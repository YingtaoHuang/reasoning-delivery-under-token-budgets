"""Multi-budget evaluation runner on frozen external prompts (AMC23 + AIME 24/25) on A100 or A30."""
import argparse
from pathlib import Path
import sys
import time

import torch
import transformers
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    StoppingCriteria,
    StoppingCriteriaList,
    set_seed,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cloud"))
from eval_protocol import batch_seed, evaluation_batches, generation_config, question_seed, stable_hash, trim_at_eos
from pilot import digest, read, verify_model, write
from .completion import first_box_end


def run_natural(out: Path, prompts_path: Path, cap: int, no_thinking: bool, batch_size: int,
                seed: int, adapter_dir: Path = None, label: str = "natural"):
    items = read(prompts_path)
    pool_sha = digest(prompts_path)
    path = verify_model(ROOT)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to("cuda")
    adapter_sha = None
    if adapter_dir is not None:
        val = read(adapter_dir / "summary.json")
        adapter_sha = val["adapter_sha256"]
        if adapter_sha != digest(adapter_dir / "adapter/adapter_model.safetensors"):
            raise ValueError("Adapter SHA mismatch")
        model = PeftModel.from_pretrained(model, adapter_dir / "adapter", is_trainable=False)
    model.eval()

    policy = read(ROOT / "cloud/comparison_config.json")["evaluation"]
    policy.update(max_new_tokens=cap, batch_size=batch_size, enable_thinking=not no_thinking)
    if no_thinking:
        policy.update(temperature=0.7, top_p=0.8)
    cfg = generation_config(model, tok, policy)

    write(out / "protocol.json", {
        "label": label,
        "ids": [r["problem_id"] for r in items],
        "pool_sha256": pool_sha,
        "adapter_sha256": adapter_sha,
        "policy": policy,
        "seed": seed,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "model_revision": read(ROOT / "cloud/model_files.json")["revision"],
    })

    for index, batch in enumerate(evaluation_batches(items, batch_size)):
        bseed = batch_seed(batch, seed)
        set_seed(bseed)
        texts = [
            tok.apply_chat_template(
                r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=policy["enable_thinking"]
            )
            for r in batch
        ]
        encoded = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        width = encoded.input_ids.shape[1]
        torch.cuda.synchronize()
        started = time.monotonic()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = model.generate(**encoded, generation_config=cfg, use_model_defaults=False)
        torch.cuda.synchronize()
        seconds = time.monotonic() - started
        rows = []
        for row, seq in zip(batch, outputs):
            ids = trim_at_eos(seq[width:].tolist(), tok.eos_token_id)
            rows.append({
                "problem_id": row["problem_id"],
                "seed": bseed,
                "output_token_ids": ids,
                "output_text": tok.decode(ids, skip_special_tokens=False),
                "eos": ids[-1] == tok.eos_token_id,
            })
        target = out / f"batch-{index}.json"
        tmp = target.with_suffix(".tmp")
        write(tmp, {"seconds": seconds, "rows": rows})
        tmp.rename(target)
        print(f"[{label} B={cap}] batch {index+1} done in {seconds:.1f}s", flush=True)


def run_forced(source: Path, out: Path, prompts_path: Path, cap: int, label: str = "forced"):
    """Same-prefix forced completion with application first-balanced-box stop at t = cap - 128 - len(close_cue)."""
    protocol = read(source / "protocol.json")
    prompts = {r["problem_id"]: r["messages"] for r in read(prompts_path)}
    if digest(prompts_path) != protocol["pool_sha256"] or protocol["policy"]["max_new_tokens"] != cap:
        raise ValueError("Source trajectory protocol mismatch")

    path = verify_model(ROOT)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to("cuda").eval()

    close_cue = tok.encode("\n</think>\n\n", add_special_tokens=False)
    close_id = tok.convert_tokens_to_ids("</think>")
    answer_stub = tok.encode("\n</think>\n\nFinal answer: \\boxed{", add_special_tokens=False)
    checkpoint = cap - 128 - len(close_cue)

    class BoxComplete(StoppingCriteria):
        def __init__(self, prompt_tokens):
            self.prompt_tokens = prompt_tokens

        def __call__(self, input_ids, scores, **kwargs):
            text = tok.decode(input_ids[0, self.prompt_tokens :].tolist(), skip_special_tokens=False)
            final_text = text.rsplit("</think>", 1)[-1]
            return first_box_end(final_text) is not None

    write(out / "protocol.json", {
        "label": label,
        "source": str(source),
        "source_protocol_sha": digest(source / "protocol.json"),
        "pool_sha256": protocol["pool_sha256"],
        "ids": protocol["ids"],
        "checkpoint": checkpoint,
        "cue_ids": answer_stub,
        "cap": cap,
        "stop_box": True,
        "gpu": torch.cuda.get_device_name(),
    })

    for bpath in sorted(source.glob("batch-*.json")):
        source_rows = read(bpath)["rows"]
        results = []
        for row in source_rows:
            pid = row["problem_id"]
            prompt_ids = tok.apply_chat_template(
                prompts[pid], tokenize=True, add_generation_prompt=True, enable_thinking=True
            )
            orig_ids = row["output_token_ids"]
            prefix = orig_ids[:checkpoint]
            already_closed = (close_id in prefix) or (tok.eos_token_id in prefix) or (len(orig_ids) <= checkpoint and row["eos"])
            if already_closed:
                results.append({
                    "problem_id": pid,
                    "checkpoint": checkpoint,
                    "prefix_sha256": stable_hash(prefix),
                    "cue_tokens": 0,
                    "answer_token_ids": [],
                    "output_token_ids": orig_ids,
                    "output_text": row["output_text"],
                    "eos": row["eos"],
                    "application_stopped": False,
                    "seconds": 0.0,
                })
                continue

            allow = min(128, cap - len(prefix) - len(answer_stub))
            full_in = prompt_ids + prefix + answer_stub
            in_tensor = torch.tensor([full_in], device="cuda")
            cfg = GenerationConfig(
                max_new_tokens=allow,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
                eos_token_id=tok.eos_token_id,
            )
            criteria = StoppingCriteriaList([BoxComplete(len(prompt_ids))])
            torch.cuda.synchronize()
            started = time.monotonic()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                out_seq = model.generate(
                    input_ids=in_tensor,
                    attention_mask=torch.ones_like(in_tensor),
                    generation_config=cfg,
                    stopping_criteria=criteria,
                    use_model_defaults=False,
                )
            torch.cuda.synchronize()
            secs = time.monotonic() - started
            ans_ids = trim_at_eos(out_seq[0, len(full_in) :].tolist(), tok.eos_token_id)
            combined = prefix + answer_stub + ans_ids
            out_text = tok.decode(combined, skip_special_tokens=False)
            final_text = out_text.rsplit("</think>", 1)[-1]
            app_stopped = (first_box_end(final_text) is not None) and (not ans_ids or ans_ids[-1] != tok.eos_token_id)
            results.append({
                "problem_id": pid,
                "checkpoint": checkpoint,
                "prefix_sha256": stable_hash(prefix),
                "cue_tokens": len(answer_stub),
                "answer_token_ids": ans_ids,
                "output_token_ids": combined,
                "output_text": out_text,
                "eos": bool(ans_ids and ans_ids[-1] == tok.eos_token_id),
                "application_stopped": app_stopped,
                "seconds": secs,
            })
        target = out / bpath.name
        tmp = target.with_suffix(".tmp")
        write(tmp, {"rows": results})
        tmp.rename(target)
        print(f"[{label} B={cap}] {bpath.name} done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pn = sub.add_parser("natural")
    pn.add_argument("out", type=Path)
    pn.add_argument("--prompts", type=Path, required=True)
    pn.add_argument("--cap", type=int, required=True)
    pn.add_argument("--no-thinking", action="store_true")
    pn.add_argument("--batch-size", type=int, default=8)
    pn.add_argument("--seed", type=int, default=6111)
    pn.add_argument("--adapter-dir", type=Path, default=None)
    pn.add_argument("--label", type=str, default="natural")

    pf = sub.add_parser("forced")
    pf.add_argument("source", type=Path)
    pf.add_argument("out", type=Path)
    pf.add_argument("--prompts", type=Path, required=True)
    pf.add_argument("--cap", type=int, required=True)
    pf.add_argument("--label", type=str, default="forced")

    a = p.parse_args()
    if a.cmd == "natural":
        run_natural(a.out, a.prompts, a.cap, a.no_thinking, a.batch_size, a.seed, a.adapter_dir, a.label)
    else:
        run_forced(a.source, a.out, a.prompts, a.cap, a.label)
