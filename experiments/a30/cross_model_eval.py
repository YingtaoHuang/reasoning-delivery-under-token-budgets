"""Cross-model / cross-size diagnostic suite (DeepSeek-R1-Distill-Qwen-1.5B, Qwen3-4B) on frozen benchmarks."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cloud"))
from eval_protocol import batch_seed, evaluation_batches, grade_output, stable_hash, trim_at_eos
from pilot import digest, read, write
from .completion import first_box_end


def format_prompt(tok, messages, is_qwen3: bool, enable_thinking: bool = True, tokenize: bool = False):
    if is_qwen3:
        return tok.apply_chat_template(
            messages, tokenize=tokenize, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    # DeepSeek-R1-Distill models automatically start <think> via their chat template (no enable_thinking arg)
    return tok.apply_chat_template(messages, tokenize=tokenize, add_generation_prompt=True)


def make_gen_cfg(tok, cap: int, no_thinking: bool = False):
    from transformers import GenerationConfig
    return GenerationConfig(
        max_new_tokens=cap,
        do_sample=True,
        temperature=0.7 if no_thinking else 0.6,
        top_p=0.8 if no_thinking else 0.95,
        top_k=20,
        pad_token_id=tok.eos_token_id,
        eos_token_id=tok.eos_token_id,
    )


def run_suite(model_dir: Path, prompts_path: Path, out: Path, cap: int = 2048, batch_size: int = 10, seed: int = 6111):
    import torch
    import transformers
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        GenerationConfig,
        StoppingCriteria,
        StoppingCriteriaList,
        set_seed,
    )
    items = read(prompts_path)
    pool_sha = digest(prompts_path)
    is_qwen3 = "qwen3" in model_dir.name.lower()

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to("cuda").eval()

    close_id = tok.convert_tokens_to_ids("</think>")
    close_cue = tok.encode("\n</think>\n\n", add_special_tokens=False)
    box_only_cue = tok.encode("\nFinal answer: \\boxed{", add_special_tokens=False)
    full_cue = tok.encode("\n</think>\n\nFinal answer: \\boxed{", add_special_tokens=False)
    checkpoint = cap - 128 - len(close_cue)

    write(out / "protocol.json", {
        "model_dir": str(model_dir),
        "model_name": model_dir.name,
        "is_qwen3": is_qwen3,
        "prompts_sha256": pool_sha,
        "n": len(items),
        "cap": cap,
        "checkpoint": checkpoint,
        "batch_size": batch_size,
        "seed": seed,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
    })

    # 1. Natural thinking generation
    nat_dir = out / "natural"
    cfg = make_gen_cfg(tok, cap, no_thinking=False)
    natural_rows = {}
    for bidx, batch in enumerate(evaluation_batches(items, batch_size)):
        bseed = batch_seed(batch, seed)
        set_seed(bseed)
        texts = [format_prompt(tok, r["messages"], is_qwen3, enable_thinking=True, tokenize=False) for r in batch]
        enc = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        width = enc.input_ids.shape[1]
        torch.cuda.synchronize()
        t0 = time.monotonic()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            outs = model.generate(**enc, generation_config=cfg, use_model_defaults=False)
        torch.cuda.synchronize()
        secs = time.monotonic() - t0
        rows = []
        for r, seq in zip(batch, outs):
            ids = trim_at_eos(seq[width:].tolist(), tok.eos_token_id)
            rec = {
                "problem_id": r["problem_id"],
                "output_token_ids": ids,
                "output_text": tok.decode(ids, skip_special_tokens=False),
                "eos": bool(ids and ids[-1] == tok.eos_token_id),
            }
            rows.append(rec)
            natural_rows[r["problem_id"]] = rec
        write(nat_dir / f"batch-{bidx}.json", {"seconds": secs, "rows": rows})
        print(f"[{model_dir.name} natural] batch {bidx+1} done in {secs:.1f}s", flush=True)

    # 2. Same-prefix cue ablations: close_only, box_only, full (close+box)
    class BoxStop(StoppingCriteria):
        def __init__(self, prompt_len: int, require_close: bool):
            self.prompt_len = prompt_len
            self.require_close = require_close

        def __call__(self, input_ids, scores, **kwargs):
            text = tok.decode(input_ids[0, self.prompt_len :].tolist(), skip_special_tokens=False)
            scope = text.rsplit("</think>", 1)[-1] if self.require_close else text
            return first_box_end(scope) is not None

    cues = [
        ("close_only", close_cue, True),
        ("box_only", box_only_cue, False),
        ("full", full_cue, True),
    ]
    prompt_map = {r["problem_id"]: r["messages"] for r in items}
    for cue_name, cue_ids, req_close in cues:
        cdir = out / f"cue_{cue_name}"
        rows = []
        for item in items:
            pid = item["problem_id"]
            row = natural_rows[pid]
            orig_ids = row["output_token_ids"]
            prefix = orig_ids[:checkpoint]
            already_done = (close_id in prefix) or (tok.eos_token_id in prefix) or (len(orig_ids) <= checkpoint and row["eos"])
            if already_done:
                rows.append({
                    "problem_id": pid,
                    "checkpoint": checkpoint,
                    "prefix_sha256": stable_hash(prefix),
                    "cue_tokens": 0,
                    "answer_token_ids": [],
                    "output_token_ids": orig_ids,
                    "output_text": row["output_text"],
                    "eos": row["eos"],
                    "application_stopped": False,
                })
                continue
            prompt_ids = format_prompt(tok, prompt_map[pid], is_qwen3, enable_thinking=True, tokenize=True)
            allow = min(128, cap - len(prefix) - len(cue_ids))
            full_in = prompt_ids + prefix + cue_ids
            in_t = torch.tensor([full_in], device="cuda")
            gcfg = GenerationConfig(
                max_new_tokens=allow, do_sample=False,
                pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
            )
            stop_list = StoppingCriteriaList([BoxStop(len(prompt_ids) + len(prefix), req_close)])
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                out_seq = model.generate(
                    input_ids=in_t, attention_mask=torch.ones_like(in_t),
                    generation_config=gcfg, stopping_criteria=stop_list, use_model_defaults=False,
                )
            ans_ids = trim_at_eos(out_seq[0, len(full_in) :].tolist(), tok.eos_token_id)
            combined = prefix + cue_ids + ans_ids
            out_text = tok.decode(combined, skip_special_tokens=False)
            scope = out_text.rsplit("</think>", 1)[-1] if req_close else out_text[len(tok.decode(prefix, skip_special_tokens=False)):]
            app_stop = (first_box_end(scope) is not None) and (not ans_ids or ans_ids[-1] != tok.eos_token_id)
            rows.append({
                "problem_id": pid,
                "checkpoint": checkpoint,
                "prefix_sha256": stable_hash(prefix),
                "cue_tokens": len(cue_ids),
                "answer_token_ids": ans_ids,
                "output_token_ids": combined,
                "output_text": out_text,
                "eos": bool(ans_ids and ans_ids[-1] == tok.eos_token_id),
                "application_stopped": app_stop,
            })
        write(cdir / "rows.json", rows)
        print(f"[{model_dir.name} cue_{cue_name}] completed {len(rows)} items", flush=True)

    # 3. No-thinking baseline (only for models with native no-thinking switch, e.g. Qwen3)
    if is_qwen3:
        nt_dir = out / "no_think"
        nt_cfg = make_gen_cfg(tok, cap, no_thinking=True)
        for bidx, batch in enumerate(evaluation_batches(items, batch_size)):
            bseed = batch_seed(batch, seed)
            set_seed(bseed)
            texts = [format_prompt(tok, r["messages"], is_qwen3, enable_thinking=False, tokenize=False) for r in batch]
            enc = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
            width = enc.input_ids.shape[1]
            torch.cuda.synchronize()
            t0 = time.monotonic()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                outs = model.generate(**enc, generation_config=nt_cfg, use_model_defaults=False)
            torch.cuda.synchronize()
            secs = time.monotonic() - t0
            rows = []
            for r, seq in zip(batch, outs):
                ids = trim_at_eos(seq[width:].tolist(), tok.eos_token_id)
                rows.append({
                    "problem_id": r["problem_id"],
                    "output_token_ids": ids,
                    "output_text": tok.decode(ids, skip_special_tokens=False),
                    "eos": bool(ids and ids[-1] == tok.eos_token_id),
                })
            write(nt_dir / f"batch-{bidx}.json", {"seconds": secs, "rows": rows})
            print(f"[{model_dir.name} no_think] batch {bidx+1} done in {secs:.1f}s", flush=True)


def grade_suite(out: Path, refs_path: Path, is_math500: bool = False):
    if is_math500:
        refs = {r["unique_id"]: r["answer"] for r in map(json.loads, refs_path.read_text().splitlines())}
    else:
        refs = {r["problem_id"]: r["reference_answer"] for r in read(refs_path)}

    proto = read(out / "protocol.json")
    cap = proto["cap"]
    summary = {"model_name": proto["model_name"], "n": proto["n"], "cap": cap, "arms": {}}

    # Natural
    nat_rows = []
    for p in sorted((out / "natural").glob("batch-*.json")):
        nat_rows.extend(read(p)["rows"])
    c = Counter()
    for r in nat_rows:
        g = grade_output(r["output_text"], refs[r["problem_id"]], True, r["eos"], not r["eos"] and len(r["output_token_ids"]) == cap)
        c.update(correct=int(g["correct"]), strict=int(g["correct"] and not g["incomplete_output"]),
                 eos=int(r["eos"]), tokens=len(r["output_token_ids"]))
    summary["arms"]["natural"] = {
        "correct": c["correct"], "strict": c["strict"], "eos": c["eos"], "mean_tokens": c["tokens"] / len(nat_rows)
    }

    # Cues (content vs protocol correctness!)
    for cue_name in ("close_only", "box_only", "full"):
        cpath = out / f"cue_{cue_name}/rows.json"
        if not cpath.exists():
            continue
        rows = read(cpath)
        cc = Counter()
        for r in rows:
            gold = refs[r["problem_id"]]
            g_proto = grade_output(r["output_text"], gold, True, r["eos"], not r["eos"] and len(r["output_token_ids"]) == cap)
            g_content = grade_output(r["output_text"], gold, False, r["eos"], not r["eos"] and len(r["output_token_ids"]) == cap)
            trig = r["cue_tokens"] > 0
            cc.update(
                protocol_correct=int(g_proto["correct"]),
                content_correct=int(g_content["correct"]),
                triggered=int(trig),
                trig_proto=int(trig and g_proto["correct"]),
                trig_content=int(trig and g_content["correct"]),
                tokens=len(r["output_token_ids"]),
            )
        summary["arms"][f"cue_{cue_name}"] = {
            "protocol_correct": cc["protocol_correct"],
            "content_correct": cc["content_correct"],
            "triggered_n": cc["triggered"],
            "triggered_protocol_correct": cc["trig_proto"],
            "triggered_content_correct": cc["trig_content"],
            "mean_tokens": cc["tokens"] / len(rows),
        }

    # No-think
    if (out / "no_think").exists():
        nt_rows = []
        for p in sorted((out / "no_think").glob("batch-*.json")):
            nt_rows.extend(read(p)["rows"])
        c = Counter()
        for r in nt_rows:
            g = grade_output(r["output_text"], refs[r["problem_id"]], False, r["eos"], not r["eos"] and len(r["output_token_ids"]) == cap)
            c.update(correct=int(g["correct"]), strict=int(g["correct"] and not g["incomplete_output"]),
                     eos=int(r["eos"]), tokens=len(r["output_token_ids"]))
        summary["arms"]["no_think"] = {
            "correct": c["correct"], "strict": c["strict"], "eos": c["eos"], "mean_tokens": c["tokens"] / len(nt_rows)
        }

    write(out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run")
    pr.add_argument("model_dir", type=Path)
    pr.add_argument("prompts", type=Path)
    pr.add_argument("out", type=Path)
    pr.add_argument("--cap", type=int, default=2048)
    pr.add_argument("--batch-size", type=int, default=10)
    pr.add_argument("--seed", type=int, default=6111)

    pg = sub.add_parser("grade")
    pg.add_argument("out", type=Path)
    pg.add_argument("refs", type=Path)
    pg.add_argument("--math500", action="store_true")

    a = p.parse_args()
    if a.cmd == "run":
        run_suite(a.model_dir, a.prompts, a.out, a.cap, a.batch_size, a.seed)
    else:
        grade_suite(a.out, a.refs, a.math500)
