"""Measure exact </think> & EOS probability and forward/reverse KL vs. prefix position on frozen dev traces."""
import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cloud"))
from pilot import read, verify_model, write

BINS = [(0, 64), (64, 128), (128, 256), (256, 512), (512, 1024), (1024, 1536)]


def eval_model_probs(base_model, tok, dev_items, adapter_path: Path = None, ref_logprobs_cache: dict = None):
    if adapter_path is not None:
        model = PeftModel.from_pretrained(base_model, adapter_path, is_trainable=False).eval()
    else:
        model = base_model.eval()

    close_id = tok.convert_tokens_to_ids("</think>")
    eos_id = tok.eos_token_id
    stats = {f"{a}-{b}": {"close_p": [], "eos_p": [], "fwd_kl": [], "rev_kl": []} for a, b in BINS}

    for item in dev_items:
        pid = item["problem_id"]
        ids = item["full_ids"]
        p_len = item["prompt_len"]
        t = torch.tensor([ids], device="cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=t, attention_mask=torch.ones_like(t)).logits
        # Prefix prediction logits: index p_len-1 .. len(ids)-2 predict tokens p_len .. len(ids)-1
        pref_logits = logits[0, p_len - 1 : -1, :].float()
        lp = F.log_softmax(pref_logits, dim=-1)
        probs = lp.exp()
        p_close = probs[:, close_id]
        p_eos = probs[:, eos_id]

        if ref_logprobs_cache is not None and adapter_path is None:
            ref_logprobs_cache[pid] = lp.cpu()

        ref_lp = ref_logprobs_cache[pid].to("cuda") if ref_logprobs_cache and pid in ref_logprobs_cache else None
        if ref_lp is not None and adapter_path is not None:
            ref_p = ref_lp.exp()
            fwd_kl_tok = (ref_p * (ref_lp - lp)).sum(dim=-1)
            rev_kl_tok = (probs * (lp - ref_lp)).sum(dim=-1)
        else:
            fwd_kl_tok = torch.zeros(lp.shape[0], device="cuda")
            rev_kl_tok = torch.zeros(lp.shape[0], device="cuda")

        n_tok = lp.shape[0]
        for a, b in BINS:
            if a >= n_tok:
                continue
            hi = min(b, n_tok)
            key = f"{a}-{b}"
            stats[key]["close_p"].append(p_close[a:hi].mean().item())
            stats[key]["eos_p"].append(p_eos[a:hi].mean().item())
            stats[key]["fwd_kl"].append(fwd_kl_tok[a:hi].mean().item())
            stats[key]["rev_kl"].append(rev_kl_tok[a:hi].mean().item())

    if adapter_path is not None:
        # Unload adapter cleanly so base_model is untouched
        model.unload()
        del model
        torch.cuda.empty_cache()

    out = {}
    for key, d in stats.items():
        n = len(d["close_p"])
        out[key] = {
            "n_traces": n,
            "mean_close_prob": sum(d["close_p"]) / n if n else 0.0,
            "mean_eos_prob": sum(d["eos_p"]) / n if n else 0.0,
            "mean_fwd_kl": sum(d["fwd_kl"]) / n if n else 0.0,
            "mean_rev_kl": sum(d["rev_kl"]) / n if n else 0.0,
        }
    return out


def main(out_path: Path, adapters_json: str):
    adapters = json.loads(adapters_json)
    path = verify_model(ROOT)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    close_id = tok.convert_tokens_to_ids("</think>")

    # Load frozen 32 dev natural prefixes (truncated strictly before </think> and <= 1536 tokens)
    pool = {
        r["audit"]["problem_id"]: r["messages"][:2]
        for r in read(ROOT / "data/processed/pilot/dev_candidates.json")
        if r["audit"]["source"] == "gptoss-120b-high"
    }
    dev_items = []
    for bpath in sorted((ROOT / "runs/dev-cues-122066/natural").glob("batch-*.json")):
        for row in read(bpath)["rows"]:
            if row.get("sample", 0) != 0:
                continue
            pid = row["problem_id"]
            out_ids = row["output_token_ids"]
            if close_id in out_ids:
                out_ids = out_ids[: out_ids.index(close_id)]
            out_ids = out_ids[:1536]
            if len(out_ids) < 64:
                continue
            prompt_ids = tok.apply_chat_template(
                pool[pid], tokenize=True, add_generation_prompt=True, enable_thinking=True
            )
            dev_items.append({
                "problem_id": pid,
                "prompt_len": len(prompt_ids),
                "full_ids": prompt_ids + out_ids,
            })

    base = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to("cuda").eval()

    ref_cache = {}
    results = {"n_dev_traces": len(dev_items), "bins": [f"{a}-{b}" for a, b in BINS], "models": {}}
    results["models"]["base"] = eval_model_probs(base, tok, dev_items, None, ref_cache)
    print("Base done", flush=True)

    for name, apath in adapters.items():
        ap = Path(apath)
        if not ap.exists():
            print(f"Skipping missing adapter {name}: {ap}", flush=True)
            continue
        # Reload clean base to avoid any PEFT weight mutation
        clean_base = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        ).to("cuda").eval()
        results["models"][name] = eval_model_probs(clean_base, tok, dev_items, ap, ref_cache)
        del clean_base
        torch.cuda.empty_cache()
        print(f"{name} done:", {k: round(v["mean_close_prob"], 5) for k, v in results["models"][name].items()}, flush=True)

    write(out_path, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out_path", type=Path)
    p.add_argument("adapters_json", type=str)
    a = p.parse_args()
    main(a.out_path, a.adapters_json)
