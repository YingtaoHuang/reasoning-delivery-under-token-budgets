"""Grade PADT / zero-teacher adapters on the frozen 32-question dev set (and optional 100-question final set)."""
import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cloud"))
from eval_protocol import grade_output
from pilot import digest, read, write


def grade_folder(folder: Path, gold: dict, expected_n: int, cap: int = 2048):
    protocol = read(folder / "protocol.json")
    seen, counts, details, seconds = set(), Counter(), [], 0.0
    think_lens = []
    for path in sorted(folder.glob("batch-*.json")):
        batch = read(path)
        seconds += batch["seconds"]
        for row in batch["rows"]:
            pid, ids = row["problem_id"], row["output_token_ids"]
            if pid in seen or len(ids) > cap:
                raise ValueError(f"Invalid prediction for {pid}: len={len(ids)}")
            seen.add(pid)
            text = row["output_text"]
            closed = "</think>" in text
            if closed:
                pre_part = text.split("</think>", 1)[0]
                # approximate token ratio if token id for </think> isn't needed; exact check below
            grade = grade_output(text, gold[pid], True, row["eos"], not row["eos"] and len(ids) == cap)
            counts.update(
                correct=int(grade["correct"]),
                strict_correct=int(grade["correct"] and not grade["incomplete_output"]),
                eos=int(row["eos"]),
                closed_thinking=int(closed),
                tokens=len(ids),
                short_output=int(len(ids) < 256),
            )
            details.append({"problem_id": pid, **grade, "generated_tokens": len(ids), "closed_thinking": closed})
            think_lens.append(len(ids))
    if seen != set(protocol["ids"]) or len(seen) != expected_n:
        raise ValueError(f"Incomplete predictions: got {len(seen)}, expected {expected_n}")
    write(folder / "grades.json", details)
    return {
        "n": expected_n,
        "counts": dict(counts),
        "accuracy": counts["correct"] / expected_n,
        "strict_accuracy": counts["strict_correct"] / expected_n,
        "mean_tokens": counts["tokens"] / expected_n,
        "generation_seconds": seconds,
    }


def main(run: Path, label: str, split: str = "dev"):
    fit = read(run / f"{label}-fit/summary.json")
    folder = run / f"{label}-{split}"
    protocol = read(folder / "protocol.json")
    if protocol["adapter_sha256"] != fit["adapter_sha256"]:
        raise ValueError("Fit/evaluation adapter SHA mismatch")

    if split == "dev":
        pool = ROOT / "data/processed/pilot/dev_candidates.json"
        if digest(pool) != protocol["pool_sha256"]:
            raise ValueError("Dev pool hash mismatch")
        gold = {r["audit"]["problem_id"]: r["audit"]["reference_answer"] for r in read(pool)}
        res = grade_folder(folder, gold, expected_n=32)
    else:
        import json
        bench = ROOT / "data/raw/MATH-500/test.jsonl"
        gold = {r["unique_id"]: r["answer"] for r in map(json.loads, bench.read_text().splitlines())}
        res = grade_folder(folder, gold, expected_n=100)

    out_summary = {
        "completed": True,
        "label": label,
        "split": split,
        "mode": fit["mode"],
        "kl_lambda": fit["kl_lambda"],
        "training_seed": fit["training_seed"],
        "gpu": fit["gpu"],
        "zero_external_teacher": True,
        "training_seconds": fit["training_seconds"],
        "peak_allocated_bytes": fit["peak_allocated_bytes"],
        "train_token_counts": fit["token_counts"],
        "mean_ce_first16": fit["mean_ce_first16"],
        "mean_ce_last16": fit["mean_ce_last16"],
        "mean_kl_first16": fit["mean_kl_first16"],
        "mean_kl_last16": fit["mean_kl_last16"],
        "adapter_sha256": fit["adapter_sha256"],
        "initial_lora_sha256": fit["initial_lora_sha256"],
        **res,
    }
    write(run / f"{label}-{split}-summary.json", out_summary)
    print(
        f"[GRADE {label} / {split}] correct={res['counts']['correct']}/{res['n']} "
        f"strict={res['counts']['strict_correct']}/{res['n']} eos={res['counts']['eos']}/{res['n']} "
        f"mean_tok={res['mean_tokens']:.1f} short<256={res['counts']['short_output']} "
        f"kl_last16={fit['mean_kl_last16']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("label")
    p.add_argument("--split", choices=["dev", "final100"], default="dev")
    a = p.parse_args()
    main(a.run, a.label, a.split)
