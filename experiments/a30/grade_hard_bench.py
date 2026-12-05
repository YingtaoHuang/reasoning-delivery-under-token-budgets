"""Grade multi-budget hard-benchmark runs (AMC23 + AIME 24/25) with paired statistics."""
import argparse
from collections import Counter
from math import comb
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cloud"))
from eval_protocol import grade_output
from pilot import read, write


def exact_mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired_stats(a_map: dict, b_map: dict, ids: list, seed: int = 5050):
    wins = sum(a_map[i] and not b_map[i] for i in ids)
    losses = sum(b_map[i] and not a_map[i] for i in ids)
    diff = (wins - losses) / len(ids)
    rng = random.Random(seed)
    diffs = []
    for _ in range(10000):
        sample = [ids[rng.randrange(len(ids))] for _ in range(len(ids))]
        diffs.append(sum(int(a_map[i]) - int(b_map[i]) for i in sample) / len(ids))
    diffs.sort()
    return {
        "wins": wins,
        "losses": losses,
        "diff": diff,
        "ci95": [diffs[250], diffs[9750]],
        "mcnemar_p": exact_mcnemar_p(wins, losses),
    }


def grade_arm(folder: Path, refs: dict, cap: int, is_thinking: bool, is_forced: bool = False):
    seen = {}
    counts = Counter()
    by_source = {}
    details = []
    for bpath in sorted(folder.glob("batch-*.json")):
        for row in read(bpath)["rows"]:
            pid = row["problem_id"]
            if pid in seen:
                raise ValueError(f"Duplicate {pid}")
            ids = row["output_token_ids"]
            if len(ids) > cap:
                raise ValueError(f"Over cap for {pid}: {len(ids)} > {cap}")
            ref = refs[pid]
            eos = bool(row["eos"])
            app_stop = bool(row.get("application_stopped", False))
            cue_applied = bool(row.get("cue_tokens", 0) > 0)
            g = grade_output(row["output_text"], ref["reference_answer"], is_thinking, eos, not eos and len(ids) == cap)
            correct = bool(g["correct"])
            # Strict requires model-complete (not forced-app-stopped and not truncated)
            strict = correct and (not g["incomplete_output"]) and (not cue_applied)
            seen[pid] = correct
            src = ref["source"]
            by_source.setdefault(src, Counter())
            rec = dict(
                n=1,
                correct=int(correct),
                strict_correct=int(strict),
                eos=int(eos),
                app_stop=int(app_stop),
                cue_applied=int(cue_applied),
                tokens=len(ids),
            )
            counts.update(rec)
            by_source[src].update(rec)
            details.append({"problem_id": pid, "source": src, "correct": correct, "strict_correct": strict,
                            "eos": eos, "app_stop": app_stop, "cue_applied": cue_applied, "tokens": len(ids),
                            "boxed_answer": g["boxed_answer"]})
    if set(seen) != set(refs):
        raise ValueError(f"Missing predictions in {folder}: {len(seen)}/{len(refs)}")
    write(folder / "grades.json", details)
    n = len(refs)
    sub = {
        k: {
            "n": c["n"],
            "correct": c["correct"],
            "accuracy": c["correct"] / c["n"],
            "strict_correct": c["strict_correct"],
            "mean_tokens": c["tokens"] / c["n"],
        }
        for k, c in sorted(by_source.items())
    }
    aime_n = sum(by_source[s]["n"] for s in ("aime24", "aime25") if s in by_source)
    aime_c = sum(by_source[s]["correct"] for s in ("aime24", "aime25") if s in by_source)
    if aime_n:
        sub["aime24_25"] = {"n": aime_n, "correct": aime_c, "accuracy": aime_c / aime_n}
    return {
        "n": n,
        "correct": counts["correct"],
        "accuracy": counts["correct"] / n,
        "strict_correct": counts["strict_correct"],
        "eos": counts["eos"],
        "app_stop": counts["app_stop"],
        "cue_applied": counts["cue_applied"],
        "mean_tokens": counts["tokens"] / n,
        "by_source": sub,
    }, seen


def main(run_root: Path, refs_path: Path):
    refs = {r["problem_id"]: r for r in read(refs_path)}
    ids = sorted(refs)
    arms_spec = [
        ("no_think_2048", 2048, False, False),
        ("base_1024", 1024, True, False),
        ("forced_1024", 1024, True, True),
        ("full_sft_1024", 1024, True, False),
        ("base_2048", 2048, True, False),
        ("forced_2048", 2048, True, True),
        ("full_sft_2048", 2048, True, False),
        ("base_4096", 4096, True, False),
        ("forced_4096", 4096, True, True),
        ("full_sft_4096", 4096, True, False),
    ]
    results = {}
    maps = {}
    for name, cap, is_think, is_forced in arms_spec:
        folder = run_root / name
        if not folder.exists():
            continue
        res, cmap = grade_arm(folder, refs, cap, is_think, is_forced)
        results[name] = res
        maps[name] = cmap
        amc = res["by_source"].get("amc23", {})
        aime = res["by_source"].get("aime24_25", {})
        print(
            f"{name:16s} | All: {res['correct']:2d}/100 ({res['accuracy']*100:5.1f}%) "
            f"| AMC23: {amc.get('correct',0):2d}/40 | AIME24+25: {aime.get('correct',0):2d}/60 "
            f"| Strict: {res['strict_correct']:2d} | EOS: {res['eos']:2d} | MeanTok: {res['mean_tokens']:6.1f}",
            flush=True,
        )

    pairs = {}
    for a, b in [
        ("forced_2048", "base_2048"),
        ("full_sft_2048", "base_2048"),
        ("full_sft_2048", "no_think_2048"),
        ("forced_2048", "no_think_2048"),
        ("forced_4096", "base_4096"),
        ("full_sft_4096", "no_think_2048"),
        ("forced_4096", "no_think_2048"),
    ]:
        if a in maps and b in maps:
            pairs[f"{a}_vs_{b}"] = paired_stats(maps[a], maps[b], ids)

    write(run_root / "summary.json", {"arms": results, "paired": pairs})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run_root", type=Path)
    p.add_argument("--refs", type=Path, required=True)
    a = p.parse_args()
    main(a.run_root, a.refs)
