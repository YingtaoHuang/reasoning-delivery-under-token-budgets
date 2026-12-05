"""Build Same-Prefix Counterfactual DPO preference pairs (zero external teacher) from frozen student rollouts."""
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cloud"))
from pilot import digest, read, verify_model, write

POINTS = (512, 1024, 1536)


def main(out: Path):
    if out.exists():
        raise FileExistsError(out)
    from transformers import AutoTokenizer

    source = ROOT / "runs/posttraining-126125"
    profile = ROOT / "runs/profile-121494"
    selection = read(source / "selection.json")
    labels_list = read(source / "readiness_labels.json")
    pool = {
        r["audit"]["problem_id"]: r
        for r in read(ROOT / "data/processed/pilot/train_candidates.json")
        if r["audit"]["source"] == "gptoss-120b-high"
    }
    natural = {}
    for bpath in sorted(profile.glob("batch-*.json")):
        for row in read(bpath)["rows"]:
            if row.get("sample", 0) == 0:
                natural[row["problem_id"]] = row

    # Load actual forced outputs at each checkpoint so premature wrong stops use real model outputs
    forced_by_pt = {}
    for pt in POINTS:
        by_pid = {}
        for bpath in sorted((source / f"train-t{pt}").glob("batch-*.json")):
            for row in read(bpath):
                by_pid[row["problem_id"]] = row
        forced_by_pt[pt] = by_pid

    ready_map = {(r["problem_id"], r["checkpoint"]): r for r in labels_list}
    tok = AutoTokenizer.from_pretrained(verify_model(ROOT), local_files_only=True)

    pairs = []
    n_stop_ready = 0
    n_dont_stop_early = 0

    for sel in selection:
        pid = sel["problem_id"]
        t_star = sel["checkpoint"]
        ans = sel["target_answer"]
        prompt = tok.apply_chat_template(
            pool[pid]["messages"][:2], tokenize=True, add_generation_prompt=True, enable_thinking=True
        )
        nat_ids = natural[pid]["output_token_ids"]
        good_suffix = tok.encode(
            "\n</think>\n\nFinal answer: " + r"\boxed{" + ans + "}", add_special_tokens=False
        ) + [tok.eos_token_id]

        # Type 1: Stop-when-ready (at t*, chosen = close+correct box, rejected = continue rambling past t*)
        prefix_star = nat_ids[:t_star]
        overrun_tail = nat_ids[t_star : min(len(nat_ids), t_star + 256)]
        if len(overrun_tail) >= 16:
            chosen_ids = prompt + prefix_star + good_suffix
            rejected_ids = prompt + prefix_star + overrun_tail
            if len(chosen_ids) <= 4096 and len(rejected_ids) <= 4096:
                pairs.append({
                    "problem_id": pid,
                    "pair_type": "stop_when_ready",
                    "prefix_len": len(prompt) + len(prefix_star),
                    "prompt_len": len(prompt),
                    "chosen_ids": chosen_ids,
                    "rejected_ids": rejected_ids,
                })
                n_stop_ready += 1

        # Type 2: Don't-stop-early (at t_early < t* where forced completion failed,
        # chosen = continue to t* + close + correct box, rejected = premature wrong forced completion at t_early)
        for t_early in POINTS:
            if t_early >= t_star:
                continue
            lbl = ready_map.get((pid, t_early))
            frow = forced_by_pt[t_early].get(pid)
            if lbl and lbl["triggered"] and (not lbl["ready"]) and frow and frow["cue_tokens"] > 0:
                prefix_early = nat_ids[:t_early]
                # Chosen continues from t_early to t* and delivers correct answer
                chosen_ids = prompt + nat_ids[:t_star] + good_suffix
                # Rejected is the actual premature forced completion at t_early (+ EOS)
                rej_suffix = frow["output_token_ids"][t_early:]
                if not rej_suffix or rej_suffix[-1] != tok.eos_token_id:
                    rej_suffix = rej_suffix + [tok.eos_token_id]
                rejected_ids = prompt + prefix_early + rej_suffix
                if len(chosen_ids) <= 4096 and len(rejected_ids) <= 4096:
                    pairs.append({
                        "problem_id": pid,
                        "pair_type": "dont_stop_early",
                        "prefix_len": len(prompt) + len(prefix_early),
                        "prompt_len": len(prompt),
                        "chosen_ids": chosen_ids,
                        "rejected_ids": rejected_ids,
                    })
                    n_dont_stop_early += 1

    # Duplicate to 2 epochs with deterministic shuffle; trim to multiple of 4 for exact accumulation
    rng = random.Random(5050)
    epoch1 = list(pairs)
    epoch2 = list(pairs)
    rng.shuffle(epoch1)
    rng.shuffle(epoch2)
    all_pairs = epoch1 + epoch2
    rem = len(all_pairs) % 4
    if rem:
        all_pairs = all_pairs[:-rem]

    write(out / "cfdpo-pairs.json", all_pairs)
    write(out / "data_manifest.json", {
        "unique_pairs": len(pairs),
        "n_stop_when_ready": n_stop_ready,
        "n_dont_stop_early": n_dont_stop_early,
        "total_training_pairs": len(all_pairs),
        "updates": len(all_pairs) // 4,
        "zero_external_teacher": True,
        "data_sha256": digest(out / "cfdpo-pairs.json"),
    })
    print(read(out / "data_manifest.json"), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
