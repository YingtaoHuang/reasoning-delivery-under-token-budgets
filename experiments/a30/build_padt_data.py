"""Build Prefix-Anchored Delivery Tuning (PADT) and Self-Prefix CE datasets from frozen student prefixes."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cloud"))
from pilot import digest, read, verify_model, write


def main(out: Path):
    if out.exists():
        raise FileExistsError(out)
    from transformers import AutoTokenizer

    source = ROOT / "runs/posttraining-126125"
    suffix_ctrl = ROOT / "runs/revision-suffix-data-20261204"
    manifest = read(source / "data_manifest.json")
    selection = read(source / "selection.json")
    suffix = read(source / "suffix-data.json")
    permutation = read(suffix_ctrl / "permutation.json")

    if len(selection) != 76 or len(suffix) != 76 or len(permutation) != 228:
        raise ValueError("Unexpected source dimensions")
    if digest(source / "selection.json") != manifest["selection_sha256"]:
        raise ValueError("Selection SHA mismatch")

    pool_path = ROOT / "data/processed/pilot/train_candidates.json"
    pool = {
        r["audit"]["problem_id"]: r
        for r in read(pool_path)
        if r["audit"]["source"] == "gptoss-120b-high"
    }
    tok = AutoTokenizer.from_pretrained(verify_model(ROOT), local_files_only=True)

    base_padt = []
    base_self_ce = []
    for index, selected in enumerate(selection):
        pid = selected["problem_id"]
        orig = suffix[index]
        ids = orig["input_ids"]
        labels = orig["labels"]
        prompt = tok.apply_chat_template(
            pool[pid]["messages"][:2],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        if ids[: len(prompt)] != prompt:
            raise ValueError(f"Prompt mismatch for {pid}")
        suffix_start = next(i for i, v in enumerate(labels) if v != -100)
        prefix_start = len(prompt)
        if suffix_start - prefix_start != selected["prefix_tokens"]:
            raise ValueError(f"Prefix length mismatch for {pid}")
        if any(v == -100 for v in labels[suffix_start:]):
            raise ValueError(f"Unexpected mask inside suffix for {pid}")

        padt_item = {
            "problem_id": pid,
            "input_ids": ids,
            "attention_mask": orig["attention_mask"],
            "labels": labels,
            "prefix_start": prefix_start,
            "suffix_start": suffix_start,
        }
        self_ce_labels = [-100] * prefix_start + ids[prefix_start:]
        self_ce_item = {
            "problem_id": pid,
            "input_ids": ids,
            "attention_mask": orig["attention_mask"],
            "labels": self_ce_labels,
            "prefix_start": prefix_start,
            "suffix_start": suffix_start,
        }
        base_padt.extend([padt_item, padt_item, padt_item])
        base_self_ce.extend([self_ce_item, self_ce_item, self_ce_item])

    padt_rows = [base_padt[i] for i in permutation]
    self_ce_rows = [base_self_ce[i] for i in permutation]
    if len(padt_rows) != 228 or len(self_ce_rows) != 228:
        raise ValueError("Unexpected permuted dataset length")

    write(out / "padt-data.json", padt_rows)
    write(out / "self_prefix_ce-data.json", self_ce_rows)
    write(out / "permutation.json", permutation)
    write(out / "data_manifest.json", {
        "n": 228,
        "unique_train_questions": 76,
        "zero_external_teacher": True,
        "source_selection_sha256": digest(source / "selection.json"),
        "source_suffix_sha256": digest(source / "suffix-data.json"),
        "source_permutation_sha256": digest(suffix_ctrl / "permutation.json"),
        "data_sha256": {
            "padt": digest(out / "padt-data.json"),
            "self_prefix_ce": digest(out / "self_prefix_ce-data.json"),
        },
        "tokens": {
            "padt": {
                "input_tokens": sum(len(r["input_ids"]) for r in padt_rows),
                "prefix_anchor_tokens": sum(r["suffix_start"] - r["prefix_start"] for r in padt_rows),
                "suffix_loss_tokens": sum(sum(v != -100 for v in r["labels"][1:]) for r in padt_rows),
            },
            "self_prefix_ce": {
                "input_tokens": sum(len(r["input_ids"]) for r in self_ce_rows),
                "loss_tokens": sum(sum(v != -100 for v in r["labels"][1:]) for r in self_ce_rows),
            },
        },
    })
    print(read(out / "data_manifest.json"), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
