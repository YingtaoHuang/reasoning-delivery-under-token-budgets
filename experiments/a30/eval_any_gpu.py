"""Hardware-agnostic adapter evaluation (A30 or A100) preserving exact generation protocol."""
import argparse
from pathlib import Path
import sys
import time

import torch
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cloud"))
from pilot import digest, read, verify_model, write
from eval_protocol import batch_seed, evaluation_batches, generation_config, trim_at_eos
from .profile import load_prompts


def main(out: Path, adapter_dir: Path, split: str = "dev", n: int = 32, prompts: Path = None,
         cap: int = 2048, batch_size: int = 4, seed: int = 6111, label: str = "adapter"):
    if torch.cuda.device_count() != 1:
        raise ValueError(f"Expected single GPU, got {torch.cuda.device_count()}")
    validation = read(adapter_dir / "summary.json")
    adapter = adapter_dir / "adapter"
    if validation["adapter_sha256"] != digest(adapter / "adapter_model.safetensors") or validation["status"] != "passed":
        raise ValueError("Unverified adapter")

    items, pool_sha = load_prompts(split, n, prompts)
    path = verify_model(ROOT)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tok.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to("cuda")
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False).eval()

    policy = read(ROOT / "cloud/comparison_config.json")["evaluation"]
    policy.update(max_new_tokens=cap, batch_size=batch_size, enable_thinking=True)
    config = generation_config(model, tok, policy)

    write(out / "protocol.json", {
        "ids": [r["problem_id"] for r in items],
        "pool_sha256": pool_sha,
        "adapter_sha256": validation["adapter_sha256"],
        "method": label,
        "split": split,
        "policy": policy,
        "seed": seed,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "source_sha256": digest(Path(__file__)),
        "model_revision": read(ROOT / "cloud/model_files.json")["revision"],
    })
    for index, batch in enumerate(evaluation_batches(items, batch_size)):
        set_seed(batch_seed(batch, seed))
        texts = [
            tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=True)
            for r in batch
        ]
        encoded = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        width = encoded.input_ids.shape[1]
        torch.cuda.synchronize()
        started = time.monotonic()
        with torch.inference_mode():
            output = model.generate(**encoded, generation_config=config, use_model_defaults=False)
        torch.cuda.synchronize()
        seconds = time.monotonic() - started
        rows = []
        for r, tokens in zip(batch, output):
            ids = trim_at_eos(tokens[width:].tolist(), tok.eos_token_id)
            rows.append({
                "problem_id": r["problem_id"],
                "output_token_ids": ids,
                "output_text": tok.decode(ids, skip_special_tokens=False),
                "eos": ids[-1] == tok.eos_token_id,
            })
        write(out / f"batch-{index}.json", {"seconds": seconds, "rows": rows})
        print(f"[{label}] batch {index+1} done in {seconds:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("adapter_dir", type=Path)
    p.add_argument("--split", choices=["dev", "external"], default="dev")
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--prompts", type=Path, default=None)
    p.add_argument("--cap", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=6111)
    p.add_argument("--label", type=str, default="padt")
    a = p.parse_args()
    main(a.out, a.adapter_dir, a.split, a.n, a.prompts, a.cap, a.batch_size, a.seed, a.label)
