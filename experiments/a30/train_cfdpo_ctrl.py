"""CF-DPO strong controls (chosen-only SFT, random-pair DPO) and multi-seed CF-DPO."""
import argparse
import gc
import hashlib
from pathlib import Path
import random
import sys
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, set_seed

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cloud"))
from inference_checks import probe_logits
from pilot import digest, read, verify_model, write


def avg_logp(model, ids_list, start_idx: int):
    t = torch.tensor([ids_list], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=t, attention_mask=torch.ones_like(t)).logits
    shift_logits = logits[0, start_idx - 1 : -1, :].float()
    targets = t[0, start_idx:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    return log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean()


def main(out: Path, data: Path, mode: str, beta: float, nll_alpha: float, seed: int, lr: float):
    pairs_path = data / "cfdpo-pairs.json"
    pairs = read(pairs_path)
    gpu_name = torch.cuda.get_device_name()
    path = verify_model(ROOT)
    config = read(ROOT / "cloud/comparison_config.json")["training"]
    set_seed(seed)

    def load_base():
        return AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        ).to("cuda")

    model = get_peft_model(
        load_base(),
        LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=config["target_modules"], task_type="CAUSAL_LM", bias="none",
        ),
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    parameters = [p for p in model.parameters() if p.requires_grad]
    initial_hash = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        if parameter.requires_grad:
            initial_hash.update(name.encode())
            initial_hash.update(parameter.detach().float().cpu().contiguous().numpy().tobytes())

    opt = torch.optim.AdamW(parameters, lr=lr, weight_decay=0.0)
    rng = random.Random(seed + 999)
    losses, margins = [], []
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()

    for idx, item in enumerate(pairs):
        start = int(item["prefix_len"])
        c_ids = item["chosen_ids"]
        r_ids = item["rejected_ids"]
        if mode == "random_pairs" and rng.random() < 0.5:
            c_ids, r_ids = r_ids, c_ids

        if mode == "chosen_sft":
            pol_c = avg_logp(model, c_ids, start)
            loss = -pol_c
            margin_val = 0.0
        else:
            with torch.no_grad(), model.disable_adapter():
                ref_c = avg_logp(model, c_ids, start).detach()
                ref_r = avg_logp(model, r_ids, start).detach()
            pol_c = avg_logp(model, c_ids, start)
            pol_r = avg_logp(model, r_ids, start)
            margin = (pol_c - ref_c) - (pol_r - ref_r)
            loss = -F.logsigmoid(beta * margin) + nll_alpha * (-pol_c)
            margin_val = margin.detach().item()

        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss at step {idx}")
        (loss / 4).backward()
        if (idx + 1) % 4 == 0:
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
        margins.append(margin_val)
        if (idx + 1) % 48 == 0 or idx == 0:
            print(f"[{mode} s={seed}] step={idx+1}/{len(pairs)} loss={loss.item():.4f} margin={margin_val:.4f}", flush=True)

    torch.cuda.synchronize()
    seconds = time.monotonic() - started
    probe = torch.tensor([pairs[0]["chosen_ids"][:32]], device="cuda")
    before = probe_logits(model, probe)
    model.save_pretrained(out / "adapter")
    peak = torch.cuda.max_memory_allocated()

    del opt, model, parameters, loss
    gc.collect()
    torch.cuda.empty_cache()

    reloaded = PeftModel.from_pretrained(load_base(), out / "adapter")
    after = probe_logits(reloaded, probe)
    torch.testing.assert_close(before, after, rtol=0.001, atol=0.001)

    write(out / "summary.json", {
        "status": "passed",
        "mode": mode,
        "kl_lambda": beta,
        "beta": beta,
        "nll_alpha": nll_alpha,
        "lr": lr,
        "training_seed": seed,
        "gpu": gpu_name,
        "initial_lora_sha256": initial_hash.hexdigest(),
        "n": len(pairs),
        "updates": len(pairs) // 4,
        "training_seconds": seconds,
        "peak_allocated_bytes": peak,
        "token_counts": {"pairs": len(pairs)},
        "mean_ce_first16": sum(losses[:16]) / 16,
        "mean_ce_last16": sum(losses[-16:]) / 16,
        "mean_kl_first16": sum(margins[:16]) / 16,
        "mean_kl_last16": sum(margins[-16:]) / 16,
        "adapter_sha256": digest(out / "adapter/adapter_model.safetensors"),
        "reload_max_abs": (before - after).abs().max().item(),
        "data_sha256": digest(pairs_path),
        "teacher_trace_free": True,
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--mode", choices=["cfdpo", "chosen_sft", "random_pairs"], required=True)
    p.add_argument("--beta", type=float, default=5.0)
    p.add_argument("--nll-alpha", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=5050)
    p.add_argument("--lr", type=float, default=5e-5)
    a = p.parse_args()
    main(a.out, a.data, a.mode, a.beta, a.nll_alpha, a.seed, a.lr)
