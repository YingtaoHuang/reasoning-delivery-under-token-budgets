"""Prefix-Anchored Delivery Tuning (PADT) trainer with zero-extra-VRAM PEFT reference KL."""
import argparse
import gc
import hashlib
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cloud"))
from pilot import digest, read, verify_model, write
from inference_checks import probe_logits


def compute_padt_loss(model, item, kl_lambda: float, chunk_size: int = 256):
    """Compute suffix CE + lambda * forward KL(pi_ref || pi_theta) on student prefix."""
    input_ids = torch.tensor([item["input_ids"]], device="cuda")
    attention_mask = torch.tensor([item["attention_mask"]], device="cuda")
    prefix_start = int(item["prefix_start"])
    suffix_start = int(item["suffix_start"])

    # Reference logits on student prefix only, using PEFT disable_adapter() (zero extra model copy)
    if kl_lambda > 0.0:
        with torch.no_grad(), model.disable_adapter(), torch.autocast("cuda", dtype=torch.bfloat16):
            ref_logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        ref_prefix = ref_logits[0, prefix_start - 1 : suffix_start - 1, :].detach()
        del ref_logits
    else:
        ref_prefix = None

    # Policy forward pass with LoRA adapter enabled
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

    # Suffix cross-entropy loss in fp32
    suf_logits = logits[0, suffix_start - 1 : -1, :].float()
    suf_targets = input_ids[0, suffix_start:]
    ce_loss = F.cross_entropy(suf_logits, suf_targets)

    # Chunked forward KL over prefix tokens: D_KL(pi_ref || pi_theta)
    if kl_lambda > 0.0:
        pol_prefix = logits[0, prefix_start - 1 : suffix_start - 1, :]
        n_pref = pol_prefix.shape[0]
        kl_sum = torch.zeros((), device=logits.device, dtype=torch.float32)
        for s in range(0, n_pref, chunk_size):
            e = min(s + chunk_size, n_pref)
            lp_ref = F.log_softmax(ref_prefix[s:e].float(), dim=-1)
            lp_pol = F.log_softmax(pol_prefix[s:e].float(), dim=-1)
            kl_sum = kl_sum + (lp_ref.exp() * (lp_ref - lp_pol)).sum()
        kl_loss = kl_sum / n_pref
        total_loss = ce_loss + kl_lambda * kl_loss
    else:
        kl_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
        total_loss = ce_loss

    return total_loss, ce_loss.detach().item(), kl_loss.detach().item()


def compute_self_ce_loss(model, item):
    """Standard CE loss over both student prefix and suffix (zero external teacher)."""
    batch = {
        "input_ids": torch.tensor([item["input_ids"]], device="cuda"),
        "attention_mask": torch.tensor([item["attention_mask"]], device="cuda"),
        "labels": torch.tensor([item["labels"]], device="cuda"),
    }
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(**batch).loss
    return loss, loss.detach().item(), 0.0


def main(out: Path, data: Path, mode: str, kl_lambda: float, seed: int, lr: float):
    manifest = read(data / "data_manifest.json")
    data_key = "self_prefix_ce" if mode == "self_prefix_ce" else "padt"
    data_path = data / f"{data_key}-data.json"
    if digest(data_path) != manifest["data_sha256"][data_key]:
        raise ValueError("PADT training data SHA mismatch")
    if torch.cuda.device_count() != 1:
        raise ValueError(f"Expected single GPU, got {torch.cuda.device_count()}")

    gpu_name = torch.cuda.get_device_name()
    path = verify_model(ROOT)
    examples = read(data_path)
    if len(examples) != manifest["n"] or len(examples) % 4:
        raise ValueError("Unexpected training dataset length")

    config = read(ROOT / "cloud/comparison_config.json")["training"]
    set_seed(seed)

    def load_base():
        return AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        ).to("cuda")

    model = get_peft_model(
        load_base(),
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=config["target_modules"],
            task_type="CAUSAL_LM",
            bias="none",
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
    ce_losses, kl_losses, total_losses = [], [], []
    counts = dict(input_tokens=0, prefix_anchor_tokens=0, suffix_loss_tokens=0)

    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    for index, item in enumerate(examples):
        if mode == "self_prefix_ce":
            loss, ce_val, kl_val = compute_self_ce_loss(model, item)
        else:
            loss, ce_val, kl_val = compute_padt_loss(model, item, kl_lambda=kl_lambda)

        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss at step {index}: ce={ce_val}, kl={kl_val}")
        (loss / 4).backward()

        if (index + 1) % 4 == 0:
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)

        ce_losses.append(ce_val)
        kl_losses.append(kl_val)
        total_losses.append(loss.item())
        counts["input_tokens"] += len(item["input_ids"])
        counts["prefix_anchor_tokens"] += int(item["suffix_start"]) - int(item["prefix_start"])
        counts["suffix_loss_tokens"] += sum(v != -100 for v in item["labels"][1:])
        if (index + 1) % 12 == 0 or index == 0:
            print(f"step={index+1}/{len(examples)} total={loss.item():.4f} ce={ce_val:.4f} kl={kl_val:.5f}", flush=True)

    torch.cuda.synchronize()
    seconds = time.monotonic() - started
    if not any(torch.count_nonzero(p).item() for n, p in model.named_parameters() if "lora_B" in n):
        raise ValueError("Adapter did not learn")

    probe = torch.tensor([examples[0]["input_ids"][:32]], device="cuda")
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
        "kl_lambda": kl_lambda,
        "lr": lr,
        "training_seed": seed,
        "gpu": gpu_name,
        "initial_lora_sha256": initial_hash.hexdigest(),
        "n": len(examples),
        "updates": len(examples) // 4,
        "training_seconds": seconds,
        "peak_allocated_bytes": peak,
        "token_counts": counts,
        "mean_ce_first16": sum(ce_losses[:16]) / 16,
        "mean_ce_last16": sum(ce_losses[-16:]) / 16,
        "mean_kl_first16": sum(kl_losses[:16]) / 16,
        "mean_kl_last16": sum(kl_losses[-16:]) / 16,
        "losses": total_losses,
        "ce_losses": ce_losses,
        "kl_losses": kl_losses,
        "adapter_sha256": digest(out / "adapter/adapter_model.safetensors"),
        "reload_max_abs": (before - after).abs().max().item(),
        "data_sha256": digest(data_path),
        "zero_external_teacher": True,
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--mode", choices=["padt_kl", "suffix3", "self_prefix_ce"], required=True)
    p.add_argument("--kl-lambda", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=5050)
    p.add_argument("--lr", type=float, default=1e-4)
    a = p.parse_args()
    lam = 0.0 if a.mode != "padt_kl" else a.kl_lambda
    main(a.out, a.data, a.mode, lam, a.seed, a.lr)
