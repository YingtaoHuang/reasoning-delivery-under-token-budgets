"""Position-gated standard LoRA for unpadded Qwen3, no gradient checkpointing."""
from contextlib import contextmanager
import torch


@contextmanager
def writer(model, start, adapter="default"):
    """Zero LoRA residuals before each row's start index in this forward pass.

    For teacher forcing set start to first supervised label position minus one.
    For cached generation, set start to zero after the first forward pass.
    Keep the context open through backward. Single active ordinary LoRA only.
    """
    if getattr(model, "is_gradient_checkpointing", False):
        raise ValueError("Disable checkpoint recomputation for this prototype")
    def mask(module, inputs, out):
        if out.ndim != 3:
            raise ValueError("Expected batch, time, channels")
        starts = torch.as_tensor(start, device=out.device).reshape(-1, 1)
        if starts.shape[0] not in (1, out.shape[0]):
            raise ValueError("Expected one boundary per sequence")
        return out * (torch.arange(out.shape[1], device=out.device) >= starts).unsqueeze(-1)
    hooks = []
    try:
        for module in model.modules():
            if hasattr(module, "lora_B") and adapter in module.lora_B:
                if module.merged or list(module.active_adapters) != [adapter] or module.use_dora.get(adapter, False):
                    raise ValueError("Requires one active, unmerged, non-DoRA adapter")
                hooks.append(module.lora_B[adapter].register_forward_hook(mask))
        if not hooks:
            raise ValueError("No matching LoRA projections")
        yield
    finally:
        for hook in hooks:
            hook.remove()


def smoke():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from peft import get_peft_model, LoraConfig
    torch.manual_seed(42)
    config = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        attn_implementation="eager")
    model = get_peft_model(Qwen3ForCausalLM(config), LoraConfig(r=4, lora_alpha=8,
        target_modules=["q_proj","k_proj","v_proj","o_proj","up_proj","gate_proj","down_proj"],
        init_lora_weights=False, task_type="CAUSAL_LM")).eval()
    x = torch.randint(0,128,(2,15))
    starts = torch.tensor([6,10])
    early = torch.arange(15)[None,:] < starts[:,None]
    with torch.no_grad(), model.disable_adapter():
        base = model(x).logits
    with writer(model, starts):
        logits = model(x).logits
        assert torch.equal(logits[early], base[early])
        assert not torch.allclose(logits[~early], base[~early])
        logits[early].sum().backward(retain_graph=True)
        assert all(p.grad is None or not p.grad.any() for p in model.parameters())
        model.zero_grad()
        labels = x.masked_fill(torch.arange(15)[None,:] <= starts[:,None], -100)
        torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,128),labels[:,1:].reshape(-1)).backward()
        assert any(p.grad is not None and p.grad.any() for p in model.parameters())
    with torch.no_grad():
        assert not torch.allclose(model(x).logits[early], base[early])
        with model.disable_adapter():
            cache = model(x[:1,:6], use_cache=True).past_key_values
        with writer(model, 0):
            cached = model(x[:1,6:], past_key_values=cache).logits
        torch.testing.assert_close(cached, logits[:1,6:], atol=1e-5, rtol=1e-4)
    print("PASS: prefix logits unchanged, zero early gradient, suffix gradient, cache agreement")


if __name__ == "__main__":
    smoke()
