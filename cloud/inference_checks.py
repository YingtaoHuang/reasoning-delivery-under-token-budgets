"""Use an explicit common precision for pre-save and post-reload probes."""


def probe_logits(model,input_ids,device_type='cuda'):
    import torch
    model.eval()
    with torch.no_grad(),torch.autocast(device_type=device_type,dtype=torch.bfloat16):
        result=model(input_ids=input_ids,attention_mask=torch.ones_like(input_ids),use_cache=False)
        return result.logits[:,-1].detach().float().cpu()


def compare_adapter_state(expected,actual):
    import torch
    if set(expected)!=set(actual):
        raise ValueError('Reloaded adapter tensor names differ from saved state')
    mismatch=[name for name in expected if not torch.equal(expected[name].detach().float().cpu(),
                                                          actual[name].detach().float().cpu())]
    if mismatch:
        raise ValueError('Reloaded adapter tensor values differ: '+str(mismatch[:5]))
    return len(expected)
