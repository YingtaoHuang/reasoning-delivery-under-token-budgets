from circuit import components,hooked,forward,measure,torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from peft import get_peft_model,LoraConfig
torch.manual_seed(5050)
m=get_peft_model(Qwen3ForCausalLM(Qwen3Config(vocab_size=128,hidden_size=64,intermediate_size=128,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=16)),LoraConfig(r=4,lora_alpha=8,target_modules=['q_proj','v_proj','down_proj'],init_lora_weights=False,task_type='CAUSAL_LM')).eval()
mods=components(m);ids=torch.randint(0,128,(3,16));mask=torch.ones_like(ids)
with torch.inference_mode():
    a,b={},{}
    with m.disable_adapter(),hooked(mods,mods,record=a):base=forward(m,ids,mask)
    with hooked(mods,mods,record=b):old=forward(m,ids,mask)
    for k in mods:
        with hooked(mods,[k],replace=b):assert torch.equal(old,forward(m,ids,mask))
        with hooked(mods,[k],replace=a):assert not torch.equal(old,forward(m,ids,mask))
    with hooked(mods,mods,replace=a):torch.testing.assert_close(forward(m,ids,mask),base,atol=1e-5,rtol=1e-5)
    assert torch.equal(old,forward(m,ids,mask))
    print('PASS self patch, cross patch, complete replacement, cleanup')
