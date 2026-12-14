"""One-question intervention. Use with circuit.py, pilot.py, isolated.py on a GPU."""
import argparse,torch
from pathlib import Path
from circuit import components,hooked,inputs,measure,forward,load,PeftModel

@torch.inference_mode()
def inspect(question,layer,component,alpha):
    base,tok=load()
    m=PeftModel.from_pretrained(base,'runs/padt-a100-135400/suffix3-fit/adapter',is_trainable=False).eval()
    modules=components(m)
    name=f'{layer:02d}.{component}'
    prompt=tok.apply_chat_template([dict(role='system',content='Please reason step by step, and put your final answer within \\boxed{}.'),dict(role='user',content=question)],tokenize=True,enable_thinking=True,add_generation_prompt=True)
    ids,mask=inputs([prompt],tok,'cuda')
    close=tok.convert_tokens_to_ids('</think>')
    for _ in range(32):
        logits=forward(m,ids,mask)
        token=logits.argmax(-1)
        if token.item() in [close,tok.eos_token_id]:break
        ids=torch.cat((ids,token[:,None]),1)
        mask=torch.ones_like(ids)
    print('Shared prefix:',repr(tok.decode(ids[0,len(prompt):])))
    a,b={},{}
    with m.disable_adapter(),hooked(modules,[name],record=a):base_logits=forward(m,ids,mask)
    with hooked(modules,[name],record=b):suffix_logits=forward(m,ids,mask)
    def show(label,y):
        print(label,'close log odds %.3f'%measure(y,close)[0,0].item(),'top tokens',[(tok.decode([j]),round(v,5)) for v,j in zip(*[x[0].tolist() for x in y.softmax(-1).topk(4)])])
    show('Base',base_logits);show('Suffix',suffix_logits)
    for strength in alpha:
        donor={name:torch.lerp(b[name].float(),a[name].float(),strength).to(b[name].dtype)}
        with hooked(modules,[name],replace=donor):edited=forward(m,ids,mask)
        show(f'Edited {name}, alpha={strength}',edited)
        if strength==0:torch.testing.assert_close(edited,suffix_logits)
    torch.testing.assert_close(forward(m,ids,mask),suffix_logits)
    print('Hook removed. Original predictions restored.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('question')
    p.add_argument('--layer',type=int,required=True,choices=range(28))
    p.add_argument('--component',choices=['self_attn','mlp'],required=True)
    p.add_argument('--alpha',type=float,nargs='+',default=[0.,.25,.5,.75,1.])
    inspect(**vars(p.parse_args()))
