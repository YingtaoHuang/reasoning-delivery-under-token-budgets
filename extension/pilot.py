"""One-GPU matched prefix experiment. Run in rsr-a30 root."""
from pathlib import Path
import json,sys,time,hashlib
from contextlib import nullcontext
import torch
from peft import get_peft_model,LoraConfig
from transformers import AutoTokenizer,AutoModelForCausalLM,set_seed
from isolated import writer
def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False))
    tmp.replace(p)
def traces(split):
    if split=='hard':
        path=Path('runs/hard100-a100-135401/base_4096')
        prompts={r['problem_id']:r['messages'] for r in read('data/processed/hard100/prompts.json')}
    else:
        path=Path('runs/dev-cues-122066/natural' if split=='dev' else 'runs/profile-121494')
        prompts={r['audit']['problem_id']:r['messages'][:2] for r in read(f'data/processed/pilot/{split}_candidates.json')}
    rows={r['problem_id']:r['output_token_ids'] for f in sorted(path.glob('batch-*.json')) for r in read(f)['rows'] if r.get('sample',0)==0}
    assert len(rows)==dict(dev=32,train=96,hard=100)[split], (split,len(rows))
    return [(pid,prompts[pid],ids) for pid,ids in sorted(rows.items())]
def train(m,out,gate):
    data=Path('runs/padt-data-20261204')
    f=data/'padt-data.json'
    assert sha(f)==read(data/'data_manifest.json')['data_sha256']['padt']
    items=read(f)
    assert len(items)==228 and len(set(i['problem_id'] for i in items))==76
    ps=[p for p in m.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(ps,lr=1e-4,weight_decay=0)
    losses=[]
    m.train()
    for i,r in enumerate(items,1):
        ids=torch.tensor([r['input_ids']],device='cuda')
        k=r['suffix_start']
        assert r['labels']==[-100]*k+r['input_ids'][k:]
        with writer(m,k-1 if gate else 0):
            logits=m(ids,use_cache=False,logits_to_keep=ids.shape[1]-k+1).logits
            loss=torch.nn.functional.cross_entropy(logits[0,:-1].float(),ids[0,k:])
            (loss/4).backward()
        losses.append(loss.item())
        if i%4==0:
            torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True)
            opt.step(); opt.zero_grad(set_to_none=True)
        if i%24==0 or i==1: print('train',gate,i,loss.item())
    m.save_pretrained(out/'adapter')
    save(out/'fit.json',dict(losses=losses,sha=sha(f),gate=gate,seed=5050,updates=57))
    m.eval()

@torch.inference_mode()
def generate(m,tok,xs,mode,cap=64):
    # Left padding. When isolated, the final input token is the first writer query.
    width=max(map(len,xs))
    mask=torch.tensor([[0]*(width-len(x))+[1]*len(x) for x in xs],device='cuda')
    ids=torch.tensor([[tok.pad_token_id]*(width-len(x))+x for x in xs],device='cuda')
    cache=None
    eos=tok.eos_token_id
    done=torch.zeros(len(xs),dtype=torch.bool,device='cuda')
    tokens=[]; scores=[]
    for j in range(cap):
        if j==0 and mode=='isolated':
            with m.disable_adapter():
                cache=m(ids[:,:-1],attention_mask=mask[:,:-1],position_ids=(mask.cumsum(-1)-1).clamp(min=0)[:,:-1],use_cache=True,logits_to_keep=1).past_key_values
            ids=ids[:,-1:]
        pos=(mask.cumsum(-1)-1).clamp(min=0)[:,-ids.shape[1]:]
        res=m(ids,attention_mask=mask,position_ids=pos,past_key_values=cache,use_cache=True,logits_to_keep=1)
        cache=res.past_key_values
        logits=res.logits[:,-1].float()
        score,nxt=logits.log_softmax(-1).max(-1)
        nxt=nxt.masked_fill(done,eos)
        tokens.append(nxt); scores.append(score)
        done |= nxt.eq(eos)
        if done.all():break
        ids=nxt[:,None]
        mask=torch.cat((mask,torch.ones_like(ids)),1)
    result=[]
    for seq,lp in zip(torch.stack(tokens,1).tolist(),torch.stack(scores,1).tolist()):
        n=seq.index(eos)+1 if eos in seq else len(seq)
        result.append(dict(text=tok.decode(seq[:n],skip_special_tokens=False),eos=eos in seq,n=n,lp=lp[:n]))
    return result

def load():
    path='models/Qwen3-1.7B'
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    m=AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda()
    return m,tok
def main(out):
    out.mkdir(parents=True,exist_ok=False)
    set_seed(5050)
    src={s:traces(s) for s in ('dev','hard')}
    base,tok=load()
    cfg=LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=read('cloud/comparison_config.json')['training']['target_modules'],task_type='CAUSAL_LM',bias='none')
    m=get_peft_model(base,cfg)
    train(m,out,True)
    m.load_adapter('runs/padt-a100-135400/suffix3-fit/adapter',adapter_name='old')
    m.load_adapter('runs/padt-a100-135400/padt_kl20-fit/adapter',adapter_name='padt')
    m.eval()
    cue='\n</think>\n\nFinal answer: \\boxed{'
    close=tok.convert_tokens_to_ids('</think>')
    for split,points in [('dev',[1024,512,1536]),('hard',[1536,3072])]:
        for t in points:
            xs=[]
            for pid,msg,z in src[split]:
                if len(z)<t or close in z[:t] or tok.eos_token_id in z[:t]:continue
                prompt=tok.apply_chat_template(msg,tokenize=True,enable_thinking=True,add_generation_prompt=True)
                xs.append((pid,prompt+z[:t]))
            for arm,adapter,mode,stub in [('base','default','base',''),('old','old','isolated',''),('new','default','isolated',''),('padt','padt','isolated',''),('oldfull','old','full',''),('newfull','default','full',''),('cue','default','base',cue),('oldcue','old','isolated',cue),('newcue','default','isolated',cue)]:
                m.set_adapter(adapter)
                m.eval()
                data=[]
                with m.disable_adapter() if mode=='base' else nullcontext():
                    for i in range(0,len(xs),8):
                        batch=xs[i:i+8]
                        add=tok.encode(stub,add_special_tokens=False)
                        rs=generate(m,tok,[x+add for _,x in batch],mode,64-len(add))
                        for (pid,_),r in zip(batch,rs):
                            data.append(dict(pid=pid,t=t,arm=arm,stub=stub,extra=len(add),**r))
                save(out/f'{split}-{t}-{arm}.json',data)
                print(split,t,arm,len(data),sum(r['eos'] for r in data))
if __name__=='__main__':main(Path(sys.argv[1]))
