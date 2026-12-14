"""Interchange interventions at a single sequence position, Qwen3 + unmerged LoRA."""
from pilot import load, traces, save, set_seed, torch, Path, sys, nullcontext
from peft import PeftModel
from contextlib import contextmanager

def hook_fn(name,record,replace,delta):
    def edit(module,inputs,out):
        y=out[0] if isinstance(out,tuple) else out
        if record is not None: record[name]=y[:,-1].clone()
        if replace is None and delta is None:return
        z=y.clone()
        z[:,-1]=replace[name] if replace is not None else (y[:,-1].float()+delta[name]).to(y.dtype)
        return (z,)+out[1:] if isinstance(out,tuple) else z
    return edit

@contextmanager
def hooked(mods,names,record=None,replace=None,delta=None):
    hs=[]
    try:
        for name in names:
            hs.append(mods[name].register_forward_hook(hook_fn(name,record,replace,delta)))
        yield
    finally:
        for h in hs:h.remove()

def components(m):
    return {f'{i:02d}.{kind}':getattr(block,kind)
        for i,block in enumerate(m.get_base_model().model.layers)
        for kind in ['self_attn','mlp']}

def inputs(xs,tok,device):
    w=max(map(len,xs))
    mask=torch.tensor([[0]*(w-len(x))+[1]*len(x) for x in xs],device=device)
    ids=torch.tensor([[tok.pad_token_id]*(w-len(x))+x for x in xs],device=device)
    return ids,mask

def forward(m,ids,mask):
    return m(ids,attention_mask=mask,position_ids=(mask.cumsum(-1)-1).clamp(min=0),
             use_cache=False,logits_to_keep=1).logits[:,-1].float()

def measure(logits,close):
    l=logits.clone()
    l[:,close]=-torch.inf
    return torch.stack([logits[:,close]-l.logsumexp(-1),logits[:,close]-l.amax(-1),logits.argmax(-1).float()],-1)

@torch.inference_mode()
def run(out):
    out.mkdir(exist_ok=False,parents=True)
    set_seed(5050)
    base,tok=load()
    m=PeftModel.from_pretrained(base,'runs/padt-a100-135400/suffix3-fit/adapter',is_trainable=False).eval()
    mods=components(m)
    close=tok.convert_tokens_to_ids('</think>')
    assert len(mods)==56 and close!=tok.unk_token_id
    sets={s:traces(s) for s in ['train','dev']}
    assert not {p for p,_,_ in sets['train']}&{p for p,_,_ in sets['dev']}
    prompts={p:tok.apply_chat_template(msg,tokenize=True,enable_thinking=True,add_generation_prompt=True) for s in sets.values() for p,msg,_ in s}
    def arm(who):return m.disable_adapter() if who=='base' else nullcontext()
    def batches(rows,n=8):
        for i in range(0,len(rows),n):yield rows[i:i+n]
    # The event anchor stops immediately BEFORE greedy closure; never insert the close token.
    def decode(xs,limit):
        ids,mask=inputs(xs,tok,'cuda')
        chunks=[]
        done=torch.zeros(len(xs),device='cuda',dtype=torch.bool)
        for j in range(limit):
            nxt=forward(m,ids,mask).argmax(-1)
            chunks.append(nxt)
            done |= (nxt==close)|(nxt==tok.eos_token_id)
            if done.all():break
            ids=torch.cat((ids,nxt[:,None]),1)
            mask=torch.cat((mask,torch.ones_like(nxt[:,None])),1)
        seqs=[]
        for seq in torch.stack(chunks,1).tolist():
            n=next((i for i,x in enumerate(seq) if x in (close,tok.eos_token_id)),len(seq))
            seqs.append(dict(tokens=seq[:n],closed=n<len(seq) and seq[n]==close,eos=n<len(seq) and seq[n]==tok.eos_token_id))
        return seqs
    def anchors(split):
        raw=sets[split][:32]
        events={}
        for batch in batches(raw):
            for (p,_,_),r in zip(batch,decode([prompts[p] for p,_,_ in batch],32)):events[p]=r
        save(out/(split+'-events.json'),events)
        rows=[(p,prompts[p]+r['tokens']) for p,r in events.items() if r['closed']]
        print(split,'greedy closures',len(rows),'/',len(raw))
        return rows if len(rows)>=8 else [(p,prompts[p]) for p,_,_ in raw]
    def sweep(rows,split,sites):
        results=[]; shifts={k:[] for k in sites}
        for batch in batches(rows):
            ids,mask=inputs([x for p,x in batch],tok,'cuda')
            states={};ms={}
            for who in ['base','suffix']:
                states[who]={}
                with arm(who),hooked(mods,sites,record=states[who]):
                    ms[who]=measure(forward(m,ids,mask),close)
            for k in sites:shifts[k].append(states['suffix'][k].float()-states['base'][k].float())
            for who,donor in [('base','suffix'),('suffix','base')]:
                with arm(who):
                    for k in sites:
                        with hooked(mods,[k],replace=states[donor]):
                            ms[who+':'+k]=measure(forward(m,ids,mask),close)
            names=list(ms);nums=torch.stack(list(ms.values()),1).cpu().tolist()
            results.extend(dict(pid=p,metrics=dict(zip(names,v))) for (p,_),v in zip(batch,nums))
            print(split,len(results))
        save(out/(split+'.json'),results)
        return results,{k:torch.cat(v).mean(0) for k,v in shifts.items()}
    train=anchors('train')
    res,deltas=sweep(train,'train',list(mods))
    def strength(k):
        return sum(r['metrics']['suffix'][0]-r['metrics']['suffix:'+k][0] for r in res)/len(res)
    top=sorted(mods,key=strength,reverse=True)[:4]
    save(out/'design.json',dict(top=top,close=close,metrics=['close_log_odds','margin','argmax_id'],effects={k:strength(k) for k in mods}))
    print('selected',top)
    dev=anchors('dev')
    sweep(dev,'dev',list(mods))
    natural=[(p,prompts[p]+z[:16]) for p,_,z in sets['dev'] if len(z)>=16 and close not in z[:16]]
    sweep(natural,'natural16',top)
    # Train-derived intervention reused on unseen questions, no donor at inference.
    controls={}
    for i in range(5):
        controls['random'+str(i)]={}
        for k in top:
            v=torch.randn_like(deltas[k]);controls['random'+str(i)][k]=v/v.norm()*deltas[k].norm()
    for who,sign in [('suffix',-1),('base',1)]:
        records=[]
        with arm(who):
            for cond,vec in [('unchanged',{}),('top1',{top[0]:deltas[top[0]]}),('half',{k:deltas[k]*.5 for k in top}),('full',{k:deltas[k] for k in top}),*controls.items()]:
                with hooked(mods,vec,delta={k:sign*v for k,v in vec.items()}):
                    for batch in batches(sets['dev']):
                        xs=[prompts[p] for p,_,_ in batch]
                        for (p,_,_),r in zip(batch,decode(xs,32)):
                            records.append(dict(pid=p,condition=cond,text=tok.decode(r['tokens']),**r))
                print(who,cond,sum(r['closed'] for r in records if r['condition']==cond))
                save(out/(who+'-steer.json'),records)
    torch.save({k:deltas[k].cpu() for k in top},out/'train_vectors.pt')
if __name__=='__main__':run(Path(sys.argv[1]))
