"""Last-position causal tracing into MLP 16. Original weights never change."""
from circuit import *

@torch.inference_mode()
def run_trace(out):
    out.mkdir(exist_ok=False,parents=True)
    set_seed(5050)
    base,tok=load()
    m=PeftModel.from_pretrained(base,'runs/padt-a100-135400/suffix3-fit/adapter',is_trainable=False).eval()
    mods=components(m); target='16.mlp'; close=tok.convert_tokens_to_ids('</think>')
    upstream=list(mods)[:list(mods).index(target)]
    assert len(upstream)==33
    def capture(ids,mask,sites):
        a={}
        with hooked(mods,sites,record=a):
            scores=measure(forward(m,ids,mask),close)
        return a,scores

    def trace(split,sites):
        rows=traces(split)[:32]
        report=[]
        for start in range(0,len(rows),8):
            batch=rows[start:start+8]
            qs=[tok.apply_chat_template(msg,tokenize=True,enable_thinking=True,add_generation_prompt=True) for pid,msg,z in batch]
            def stem(end):
                x=tok.encode('<think>\nOkay'+end,add_special_tokens=False)
                return inputs([q+x for q in qs],tok,'cuda')
            nl=stem('\n'); comma=stem(',')
            ans={}; allsites=sites+[target]
            pre=[]
            def grab(mod,x):pre.append(x[0][:,-1:].contiguous())
            h=mods[target].register_forward_pre_hook(grab)
            with m.disable_adapter():a,ans['base']=capture(*nl,allsites)
            b,ans['adapted']=capture(*nl,allsites)
            h.remove()
            c,ans['adaptedComma']=capture(*comma,[target])
            local=mods[target](pre[0])[:,0]
            with m.disable_adapter():
                inherited=mods[target](pre[1])[:,0]
                def transplant(pair,value):
                    with hooked(mods,[target],replace={target:value}):
                        return measure(forward(m,*pair),close)
                ans['self']=transplant(nl,a[target])
                assert torch.equal(ans['self'],ans['base'])
                ans['local']=transplant(nl,local)
                ans['upstream']=transplant(nl,inherited)
                ans['full']=transplant(nl,b[target])
                ans['baseComma']=measure(forward(m,*comma),close)
                ans['commaToComma']=transplant(comma,c[target])
                ans['commaToNL']=transplant(nl,c[target])
                ans['nlToComma']=transplant(comma,b[target])
            # Replace one upstream sublayer in donor with base output. Transfer only
            # the resulting target MLP output to a fresh, otherwise untouched base.
            interventions=[(k,[k]) for k in sites]
            if split=='dev':interventions += [('joint',sites[:4])]
            for name,group in interventions:
                with hooked(mods,group,replace=a):
                    alt,_=capture(*nl,[target])
                with m.disable_adapter():
                    ans['remove:'+name]=transplant(nl,alt[target])
            nums=torch.stack(list(ans.values()),1).tolist()
            for (p,_,_),values in zip(batch,nums):
                report.append(dict(pid=p,metrics=dict(zip(ans,values))))
            print(split,len(report),flush=True)
        save(out/(split+'.json'),report)
        return report
    train=trace('train',upstream)
    def effect(k):
        return sum(r['metrics']['full'][0]-r['metrics']['remove:'+k][0] for r in train)/len(train)
    rank=sorted(upstream,key=effect,reverse=True)
    save(out/'design.json',dict(close=close,rank=rank,effects={k:effect(k) for k in rank}))
    print('top',rank[:4],flush=True)
    dev=trace('dev',rank[:4]+rank[-2:])
    assert not {r['pid'] for r in train}&{r['pid'] for r in dev}
    print({k:sum(r['metrics'][k][2]==close for r in dev) for k in dev[0]['metrics']})
if __name__=='__main__':run_trace(Path(sys.argv[1]))
