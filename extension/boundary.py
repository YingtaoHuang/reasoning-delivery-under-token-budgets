"""Hold question and stem fixed. Manipulate punctuation, donor strength and local weights."""
from circuit import *
@torch.inference_mode()
def boundary(out):
    out.mkdir(exist_ok=False,parents=True)
    set_seed(5050)
    base,tok=load()
    m=PeftModel.from_pretrained(base,'runs/padt-a100-135400/suffix3-fit/adapter',is_trainable=False).eval()
    mods=components(m); k='16.mlp'; close=tok.convert_tokens_to_ids('</think>')
    rows=traces('hard')
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    prompt=lambda msg:tok.apply_chat_template(msg,tokenize=True,enable_thinking=True,add_generation_prompt=True)
    save(out/'protocol.json',dict(close=close,site=k,tail=tok.decode(prompt(rows[0][1])[-14:]),step='last token only'))
    for tag in ['okay_nl','okay_comma','okay','open','natural16','natural16_nl','natural128_nl']:
        report=[]
        for start in range(0,len(rows),8):
            batch=rows[start:start+8]
            def stem(z):
                return dict(okay_nl=enc('<think>\nOkay\n'),okay_comma=enc('<think>\nOkay,'),okay=enc('<think>\nOkay'),open=enc('<think>\n'),natural16=z[:16],natural16_nl=z[:16]+enc('\n'),natural128_nl=z[:128]+enc('\n'))[tag]
            ids,mask=inputs([prompt(msg)+stem(z) for p,msg,z in batch],tok,'cuda')
            a,b,ans,pre={},{},{},[]
            h=mods[k].register_forward_pre_hook(lambda module,x:pre.append(x[0][:,-1:].contiguous()))
            with m.disable_adapter(),hooked(mods,[k],record=a):ans['base']=forward(m,ids,mask)
            h.remove()
            with hooked(mods,[k],record=b):ans['suffix']=forward(m,ids,mask)
            local=mods[k](pre[0])[:,0]
            diff=b[k].float()-a[k].float()
            vec=torch.randn_like(diff)
            random=a[k].float()+vec*diff.norm(dim=1,keepdim=True)/vec.norm(dim=1,keepdim=True)
            with m.disable_adapter():
                for label,v in [('self',a[k]),('local',local),('random',random),('quarter',a[k].float()+.25*diff),('half',a[k].float()+.5*diff),('threequarter',a[k].float()+.75*diff),('donor',b[k])]:
                    with hooked(mods,[k],replace={k:v.to(a[k].dtype)}):ans[label]=forward(m,ids,mask)
            with hooked(mods,[k],replace=a):ans['reverse']=forward(m,ids,mask)
            assert torch.equal(ans['self'],ans['base'])
            arr=torch.stack([measure(y,close) for y in ans.values()],1).tolist()
            for (p,msg,z),r in zip(batch,arr):
                report.append(dict(pid=p,stem=tok.decode(stem(z)),metrics=dict(zip(ans,r)),top={name:tok.decode([int(v[2])]) for name,v in zip(ans,r)}))
        save(out/(tag+'.json'),report)
        print(tag,{name:sum(r['metrics'][name][2]==close for r in report) for name in ans})
if __name__=='__main__':boundary(Path(sys.argv[1]))
