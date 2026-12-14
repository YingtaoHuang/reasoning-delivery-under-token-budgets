"""Specificity controls for the selected 14 -> 16 route on Hard-100."""
from circuit import *

@torch.inference_mode()
def path_control(out):
    out.mkdir(exist_ok=False,parents=True)
    set_seed(5050)
    base,tok=load()
    m=PeftModel.from_pretrained(base,'runs/padt-a100-135400/suffix3-fit/adapter',is_trainable=False).eval()
    mods=components(m); source='14.mlp';target='16.mlp';close=tok.convert_tokens_to_ids('</think>')
    rows=traces('hard')
    for ending in ['okay_nl','okay_comma','natural16_nl']:
        records=[]
        for start in range(0,len(rows),8):
            batch=rows[start:start+8]
            def prefix(msg,z):
                q=tok.apply_chat_template(msg,tokenize=True,enable_thinking=True,add_generation_prompt=True)
                def enc(x):return tok.encode(x,add_special_tokens=False)
                stem={'okay_nl':enc('<think>\nOkay\n'),'okay_comma':enc('<think>\nOkay,'),'natural16_nl':z[:16]+enc('\n')}[ending]
                return q+stem
            x=inputs([prefix(msg,z) for p,msg,z in batch],tok,'cuda')
            def grab():
                values={}
                with hooked(mods,[source,target],record=values):
                    score=measure(forward(m,*x),close)
                return values,score
            ans={}
            with m.disable_adapter():a,ans['base']=grab()
            b,ans['suffix']=grab()
            def send(v):
                with m.disable_adapter(),hooked(mods,[target],replace={target:v}):
                    return measure(forward(m,*x),close)
            ans['full']=send(b[target])
            # necessity for the transfer vs necessity for original model behavior
            diff=a[source].float()-b[source].float()
            edits={'self':b[source],'base14':a[source],'otherQ':b[source].roll(1,dims=0)}
            for i in range(5):
                v=torch.randn_like(diff)
                edits['random'+str(i)]=(b[source].float()+v*diff.norm(dim=1,keepdim=True)/v.norm(dim=1,keepdim=True)).to(b[source].dtype)
            for k,output in edits.items():
                with hooked(mods,[source],replace={source:output}):
                    alt,ans['direct:'+k]=grab()
                ans['via16:'+k]=send(alt[target])
            # Sufficiency of 14 in otherwise frozen computation with either native
            # downstream processing or 16 clamped back to the base activation.
            with m.disable_adapter(),hooked(mods,[source],replace=b):
                alt,ans['insert14']=grab()
                with hooked(mods,[target],replace=a):
                    ans['insert14_block16']=measure(forward(m,*x),close)
            ans['insert14_onlyvia16']=send(alt[target])
            assert torch.equal(ans['full'],ans['via16:self']) and torch.equal(ans['suffix'],ans['direct:self'])
            vals=torch.stack(list(ans.values()),1).tolist()
            for (p,_,_),v in zip(batch,vals):records.append(dict(pid=p,metrics=dict(zip(ans,v))))
        save(out/(ending+'.json'),records)
        print(ending,{k:sum(r['metrics'][k][2]==close for r in records) for k in ans})
if __name__=='__main__':path_control(Path(sys.argv[1]))
