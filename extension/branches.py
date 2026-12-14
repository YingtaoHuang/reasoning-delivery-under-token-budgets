"""One decision after a common candidate. No targets at generation time."""
from pilot import *
import math,re
cue='\n</think>\n\nFinal answer: \\boxed{'
def run(out):
    out.mkdir(parents=True,exist_ok=False)
    set_seed(5050)
    m,tok=load()
    m.eval()
    close=tok.convert_tokens_to_ids('</think>')
    enc=lambda text:tok.encode(text,add_special_tokens=False)
    c=enc(cue)
    def ask(xs,cap):
        ans=[]
        for i in range(0,len(xs),8):
            ans.extend(generate(m,tok,xs[i:i+8],'base',cap))
        return ans
    for split in ['dev','train','hard']:
        rows=traces(split)
        for t in ([512,1024,1536] if split!='hard' else [512,1024,1536,3072]):
            data=[]; states=[]
            for pid,msg,z in rows:
                if len(z)<t or close in z[:t] or tok.eos_token_id in z[:t]:continue
                q=tok.apply_chat_template(msg,tokenize=True,enable_thinking=True,add_generation_prompt=True)
                restart=tok.apply_chat_template(msg,tokenize=True,enable_thinking=False,add_generation_prompt=True)
                states.append((q,z,restart))
                data.append(dict(pid=pid,t=t,qlen=len(q),repeat=1-len(set(zip(z[t-256:t-1],z[t-255:t])))/255))
            commit=ask([q+z[:t]+c for q,z,_ in states],64-len(c))
            for d,r in zip(data,commit):d['commit']=dict(stub=cue,extra=len(c),**r)
            # Continue replays the archived next 384 tokens, then reads out.
            pend=[]; xs=[]
            for d,(q,z,_) in zip(data,states):
                tail=z[t:t+384]
                if close in tail or tok.eos_token_id in tail or len(tail)<384:
                    tail=z[t:t+448]
                    d['continue']=dict(text=tok.decode(tail,skip_special_tokens=False),eos=tok.eos_token_id in tail,n=len(tail),stub='',extra=0)
                else:
                    pend.append(d);xs.append(q+z[:t+384]+c)
            for d,r in zip(pend,ask(xs,64-len(c))):d['continue']=dict(stub=cue,extra=384+len(c),**r)
            save(out/f'{split}-{t}.partial',data)
            # Keep candidate on a side branch. Verification gets up to 256 generated tokens.
            prompts=[]; lens=[]
            for d,(q,z,_) in zip(data,states):
                a=d['commit']['text'].split('<|')[0][:120]
                hint=enc('\nMy tentative answer is \\boxed{'+a+'\nCheck it independently. Correct any mistake and give the final answer in a box.\n</think>\n\n')
                prompts.append(q+z[:t]+hint);lens.append(len(hint))
            for d,r,k in zip(data,ask(prompts,256),lens):
                d['verify']=dict(stub='</think>',extra=k,**r)
            for d,r in zip(data,ask([p for _,_,p in states],448)):
                d['restart']=dict(stub='</think>',extra=0,**r)
            save(out/f'{split}-{t}.json',data)
            print(split,t,len(data),time.time())
if __name__=='__main__':run(Path(sys.argv[1]))
