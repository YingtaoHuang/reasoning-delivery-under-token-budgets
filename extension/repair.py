"""Follow-up to verbose self-check pilot. Reuses drafts and open states."""
from branches import *
def first(s):
    depth=1
    for i,c in enumerate(s):
        depth+=(c=='{')-(c=='}')
        if not depth:return s[:i+1]
    return None

def main2(source,out):
    out.mkdir(exist_ok=False,parents=True)
    set_seed(5050)
    m,tok=load();m.eval()
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    close=tok.convert_tokens_to_ids('</think>')
    cueids=enc(cue)
    for split in ['dev','train','hard']:
        traces_by_id={pid:(tok.apply_chat_template(msg,tokenize=True,enable_thinking=True,add_generation_prompt=True),z) for pid,msg,z in traces(split)}
        for t in ([512,1024,1536,3072] if split=='hard' else [512,1024,1536]):
            filename=f'{split}-{t}.json'
            data=read(source/filename)
            for i in range(0,len(data),8):
                batch=data[i:i+8]; inputs=[]; extra=[]
                for d in batch:
                    q,z=traces_by_id[d['pid']]
                    a=first(d['commit']['text'])
                    note='My tentative result is '+r'\boxed{'+a if a else 'My solution may be incomplete.'
                    hint=enc('\n'+note+'\nI will check the calculation for mistakes before answering.\n')
                    inputs.append(q+z[:t]+hint);extra.append(len(hint))
                checks=generate(m,tok,inputs,'base',192)
                prompts=[]
                for x,r in zip(inputs,checks):
                    tokens=enc(r['text'].split('</think>')[0].split(tok.eos_token)[0])[:192]
                    prompts.append(x+tokens+cueids)
                answers=generate(m,tok,prompts,'base',64-len(cueids))
                for d,r,a,k in zip(batch,checks,answers,extra):
                    d['verify']=dict(stub=cue,extra=k+r['n']+len(cueids),**a)
                    assert d['verify']['extra']+a['n']<=448
            save(out/filename,data);print(filename,len(data))
if __name__=='__main__':main2(Path(sys.argv[1]),Path(sys.argv[2]))
