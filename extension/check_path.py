"""Recompute paired closing outcomes for the MLP 14/16 control conditions."""
from pathlib import Path
import json
from statistics import mean
root=Path(__file__).parent/'results'
def read(p):return json.loads(p.read_text())
close=read(root/'boundary/protocol.json')['close']
def summarize():
    summary={}
    for stem in ['okay_nl','okay_comma','natural16_nl']:
        rs=read(root/f'path/{stem}.json')
        assert len(rs)==len(set(r['pid'] for r in rs))==100
        assert all(r['metrics']['self']==r['metrics']['base'] for r in read(root/f'boundary/{stem}.json'))
        assert {r['pid'] for r in rs}=={r['pid'] for r in read(root/f'boundary/{stem}.json')}
        for r in rs:
            m=r['metrics']
            assert m['suffix']==m['direct:self'] and m['full']==m['via16:self']
        def values(k):return {r['pid'] for r in rs if r['metrics'][k][2]==close}
        results={k:len(values(k)) for k in rs[0]['metrics']}
        for a,b in [('insert14','insert14_block16'),('full','via16:base14')]:
            results[a+'-lost']=len(values(a)-values(b))
            results[a+'-gained']=len(values(b)-values(a))
        summary[stem]=results
    return summary
if __name__=='__main__':
    data=summarize()
    print(json.dumps(data,indent=2))
    (root/'path_control.json').write_text(json.dumps(data,indent=2))
