"""Frozen one-step routing protocol. Fit only train, never select on hard."""
import numpy as np, json, collections, pathlib
import sys
root=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else pathlib.Path(__file__).resolve().parent/'results'
actions=['commit','continue','verify','restart']
def features(d):
    p=d['lp']
    return [d['t']/1024,d['qlen']/256,d['repeat'],len(p)/64,np.mean(p),min(p),np.mean(p[:3]),int(d['commit']['answer'] is not None)]
def matrix(split):
    rows=json.loads((root/(split+'.branches')).read_text())
    X=np.array([features(d) for d in rows])
    Y=np.array([[int(d[a]['correct']) for a in actions] for d in rows])
    costs=np.array([[d['commit']['cost']+(d[a]['cost'] if a!='commit' else 0) for a in actions] for d in rows])
    return rows,X,Y,costs

def report():
    train,x,y,c=matrix('train')
    mu=x.mean(0);sd=np.maximum(x.std(0),.0001)
    def design(x):return np.c_[np.ones(len(x)),(x-mu)/sd]
    z=design(x)
    # One shared linear representation, paired gain and incremental token cost heads.
    w=np.linalg.solve(np.einsum("ni,nj->ij",z,z)+np.diag([0]+[25]*x.shape[1]),np.einsum("ni,nj->ij",z,np.c_[y-y[:,[0]],c-c[:,[0]],y[:,0]]))
    assert np.isfinite(w).all()
    results={}
    for split in ['dev','hard']:
        rows,X,Y,C=matrix(split)
        assert not {r['pid'] for r in train}&{r['pid'] for r in rows}
        assert len(set((r['pid'],r['t']) for r in rows))==len(rows)
        for t in sorted(set(r['t'] for r in rows)):
            idx=np.array([i for i,r in enumerate(rows) if r['t']==t])
            n=len(idx); ix=np.arange(n)
            pred=np.einsum("ni,ij->nj",design(X[idx]),w)
            assert np.isfinite(pred).all()
            y0=Y[idx];c0=C[idx]
            assert c0.max()<=512
            methods={a:np.full(n,i) for i,a in enumerate(actions)}
            methods['readiness']=np.where(pred[:,8]>=.5,0,1)
            methods['confidence']=np.where(X[idx,4]>=np.median(x[:,4]),0,1)
            for price in [0,.10,.25]:
                score=pred[:,:4]-price*np.clip(pred[:,4:8],0,448)/448
                methods[f'policy{price}']=score.argmax(1)
            methods['oracle']=y0.argmax(1)
            stats={}
            for name,j in methods.items():
                hit=y0[ix,j]
                stats[name]=dict(correct=int(hit.sum()),tokens=float(c0[ix,j].mean()),choices=np.bincount(j,minlength=4).tolist(),
                    wins=int(((hit==1)&(y0[:,0]==0)).sum()),losses=int(((hit==0)&(y0[:,0]==1)).sum()))
            results[split+str(t)]={'n':n,'arms':stats}
            print(split,t,n,[(k,v['correct'],round(v['tokens'])) for k,v in stats.items()])
    (root/'controller.json').write_text(json.dumps(dict(mean=mu.tolist(),sd=sd.tolist(),weights=w.tolist(),results=results),indent=2))
if __name__=='__main__':report()
