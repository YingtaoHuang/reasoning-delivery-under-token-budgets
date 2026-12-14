from grade import *
out=Path(sys.argv[1])
for split in ['train','dev','hard']:
    rows=[]
    gold=golds(split)
    for f in sorted(out.glob(split+'-*.json')):
        for d in read(f):
            row={k:d[k] for k in ['pid','t','qlen','repeat']}
            for a in ('commit','continue','verify','restart'):
                r=d[a]
                row[a]=dict(cost=r['n']+r['extra'],**score(r,gold[d['pid']]))
            row['lp']=d['commit']['lp']
            rows.append(row)
    (out/(split+'.branches')).write_text(json.dumps(rows))
    print(split,len(rows))
