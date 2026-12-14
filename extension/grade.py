import sys,json
from pathlib import Path
from eval_protocol import grade_output
def read(p):return json.loads(Path(p).read_text())
def golds(split):
    if split=='hard':return {r['problem_id']:r['reference_answer'] for r in read('data/processed/hard100/references.json')}
    return {r['audit']['problem_id']:r['audit']['reference_answer'] for r in read('data/processed/'+ 'pilot/'+split+'_candidates.json')}
def score(r,gold):
    g=grade_output(r['stub']+r['text'],gold,True,r['eos'],not r['eos'])
    return dict(correct=bool(g['correct']),strict=bool(g['correct'] and not g['incomplete_output']),closed=g['thinking_closed'],answer=g['boxed_answer'])
if __name__=='__main__':
    out=Path(sys.argv[1])
    for split in ['dev','hard']:
        gold=golds(split)
        rows=[]
        for f in sorted(out.glob(split+'-*.json')):
            for r in read(f):
                rows.append(dict(pid=r['pid'],t=r['t'],arm=r['arm'],tokens=r['n']+r['extra'],eos=r['eos'],**score(r,gold[r['pid']])))
        (out/(split+'.graded')).write_text(json.dumps(rows))
        print(split,len(rows))
