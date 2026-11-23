"""Summarize paired quality results, including sample-bootstrap PPL-ratio intervals."""
import argparse
import json
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    args=p.parse_args()
    rows=[]
    for path in args.directory.rglob('metrics.json'):
        manifest=json.loads((path.parent/'run.json').read_text())
        metric=json.loads(path.read_text())
        rows.append({'method':manifest['method'],'steps':manifest['steps'],
                     'samples':metric['samples'],'seed':manifest['seed'],
                     'batch_size':manifest.get('batch_size',1),
                     'ppl':metric['ppl'],'entropy':metric['mean_entropy'],
                     'path':str(path.parent),'per_sample':metric['per_sample']})
    for row in rows:
        refs=[r for r in rows if r['method']=='none' and
              (r['steps'],r['samples'],r['seed'],r['batch_size'])==
              (row['steps'],row['samples'],row['seed'],row['batch_size'])]
        if len(refs)!=1:
            continue
        reference=refs[0]
        a,b=row['per_sample'],reference['per_sample']
        if [r['id'] for r in a]!=[r['id'] for r in b]:
            raise ValueError('Unpaired sample IDs')
        rng=np.random.default_rng(42)
        idx=rng.integers(0,len(a),size=(2000,len(a)))
        def logppl(records):
            nll=np.array([r['nll_sum'] for r in records])
            count=np.array([r['token_count'] for r in records])
            return nll[idx].sum(-1)/count[idx].sum(-1)
        row['ppl_ratio']=row['ppl']/reference['ppl']
        row['paired_bootstrap_ratio_95pct']=np.quantile(np.exp(logppl(a)-logppl(b)),[.025,.975]).tolist()
    for row in rows:
        del row['per_sample']
    result={'note':'Paired sample-bootstrap intervals; one seed stream, no claim of across-seed uncertainty.',
            'runs':sorted(rows,key=lambda r:(r['steps'],r['method']))}
    (args.directory/'paired_summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
