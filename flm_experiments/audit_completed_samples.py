"""Read-only sample integrity and repetition audit of the completed campaigns."""
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
records=[]
for campaign in ('matched-v1','l40s-timed-replay-v1'):
    for path in sorted((root/'results/flm'/campaign).rglob('metrics.json')):
        metrics=json.loads(path.read_text())
        n=0
        distinct=[]
        excerpts=[]
        for line in (path.parent/'samples.jsonl').open():
            row=json.loads(line)
            assert row['id']==n
            assert len(row['tokens'])==1024
            if 'primary' in path.parts and path.parent.name in ('flm-32-none','flm-32-int4_gptq_w4a16','flm-128-int4_gptq_w4a16'):
                tokens=row['tokens']
                distinct.append(len(set(zip(tokens,tokens[1:],tokens[2:])))/(len(tokens)-2))
                if n<2: excerpts.append(row['generated'][:1000])
            n+=1
        assert n==metrics['samples']==len(metrics['per_sample'])
        records.append(dict(run=str(path.parent.relative_to(root)),samples=n,
            distinct_trigram_fraction=sum(distinct)/len(distinct) if distinct else None,
            excerpts=excerpts))
output=root/'results/flm/completed_sample_audit.json'
output.write_text(json.dumps(records,indent=2))
print(json.dumps(dict(runs=len(records),samples=sum(r['samples'] for r in records))))
for r in records:
    if r['excerpts']: print(json.dumps(r))
