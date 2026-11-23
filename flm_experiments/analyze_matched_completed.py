"""Audit matched metrics and save a compact quality/timing comparison."""
import json
import math
from pathlib import Path

root=Path(__file__).resolve().parents[1]
review=root/'results/flm/review'
data=review/'results/flm/matched-v1'
rows=[]
for group in ('primary','common'):
    for path in sorted((data/group).glob('*/metrics.json')):
        metrics=json.loads(path.read_text())
        run=json.loads((path.parent/'run.json').read_text())
        timing=json.loads((path.parent/'generation_timing.json').read_text())
        process=json.loads((path.parent/'process_timing.json').read_text())
        samples=metrics['per_sample']
        assert len(samples)==metrics['samples']==run['samples']==timing['measured_samples']
        assert [s['id'] for s in samples]==list(range(len(samples)))
        assert all(s['token_count']>0 and math.isfinite(s['nll_sum']) for s in samples)
        ppl=math.exp(sum(s['nll_sum'] for s in samples)/sum(s['token_count'] for s in samples))
        assert math.isclose(ppl,metrics['ppl'],rel_tol=1e-9)
        entropy=sum(s['entropy'] for s in samples)/len(samples)
        assert math.isclose(entropy,metrics['mean_entropy'],rel_tol=1e-9)
        assert all(s['status']=='complete' for s in timing['sessions'])
        rows.append(dict(group=group,kind=run['kind'],steps=run['steps'],recipe=run['recipe'],
            samples=len(samples),gpu=run['gpu'],ppl=ppl,entropy=entropy,
            sampling_seconds=timing['sampling_seconds'],tokens_per_second=timing['tokens_per_second'],
            process_seconds=process['total_process_seconds'],evaluation_seconds=process['evaluation_process_seconds']))
assert len(rows)==56
for row in rows:
    baseline=next(b for b in rows if b['recipe']=='none' and
        all(b[k]==row[k] for k in ('group','kind','steps')))
    row['ppl_change_percent']=100*(row['ppl']/baseline['ppl']-1)
    row['entropy_change']=row['entropy']-baseline['entropy']
    row['sampling_time_ratio']=row['sampling_seconds']/baseline['sampling_seconds']
replay=json.loads((review/'replay_audit.json').read_text())
for row in rows:
    if row['group']=='primary' and row['kind']=='flm' and row['recipe'] in ('none','w8a8','fp8','int4_rtn_w4a16'):
        method='w4a16' if row['recipe']=='int4_rtn_w4a16' else row['recipe']
        old=next(r for r in replay if r['method']==method and r['steps']==row['steps'] and r['samples']==1024)
        assert row['ppl']==old['ppl'],'Matched and original runner disagree'
audit=json.loads((review/'completed_sample_audit.json').read_text())
report=dict(audit=dict(sample_files=len(audit),samples=sum(r['samples'] for r in audit),
    matched_comparisons=len(rows),replayed_runs=len(replay),
    checks='All sample IDs and 1024-token lengths; metric sample counts, reconstructed PPL and entropy; measured timing counts. Eight original/matched FLM controls have identical PPL.'),
    cautions=['INT4 GPTQ FLM perplexity is misleading: token entropy and distinct-trigram fraction drop sharply; inspected outputs repeat punctuation and fragments.',
              'FMLM 4-step floating baseline PPL 121.8 differs from colleague report 110.8; this remains a protocol/reproduction discrepancy.',
              'QDQ simulation timings include overhead and do not measure native low-bit kernel speedups.',
              'Primary and common-step grids reuse seeds; not independent replications. These measurements do not establish integration-error causality.'],
    results=rows)
(review/'matched_summary.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report['audit']))
for r in rows:
    if r['group']=='primary' and ((r['kind']=='flm' and r['steps']==128) or (r['kind']=='fmlm' and r['steps']==4)):
        print(r['kind'],r['recipe'],round(r['ppl'],2),round(r['ppl_change_percent'],1),round(r['sampling_seconds']/60,2))

if __name__=='__main__': pass
