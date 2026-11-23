"""Audit collected samples and summarize within-campaign paired comparisons."""
import json
import math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/flm/orcd'
DATA=OUT/'collected/results/flm'


def main():
    runs=[]
    for path in sorted(DATA.rglob('metrics.json')):
        m=json.loads(path.read_text())
        r=json.loads((path.parent/'run.json').read_text())
        records=[json.loads(line) for line in (path.parent/'samples.jsonl').read_text(encoding='utf-8').splitlines()]
        assert r['status']=='complete',path
        assert m['evaluator_dtype']=='float32',path
        if r['method']!='none':
            assert len(r['quantized_layers'])==48,path
        if r['method']=='w4a16':
            assert all(layer['weight_bits']==(8 if layer['name'] in r['keep'] else 4)
                       for layer in r['quantized_layers']),path
        assert len(records)==r['samples']==m['samples']==len(m['per_sample']),path
        assert [s['id'] for s in records]==list(range(r['samples'])),path
        assert [s['id'] for s in m['per_sample']]==list(range(r['samples'])),path
        assert all(len(s['tokens'])==1024 for s in records),path
        assert all(s['token_count']>0 and math.isfinite(s['nll_sum']) for s in m['per_sample']),path
        recomputed=math.exp(sum(s['nll_sum'] for s in m['per_sample'])/
                            sum(s['token_count'] for s in m['per_sample']))
        assert math.isclose(recomputed,m['ppl'],rel_tol=1e-10),path
        entropy=sum(s['entropy'] for s in m['per_sample'])/len(m['per_sample'])
        assert math.isclose(entropy,m['mean_entropy'],rel_tol=1e-10),path
        runs.append(dict(campaign=path.relative_to(DATA).parts[0],method=r['method'],
                         steps=r['steps'],samples=r['samples'],seed=r['seed'],
                         batch_size=r.get('batch_size',1),keep_count=len(r['keep']),
                         gpu=r['gpu'],ppl=m['ppl'],entropy=m['mean_entropy'],
                         path=str(path.parent.relative_to(OUT)),per_sample=m['per_sample']))
    assert len(runs)==33,len(runs)
    assert sum(r['samples'] for r in runs)==12176
    for r in runs:
        refs=[b for b in runs if b['campaign']==r['campaign'] and b['method']=='none'
              and all(b[k]==r[k] for k in ('steps','samples','seed','batch_size','gpu'))]
        if not refs:
            continue  # Separate smoke-job directories have no baseline inside them.
        assert len(refs)==1
        b=refs[0]
        rng=np.random.default_rng(42)
        # Dynamic FP8 tensor scaling couples samples inside each generation batch.
        # Resample paired whole batches, retaining that dependence for all methods.
        batch_size=r['batch_size']
        assert r['samples'] % batch_size == 0
        groups=rng.integers(0,r['samples']//batch_size,size=(4000,r['samples']//batch_size))
        indices=(groups[...,None]*batch_size+np.arange(batch_size)).reshape(4000,r['samples'])
        def bootstrap_logppl(row):
            nll=np.array([s['nll_sum'] for s in row['per_sample']])
            count=np.array([s['token_count'] for s in row['per_sample']])
            return nll[indices].sum(-1)/count[indices].sum(-1)
        r['ppl_ratio']=r['ppl']/b['ppl']
        r['ratio_ci95']=np.quantile(np.exp(bootstrap_logppl(r)-bootstrap_logppl(b)),[.025,.975]).tolist()
    for r in runs:
        del r['per_sample']
    report=dict(audit=dict(runs=33,samples=12176,tokens=12176*1024,
                          checks='Run completion, sample IDs/counts/lengths, per-sample metric counts, recomputed PPL and entropy'),
                uncertainty='4000 paired generation-batch bootstrap replicates within each campaign, preserving FP8 batch-scale coupling; not cross-seed or cross-hardware confidence intervals.',
                runs=runs)
    (OUT/'completed_analysis.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report['audit']))
    for r in runs:
        if 'ppl_ratio' in r:
            print(r['campaign'],r['method'],r['steps'],'keep',r['keep_count'],
                  'PPL',round(r['ppl'],3),'ratio',round(r['ppl_ratio'],4),
                  'CI',[round(v,4) for v in r['ratio_ci95']])


if __name__=='__main__':
    main()
