"""Audit and summarize the completed same-state/trajectory diagnostic."""
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/flm/drift-review'
DATA=OUT/'results/flm/paired-drift-v1'

def main():
    summaries=[];curves={};max_residual=0.;max_energy_residual=0.;zero_controls=0;points=0
    for path in sorted(DATA.glob('*/COMPLETE.json')):
        meta=json.loads(path.read_text());rows=json.loads((path.parent/'trace.json').read_text())
        endpoints=json.loads((path.parent/'endpoints.json').read_text())
        n,steps=meta['samples'],meta['steps']
        assert len(rows)==n*steps and len(endpoints)==n
        assert {(r['sample_id'],r['step']) for r in rows}=={(s,i) for s in range(n) for i in range(steps)}
        for r in rows:
            assert all(math.isfinite(v) for v in r.values() if isinstance(v,(float,int)))
            energy=r['local_update_rms']**2+r['propagated_update_rms']**2+r['update_cross_term']
            max_energy_residual=max(max_energy_residual,abs(r['next_state_drift_rms']**2-energy)/max(r['next_state_drift_rms']**2,1e-20))
            max_residual=max(max_residual,r['decomposition_residual_rms'])
        if meta['recipe']=='none':
            for r in rows:
                assert all(r[k]==0 for k in ['state_rms','local_prediction_rms','feedback_prediction_rms','next_state_drift_rms'])
            assert all(e['token_agreement']==1 for e in endpoints)
            zero_controls+=1
        points+=len(rows)
        last=[r for r in rows if r['final_denoise']]
        first=[r for r in rows if r['step']==0]
        def mean(seq,k):return float(np.mean([r[k] for r in seq]))
        summary={k:meta[k] for k in ['kind','recipe','steps','samples','batch','seed']}
        for key in ['local_kl','trajectory_kl','state_relative_l2','local_prediction_rms',
                    'feedback_prediction_rms','reference_state_local_rms','local_update_rms',
                    'propagated_update_rms','next_state_drift_rms','update_cross_term']:
            summary['final_'+key]=mean(last,key)
            batch_means=[mean([r for r in last if r['sample_id']//meta['batch']==b],key)
                         for b in range(n//meta['batch'])]
            summary['final_'+key+'_batch_mean_range']=[min(batch_means),max(batch_means)]
        summary.update(initial_local_kl=mean(first,'local_kl'),
             final_token_agreement=mean(endpoints,'token_agreement'),
             reference_entropy=mean(endpoints,'reference_entropy'),
             quantized_entropy=mean(endpoints,'quantized_entropy'),
             final_feedback_to_local_rms=mean(last,'feedback_prediction_rms')/max(mean(last,'local_prediction_rms'),1e-30))
        summaries.append(summary)
        metrics=['local_kl','reference_local_kl','trajectory_kl','state_rms','state_relative_l2',
                 'local_update_rms','propagated_update_rms','next_state_drift_rms']
        curve=[]
        for i in range(steps):
            rs=[r for r in rows if r['step']==i]
            curve.append(dict(step=i,tau=rs[0]['tau'],final_denoise=rs[0]['final_denoise'],
                              **{k:mean(rs,k) for k in metrics}))
        curves[path.parent.name]=curve
    assert len(summaries)==48 and zero_controls==6
    assert max_energy_residual<1e-5 and max_residual<1e-7
    report=dict(audit=dict(configurations=48,paired_trajectories=48*16,trace_points=points,
                exact_zero_controls=zero_controls,max_decomposition_rms=max_residual,
                max_relative_squared_norm_identity_residual=max_energy_residual),
        interpretation=[
            'Late prediction differences are dominated by changed trajectory states, not only local same-state quantization perturbations.',
            'At equal step counts, faithful full-state gamma-one FMLM often diverges more than FLM. These traces do not support a universal claim that FLM has larger error amplification.',
            'Trajectory divergence is not generation-quality loss. KL is not additive; ratios of KL or RMS terms are descriptive, not causal amplification gains.',
            'Propagated update includes carried existing drift; its dominance over a small local step increment does not itself prove dynamical instability.',
            'FMLM full-state noise goes through activation-quantized vocabulary embedding; the previous optimized sampler samples embedded noise directly. Thus these diagnostics cannot be directly substituted for optimized-sampler quality results.',
            'FMLM INT4 RTN at 32/128 steps collapses to very low entropy. Its small terminal local error is not evidence of robustness.',
            'Four generation batches of four samples per configuration; reported ranges are batch-mean ranges, not confidence intervals.'
        ],results=summaries)
    (OUT/'summary.json').write_text(json.dumps(report,indent=2))
    (OUT/'mean_curves.json').write_text(json.dumps(curves,indent=2))
    fig,axes=plt.subplots(2,2,figsize=(11,7.8),layout='constrained')
    colors=['#1565c0','#c2410c']
    for col,kind in enumerate(['flm','fmlm']):
        curve=curves[f'{kind}-128-W4A4-NVFP4-GPTQ']
        x=[r['tau'] for r in curve]
        for key,label,color in zip(['local_kl','trajectory_kl'],['Same-state local KL','Paired-trajectory KL'],colors):
            axes[0,col].plot(x,[r[key] for r in curve],label=label,color=color,lw=2)
        axes[0,col].set(title=f'{kind.upper()}: 128 steps',ylabel='Mean KL per token (nats)',yscale='log')
        # Exclude final denoising: it is a different update, not an integration step.
        c=curve[:-1]
        for key,label,color in zip(['local_update_rms','propagated_update_rms'],['Local update error','Propagated drift contribution'],colors):
            axes[1,col].plot([r['tau'] for r in c],[r[key] if r[key]>0 else np.nan for r in c],label=label,color=color,lw=2)
        axes[1,col].set(ylabel='Mean per-sample RMS',yscale='log')
    for ax in axes.flat:
        ax.set_xlabel('Conditioning time tau');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('NVFP4 W4A4 GPTQ: local perturbations versus trajectory drift\n16 paired trajectories; full-state samplers; unquantized BF16-compute reference',fontsize=12)
    fig.savefig(OUT/'paired_drift.png',dpi=180)
    fig.savefig(OUT/'paired_drift.pdf')
    print(json.dumps(report['audit']))

if __name__=='__main__':main()
