"""FLM velocity-error budgets and empirical coupling distances, no new GPU runs."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/flm/drift-review'
DATA=BASE/'results/flm/paired-drift-v1'
OUT=BASE/'velocity-budget'
DIMENSION=1024*50258

def aggregate(values):
    return np.sqrt(np.mean(np.square(values),axis=0))

def weighted_bound(h,eps,L):
    # Equivalent to sum h_k eps_k product_{j>k}(1+h_j L).
    bound=0.
    for dt,error in zip(h,eps):bound=(1+dt*L)*bound+dt*error
    return float(bound)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    results=[];curves={}
    for path in sorted(DATA.glob('flm-*/COMPLETE.json')):
        meta=json.loads(path.read_text());rows=json.loads((path.parent/'trace.json').read_text())
        n,steps=meta['samples'],meta['steps']
        lookup={(r['sample_id'],r['step']):r for r in rows}
        assert len(lookup)==n*steps
        def arr(key):return np.array([[lookup[s,k][key] for k in range(steps)] for s in range(n)])
        # Last model call is final denoising, NOT an Euler transition to t=1.
        h=np.array([lookup[0,k]['raw_t_next']-lookup[0,k]['raw_t'] for k in range(steps-1)])
        assert all(h>0)
        local=arr('local_velocity_rms')[:,:-1]
        feedback=arr('feedback_velocity_rms')[:,:-1]
        eps=aggregate(local);eta=aggregate(feedback)
        state=aggregate(arr('state_rms'))
        rounding=aggregate(arr('update_roundoff_residual_rms')[:,:-1])
        observed_next=aggregate(arr('next_state_drift_rms')[:,:-1])
        np.testing.assert_allclose(observed_next,state[1:],rtol=1e-6,atol=1e-12)
        budget=float(h@eps);fbudget=float(h@eta)
        empirical_upper=budget+fbudget+float(rounding.sum())
        assert state[-1]<=empirical_upper+1e-10
        # Four independent batch groups; dynamic scales couple the four samples inside each.
        batch_results=[]
        for start in range(0,n,meta['batch']):
            ids=slice(start,start+meta['batch'])
            eb=float(h@aggregate(local[ids]));distance=float(aggregate(arr('state_rms')[ids])[-1])
            batch_results.append(dict(batch=start//meta['batch'],local_budget=eb,endpoint_distance=distance,
                                      endpoint_over_budget=distance/eb if eb else None))
        final_local=float(aggregate(arr('local_prediction_rms'))[-1])
        final_feedback=float(aggregate(arr('feedback_prediction_rms'))[-1])
        final_distance=float(aggregate(arr('next_state_drift_rms'))[-1])
        assert final_distance<=final_local+final_feedback+1e-9
        assumed={str(L):weighted_bound(h,eps,L) for L in [0,1,2,5,10,20]}
        result=dict(recipe=meta['recipe'],steps=steps,euler_updates=steps-1,samples=n,
            integration_end_t=lookup[0,steps-1]['raw_t'],dimension=DIMENSION,
            local_velocity_error_budget=budget,
            time_integrated_velocity_mse=float(h@(eps**2)),
            time_rms_velocity_error=float(np.sqrt(h@(eps**2)/h.sum())),
            coupled_euler_endpoint_distance=float(state[-1]),
            coupled_endpoint_over_local_budget=float(state[-1]/budget) if budget else None,
            feedback_velocity_budget=fbudget,roundoff_budget=float(rounding.sum()),
            measured_local_plus_feedback_triangle_upper=empirical_upper,
            cumulative_local_path_norm_bound=float(aggregate(local@h)),
            assumed_constant_L_bounds=assumed,
            final_denoise_local_error=final_local,final_denoise_feedback_error=final_feedback,
            coupled_post_denoise_distance=final_distance,
            post_denoise_triangle_upper=final_local+final_feedback,
            euclidean_euler_endpoint_distance=float(state[-1]*np.sqrt(DIMENSION)),
            batch_results=batch_results)
        results.append(result)
        curves[f"{meta['steps']}-{meta['recipe']}"]=dict(
            t=[lookup[0,k]['raw_t'] for k in range(steps)],
            epsilon=eps.tolist(),h=h.tolist(),state_distance=state.tolist(),
            cumulative_local_budget=np.r_[0,np.cumsum(h*eps)].tolist())
    assert len(results)==24
    for r in results:
        if r['recipe']=='none':assert r['local_velocity_error_budget']==r['coupled_post_denoise_distance']==0
    report=dict(definitions={
        'normalization':'Every vector norm is divided by sqrt(d), d=1024*50258; expectations aggregate squared norms before taking a square root.',
        'epsilon_k':'sqrt(mean_samples(||v_Q(x_Q,t)-v_ref(x_Q,t)||^2/d))',
        'local_budget':'sum over actual Euler updates h_k epsilon_k; no final-denoise interval is included.',
        'coupled_endpoint_distance':'sqrt(mean_samples(||x_Q-x_ref||^2/d)); an upper bound on normalized W2 BETWEEN EMPIRICAL endpoint measures under their observed pairing, not an estimate of optimal W2 or a certified population bound.',
        'assumed_L_bounds':'sum h_k epsilon_k product_{j>k}(1+h_j L); conditional stability scenarios only. No global Lipschitz bound has been established for the implemented numerical field.',
        'feedback_budget':'sum h_k sqrt(mean_samples(||v_ref(x_Q)-v_ref(x_ref)||^2/d)); measured along these trajectories, not a Lipschitz estimate.',
        'roundoff':'Measured residual of the exact drift recurrence; local+feedback+roundoff provides an empirical triangle bound.',
        'final_denoise':'Separate same-state denoiser error plus state-induced denoiser difference. No argmax/token-distribution W2 bound is claimed.'},
        limitations=['16 trajectories, four independent generation batches; batch ranges are descriptive, not confidence intervals.',
                     'The last Euler endpoint occurs before t=1 and differs between step grids. Do not interpret cross-grid comparisons as identical-time endpoints.',
                     'Reference has FP32 weights/state, BF16 transformer compute and TF32 enabled. BF16 rounding precludes assuming a globally smooth implementation.',
                     'The endpoint/local-budget ratio is descriptive; it is neither a fitted Lipschitz constant nor a general causal amplification factor.'],
        results=results)
    (OUT/'summary.json').write_text(json.dumps(report,indent=2))
    (OUT/'curves.json').write_text(json.dumps(curves,indent=2))
    names=['W8A8-INT8','W8A8-FP8t','MP-alloc-top16FP8-GPTQ','W4A4-NVFP4-GPTQ','W4A4-NVFP4','W4A16-INT4-AWQ','W4A16-INT4']
    labels=['INT8','FP8','NVFP4 GPTQ\n+ top16 FP8','NVFP4 GPTQ','NVFP4 RTN','INT4 AWQ','INT4 RTN']
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    selected=[next(r for r in results if r['steps']==128 and r['recipe']==name) for name in names]
    x=np.arange(len(names));ax=axes[0]
    ax.bar(x-.19,[r['local_velocity_error_budget'] for r in selected],.38,label='Local velocity budget',color='#1565c0')
    ax.bar(x+.19,[r['coupled_euler_endpoint_distance'] for r in selected],.38,label='Coupled endpoint distance',color='#c2410c')
    ax.set_xticks(x,labels,rotation=35,ha='right');ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0))
    ax.set_title('FLM: 128 evaluations, 127 Euler updates');ax.set_ylabel('Dimension-normalized Euclidean units')
    ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2)
    c=curves['128-W4A4-NVFP4-GPTQ'];ax=axes[1]
    ax.plot(c['t'][1:],c['cumulative_local_budget'][1:],label='Cumulative local budget',color='#1565c0')
    ax.plot(c['t'][1:],c['state_distance'][1:],label='Coupled state distance',color='#c2410c')
    ax.set(yscale='log',xlabel='Actual integration time t',ylabel='Dimension-normalized Euclidean units',title='NVFP4 W4A4 GPTQ: drift versus injected error')
    ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.suptitle('Velocity-error budgets from 16 paired FLM trajectories\nLocal-only budgets omit stability factors; final denoising is excluded',fontsize=12)
    fig.savefig(OUT/'velocity_budget.png',dpi=180);fig.savefig(OUT/'velocity_budget.pdf')
    for r in selected:
        print(r['recipe'],*[f'{r[k]:.6g}' for k in ['local_velocity_error_budget','coupled_euler_endpoint_distance','coupled_endpoint_over_local_budget','coupled_post_denoise_distance']])
    print('Euler endpoint times:',{r['steps']:r['integration_end_t'] for r in results})

if __name__=='__main__':main()
