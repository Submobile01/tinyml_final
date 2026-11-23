"""Join matched same-state errors, exact empirical W2, and sample quality."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SELECTED=[('none','Reference'),('W8A8-INT8','INT8 W8A8'),
          ('W4A16-INT4','INT4 W4A16, RTN'),('W4A4-NVFP4','NVFP4 W4A4, RTN'),
          ('W4A4-NVFP4-GPTQ','NVFP4 W4A4 + GPTQ'),
          ('MP-alloc-top16FP8-GPTQ','Mixed NVFP4 / FP8 + GPTQ')]


def main(endpoint_root,trace_root,output):
    output.mkdir(parents=True,exist_ok=True)
    records=[];lines=['# Quantization: local error, endpoint W2, and quality','',
        'Rows highlight the reference and five quantization choices. W8A8/W4A16/W4A4 denote weight/activation precision. '
        'RTN uses the base rounding quantizer; GPTQ uses calibrated weight correction. Mixed precision protects '
        'the top 16 ranked body layers plus vocabulary embedding/output in FP8, with NVFP4 and GPTQ on the remaining body layers.',
        '', 'All error and W2 columns below are multiplied by 1,000 for readability and normalized by sqrt(d), '
        'where d = sequence length × vocabulary size. PPL and entropy use exactly the same 16 samples as W2. '
        'Each reference is the unquantized model at the same step count (FP32 weights/state, BF16 transformer, TF32 enabled).',
        '', 'FLM local error is the time-weighted RMS of v_Q(x_Q,t) − v_ref(x_Q,t), evaluated at the same quantized state and time. '
        'It excludes the final denoising call. FMLM local error is the RMS denoising flow-map error '
        'F_Q(x_Q,t,1) − F_ref(x_Q,t,1), averaged over non-final calls; gamma is 1. '
        'These are different quantities with different units; do not compare their magnitudes directly across model families.',
        '', 'W2 uses exact optimal assignment between empirical full-sequence continuous endpoint vectors. '
        'Pre-denoise and final-output W2 are both retained. This is not token-space or population W2. '
        'Entropy is mean within-sequence token unigram entropy in nats. Low PPL accompanied by low entropy can indicate repetition.',
        '', 'AWQ is excluded from this compact comparison because its older local-error traces used an unseeded calibration search; '
        'combining those traces with newly seeded AWQ weights would mismatch the experiments. FP8-only is omitted to keep the main table compact.']
    for complete in sorted((endpoint_root/'runs').glob('*/COMPLETE.json')):
        meta=json.loads(complete.read_text())
        comparisons={r['recipe']:r for r in json.loads((complete.parent/'comparison.json').read_text())}
        group=[]
        for recipe,label in SELECTED:
            row=comparisons[recipe]
            folder=trace_root/f"{meta['kind']}-{meta['steps']}-{recipe}"
            previous=json.loads((folder/'COMPLETE.json').read_text())
            for key in ['kind','steps','samples','batch','seed','checkpoint_sha256','gpu','torch','tf32','attention']:
                assert meta[key]==previous[key],f'Mismatched {key}: {folder}'
            assert all(row['prior_trace_token_reproduction'].values())
            points=json.loads((folder/'trace.json').read_text())
            lookup={(r['sample_id'],r['step']):r for r in points}
            n,k=meta['samples'],meta['steps']
            assert len(lookup)==n*k
            def arr(key):
                return np.array([[lookup[s,i][key] for i in range(k)] for s in range(n)])
            # Verify old/new endpoint scalar distances as well as exact token reproduction.
            for stage,key in [('pre_denoise','state_rms'),('final_output','next_state_drift_rms')]:
                distance=float(np.sqrt(np.mean(arr(key)[:,-1]**2)))
                np.testing.assert_allclose(row[stage]['paired_rms'],distance,rtol=2e-5,atol=1e-10)
            if meta['kind']=='flm':
                h=np.array([lookup[0,i]['raw_t_next']-lookup[0,i]['raw_t'] for i in range(k-1)])
                error_sq=np.mean(arr('local_velocity_rms')[:,:-1]**2,axis=0)
                error=float(np.sqrt(h@error_sq/h.sum()))
                metric='Time-RMS same-state velocity error'
            else:
                error=float(np.sqrt(np.mean(arr('local_prediction_rms')[:,:-1]**2)))
                metric='Call-RMS same-state denoising flow-map error'
            result=dict(kind=meta['kind'],steps=k,recipe=recipe,label=label,samples=n,
                local_error=error,local_metric=metric,pre_w2=row['pre_denoise']['w2_normalized'],
                final_w2=row['final_output']['w2_normalized'],ppl=row['ppl'],entropy=row['mean_token_entropy'],
                local_error_source=str(folder/'trace.json'),quality_source=str(complete.parent/'comparison.json'),
                endpoint_and_token_checks_passed=True)
            group.append(result);records.append(result)
        heading=f"{meta['kind'].upper()}, {meta['steps']} model evaluations, {meta['samples']} samples"
        error_label='Velocity error' if meta['kind']=='flm' else 'Flow-map error'
        lines+=['',f'## {heading}','',f'| Quantization | {error_label} ×10³ | Pre W2 ×10³ | Final W2 ×10³ | PPL | Entropy |',
                '|---|---:|---:|---:|---:|---:|']
        table=[]
        for r in group:
            values=[r['label']]+[f'{r[key]*1000:.3f}' for key in ['local_error','pre_w2','final_w2']]+[f"{r['ppl']:.2f}",f"{r['entropy']:.3f}"]
            table.append(values);lines.append('| '+' | '.join(values)+' |')
        fig,ax=plt.subplots(figsize=(14,3.7));ax.axis('off')
        tab=ax.table(cellText=table,colLabels=['Quantization',error_label+'\n×10³','Pre W₂\n×10³','Final W₂\n×10³','Perplexity','Entropy\n(nats)'],
                     colWidths=[.34,.16,.13,.13,.12,.12],loc='center',cellLoc='right')
        tab.auto_set_font_size(False);tab.set_fontsize(11);tab.scale(1,1.9)
        for (i,j),cell in tab.get_celld().items():
            cell.set_edgecolor('white')
            if i==0:cell.set_facecolor('#16324f');cell.set_text_props(color='white',weight='bold')
            else:cell.set_facecolor('#e8eef5' if i%2 else '#f5f7fa')
            if j==0:cell.get_text().set_ha('left')
        ax.set_title(heading,fontsize=14,pad=10)
        fig.text(.5,.025,'Errors and W₂ normalized by √dimension. Same samples; same-state local error; exact empirical OT.',ha='center',fontsize=10)
        fig.tight_layout(rect=(0,.07,1,1))
        stem=f"{meta['kind']}-{meta['steps']}-comparison"
        fig.savefig(output/f'{stem}.png',dpi=170);fig.savefig(output/f'{stem}.pdf');plt.close(fig)
    assert records,'No completed grids to combine'
    (output/'comparison.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    (output/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(f'Combined {len(records)} matched configurations into {output}')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('endpoint_root',type=Path);parser.add_argument('trace_root',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();main(args.endpoint_root,args.trace_root,args.output)
