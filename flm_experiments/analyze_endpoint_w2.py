"""Place empirical endpoint W2 and matched-sample quality side by side."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def analyze(root):
    rows=[];awq_hashes={}
    for path in sorted((root/'runs').glob('*/COMPLETE.json')):
        meta=json.loads(path.read_text())
        values=json.loads((path.parent/'comparison.json').read_text())
        ref=next(v for v in values if v['recipe']=='none')
        for value in values:
            if value['recipe']=='W4A16-INT4-AWQ' and value.get('quantized_state_sha256'):
                awq_hashes.setdefault(meta['kind'],set()).add(value['quantized_state_sha256'])
            rows.append(dict(kind=meta['kind'],steps=meta['steps'],samples=meta['samples'],
                recipe=value['recipe'],pre_w2=value['pre_denoise']['w2_normalized'],
                final_w2=value['final_output']['w2_normalized'],ppl=value['ppl'],
                reference_ppl=ref['ppl'],ppl_ratio=value['ppl']/ref['ppl'],
                entropy=value['mean_token_entropy'],reference_entropy=ref['mean_token_entropy'],
                pre_reassigned=value['pre_denoise']['reassigned_fraction'],
                final_reassigned=value['final_output']['reassigned_fraction']))
    if not rows:raise SystemExit('No completed grids yet')
    assert all(len(hashes)==1 for hashes in awq_hashes.values()),'AWQ weights differ across step grids'
    (root/'summary.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    lines=['# Empirical W2 and matched-sample quality','',
        'W2 is exact optimal transport between equal-weight empirical distributions of full-sequence continuous vectors. '
        'Both W2 columns use Euclidean distance divided by sqrt(dimension). Each grid uses 16 common-seed samples '
        '(seeds 90001–90016). These small, correlated empirical samples do not establish population W2. '
        'Reference: unquantized FP32 weights/state, BF16 transformer, TF32 enabled. '
        'FMLM uses the full-state gamma=1 sampler. PPL is GPT2-large generative perplexity; entropy is mean '
        'within-sequence token unigram entropy in nats. Lower entropy can indicate collapse, so low PPL alone '
        'does not establish better quality. Quality uses exactly the samples whose continuous outputs enter W2.',
        '', '| Model | Steps | Recipe | Pre-denoise W2 | Final W2 | PPL | Reference PPL | Entropy | Reference entropy |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['kind'].upper()} | {r['steps']} | {r['recipe']} | {r['pre_w2']:.6g} | {r['final_w2']:.6g} | {r['ppl']:.3f} | {r['reference_ppl']:.3f} | {r['entropy']:.3f} | {r['reference_entropy']:.3f} |")
    lines+=['','Cost matrices and assignments are retained per grid. If the assignment stays on the diagonal, '
            'the original seed coupling already minimizes transport cost on this finite sample; W2 then equals its RMS distance. '
            'This can occur especially in the high-dimensional, noise-dominated pre-denoising state. '
            'The final vectors are actual denoiser outputs before argmax, without extra probability renormalization.',
            '', 'These results are separate from the earlier 1,024-sample quality sweep, whose sample set and FMLM fast sampler differ.']
    (root/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    for kind in sorted({r['kind'] for r in rows}):
        steps=sorted({r['steps'] for r in rows if r['kind']==kind})
        fig,axes=plt.subplots(len(steps),3,figsize=(17,4.5*len(steps)),squeeze=False)
        for i,step in enumerate(steps):
            group=[r for r in rows if r['kind']==kind and r['steps']==step]
            x=list(range(len(group)))
            labels=[r['recipe'].replace('W4A4-','').replace('W4A16-','').replace('W8A8-','').replace('MP-alloc-','') for r in group]
            axes[i,0].plot(x,[r['pre_w2'] for r in group],'o-',label='Pre-denoise')
            axes[i,0].plot(x,[r['final_w2'] for r in group],'s-',label='Final output')
            axes[i,0].set_ylabel('Empirical W2 / sqrt(dimension)');axes[i,0].legend()
            axes[i,1].plot(x,[r['ppl'] for r in group],'o-')
            axes[i,1].axhline(group[0]['reference_ppl'],color='gray',linestyle='--',label='Reference')
            axes[i,1].set_ylabel('Generative perplexity');axes[i,1].set_yscale('log');axes[i,1].legend()
            axes[i,2].plot(x,[r['entropy'] for r in group],'o-')
            axes[i,2].axhline(group[0]['reference_entropy'],color='gray',linestyle='--',label='Reference')
            axes[i,2].set_ylabel('Token unigram entropy (nats)');axes[i,2].legend()
            for ax in axes[i]:
                ax.set_title(f'{kind.upper()}, {step} steps, n={group[0]["samples"]}')
                ax.set_xticks(x,labels,rotation=40,ha='right');ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(root/f'{kind}-w2-quality.png',dpi=160)
        fig.savefig(root/f'{kind}-w2-quality.pdf')
        plt.close(fig)
    print(f'Summarized {len(rows)} configurations in {root}')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    analyze(p.parse_args().root)
