"""Additional overnight campaigns using the already-tested inference runner."""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def configurations(campaign):
    if campaign == 'replication':
        return [dict(method=m, steps=s, samples=128, seed=20001, keep_count=0)
                for s in (32, 128) for m in ('none', 'w8a8', 'w4a16', 'fp8')]
    if campaign == 'long_steps':
        return [dict(method=m, steps=512, samples=128, seed=1, keep_count=0)
                for m in ('none', 'w8a8', 'w4a16')]
    if campaign == 'mixed':
        return [dict(method=m, steps=s, samples=256, seed=1, keep_count=k)
                for s in (32, 128)
                for m, k in [('none', 0), ('w4a16', 0), ('w4a16', 4),
                             ('w4a16', 8), ('w4a16', 16)]]
    raise ValueError(campaign)


def read_ranking(path):
    data = json.loads(Path(path).read_text())
    rows = data['ranking']
    expected = {f'blocks.{i}.{suffix}' for i in range(12)
                for suffix in ('attn_qkv', 'attn_out', 'mlp.0', 'mlp.2')}
    names = [r['name'] for r in rows]
    if len(names) != 48 or set(names) != expected:
        raise ValueError('Sensitivity ranking must contain exactly the 48 target modules')
    if not all(math.isfinite(r['mean_kl']) for r in rows):
        raise ValueError('Sensitivity ranking contains non-finite scores')
    if data['seed'] in range(1, 257):
        raise ValueError('Calibration seed overlaps mixed-precision evaluation seeds')
    return [r['name'] for r in sorted(rows, key=lambda r:r['mean_kl'], reverse=True)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('campaign', choices=['replication', 'long_steps', 'mixed'])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--ranking', type=Path)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    ranking = []
    if a.campaign == 'mixed':
        if a.ranking is None:
            p.error('mixed requires --ranking')
        ranking = read_ranking(a.ranking)
    plan = []
    for config in configurations(a.campaign):
        config['keep'] = ranking[:config['keep_count']]
        label = '{method}_steps{steps}_n{samples}_seed{seed}_keep{keep_count}'.format(**config)
        folder = a.output/label
        command = [sys.executable, str(HERE/'run.py'), '--output', str(folder),
                   '--method', config['method'], '--steps', str(config['steps']),
                   '--samples', str(config['samples']), '--seed', str(config['seed']),
                   '--batch-size', '4', '--resume']
        if config['keep']:
            command += ['--keep', *config['keep']]
        plan.append(dict(config=config, folder=str(folder), command=command))
    if a.dry_run:
        print(json.dumps(plan, indent=2))
        return
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/'plan.json').write_text(json.dumps(plan, indent=2))
    if a.ranking:
        (a.output/'calibration_ranking.json').write_bytes(a.ranking.read_bytes())
    summary = []
    for item in plan:
        folder = Path(item['folder'])
        manifest = folder/'run.json'
        complete = manifest.exists() and json.loads(manifest.read_text()).get('status') == 'complete'
        if not complete:
            subprocess.run(item['command'], check=True)
        else:
            saved = json.loads(manifest.read_text())
            for key in ('method', 'steps', 'samples', 'seed', 'keep'):
                if saved[key] != item['config'][key]:
                    raise ValueError(f'Existing run mismatch: {folder}: {key}')
            if saved.get('batch_size', 1) != 4:
                raise ValueError('Existing run batch size mismatch')
        if not (folder/'metrics.json').exists():
            subprocess.run([sys.executable, str(HERE/'run.py'), '--output', str(folder),
                            '--eval-only'], check=True)
        metrics = json.loads((folder/'metrics.json').read_text())
        summary.append(dict(**item['config'], batch_size=4, ppl=metrics['ppl'],
                            entropy=metrics['mean_entropy'], folder=str(folder)))
        (a.output/'summary.json').write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary[-1]), flush=True)


if __name__ == '__main__':
    main()
