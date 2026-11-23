"""Resumable quality sweep; each run is a separate process to release GPU memory."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--samples',type=int,default=16)
    p.add_argument('--batch-size',type=int,default=1)
    p.add_argument('--steps',type=int,nargs='+',default=[32,128])
    p.add_argument('--methods',nargs='+',default=['none','w8a16','w8a8','w4a16'])
    p.add_argument('--output',default=str(ROOT/'results/flm/pilot'))
    p.add_argument('--checkpoint',default=str(ROOT/'.cache/models/flm-b-owt'))
    p.add_argument('--evaluator',default=str(ROOT/'.cache/models/gpt2-large'))
    args=p.parse_args()
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    summary=[]
    for steps in args.steps:
        for method in args.methods:
            folder=out/f'{method}_steps{steps}_n{args.samples}'
            command=[sys.executable,str(HERE/'run.py'),'--output',str(folder),
                     '--checkpoint',args.checkpoint,'--evaluator',args.evaluator]
            if not (folder/'run.json').exists() or json.loads((folder/'run.json').read_text()).get('status')!='complete':
                subprocess.run(command+['--method',method,'--steps',str(steps),'--samples',str(args.samples),
                                        '--batch-size',str(args.batch_size),'--resume'],check=True)
            if not (folder/'metrics.json').exists():
                subprocess.run(command+['--eval-only'],check=True)
            run=json.loads((folder/'run.json').read_text())
            metrics=json.loads((folder/'metrics.json').read_text())
            summary.append({'method':method,'steps':steps,'samples':args.samples,
                            'ppl':metrics['ppl'],'entropy':metrics['mean_entropy'],
                            'elapsed_seconds':run['elapsed_seconds'],'peak_allocated_gib':run['peak_allocated_gib']})
            (out/'summary.json').write_text(json.dumps(summary,indent=2))
            print(json.dumps(summary[-1]),flush=True)

if __name__=='__main__':
    main()
