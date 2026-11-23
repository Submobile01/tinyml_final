"""Slurm task dispatcher. Any failure blocks dependent sweeps."""
import os
import subprocess
import sys
import time
import json
from pathlib import Path
from matched_run import RECIPES
from run import ROOT

def run(*args):
    subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,check=True)

def generate(kind,recipe,steps,samples,group):
    out=ROOT/f'results/flm/matched-v1/{group}/{kind}-{steps}-{recipe}'
    started=time.perf_counter()
    run('flm_experiments/matched_run.py','--kind',kind,'--recipe',recipe,
        '--steps',steps,'--samples',samples,'--output',out)
    generated=time.perf_counter()
    timing=dict(generation_process_seconds=generated-started,
                slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                note='Process wall times include Python startup and model loading; exclude Slurm queue time.')
    (out/'process_timing.json').write_text(json.dumps(timing,indent=2))
    run('flm_experiments/run.py','--eval-only','--output',out)
    finished=time.perf_counter()
    timing.update(evaluation_process_seconds=finished-generated,total_process_seconds=finished-started)
    (out/'process_timing.json').write_text(json.dumps(timing,indent=2))

def main():
    stage=sys.argv[1]; task=int(os.environ.get('SLURM_ARRAY_TASK_ID',0))
    if stage=='smoke':
        run('flm_experiments/matched_tests.py')
        for kind in ('flm','fmlm'):
            for recipe in [r for r in RECIPES if 'gptq' not in r]:
                generate(kind,recipe,4,4,'smoke')
    elif stage=='calibrate':
        kind=['flm','fmlm'][task]
        run('flm_experiments/matched_calibrate.py','--kind',kind,
            '--output',ROOT/f'.cache/matched-v1/{kind}')
    elif stage=='validate':
        kind=['flm','fmlm'][task]
        for recipe in [r for r in RECIPES if 'gptq' in r]:
            generate(kind,recipe,4,4,'smoke')
    elif stage=='primary':
        matrix=[(k,r,s) for k,steps in [('flm',[32,128]),('fmlm',[1,4])] for s in steps for r in RECIPES]
        generate(*matrix[task],1024,'primary')
    elif stage=='common':
        matrix=[(k,r,s) for k in ['flm','fmlm'] for s in [4,32]
                for r in ['none','fp8','int4_gptq_w4a16','nvfp4_gptq_w4a4']]
        generate(*matrix[task],256,'common')
    else: raise ValueError(stage)

if __name__=='__main__': main()
