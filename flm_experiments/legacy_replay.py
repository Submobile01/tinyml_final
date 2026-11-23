"""Replay an explicit archived experiment manifest on L40S."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/flm/l40s-timed-replay-v1'

def invoke(script,args):
    started=time.perf_counter()
    result=subprocess.run([sys.executable,str(ROOT/'flm_experiments'/script),*map(str,args)],cwd=ROOT)
    elapsed=time.perf_counter()-started
    if result.returncode: raise subprocess.CalledProcessError(result.returncode,result.args)
    return elapsed

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if sys.argv[1]=='quality_bundle':
        group=int(os.environ['SLURM_ARRAY_TASK_ID'])
        plan=json.loads((ROOT/'flm_experiments/legacy_replay_plan.json').read_text())
        for index in range(group*17,min((group+1)*17,len(plan['runs']))):
            env=dict(os.environ,SLURM_ARRAY_TASK_ID=str(index))
            subprocess.run([sys.executable,__file__,'quality'],cwd=ROOT,env=env,check=True)
        return
    if sys.argv[1]=='diagnostics':
        folder=OUT/'diagnostics'; folder.mkdir(exist_ok=True)
        configs=[('diagnose.py',['--method','none','--steps','8'],'zero_control')]
        configs += [('diagnose.py',['--method',m,'--steps',str(s)],f'{m}_{s}')
                    for s in (32,128) for m in ('w8a8','w4a16')]
        configs += [('convergence.py',['--coarse',str(c),'--fine',str(f)],f'convergence_{c}_{f}')
                    for c,f in [(32,128),(128,512)]]
        configs += [('sensitivity.py',['--steps','32'],'sensitivity')]
        timings=[]
        for script,args,label in configs:
            seconds=invoke(script,args+['--output',folder/f'{label}.json'])
            timings.append(dict(label=label,process_seconds=seconds))
            (folder/'timing.json').write_text(json.dumps(timings,indent=2))
        return
    plan=json.loads((ROOT/'flm_experiments/legacy_replay_plan.json').read_text())
    item=plan['runs'][int(os.environ['SLURM_ARRAY_TASK_ID'])]
    folder=OUT/item['label']; folder.mkdir(parents=True,exist_ok=True)
    (folder/'source.json').write_text(json.dumps(item,indent=2))
    args=['--output',folder]
    for key in ('method','steps','samples','seed','batch_size'):
        args += ['--'+key.replace('_','-'),str(item[key])]
    if item['keep']: args += ['--keep',*item['keep']]
    generation=invoke('legacy_timed.py',args)
    evaluation=invoke('legacy_timed.py',['--output',folder,'--eval-only'])
    (folder/'process_timing.json').write_text(json.dumps(dict(
        generation_seconds=generation,evaluation_seconds=evaluation,
        total_seconds=generation+evaluation,slurm_job_id=os.environ.get('SLURM_JOB_ID'),
        note='Subprocess wall times include imports/loading; queue wait excluded.'),indent=2))

if __name__=='__main__': main()
