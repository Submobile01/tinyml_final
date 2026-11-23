import json
import subprocess
from pathlib import Path

root=Path(__file__).resolve().parents[1]
record=root/'matched_jobs.json'
if record.exists(): raise FileExistsError('Submission record exists; refusing duplicates')
jobs={}
for stage,array,parent in [('smoke',None,None),('calibrate','0-1%2','smoke'),
                           ('validate','0-1%2','calibrate'),('primary','0-39%2','validate'),
                           ('common','0-15%2','validate')]:
    cmd=['sbatch','--parsable',f'--job-name=match-{stage}']
    if stage in ('smoke','validate'): cmd += ['--time=01:00:00']
    if stage=='smoke': cmd += ['--gres=gpu:l40s:1']
    if array: cmd += [f'--array={array}']
    if parent: cmd += [f'--dependency=afterok:{jobs[parent]}']
    result=subprocess.run(cmd+['flm_experiments/matched.sbatch',stage],cwd=root,
                          check=True,capture_output=True,text=True)
    job=result.stdout.strip().split(';')[0]
    assert job.isdigit(),result.stdout
    jobs[stage]=int(job)
    record.write_text(json.dumps(dict(jobs=jobs,max_concurrent_gpus=4,gpu='l40s'),indent=2))
    print(stage,job,flush=True)
