import json
import subprocess
from pathlib import Path

root=Path(__file__).resolve().parents[1]
record=root/'aligned_v2_jobs.json'
jobs=json.loads(record.read_text())['jobs'] if record.exists() else {}
for stage,array,parent,limit in [('smoke',None,None,'01:00:00'),('baseline',None,'smoke','01:00:00'),
        ('calibrate','0-1%2','baseline','02:00:00'),('validate','0-1%2','calibrate','02:00:00'),
        ('primary','0-27%2','validate','04:00:00'),('common','0-7%1','validate','02:00:00')]:
    if stage in jobs:print('Already submitted',stage,jobs[stage]);continue
    args=['sbatch','--parsable',f'--job-name=aligned-{stage}',f'--time={limit}']
    if array:args += [f'--array={array}']
    if parent:args += [f'--dependency=afterok:{jobs[parent]}']
    result=subprocess.run(args+['flm_experiments/aligned.sbatch',stage],cwd=root,capture_output=True,text=True)
    if result.returncode:raise RuntimeError(result.stderr)
    job=result.stdout.strip().split(';')[0];assert job.isdigit(),result.stdout
    jobs[stage]=int(job)
    record.write_text(json.dumps(dict(jobs=jobs,gpu='l40s',max_concurrent_gpus=3,
          output='results/flm/teammate-aligned-v2',primary_configurations=56,common_configurations=16),indent=2))
    print(stage,job,flush=True)
