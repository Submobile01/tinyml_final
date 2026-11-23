import json
import subprocess
from pathlib import Path

root=Path(__file__).resolve().parents[1];record=root/'paired_drift_jobs.json'
jobs=json.loads(record.read_text())['jobs'] if record.exists() else {}
for stage in ('validate','sweep'):
    if stage in jobs:continue
    args=['sbatch','--parsable',f'--job-name=drift-{stage}']
    if stage=='validate':args+=['--time=00:30:00']
    else:args+=['--array=0-47%2',f'--dependency=afterok:{jobs["validate"]}']
    result=subprocess.run(args+['flm_experiments/paired.sbatch',stage],cwd=root,capture_output=True,text=True)
    if result.returncode:raise RuntimeError(result.stderr)
    job=result.stdout.strip().split(';')[0];assert job.isdigit()
    jobs[stage]=int(job)
    record.write_text(json.dumps(dict(jobs=jobs,gpu='l40s',max_concurrent_gpus=2,
         configurations=48,trajectories_per_configuration=16,seed=90001,batch=4),indent=2))
    print(stage,job,flush=True)
