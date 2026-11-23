import json
import subprocess
from pathlib import Path

root=Path(__file__).resolve().parents[1]
record=root/'legacy_replay_jobs.json'
plan=json.loads((root/'flm_experiments/legacy_replay_plan.json').read_text())
jobs=json.loads(record.read_text())['jobs'] if record.exists() else {}
for stage in ('diagnostics','quality'):
    if stage in jobs:
        print('Already submitted',stage,jobs[stage],flush=True)
        continue
    args=['sbatch','--parsable',f'--job-name=replay-{stage}']
    if stage=='diagnostics': args+=['--time=01:00:00']
    else: args += ['--array=0-1%1','--time=06:00:00',f'--dependency=afterok:{jobs["diagnostics"]}']
    result=subprocess.run(args+['flm_experiments/legacy_replay.sbatch','quality_bundle' if stage=='quality' else stage],
                          cwd=root,capture_output=True,text=True,check=True)
    job=result.stdout.strip().split(';')[0]
    assert job.isdigit(),result.stdout
    jobs[stage]=int(job)
    record.write_text(json.dumps(dict(jobs=jobs,gpu='l40s',max_concurrent_replay_gpus=1,
                                    quality_runs=len(plan['runs'])),indent=2))
    print(stage,job,flush=True)
