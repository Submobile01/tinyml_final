"""Run on ORCD once. Save every submitted job ID before submitting the next."""
import json
import subprocess
from pathlib import Path


def main():
    root=Path(__file__).resolve().parents[1]
    destination=root/'overnight_jobs.json'
    if destination.exists():
        raise FileExistsError('Overnight submission record exists; refusing duplicate submission')
    jobs={}
    # All baseline/quantization smoke tasks were verified COMPLETED with exit 0.
    # Finished jobs may already be purged from Slurm's live dependency registry.
    dependencies={'replication':None}
    for campaign in ('replication','long_steps','mixed'):
        if campaign=='long_steps':
            dependencies[campaign]=f"afterany:{jobs['replication']}"
        elif campaign=='mixed':
            dependencies[campaign]=f"afterany:{jobs['long_steps']},afterok:29603035"
        dependency_args=[f'--dependency={dependencies[campaign]}'] if dependencies[campaign] else []
        result=subprocess.run(['sbatch','--parsable',f'--job-name=flm-{campaign}',
                               *dependency_args,
                               'flm_experiments/orcd_overnight.sbatch',campaign],
                              cwd=root,capture_output=True,text=True)
        if result.returncode:
            raise RuntimeError(f'sbatch rejected {campaign}: {result.stderr}')
        job_id=result.stdout.strip().split(';')[0]
        if not job_id.isdigit():
            raise ValueError(f'Unexpected sbatch output: {result.stdout}')
        jobs[campaign]=int(job_id)
        destination.write_text(json.dumps(dict(jobs=jobs,dependencies=dependencies,
                               gpu='l40s',max_extra_gpus=1,time_limit_per_job='04:00:00'),indent=2))
        print(f'{campaign}: {job_id}',flush=True)


if __name__=='__main__':
    main()
