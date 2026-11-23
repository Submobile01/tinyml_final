import os
import sys
import subprocess
import paired_drift as pd

def main():
    if sys.argv[1]=='validate':
        subprocess.run([sys.executable,str(pd.ROOT/'flm_experiments/test_paired_drift.py')],check=True)
        pd.DRIFT=pd.DRIFT/'validation'
        for kind,steps in [('flm',32),('fmlm',4)]:
            for recipe in ['none','W4A4-NVFP4-GPTQ']:
                pd.experiment(kind,recipe,steps,samples=4)
        pd.save(pd.DRIFT/'PASSED.json',dict(status='passed'))
    else:
        matrix=[(k,r,s) for k,steps in [('flm',[32,128,512]),('fmlm',[4,32,128])]
                for s in steps for r in pd.RECIPES_DRIFT]
        pd.experiment(*matrix[int(os.environ['SLURM_ARRAY_TASK_ID'])])

if __name__=='__main__':main()
