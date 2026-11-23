"""Success-gated ORCD campaign for teammate-aligned protocol v2."""
import copy
import subprocess
import time
from aligned_core import *

def invoke(script,*args):
    subprocess.run([sys.executable,str(ROOT/'flm_experiments'/script),*map(str,args)],cwd=ROOT,check=True)

def generate(kind,recipe,steps,samples=1024,group='primary',mode='fast',gamma=1.):
    out=OUT/group/f'{kind}-{steps}-{recipe}'
    batch=8 if kind=='fmlm' and mode=='fast' else 4
    args=['--kind',kind,'--recipe',recipe,'--steps',steps,'--samples',samples,
          '--batch',batch,'--output',out,'--mode',mode,'--gamma',gamma]
    before=time.perf_counter();invoke('aligned_run.py',*args);mid=time.perf_counter()
    invoke('aligned_run.py',*args,'--phase','evaluate')
    save(out/'process_timing.json',dict(generation_process_seconds=mid-before,
         evaluation_process_seconds=time.perf_counter()-mid,slurm_job_id=os.environ.get('SLURM_JOB_ID'),
         note='Invocation time; already complete phases may be skipped. See run.json/timing.json for original generation timing.'))
    return json.loads((out/'metrics.json').read_text())

@torch.no_grad()
def smoke():
    invoke('aligned_tests.py')
    from run import load_model
    from fq.quant import quantize_model
    results=[]
    for kind in ('flm','fmlm'):
        configure('custom');model=load(kind);upstream=load_model(ROOT/f'.cache/models/{kind}-b-owt')
        torch.manual_seed(17);z=torch.randn(1,64,model.vocab_size,device='cuda')
        tau=torch.tensor([.5],device='cuda');target=torch.ones_like(tau) if kind=='fmlm' else None
        ref=process_output(upstream(z,tau,target,use_jvp_attn=True)).float()
        actual=process_output(model(z,tau,target)).float()
        kl=(ref.exp()*(ref-actual)).sum(-1).mean().item()
        assert abs(kl)<.01,(kind,'model port mismatch',kl)
        del upstream
        configure('flex')
        fast=process_output(model(z,tau,target)).float()
        backend_kl=(actual.exp()*(actual-fast)).sum(-1).mean().item()
        assert abs(backend_kl)<.01,(kind,'FlexAttention mismatch',backend_kl)
        plans={n:p for n,d,p in named_plans(model)}
        for recipe in ['W8A8-INT8','W8A8-FP8t','W4A16-INT4','W4A4-NVFP4']:
            q=copy.deepcopy(model);quantize_model(q,plans[recipe])
            assert torch.isfinite(q(z,tau,target)).all(),recipe
            del q
        s=sampler(model,kind);s.L=64
        ids=s.sample_fast(1,4,generator=torch.Generator(device='cuda').manual_seed(5))
        assert ids.shape==(1,64)
        results.append(dict(kind=kind,upstream_kl=kl,flex_kl=backend_kl,gpu=torch.cuda.get_device_name()))
        del model,s;torch.cuda.empty_cache()
    save(OUT/'smoke.json',results)

def main():
    stage=sys.argv[1];task=int(os.environ.get('SLURM_ARRAY_TASK_ID',0))
    if stage=='smoke':smoke()
    elif stage=='baseline':
        results={}
        for steps,reference in [(1,169.6),(4,110.8)]:
            m=generate('fmlm','none',steps)
            results[str(steps)]=m
            assert abs(m['ppl']/reference-1)<.08,('Baseline outside 8% reference tolerance',m['ppl'],reference)
            assert 4.8<m['mean_entropy']<5.7,m
        for gamma in (0.,1.):
            results[f'faithful_gamma{gamma}']=generate('fmlm','none',4,256,
                  f'gamma-ablation-{int(gamma)}','faithful',gamma)
        save(OUT/'baseline_gate.json',dict(status='passed',results=results))
    elif stage=='calibrate':invoke('aligned_calibrate.py','--kind',['flm','fmlm'][task])
    elif stage=='validate':
        kind=['flm','fmlm'][task]
        for r in ['W4A16-INT4-AWQ','W4A4-INT4-AWQ','W4A4-NVFP4-GPTQ','MP-alloc-top16FP8-GPTQ']:
            generate(kind,r,4 if kind=='fmlm' else 32,8,'calibrated-smoke')
    elif stage in ('primary','common'):
        if stage=='primary':
            matrix=[(k,r,s) for k,steps in [('flm',[32,128]),('fmlm',[1,4])] for s in steps for r in RECIPES]
        else:
            matrix=[(k,r,s) for k in ['flm','fmlm'] for s in [4,32]
                    for r in ['none','W8A8-FP8t','W4A4-NVFP4-GPTQ','MP-alloc-top16FP8-GPTQ']]
        for item in matrix[task*2:task*2+2]:generate(*item,1024 if stage=='primary' else 256,stage)
    else:raise ValueError(stage)

if __name__=='__main__':main()
