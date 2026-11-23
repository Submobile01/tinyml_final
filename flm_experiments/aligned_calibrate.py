"""Fresh protocol-v2 calibration; no gamma-zero artifacts are reused."""
import argparse
import copy
import gc
import time
import torch
from aligned_core import *
from fq.calib import StatsCollector,all_target_names,collect_stats
from fq.gptq import collect_hessians,gptq_select
from fq.screen import Screener,screen_plans

@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['flm','fmlm'],required=True)
    a=p.parse_args();configure();torch.manual_seed(1234)
    out=calibration_dir(a.kind);out.mkdir(parents=True,exist_ok=True)
    if (out/'COMPLETE.json').exists(): raise FileExistsError('Calibration already complete')
    start=time.perf_counter();model=load(a.kind);s=sampler(model,a.kind)
    names=all_target_names(model)
    if a.kind=='fmlm':
        stats=collect_stats(s,names,n_samples=8,steps_list=(1,2,4),seed=1234,batch=4)
    else:
        # FLM calibration uses deployment trajectories, not meaningless 1/2/4-step FLM samples.
        stats=collect_stats(s,names,n_samples=8,steps_list=(32,128),seed=1234,batch=4)
    torch.save(stats,out/'stats.pt')
    targets=block_linear_names(model)+['output_layer.linear']
    if a.kind=='fmlm':
        H,counts=collect_hessians(s,targets,n_samples=32,steps_list=(1,2,4),seed=777,batch=8)
    else:
        H={};counts={};handles=[]
        def hook(name):
            def collect(module,inputs):
                if not s.active: return
                x=inputs[0].detach().reshape(-1,inputs[0].shape[-1]).float()
                if name not in H:
                    H[name]=torch.zeros(x.shape[1],x.shape[1],device=x.device);counts[name]=0
                H[name].addmm_(x.T,x);counts[name]+=len(x)
            return collect
        for n in targets: handles.append(get_module(model,n).register_forward_pre_hook(hook(n)))
        s.capture_only=True;torch.backends.cuda.matmul.allow_tf32=False
        try:
            g=torch.Generator(device='cuda').manual_seed(777)
            for _ in range(14): s.sample_fast(4,128,generator=g)
        finally:
            for h in handles:h.remove()
            s.capture_only=False;torch.backends.cuda.matmul.allow_tf32=True
        H={n:h/counts[n] for n,h in H.items()}
    assert set(counts.values())=={229376},counts
    weights,report=gptq_select(model,targets,H,stats,damps=(.01,.1),log=print)
    torch.save({n:tuple(t.cpu() if torch.is_tensor(t) else t for t in value)
                for n,value in weights.items()},out/'gptq.pt')
    save(out/'gptq_report.json',report)
    del H,weights;gc.collect();torch.cuda.empty_cache()
    body=block_linear_names(model)
    if a.kind=='fmlm':
        # Teammate uses custom attention for sensitivity, FlexAttention for GPTQ/eval.
        fm.set_attn_backend('custom')
        screen=Screener(model,B=8,seed=4321)
        plans=[(n,make_plan(model,None,None,None,{n:C(NV4,NV4)})) for n in body]
        rows=screen_plans(model,plans,stats,screener=screen)
        assert all('error' not in r for r in rows),rows
        for r in rows:r['score']=r['kl_1step']+r['kl_mid']
        fm.set_attn_backend('flex')
    else:
        # Same first-state + mean-later-state KL criterion on a 32-step FLM trajectory.
        rec=[];s.sample_fast(4,32,generator=torch.Generator(device='cuda').manual_seed(4322),record=rec)
        refs=[]
        for item in rec:
            refs.append(process_output(model(item['z'].cuda(),item['tau'].cuda())).float().cpu())
        rows=[]
        for n in body:
            q=copy.deepcopy(model);quantize_model(q,make_plan(q,None,None,None,{n:C(NV4,NV4)}),stats)
            kls=[]
            for item,ref in zip(rec,refs):
                lp=process_output(q(item['z'].cuda(),item['tau'].cuda())).float()
                lr=ref.cuda();kls.append((lr.exp()*(lr-lp)).sum(-1).mean().item())
            rows.append(dict(name=n,kl_1step=kls[0],kl_mid=sum(kls[1:])/3,score=kls[0]+sum(kls[1:])/3))
            del q;torch.cuda.empty_cache()
    ranked=[r['name'] for r in sorted(rows,key=lambda r:r['score'],reverse=True)]
    save(out/'ranking.json',dict(ranked=ranked,rows=rows))
    save(out/'COMPLETE.json',dict(**identity(a.kind),tokens_per_layer=counts,
         elapsed_seconds=time.perf_counter()-start,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
         stats_trajectory_steps=[1,2,4] if a.kind=='fmlm' else [32,128],
         hessian_protocol='teammate 32 trajectories at each of 1/2/4 steps' if a.kind=='fmlm' else '56 trajectories at 128 steps, tau=0/.25/.5/.75',
         sensitivity_protocol='teammate exact B8 seed4321/4322 custom-attention screener' if a.kind=='fmlm' else 'B4 seed4322 full-state 32-step trajectory, first+mean-mid KL'))

if __name__=='__main__':main()
