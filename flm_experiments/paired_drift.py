"""Same-state quantization perturbations versus propagated trajectory drift.

Both paths use full vocabulary states. FMLM uses faithful gamma=1 and common
random numbers, avoiding the different embedding bases of the fast sampler.
"""
import argparse
import copy
import time
from aligned_core import *

RECIPES_DRIFT=['none','W8A8-INT8','W8A8-FP8t','W4A16-INT4','W4A16-INT4-AWQ',
               'W4A4-NVFP4','W4A4-NVFP4-GPTQ','MP-alloc-top16FP8-GPTQ']
DRIFT=ROOT/'results/flm/paired-drift-v1'

def coefficients(kind,t,tn,final=False):
    if final:return 0.,1.
    if kind=='flm':
        b=(tn-t)/(1-t+1e-5)
        return 1-b,b
    # gamma=1: t_tilde=1, weight_z=0, weight_D=1, mean_adjustment=-(1-tn).
    return 0.,tn

def advance(kind,z,probs,t,tn,noise=None,final=False):
    if final:return probs.float()
    if kind=='flm':
        velocity=(probs-z)/(1-t+1e-5)
        return z+(tn-t)*velocity
    # Preserve the faithful sampler's arithmetic order, not merely its algebra.
    B=z.shape[0]
    tc=t.expand(B).view(-1,1,1)
    next_t=torch.ones_like(tc)
    sigma=(1-tn).expand(B).view(-1,1,1)
    wz=(1-next_t)/(1-tc);wd=(next_t-tc)/(1-tc)
    intermediate=wz*z+wd*probs
    return intermediate-sigma*probs+sigma*noise

def rms(x):return x.float().square().flatten(1).mean(1).sqrt()
def relative(x,ref):return rms(x)/rms(ref).clamp_min(1e-12)

def distribution_metrics(reference,actual):
    p=reference.float().clamp_min(1e-30);p=p/p.sum(-1,keepdim=True)
    q=actual.float().clamp_min(1e-30);q=q/q.sum(-1,keepdim=True)
    return dict(kl=(p*(p.log()-q.log())).sum(-1).mean(-1).clamp_min(0),
                top1_agreement=(p.argmax(-1)==q.argmax(-1)).float().mean(-1))

@torch.no_grad()
def experiment(kind,recipe,steps,samples=16,batch=4,seed=90001):
    configure();folder=DRIFT/f'{kind}-{steps}-{recipe}'
    if (folder/'COMPLETE.json').exists():
        old=json.loads((folder/'COMPLETE.json').read_text())
        assert all(old[k]==v for k,v in dict(kind=kind,recipe=recipe,steps=steps,samples=samples,batch=batch,seed=seed).items())
        return
    assert samples%batch==0
    folder.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter();ref=load(kind);quant=copy.deepcopy(ref)
    plan=apply(quant,kind,recipe)
    tm=FMLMSampler(ref).tm
    taus=torch.linspace(0,1,steps+1,device='cuda');ts=tm.tau_to_t(taus)
    rows=[];endpoints=[];quant_tokens=[];ref_tokens=[]
    torch.cuda.reset_peak_memory_stats()
    for first in range(0,samples,batch):
        # Independent sample streams allow common noise even if batching changes.
        generators=[torch.Generator(device='cuda').manual_seed(seed+first+j) for j in range(batch)]
        def noise():
            return torch.cat([torch.randn((1,1024,ref.vocab_size),device='cuda',generator=g) for g in generators])
        zr=noise();zq=zr.clone()
        for i in range(steps):
            tau=taus[i].expand(batch);target=tm.t_to_tau(torch.ones_like(tau)) if kind=='fmlm' else None
            # All four evaluations use identical time conditions.
            pr=process_output(ref(zr,tau,target)).exp()
            pq=process_output(quant(zq,tau,target)).exp()
            pc=process_output(ref(zq,tau,target)).exp()
            qr=process_output(quant(zr,tau,target)).exp()
            local=pq.float()-pc.float()
            feedback=pc.float()-pr.float()
            dx=zq-zr
            values=dict(state_rms=rms(dx),state_relative_l2=relative(dx,zr),
                        local_prediction_rms=rms(local),local_prediction_relative_l2=relative(local,pc),
                        reference_state_local_rms=rms(qr.float()-pr.float()),
                        feedback_prediction_rms=rms(feedback),
                        total_prediction_rms=rms(pq.float()-pr.float()))
            for prefix,p,q in [('local',pc,pq),('reference_local',pr,qr),('trajectory',pr,pq)]:
                values.update({prefix+'_'+k:v for k,v in distribution_metrics(p,q).items()})
            del qr
            if kind=='flm':
                denom=1-ts[i]+1e-5
                values['local_velocity_rms']=rms(local/denom)
                values['feedback_velocity_rms']=rms((feedback-dx)/denom)
            final=i==steps-1
            shared_noise=noise() if kind=='fmlm' and not final else None
            nr=advance(kind,zr,pr,ts[i],ts[i+1],shared_noise,final)
            nq=advance(kind,zq,pq,ts[i],ts[i+1],shared_noise,final)
            nc=advance(kind,zq,pc,ts[i],ts[i+1],shared_noise,final)
            # Counterfactual difference decomposition includes actual arithmetic/noise.
            lu=nq-nc;fu=nc-nr;total=nq-nr
            values.update(local_update_rms=rms(lu),propagated_update_rms=rms(fu),
                          next_state_drift_rms=rms(total),
                          update_cross_term=(2*lu*fu).flatten(1).mean(1),
                          decomposition_residual_rms=rms(total-lu-fu))
            a,b=coefficients(kind,ts[i],ts[i+1],final)
            values['analytical_local_update_rms']=rms(b*local)
            values['analytical_propagated_update_rms']=rms(a*dx+b*feedback)
            values['update_roundoff_residual_rms']=rms(total-(a*dx+b*(local+feedback)))
            assert torch.isfinite(total).all()
            if recipe=='none':
                assert torch.equal(zr,zq) and torch.equal(pr,pq) and torch.equal(nr,nq),'Zero control failed'
            arrays={k:v.cpu().tolist() for k,v in values.items()}
            for j in range(batch):
                rows.append(dict(sample_id=first+j,step=i,tau=float(taus[i]),raw_t=float(ts[i]),
                     raw_t_next=float(ts[i+1]),target_tau=float(target[j]) if target is not None else None,
                     final_denoise=final,**{k:v[j] for k,v in arrays.items()}))
            if final:
                rt=pr.argmax(-1).cpu();qt=pq.argmax(-1).cpu()
                ref_tokens.append(rt);quant_tokens.append(qt)
                for j in range(batch):
                    def entropy(x):
                        _,counts=x.unique(return_counts=True);p=counts.float()/len(x)
                        return torch.special.entr(p).sum().item()
                    endpoints.append(dict(sample_id=first+j,token_agreement=(rt[j]==qt[j]).float().mean().item(),
                         reference_entropy=entropy(rt[j]),quantized_entropy=entropy(qt[j])))
            zr,zq=nr,nq
            del pr,pq,pc,local,feedback,dx,nc,lu,fu,total,shared_noise
        save(folder/'trace.json',rows);save(folder/'endpoints.json',endpoints)
        print(kind,recipe,steps,first+batch,'/',samples,flush=True)
    torch.save(dict(reference=torch.cat(ref_tokens),quantized=torch.cat(quant_tokens)),folder/'tokens.pt')
    metadata=identity(kind)
    metadata['sampler']='full-vocabulary faithful gamma-one' if kind=='fmlm' else 'full-vocabulary Euler'
    save(folder/'COMPLETE.json',dict(**metadata,recipe=recipe,steps=steps,samples=samples,batch=batch,seed=seed,
        plan=plan,elapsed_seconds=time.perf_counter()-started,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        reference_precision='FP32 weights and state; BF16 transformer; TF32 enabled',
        note='Four model evaluations per state plus diagnostics. Not generation latency. Full-state FMLM differs from optimized aligned-v2 sampler; no PPL comparability claim.'))

def main():
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['flm','fmlm'],required=True)
    p.add_argument('--recipe',choices=RECIPES_DRIFT,required=True);p.add_argument('--steps',type=int,required=True)
    p.add_argument('--samples',type=int,default=16)
    a=p.parse_args();experiment(a.kind,a.recipe,a.steps,a.samples)

if __name__=='__main__':main()
