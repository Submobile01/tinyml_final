"""Exact equal-mass empirical W2 and quality on the SAME generated samples.

One atom is one full sequence vector in R^(1024*vocab_size). This is not
tokenwise OT, a population W2 estimate with a guarantee, or entropic OT.
"""
import argparse
import gc
import math
import time
try:
    import resource
except ImportError:
    resource=None
import numpy as np
from scipy.optimize import linear_sum_assignment
from paired_drift import RECIPES_DRIFT, DRIFT, advance
from aligned_core import *
from fq.genppl import GenPPL, fmlm_tokenizer, sample_entropy

OUTPUT = ROOT/'results/flm/endpoint-w2-v2'
GRID = [('flm',32),('flm',128),('flm',512),('fmlm',4),('fmlm',32),('fmlm',128)]


def solve(cost, dimension):
    """Cost contains squared Euclidean distances divided by dimension."""
    cost = np.asarray(cost, dtype=np.float64)
    assert cost.ndim == 2 and cost.shape[0] == cost.shape[1]
    assert np.isfinite(cost).all() and (cost >= 0).all()
    rows, cols = linear_sum_assignment(cost)
    squared = float(cost[rows, cols].mean())
    paired = float(np.diag(cost).mean())
    assert squared <= paired + 1e-12
    return dict(w2_normalized=math.sqrt(squared), w2=math.sqrt(squared*dimension),
                paired_rms=math.sqrt(paired), assignment=cols.tolist(),
                reassigned_fraction=float(np.mean(rows != cols)),
                squared_cost_improvement=paired-squared, dimension=dimension)


@torch.no_grad()
def costs(actual, reference, device='cuda'):
    # Direct double-precision differences avoid subtracting nearly equal norms.
    # Never use the GEMM-based cdist path, which can lose small diagonal costs.
    x=actual.flatten(1); y=reference.flatten(1)
    assert x.shape == y.shape
    yr=y.to(device=device,dtype=torch.float64)
    output=[]
    for first in range(0,len(x),4):
        xr=x[first:first+4].to(device=device,dtype=torch.float64)
        distance=torch.cdist(xr,yr,p=2,compute_mode='donot_use_mm_for_euclid_dist')
        output.append((distance.square()/x.shape[1]).cpu())
    return torch.cat(output).numpy()


def self_test():
    x=torch.tensor([[0.,0.],[2.,0.],[0.,3.]],dtype=torch.float32)
    c=costs(x[[2,0,1]],x,'cpu'); result=solve(c,2)
    assert result['w2']==0 and result['paired_rms']>0
    c=costs(x+torch.tensor([4.,5.]),x,'cpu')
    assert abs(solve(c,2)['w2']-math.sqrt(41))<1e-12
    assert solve(costs(x,x,'cpu'),2)['w2']==0
    # Resolve tiny differences on top of a large common offset.
    x=torch.tensor([[10000.,10000.],[10002.,10000.]])
    q=x.clone();q[0,0]+=0.001
    expected=(q.double()-x.double()).square().sum().item()/2
    assert abs(solve(costs(q,x,'cpu'),2)['w2']**2-expected)<1e-12
    print('W2 self-tests passed',flush=True)


@torch.no_grad()
def generate(kind,recipe,steps,samples,batch,seed):
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    model=load(kind)
    # AWQ's row subsampling uses the global CUDA RNG, unlike generation's
    # independent per-sample generators. Seed AFTER model initialization.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(0)
        plan=apply(model,kind,recipe)
    weight_hash=None
    if recipe=='W4A16-INT4-AWQ':
        digest=hashlib.sha256()
        for name,tensor in sorted(model.state_dict().items()):
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        weight_hash=digest.hexdigest()
    tm=FMLMSampler(model).tm
    taus=torch.linspace(0,1,steps+1,device='cuda');ts=tm.tau_to_t(taus)
    states=[];outputs=[];tokens=[];timings=[]
    for first in range(0,samples,batch):
        generators=[torch.Generator(device='cuda').manual_seed(seed+first+j) for j in range(batch)]
        def noise():
            return torch.cat([torch.randn((1,1024,model.vocab_size),device='cuda',generator=g) for g in generators])
        torch.cuda.synchronize();before=time.perf_counter()
        z=noise()
        for i in range(steps):
            tau=taus[i].expand(batch)
            target=tm.t_to_tau(torch.ones_like(tau)) if kind=='fmlm' else None
            probs=process_output(model(z,tau,target)).exp()
            if i==steps-1:break
            shared=noise() if kind=='fmlm' else None
            z=advance(kind,z,probs,ts[i],ts[i+1],shared)
            del shared,probs
        torch.cuda.synchronize();timings.append(time.perf_counter()-before)
        states.append(z.cpu());outputs.append(probs.float().cpu());tokens.append(probs.argmax(-1).cpu())
        del z,probs
        print('GENERATED',kind,steps,recipe,first+batch,flush=True)
    metadata=dict(plan=plan,quantization_seed=0,quantized_state_sha256=weight_hash,
                  sampling_seconds=sum(timings),batch_seconds=timings,
                  setup_and_generation_seconds=time.perf_counter()-start,
                  generation_peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                  generation_peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                  pre_denoise_t=float(ts[steps-1]))
    del model;gc.collect();torch.cuda.empty_cache()
    return dict(pre_denoise=torch.cat(states),final_output=torch.cat(outputs)),torch.cat(tokens),metadata


def run(kind,steps,samples=16,batch=4,seed=90001,smoke=False):
    assert samples%batch==0 and (samples<8 or samples%8==0)
    configure();self_test();start=time.perf_counter()
    folder=OUTPUT/('smoke' if smoke else 'runs')/f'{kind}-{steps}'
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'COMPLETE.json').exists():return
    metadata=identity(kind)
    metadata.update(kind=kind,steps=steps,samples=samples,batch=batch,seed=seed,quantization_seed=0,
        protocol_revision='v2: fixed AWQ calibration-row RNG; prior AWQ traces used an unseeded search',
        sampler='full-vocabulary faithful gamma-one' if kind=='fmlm' else 'full-vocabulary Euler',
        reference_precision='FP32 weights and states; BF16 transformer; TF32 enabled',
        ground_metric='Euclidean on flattened full-sequence continuous vectors; normalized by sqrt(dimension)',
        final_output='Actual denoiser exp(logits), before argmax; no extra simplex renormalization',
        estimator='Exact optimal assignment of equal-weight empirical measures, not population W2',
        quality='GPT2-large PPL and mean within-sequence token unigram entropy on these same samples')
    save(folder/'run.json',metadata)
    reference,rt,ref_timing=generate(kind,'none',steps,samples,batch,seed)
    all_tokens={};results=[]
    recipes=['none','W4A16-INT4-AWQ','W4A4-NVFP4-GPTQ'] if smoke else RECIPES_DRIFT
    for recipe in recipes:
        torch.cuda.reset_peak_memory_stats()
        if recipe=='none':actual,qt,timing=reference,rt,ref_timing
        else:actual,qt,timing=generate(kind,recipe,steps,samples,batch,seed)
        row=dict(recipe=recipe,**timing)
        old=DRIFT/f'{kind}-{steps}-{recipe}'/'tokens.pt'
        if old.exists() and seed==90001:
            previous=torch.load(old,map_location='cpu',weights_only=True)
            checks={key:bool(torch.equal(value,previous[key][:samples]))
                    for key,value in [('reference',rt),('quantized',qt)]}
            row['prior_trace_token_reproduction']=checks
            assert checks['reference'],'Reference sampler reproduction failed'
            if recipe!='W4A16-INT4-AWQ':
                assert checks['quantized'],f'Sampler reproduction failed: {recipe}: {checks}'
            else:
                row['prior_awq_note']='Prior calibration row RNG was unseeded; v2 intentionally fixes quantization seed 0.'
                row['prior_awq_token_agreement']=float((qt==previous['quantized'][:samples]).float().mean())
        if smoke and recipe=='W4A16-INT4-AWQ':
            repeated,repeat_tokens,repeat_meta=generate(kind,recipe,steps,samples,batch,seed)
            assert timing['quantized_state_sha256']==repeat_meta['quantized_state_sha256']
            assert torch.equal(qt,repeat_tokens)
            assert all(torch.equal(actual[stage],repeated[stage]) for stage in actual)
            row['seeded_awq_repeat_exact']=True
            del repeated,repeat_tokens
        ot_start=time.perf_counter()
        for stage in ['pre_denoise','final_output']:
            c=costs(actual[stage],reference[stage])
            np.save(folder/f'{recipe}-{stage}-cost.npy',c)
            row[stage]=solve(c,reference[stage][0].numel())
            if recipe=='none':assert row[stage]['w2']==0
        row['transport_seconds']=time.perf_counter()-ot_start
        row['diagnostic_peak_allocated_gib']=torch.cuda.max_memory_allocated()/2**30
        all_tokens[recipe]=qt;results.append(row)
        save(folder/'transport.json',results)
        del actual;gc.collect();torch.cuda.empty_cache()
        print('TRANSPORT',recipe,row['final_output']['w2_normalized'],flush=True)
    del reference;gc.collect();torch.cuda.empty_cache()
    torch.save(all_tokens,folder/'tokens.pt')
    tok=fmlm_tokenizer(ROOT/'.cache/models/gpt2-large')
    ev=GenPPL(ROOT/'.cache/models/gpt2-large',batch_size=min(8,samples))
    for row in results:
        ids=all_tokens[row['recipe']];before=time.perf_counter()
        ppl,nll=ev(tok.batch_decode(ids))
        assert math.isfinite(ppl) and len(nll)==samples
        row.update(ppl=ppl,mean_token_entropy=sample_entropy(ids),per_sample_mean_nll=nll,
                   quality_evaluation_seconds=time.perf_counter()-before)
        save(folder/'comparison.json',results)
    save(folder/'COMPLETE.json',dict(**metadata,elapsed_seconds=time.perf_counter()-start,
         peak_cpu_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20))
    print('COMPLETE',folder,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['test','smoke','array'])
    a=p.parse_args()
    if a.mode=='test':self_test()
    elif a.mode=='smoke':
        run('flm',32,samples=4,smoke=True)
        run('fmlm',4,samples=4,smoke=True)
    else:run(*GRID[int(os.environ['SLURM_ARRAY_TASK_ID'])])
