"""Generation and evaluation with the teammate's protocol; fresh process per phase."""
import argparse
import gc
import time
import math
import resource
import numpy as np
from aligned_core import *
from fq.genppl import GenPPL,fmlm_tokenizer,sample_entropy

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--phase',choices=['generate','evaluate'],default='generate')
    p.add_argument('--kind',choices=['flm','fmlm'],required=True)
    p.add_argument('--recipe',choices=RECIPES,required=True)
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--samples',type=int,default=1024)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=['fast','faithful'],default='fast')
    p.add_argument('--gamma',type=float,choices=[0.,1.],default=1.)
    a=p.parse_args();configure();a.output.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    if a.phase=='evaluate':
        if (a.output/'metrics.json').exists():return
        tokens=torch.load(a.output/'tokens.pt',map_location='cpu',weights_only=True)
        assert tokens.shape==(a.samples,1024)
        tok=fmlm_tokenizer(ROOT/'.cache/models/gpt2-large')
        texts=tok.batch_decode(tokens)
        ev=GenPPL(ROOT/'.cache/models/gpt2-large',batch_size=8)
        ppl,per=ev(texts)
        entropy=sample_entropy(tokens)
        assert math.isfinite(ppl) and math.isfinite(entropy) and len(per)==a.samples
        torch.cuda.synchronize()
        save(a.output/'metrics.json',dict(samples=a.samples,ppl=ppl,mean_entropy=entropy,
             per_sample_mean_nll=per,evaluator='GPT2-large FP32, TF32 enabled, batch8; teammate EOS mask',
             peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
             peak_gpu_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
             peak_cpu_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
             evaluation_seconds=time.perf_counter()-started))
        (a.output/'examples.txt').write_text('\n\n=====\n\n'.join(texts[:5]),encoding='utf-8')
        print('METRICS',ppl,entropy,flush=True);return
    manifest=a.output/'run.json'
    if manifest.exists():
        previous=json.loads(manifest.read_text())
        for key in ('kind','recipe','steps','samples','batch','mode','gamma'):
            assert previous[key]==getattr(a,key)
        if previous.get('status')=='complete':return
        raise RuntimeError('Incomplete output exists; inspect before retry')
    assert a.samples%a.batch==0
    model=load(a.kind)
    original_parameters=sum(p.numel() for p in model.parameters())
    original_weight_bytes=sum(p.numel()*p.element_size() for p in model.parameters())
    plan=apply(model,a.kind,a.recipe)
    s=sampler(model,a.kind)
    meta=dict(**identity(a.kind),recipe=a.recipe,steps=a.steps,samples=a.samples,
              batch=a.batch,mode=a.mode,seed=1,plan=plan,status='running')
    meta['gamma']=a.gamma if a.kind=='fmlm' else None
    # FLM has no gamma parameter; parser value is stored separately for resume consistency.
    meta['gamma']=a.gamma
    meta['gamma_applies']=a.kind=='fmlm'
    meta['sampler']=('teammate '+a.mode) if a.kind=='fmlm' else 'full-state upstream Euler'
    storages={}
    for tensor in list(model.parameters())+list(model.buffers()):
        storage=tensor.untyped_storage();storages[(str(tensor.device),storage.data_ptr())]=storage.nbytes()
    meta.update(parameter_count=original_parameters,original_fp32_parameter_bytes=original_weight_bytes,
                actual_model_tensor_storage_bytes=sum(storages.values()),
                gpu_total_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                setup_peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                setup_peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                generation_tokens_per_sample=1024)
    torch.cuda.synchronize();meta['setup_seconds']=time.perf_counter()-started
    save(manifest,meta)
    g=torch.Generator(device='cuda').manual_seed(1)
    batches=[];tokens=[]
    torch.cuda.reset_peak_memory_stats()
    for first in range(0,a.samples,a.batch):
        torch.cuda.synchronize();before=time.perf_counter()
        fn=s.sample_fast if a.mode=='fast' else s.sample_faithful
        ids=fn(a.batch,a.steps,gamma=a.gamma,generator=g,**({'chunk':max(16,2048//a.batch)} if a.mode=='fast' else {}))
        torch.cuda.synchronize();elapsed=time.perf_counter()-before
        transfer=time.perf_counter();tokens.append(ids.cpu());transfer=time.perf_counter()-transfer
        batches.append(dict(first_sample=first,samples=a.batch,sampling_seconds=elapsed,cpu_transfer_seconds=transfer))
        save(a.output/'timing.json',dict(batches=batches))
        print(a.kind,a.recipe,a.steps,first+a.batch,'/',a.samples,flush=True)
    torch.save(torch.cat(tokens).to(torch.int32),a.output/'tokens.pt')
    total=sum(b['sampling_seconds'] for b in batches)
    steady=batches[2:] if len(batches)>3 else batches[-1:]
    latency=np.array([b['sampling_seconds'] for b in steady])
    save(a.output/'timing.json',dict(batches=batches,sampling_seconds=total,
         samples_per_second=a.samples/total,tokens_per_second=a.samples*1024/total,
         first_batch_seconds=batches[0]['sampling_seconds'],
         steady_batch_latency_ms_p50=float(np.quantile(latency,.50)*1000),
         steady_batch_latency_ms_p95=float(np.quantile(latency,.95)*1000),
         steady_amortized_sample_latency_ms_p50=float(np.quantile(latency,.50)*1000/a.batch),
         steady_amortized_sample_latency_ms_p95=float(np.quantile(latency,.95)*1000/a.batch),
         steady_tokens_per_second=sum(b['samples'] for b in steady)*1024/sum(b['sampling_seconds'] for b in steady),
         steady_ms_per_sample=1000*sum(b['sampling_seconds'] for b in steady)/sum(b['samples'] for b in steady),
         note='CUDA-synchronized; first two batches excluded from steady metric, retained in total. CPU transfer separate. Simulated quantization.'))
    meta.update(status='complete',elapsed_seconds=time.perf_counter()-started,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                peak_cpu_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    save(manifest,meta)

if __name__=='__main__':main()
