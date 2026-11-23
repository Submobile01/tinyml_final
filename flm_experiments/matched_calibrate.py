"""Equal-budget trajectory calibration and GPTQ selection for FLM and FMLM."""
import argparse
import json
from pathlib import Path
import torch
from run import ROOT, write_json
from matched_core import load_model,target_layers,initial_noise,walk,model_probs,block_qdq
from matched_gptq import reconstruct,output_error
from schedule import build_luts


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--kind',choices=['flm','fmlm'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--train-samples',type=int,default=56)
    p.add_argument('--validation-samples',type=int,default=8)
    p.add_argument('--rank-samples',type=int,default=2)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'COMPLETE.json').exists():
        print('Calibration already complete',flush=True)
        return
    torch.backends.cuda.matmul.allow_tf32=False
    model=load_model(ROOT/f'.cache/models/{a.kind}-b-owt')
    layers=target_layers(model)
    luts=build_luts(model.vocab_size)
    steps=128 if a.kind=='flm' else 4
    selected={0,steps//4,steps//2,3*steps//4}
    grams={}
    counts={}
    for split,n,seed in [('train',a.train_samples,50001),('validation',a.validation_samples,60001)]:
        grams[split]={name:torch.zeros(layer.in_features,layer.in_features,device='cuda')
                      for name,layer in layers.items()}
        counts[split]={name:0 for name in layers}
        active=[False]
        handles=[]
        def hook_for(name):
            def hook(layer,inputs):
                if active[0]:
                    x=inputs[0].detach().reshape(-1,layer.in_features).to(torch.bfloat16).float()
                    with torch.autocast('cuda',enabled=False):
                        grams[split][name].addmm_(x.T,x)
                    counts[split][name]+=len(x)
            return hook
        for name,layer in layers.items():
            handles.append(layer.register_forward_pre_hook(hook_for(name)))
        def observer(stage,i,*args):
            if stage=='before': active[0]=i in selected
        for start in range(0,n,4):
            z=initial_noise(model,seed,start,min(4,n-start))
            walk(model,a.kind,steps,z,luts,observer)
            print(f'{a.kind} {split}: {min(start+4,n)}/{n}',flush=True)
        for h in handles: h.remove()
        for name in layers:
            assert counts[split][name]==n*4*1024
            grams[split][name]/=counts[split][name]
    metadata=dict(kind=a.kind,steps=steps,condition_times=[0,.25,.5,.75],
                  train_samples=a.train_samples,validation_samples=a.validation_samples,
                  train_seed=50001,validation_seed=60001,rank_seed=70001,
                  train_tokens_per_layer=a.train_samples*4096,
                  validation_tokens_per_layer=a.validation_samples*4096,
                  scope='48 transformer linear modules; vocabulary/conditioning excluded',
                  algorithm='Independent-layer GPTQ, fixed original group scales, no activation ordering; held-out damping selection and RTN fallback',
                  activation_calibration='BF16 inputs from unquantized trajectories; no quantized feedback during Gram collection',
                  results={})
    for fmt in ('int4','nvfp4'):
        weights={}
        metadata['results'][fmt]={}
        for name,layer in layers.items():
            original=layer.weight.float()
            rtn=block_qdq(original,fmt)
            val=grams['validation'][name]
            reference=original.to(torch.bfloat16).float()
            best=rtn
            best_error=output_error(reference,rtn.to(torch.bfloat16).float(),val)
            choices=[dict(method='rtn',validation_relative_mse=best_error)]
            chosen='rtn'
            for damp in (.01,.05,.1):
                candidate=reconstruct(original,grams['train'][name],fmt,damp)
                error=output_error(reference,candidate.to(torch.bfloat16).float(),val)
                choices.append(dict(method='gptq',damping=damp,validation_relative_mse=error))
                if error<best_error:
                    best,best_error,chosen=candidate,error,f'gptq_damp_{damp}'
            weights[name]=best.cpu()
            metadata['results'][fmt][name]=dict(chosen=chosen,candidates=choices,
                                               selected_validation_relative_mse=best_error)
            print(f'{a.kind} {fmt} {name}: {chosen} held-out MSE={best_error:.6g}',flush=True)
        torch.save(weights,a.output/f'{fmt}.pt')
        write_json(a.output/'calibration.json',metadata)
    # Rank single-module NVFP4 W4A4 perturbations on separate held-out trajectories.
    scores={name:[] for name in layers}
    def rank_observer(stage,i,z,ref,tau,target):
        if stage!='after' or i not in selected: return
        ref=ref.float().clamp_min(1e-30)
        ref/=ref.sum(-1,keepdim=True)
        logref=ref.log()
        for name,layer in layers.items():
            saved=layer.weight.clone()
            handle=None
            try:
                layer.weight.copy_(block_qdq(saved,'nvfp4'))
                handle=layer.register_forward_pre_hook(lambda m,args:(block_qdq(args[0],'nvfp4'),))
                pred=model_probs(model,z,tau,target).float().clamp_min(1e-30)
                pred/=pred.sum(-1,keepdim=True)
                scores[name].append((ref*(logref-pred.log())).sum(-1).mean().item())
            finally:
                if handle: handle.remove()
                layer.weight.copy_(saved)
        print(f'{a.kind}: sensitivity at tau {tau[0].item():.2f}',flush=True)
    # Free the large Grams before repeated end-to-end sensitivity forwards.
    del grams
    for i in range(a.rank_samples):
        walk(model,a.kind,steps,initial_noise(model,70001,i,1),luts,rank_observer)
    ranking=sorted(scores,key=lambda name:sum(scores[name])/len(scores[name]),reverse=True)
    metadata['ranking']=ranking
    metadata['ranking_scores']={n:sum(v)/len(v) for n,v in scores.items()}
    metadata['rank_samples']=a.rank_samples
    write_json(a.output/'calibration.json',metadata)
    write_json(a.output/'COMPLETE.json',dict(kind=a.kind,status='complete'))


if __name__=='__main__':
    main()
