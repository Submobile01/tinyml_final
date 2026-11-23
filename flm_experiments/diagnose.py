"""Separate shared-state quantization error from accumulated trajectory drift."""
import argparse
from pathlib import Path
import torch
from run import ROOT, load_model, probabilities, quantize, write_json
from schedule import build_luts, alpha_to_gamma


def relative(a,b):
    return ((a.float()-b.float()).square().sum()/b.float().square().sum().clamp_min(1e-30)).sqrt().item()


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',default=str(ROOT/'.cache/models/flm-b-owt'))
    p.add_argument('--output',required=True)
    p.add_argument('--steps',type=int,default=32)
    p.add_argument('--method',choices=['none','w8a16','w8a8','w4a16','fp8'],default='w8a8')
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--keep',nargs='*',default=[])
    args=p.parse_args()
    ref=load_model(args.checkpoint)
    quant=load_model(args.checkpoint)
    layers=quantize(quant,args.method,args.keep)
    lut,_=build_luts(ref.vocab_size)
    taus=torch.linspace(0,1,args.steps+1,device='cuda')
    times=alpha_to_gamma(taus,lut)
    rng=torch.Generator(device='cuda').manual_seed(args.seed)
    z=torch.randn((1,1024,ref.vocab_size),generator=rng,device='cuda')
    zq=z.clone()
    rows=[]
    for i in range(args.steps):
        tau=taus[i:i+1]
        pr=probabilities(ref,z,tau)
        pq_shared=probabilities(quant,z,tau)
        pq=probabilities(quant,zq,tau)
        denom=1-times[i]+1e-5
        vr=(pr-z)/denom
        vq_shared=(pq_shared-z)/denom
        row={'step':i,'tau':tau.item(),'t':times[i].item(),
             'state_relative_l2':relative(zq,z),
             'shared_probability_relative_l2':relative(pq_shared,pr),
             'shared_velocity_relative_l2':relative(vq_shared,vr),
             'trajectory_probability_relative_l2':relative(pq,pr)}
        rows.append(row)
        if i==args.steps-1:
            disagreement=(pq.argmax(-1)!=pr.argmax(-1)).float().mean().item()
        else:
            z=z+(times[i+1]-times[i])*vr
            vq=(pq-zq)/denom
            zq=zq+(times[i+1]-times[i])*vq
        if i%16==0:
            print(f'{args.method}: paired step {i}/{args.steps}',flush=True)
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    write_json(args.output,dict(vars(args),layers=layers,trace=rows,token_disagreement=disagreement,
                               note='One paired trajectory; relative to same-step floating point, not an exact ODE solution'))


if __name__=='__main__':
    main()
