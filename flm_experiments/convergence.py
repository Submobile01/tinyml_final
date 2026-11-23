"""Compare Euler grids at matching times; fine grid is a reference, not truth."""
import argparse
from pathlib import Path
import torch
from run import ROOT, load_model, probabilities, write_json
from diagnose import relative
from schedule import build_luts, alpha_to_gamma


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',default=str(ROOT/'.cache/models/flm-b-owt'))
    p.add_argument('--coarse',type=int,default=32)
    p.add_argument('--fine',type=int,default=128)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    if a.fine<=a.coarse or a.fine%a.coarse:
        p.error('fine must be an integer multiple of coarse, and larger')
    model=load_model(a.checkpoint)
    lut,_=build_luts(model.vocab_size)
    tau=torch.linspace(0,1,a.fine+1,device='cuda')
    ts=alpha_to_gamma(tau,lut)
    rng=torch.Generator(device='cuda').manual_seed(a.seed)
    zf=torch.randn((1,1024,model.vocab_size),generator=rng,device='cuda')
    zc=zf.clone()
    ratio=a.fine//a.coarse
    rows=[]
    for i in range(a.fine):
        pf=probabilities(model,zf,tau[i:i+1])
        if i%ratio==0:
            pc=probabilities(model,zc,tau[i:i+1])
            rows.append({'tau':tau[i].item(),'t':ts[i].item(),
                         'state_relative_l2':relative(zc,zf),
                         'probability_relative_l2':relative(pc,pf)})
            if i//ratio==a.coarse-1:
                tc=pc.argmax(-1)
            else:
                vc=(pc-zc)/(1-ts[i]+1e-5)
                zc=zc+(ts[i+ratio]-ts[i])*vc
        if i==a.fine-1:
            tf=pf.argmax(-1)
        else:
            vf=(pf-zf)/(1-ts[i]+1e-5)
            zf=zf+(ts[i+1]-ts[i])*vf
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    write_json(a.output,dict(vars(a),trace=rows,token_disagreement=(tc!=tf).float().mean().item(),
                            note='Floating-point step-refinement difference, not absolute integration error'))


if __name__=='__main__':
    main()
