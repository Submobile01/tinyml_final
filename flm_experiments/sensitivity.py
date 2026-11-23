"""Rank INT4 weight-only layer sensitivity on held-out FLM trajectory states."""
import argparse
from pathlib import Path
import torch
from run import ROOT, load_model, sample, probabilities, qdq, write_json
from schedule import build_luts


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',default=str(ROOT/'.cache/models/flm-b-owt'))
    p.add_argument('--output',required=True)
    p.add_argument('--steps',type=int,default=32)
    p.add_argument('--seed',type=int,default=10001)
    args=p.parse_args()
    model=load_model(args.checkpoint)
    lut,_=build_luts(model.vocab_size)
    layers={n:m for n,m in model.named_modules() if n.startswith('blocks.')
            and isinstance(m,torch.nn.Linear) and 'adaLN' not in n}
    scores={n:[] for n in layers}
    checkpoints={0,args.steps//4,args.steps//2,3*args.steps//4,args.steps-1}
    def trace(i,z,ref,tau,t,tnext):
        if i not in checkpoints:
            return
        ref32=ref.float().clamp_min(1e-30)
        ref32=ref32/ref32.sum(-1,keepdim=True)
        logref=ref32.log()
        for name,layer in layers.items():
            saved=layer.weight.clone()
            try:
                layer.weight.copy_(qdq(saved,4,128))
                actual=probabilities(model,z,tau).float().clamp_min(1e-30)
                actual=actual/actual.sum(-1,keepdim=True)
                kl=(ref32*(logref-actual.log())).sum(-1).mean().item()
                scores[name].append({'step':i,'tau':tau.item(),'kl':kl})
            finally:
                layer.weight.copy_(saved)
        print(f'sensitivity state {i}/{args.steps} complete',flush=True)
    sample(model,args.steps,args.seed,0,lut,trace=trace)
    ranking=sorted(({'name':n,'mean_kl':sum(v['kl'] for v in rows)/len(rows),'states':rows}
                    for n,rows in scores.items()),key=lambda r:r['mean_kl'],reverse=True)
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    write_json(args.output,dict(vars(args),ranking=ranking,
                               note='Pilot: one held-out trajectory, five times; INT4 weight-only single-layer perturbations'))


if __name__=='__main__':
    main()
