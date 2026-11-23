"""Damped Hessian GPTQ with fixed group scales and held-out RTN fallback.

Algorithm reference: https://github.com/IST-DASLab/gptq (Frantar et al.).
This implementation uses our explicit symmetric INT4 / E2M1 codebooks.
"""
import torch
from matched_core import scales_for, round_scaled


@torch.inference_mode()
def reconstruct(weight,gram,fmt,damping=.01,block_size=128):
    w=weight.float().clone()
    h=gram.float().clone()
    dead=h.diag()==0
    diagonal=torch.arange(h.shape[0],device=h.device)
    h[diagonal[dead],diagonal[dead]]=1
    w[:,dead]=0
    scales,group=scales_for(w,fmt)
    h.diagonal().add_(damping*h.diag().mean())
    inverse=torch.cholesky_inverse(torch.linalg.cholesky(h))
    upper=torch.linalg.cholesky(inverse,upper=True)
    quantized=torch.empty_like(w)
    for start in range(0,w.shape[1],block_size):
        stop=min(start+block_size,w.shape[1])
        current=w[:,start:stop].clone()
        errors=torch.zeros_like(current)
        for j in range(stop-start):
            col=start+j
            q=round_scaled(current[:,j],scales[:,col//group],fmt)
            quantized[:,col]=q
            err=(current[:,j]-q)/upper[col,col]
            errors[:,j]=err
            current[:,j:]-=err[:,None]*upper[col,col:stop][None,:]
        if stop<w.shape[1]:
            w[:,stop:]-=errors@upper[start:stop,stop:]
    if not torch.isfinite(quantized).all():
        raise ValueError('GPTQ produced non-finite weights')
    return quantized


def output_error(original,candidate,gram):
    diff=candidate.float()-original.float()
    numerator=((diff@gram)*diff).sum().clamp_min(0)
    denominator=((original.float()@gram)*original.float()).sum().clamp_min(1e-30)
    return (numerator/denominator).item()
