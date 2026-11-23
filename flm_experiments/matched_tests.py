"""Numerical checks before scheduling expensive quality sweeps."""
import torch
import ast
from types import SimpleNamespace
from run import ROOT
import matched_core as core
from schedule import build_luts,alpha_to_gamma,gamma_to_alpha
from matched_core import fp4_round,block_qdq,scales_for,round_scaled
from matched_gptq import reconstruct

def main():
    tree=ast.parse((ROOT/'flm/algo.py').read_text())
    luts=build_luts(32)
    for kind,cls in [('flm','FLM'),('fmlm','FMLM')]:
        node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls)
        method=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='generate_samples')
        scope={'torch':torch}
        exec(compile(ast.Module(body=[method],type_ignores=[]),'upstream_sampler','exec'),scope)
        states=[]
        def forward(z,tau,target=None):
            states.append((z.clone(),None if target is None else target.clone()))
            return z.log_softmax(-1)
        fake=SimpleNamespace(vocab_size=32,num_tokens=8,device='cpu',dtype=torch.float32,
            config=SimpleNamespace(sampling=SimpleNamespace(gamma=0.)),forward=forward,
            _tau_to_t=lambda t:alpha_to_gamma(t,luts[0]),
            _t_to_tau=lambda t:gamma_to_alpha(t,luts[1]))
        torch.manual_seed(17)
        expected=scope['generate_samples'](fake,2,num_steps=4)
        reference=states.copy(); states.clear()
        torch.manual_seed(17); z=torch.randn(2,8,32)
        saved=core.model_probs
        try:
            core.model_probs=lambda model,z,tau,target=None:forward(z,tau,target).exp()
            actual=core.walk(fake,kind,4,z,luts)
        finally: core.model_probs=saved
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        for (z,t),(zr,tr) in zip(states,reference):
            torch.testing.assert_close(z,zr,atol=0,rtol=0)
            if t is not None: torch.testing.assert_close(t,tr,atol=0,rtol=0)
    torch.manual_seed(41)
    x=torch.tensor([0,.25,.75,1.25,1.75,2.5,3.5,5,100.])
    expected=torch.tensor([0,0,1,1,2,2,4,4,6.])
    torch.testing.assert_close(fp4_round(x),expected)
    torch.testing.assert_close(fp4_round(-x),-expected)
    for fmt in ('int4','nvfp4'):
        w=torch.randn(5,256)
        torch.testing.assert_close(block_qdq(torch.zeros_like(w),fmt),torch.zeros_like(w))
        torch.testing.assert_close(reconstruct(w,torch.eye(256),fmt),block_qdq(w,fmt))
        # Independent dense sequential reference exercises cross-block error propagation.
        a=torch.randn(256,300); h=a@a.T/300
        damp=.05
        hd=h.clone(); hd.diagonal().add_(damp*hd.diagonal().mean())
        upper=torch.linalg.cholesky(torch.linalg.inv(hd),upper=True)
        work=w.clone(); expected=torch.empty_like(w); scales,g=scales_for(w,fmt)
        for i in range(256):
            q=round_scaled(work[:,i],scales[:,i//g],fmt)
            expected[:,i]=q
            error=(work[:,i]-q)/upper[i,i]
            work[:,i:]-=error[:,None]*upper[i,i:]
        torch.testing.assert_close(reconstruct(w,h,fmt,damp,128),expected,atol=2e-5,rtol=2e-5)
        assert torch.isfinite(reconstruct(w,torch.zeros_like(h),fmt)).all()
    print('Quantizer and blockwise GPTQ numerical checks passed',flush=True)

if __name__=='__main__': main()
