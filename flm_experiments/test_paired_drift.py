"""Check recurrence, common-noise cancellation, and the error decomposition."""
import torch
from paired_drift import advance,coefficients
from aligned_core import FMLMSampler,FLMSampler,process_output

def main():
    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__();self.anchor=torch.nn.Parameter(torch.zeros(1));self.vocab_size=32
        def forward(self,z,tau,target=None):return (torch.sin(z)*.3+tau[:,None,None]).to(torch.bfloat16)
    model=Fake()
    for kind,cls in [('flm',FLMSampler),('fmlm',FMLMSampler)]:
        s=cls(model);s.L=8
        for steps in (1,4,16):
            torch.manual_seed(12);expected=s.sample_faithful(2,steps)
            torch.manual_seed(12);z=torch.randn(2,8,32)
            taus=torch.linspace(0,1,steps+1);ts=s.tm.tau_to_t(taus)
            for i in range(steps):
                tau=taus[i].expand(2);target=s.tm.t_to_tau(torch.ones_like(tau)) if kind=='fmlm' else None
                p=process_output(model(z,tau,target)).exp()
                noise=torch.randn_like(z) if kind=='fmlm' and i<steps-1 else None
                z=advance(kind,z,p,ts[i],ts[i+1],noise,i==steps-1)
            torch.testing.assert_close(z.argmax(-1),expected,atol=0,rtol=0)
        torch.manual_seed(41)
        zr=torch.randn(2,8,32);zq=zr+.01*torch.randn_like(zr)
        pr=torch.softmax(zr,-1);pc=torch.softmax(zq,-1);pq=torch.softmax(zq+.03*torch.randn_like(zq),-1)
        noise=torch.randn_like(zr);t=torch.tensor(.3);tn=torch.tensor(.5)
        for final in (False,True):
            nr=advance(kind,zr,pr,t,tn,noise,final)
            nq=advance(kind,zq,pq,t,tn,noise,final)
            nc=advance(kind,zq,pc,t,tn,noise,final)
            local=nq-nc;prop=nc-nr;total=nq-nr
            torch.testing.assert_close(total,local+prop,atol=2e-7,rtol=1e-5)
            a,b=coefficients(kind,t,tn,final)
            torch.testing.assert_close(total,a*(zq-zr)+b*(pq-pr),atol=2e-7,rtol=1e-4)
            torch.testing.assert_close(total.square().sum(),local.square().sum()+prop.square().sum()+2*(local*prop).sum())
            assert torch.equal(advance(kind,zr,pr,t,tn,noise,final),nr)
    print('Paired recurrence and decomposition checks passed',flush=True)

if __name__=='__main__':main()
