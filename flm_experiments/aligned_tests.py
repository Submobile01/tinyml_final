"""Test original sampler equivalence for gamma-one and unchanged FLM Euler."""
import ast
from types import SimpleNamespace
from unittest.mock import patch
from aligned_core import *
from fq import sampler as fs

def main():
    tree=ast.parse((ROOT/'flm/algo.py').read_text())
    for kind,cls in [('flm','FLM'),('fmlm','FMLM')]:
        node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls)
        method=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='generate_samples')
        scope={'torch':torch};exec(compile(ast.Module(body=[method],type_ignores=[]),'upstream','exec'),scope)
        states=[]
        class Fake(torch.nn.Module):
            def __init__(self):
                super().__init__();self.anchor=torch.nn.Parameter(torch.zeros(1));self.vocab_size=32
            def forward(self,z,tau,target=None):
                states.append((z.clone(),None if target is None else target.clone()))
                return z.log_softmax(-1)
        model=Fake();s=sampler(model,kind);s.L=8
        fake=SimpleNamespace(vocab_size=32,num_tokens=8,device='cpu',dtype=torch.float32,
             config=SimpleNamespace(sampling=SimpleNamespace(gamma=1.)),forward=model,
             _tau_to_t=s.tm.tau_to_t,_t_to_tau=s.tm.t_to_tau)
        torch.manual_seed(17);expected=scope['generate_samples'](fake,2,num_steps=4)
        reference=states.copy();states.clear();torch.manual_seed(17)
        with patch('fq.sampler.process_output',side_effect=lambda x:x),patch('aligned_core.process_output',side_effect=lambda x:x):
            actual=s.sample_faithful(2,4)
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        assert len(states)==len(reference)
        for (z,t),(zr,tr) in zip(states,reference):
            torch.testing.assert_close(z,zr,atol=0,rtol=0)
            if t is not None:torch.testing.assert_close(t,tr,atol=0,rtol=0)
    print('Upstream gamma-one FMLM and FLM state-by-state equivalence passed',flush=True)

if __name__=='__main__':main()
