"""Check the extracted sampler against the actual upstream method, on CPU."""
import ast
import types
import unittest
from unittest.mock import patch
from pathlib import Path
import torch
from run import qdq, sample
from schedule import build_luts, alpha_to_gamma


class ProtocolTests(unittest.TestCase):
    def test_upstream_euler_formula(self):
        source = ast.parse((Path(__file__).resolve().parents[1]/'flm/algo.py').read_text())
        cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == 'FLM')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'generate_samples')
        namespace = {'torch': torch}
        exec(compile(ast.Module(body=[method], type_ignores=[]), 'upstream_sampler', 'exec'), namespace)
        lut, _ = build_luts(17)
        upstream_states=[]
        def forward(z,t):
            upstream_states.append(z.clone())
            return (z*0.3+t[:,None,None]).log_softmax(-1)
        fake = types.SimpleNamespace(vocab_size=17,num_tokens=8,device='cpu',dtype=torch.float32,
                                     _tau_to_t=lambda t: alpha_to_gamma(t,lut),forward=forward)
        model=torch.nn.Linear(1,1)
        model.vocab_size=17
        for steps in (1,8,32):
            upstream_states.clear()
            torch.manual_seed(7)
            expected=namespace['generate_samples'](fake,1,steps)
            actual_states=[]
            with patch('run.probabilities',side_effect=lambda m,z,t: (z*0.3+t[:,None,None]).log_softmax(-1).exp()):
                actual=sample(model,steps,7,0,lut,length=8,
                              trace=lambda i,z,*args: actual_states.append(z.clone()))
            self.assertTrue(torch.equal(actual,expected))
            for a,b in zip(actual_states,upstream_states):
                self.assertTrue(torch.equal(a,b))

    def test_quantization_error_and_zero(self):
        torch.manual_seed(3)
        weight=torch.randn(8,256)
        for bits,group in ((8,0),(4,128)):
            self.assertTrue(torch.equal(qdq(torch.zeros_like(weight),bits,group),torch.zeros_like(weight)))
            reconstructed=qdq(weight,bits,group)
            groups=weight.reshape(8,-1,group) if group else weight
            bound=groups.abs().amax(-1,keepdim=True)/(2**(bits-1)-1)/2
            err=(weight-reconstructed).reshape_as(groups).abs()
            self.assertTrue(bool((err <= bound+1e-6).all()))

    def test_batched_noise_preserves_sample_seeds(self):
        lut,_=build_luts(17)
        model=torch.nn.Linear(1,1)
        model.vocab_size=17
        states=[]
        with patch('run.probabilities',side_effect=lambda m,z,t: z.softmax(-1)):
            sample(model,1,7,0,lut,length=8,batch_size=3,
                   trace=lambda i,z,*args: states.append(z.clone()))
            for j in range(3):
                sample(model,1,7,j,lut,length=8,
                       trace=lambda i,z,*args: states.append(z.clone()))
        self.assertTrue(torch.equal(states[0],torch.cat(states[1:])))


if __name__=='__main__':
    unittest.main()
