"""Protocol v2: pinned teammate quantizers and FMLM sampler, FLM Euler adapter."""
import hashlib
import json
import os
import sys
from pathlib import Path
import torch
from safetensors.torch import load_file

ROOT=Path(__file__).resolve().parents[1]
VENDOR=ROOT/'flm_experiments/vendor/teammate_38b91df'
sys.path.insert(0,str(VENDOR))
OUT=ROOT/'results/flm/teammate-aligned-v2'
os.environ['FQ_ROOT']=str(VENDOR)
from fq import model as fm
from fq.sampler import FMLMSampler,process_output
from fq.quant import block_linear_names,get_module,quantize_model,model_size_bytes
from fq.plans import named_plans,make_plan,C,F8T,NV4

RECIPES=['none','W8A8-INT8','W8A8-FP8t','W8A8-INT8-SQ','W4A16-INT4',
         'W4A16-INT4-AWQ','W4A16-NVFP4','W4A4-NVFP4','W4A4-INT4-AWQ',
         'W4A4-NVFP4-GPTQ','MP-NVFP4body-FP8tvocab-GPTQ',
         'MP-alloc-top8FP8-GPTQ','MP-alloc-top16FP8-GPTQ','MP-alloc-top16FP8']

def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2),encoding='utf-8')

def configure(backend='flex'):
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    fm.set_attn_backend(backend)

def load(kind,device='cuda'):
    folder=ROOT/f'.cache/models/{kind}-b-owt'
    sd=load_file(str(folder/'model.safetensors'))
    cfg=json.loads((folder/'config.json').read_text())['config']
    vocab,hidden=sd['vocab_embed.embedding'].shape
    count=1+max(int(k.split('.')[1]) for k in sd if k.startswith('blocks.'))
    model=fm.DIT(vocab,hidden,sd['sigma_map.mlp.2.weight'].shape[0],count,cfg['model']['n_heads'])
    if kind=='flm': model.sigma_map_prime=None
    model.load_state_dict(sd,strict=True)
    return model.to(device).eval().requires_grad_(False)

class FLMSampler(FMLMSampler):
    """Original full-state Euler update; quantized embedding remains in the path."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.capture_only=False
        self.active=True
    @torch.no_grad()
    def sample_fast(self,B,steps,gamma=None,generator=None,chunk=128,record=None):
        z=torch.randn((B,self.L,self.V),device=self.device,dtype=torch.float32,generator=generator)
        tau=torch.linspace(0,1,steps+1,device=self.device)
        times=self.tm.tau_to_t(tau)
        capture={0,steps//4,steps//2,3*steps//4}
        for i in range(steps):
            self.active=not self.capture_only or i in capture
            current=tau[i].expand(B)
            if record is not None and i in capture:
                record.append(dict(z=z.cpu(),tau=current.cpu(),step=i))
            probs=process_output(self.model(z,current)).exp()
            if i==steps-1: return probs.argmax(-1)
            velocity=(probs-z)/(1-times[i]+1e-5)
            z=z+(times[i+1]-times[i])*velocity
    sample_faithful=sample_fast

def sampler(model,kind):
    return FMLMSampler(model) if kind=='fmlm' else FLMSampler(model)

def calibration_dir(kind): return OUT/'calibration'/kind

def apply(model,kind,recipe):
    if recipe=='none': return dict(layers={},estimated_packed_weight_bytes=model_size_bytes(model,{}))
    folder=calibration_dir(kind)
    assert (folder/'COMPLETE.json').exists(),'Calibration gate not complete'
    stats=torch.load(folder/'stats.pt',map_location='cpu',weights_only=False)
    plans={n:p for n,d,p in named_plans(model)}
    body=block_linear_names(model)
    targets=[]
    if recipe.startswith('MP-alloc'):
        ranking=json.loads((folder/'ranking.json').read_text())['ranked']
        count=8 if 'top8' in recipe else 16
        protected=set(ranking[:count])
        plan=make_plan(model,body=C(NV4,NV4),head=C(F8T,F8T),embed=C(F8T,F8T),
                       per_layer={n:C(F8T,F8T) for n in protected})
        targets=[n for n in body if n not in protected] if recipe.endswith('GPTQ') else []
    elif recipe=='MP-NVFP4body-FP8tvocab-GPTQ':
        plan=plans['MP-NVFP4body-FP8tvocab'];targets=body
    elif recipe=='W4A4-NVFP4-GPTQ':
        plan=plans['W4A4-NVFP4'];targets=body+['output_layer.linear']
    else: plan=plans[recipe]
    packed=model_size_bytes(model,plan)
    quantize_model(model,plan,stats,seed=0)
    if targets:
        weights=torch.load(folder/'gptq.pt',map_location='cpu',weights_only=True)
        for name in targets:
            module=get_module(model,name)
            module.Wq.copy_(weights[name][0].to(module.Wq.device,module.Wq.dtype))
    return dict(layers={n:repr(c) for n,c in plan.items()},estimated_packed_weight_bytes=packed,
                storage_note='Teammate analytical packed-weight estimate, BF16 for uncovered parameters; not actual QDQ tensor storage.')

def identity(kind):
    with (ROOT/f'.cache/models/{kind}-b-owt/model.safetensors').open('rb') as f:
        sha=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(kind=kind,checkpoint_sha256=sha,teammate_commit='38b91df8b8b06e9a706c10eacf81a301e832b542',
        gpu=torch.cuda.get_device_name(),torch=torch.__version__,tf32=True,
        attention=fm.ATTN_BACKEND,simulation=True,
        gamma=1.0 if kind=='fmlm' else None,
        sampler='teammate embedding-space fast' if kind=='fmlm' else 'full-state upstream Euler')
