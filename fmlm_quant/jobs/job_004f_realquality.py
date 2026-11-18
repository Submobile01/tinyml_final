"""Job 008: quality of the *deployed* models (real FP8 / NVFP4 kernels, fused FlexAttention,
torch.compile) - Gen PPL with 1024 samples at 1 and 4 steps, same seed as everything else."""
import gc

import torch

import fq.model as fm
import fq.nvfp4 as fn
from fq.common import load_all, log, setup_torch
from fq.deploy import deploy, weight_bytes
from fq.evaluate import run_eval
from fq.genppl import GenPPL
from fq.sampler import FMLMSampler

setup_torch()
base, tok, P = load_all(device="cpu")
ev = GenPPL(P["openai-community/gpt2-large"])
fm.set_attn_backend("flex")
fn.set_compiled_quant(True)
CONFIGS = [
    ("real:BF16+flex+compile", dict(body="bf16", head="bf16", embed="bf16", small="bf16")),
    ("real:W8A8-FP8+flex+compile", dict(body="fp8", head="fp8", embed="fp8", small="bf16")),
    ("real:MP-NVFP4body-FP8vocab+flex+compile", dict(body="nvfp4", head="fp8", embed="fp8", small="bf16")),
    ("real:W4A4-NVFP4+flex+compile", dict(body="nvfp4", head="nvfp4", embed="nvfp4", small="bf16")),
]
for tag, kw in CONFIGS:
    torch._dynamo.reset()
    m = deploy(base, **kw).to("cuda").eval()
    wb = weight_bytes(m)
    m.trunk = torch.compile(m.trunk, dynamic=False)
    m.head = torch.compile(m.head, dynamic=False)
    s = FMLMSampler(m)
    for steps in (1, 4):
        run_eval(s, tok, ev, tag, steps, n=1024, batch=32, seed=1, mode="fast",
                 extra=dict(weight_mib=round(wb / 2**20, 1), real_kernels=True))
    del m, s
    gc.collect()
    torch.cuda.empty_cache()
log("REALQ_DONE")
