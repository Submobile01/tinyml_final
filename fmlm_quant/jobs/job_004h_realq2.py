"""Job 004h: quality of the *deployed* models exactly as benchmarked for speed: real FP8 /
NVFP4 kernels, FlexAttention, torch.compile and the fused sampler. Gen PPL with 1024 samples
(GPT-2 Large judge, seed 1 like every other run) at 1 and 4 steps."""
import gc
import json

import torch

import fq.model as fm
import fq.nvfp4 as fn
from fq.common import RESULTS, load_all, load_json, log, setup_torch
from fq.deploy import deploy, embed_bytes, weight_bytes
from fq.evaluate import run_eval
from fq.genppl import GenPPL
from fq.sampler import FMLMSampler

setup_torch()
base, tok, P = load_all(device="cpu")
ev = GenPPL(P["openai-community/gpt2-large"])
alloc = load_json("screen_alloc.json")
top8 = {n: "fp8" for n in alloc["ranked"][:8]} if alloc else {}
fm.set_attn_backend("flex")
CONFIGS = [
    ("deploy:BF16", dict(body="bf16", head="bf16", embed="bf16", small="bf16")),
    ("deploy:W8A8-FP8", dict(body="fp8", head="fp8", embed="fp8", small="bf16")),
    ("deploy:MP-NVFP4body-FP8vocab", dict(body="nvfp4", head="fp8", embed="fp8", small="bf16")),
    ("deploy:MP-alloc-top8FP8", dict(body="nvfp4", head="fp8", embed="fp8", small="bf16", per_layer=top8)),
    ("deploy:W4A4-NVFP4", dict(body="nvfp4", head="nvfp4", embed="nvfp4", small="bf16")),
]
done = set()
if (RESULTS / "evals.jsonl").exists():
    for line in (RESULTS / "evals.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        done.add((r["tag"], r["steps"]))
for tag, kw in CONFIGS:
    if all((tag, s) in done for s in (1, 4)):
        continue
    try:
        torch._dynamo.reset()
        fn.set_compiled_quant(True)
        m = deploy(base, **kw).to("cuda").eval()
        wb, eb = weight_bytes(m), embed_bytes(m)
        m.trunk = torch.compile(m.trunk, dynamic=False)
        m.head = torch.compile(m.head, dynamic=False)
        s = FMLMSampler(m, fused=True)
        for steps in (1, 4):
            if (tag, steps) in done:
                continue
            run_eval(s, tok, ev, tag, steps, n=1024, batch=32, seed=1, mode="fast",
                     extra=dict(weight_mib=round(wb / 2**20, 1), embed_mib=round(eb / 2**20, 1),
                                real_kernels=True, fused=True, compiled=True, attn="flex"))
        del m, s
    except Exception as e:
        log(f"[{tag}] FAILED: {e!r}"[:600])
    gc.collect()
    torch.cuda.empty_cache()
fn.set_compiled_quant(False)
log("REALQ2_DONE")
