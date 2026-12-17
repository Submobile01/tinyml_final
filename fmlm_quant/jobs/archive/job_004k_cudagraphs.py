"""Job 004k: single-request latency with CUDA graphs (torch.compile mode="reduce-overhead").

At batch 1 the GPU mostly waits for kernel launches, so every configuration is launch-bound
(~8 ms per 1-step sample). CUDA graphs replay the whole trunk as one launch. Appends to
bench.json; quality is unchanged (same kernels)."""
import gc
import statistics
import time

import torch

import fq.model as fm
import fq.nvfp4 as fn
from fq.common import Timer, load_all, load_json, log, save_json, setup_torch
from fq.deploy import deploy, embed_bytes, weight_bytes
from fq.sampler import FMLMSampler

setup_torch()
fm.set_attn_backend("flex")
base, tok, P = load_all(device="cpu")
alloc = load_json("screen_alloc.json")
top8 = {n: "fp8" for n in alloc["ranked"][:8]} if alloc else {}
CONFIGS = [
    ("BF16, Flex + compile(CUDA graphs) + fused", dict(body="bf16", head="bf16", embed="bf16", small="bf16")),
    ("W8A8-FP8, Flex + compile(CUDA graphs) + fused", dict(body="fp8", head="fp8", embed="fp8", small="bf16")),
    ("MP-T: NVFP4 body (traced) + FP8 vocab, Flex + compile(CUDA graphs) + fused",
     dict(body="nvfp4t", head="fp8", embed="fp8", small="bf16")),
    ("MP-alloc-top8-T, Flex + compile(CUDA graphs) + fused",
     dict(body="nvfp4t", head="fp8", embed="fp8", small="bf16", per_layer=top8)),
]
rows = load_json("bench.json") or []
for name, kw in CONFIGS:
    gc.collect()
    torch.cuda.empty_cache()
    torch._dynamo.reset()
    fn.set_compiled_quant(True)
    try:
        m = deploy(base, **kw).to("cuda").eval()
        wb, eb = weight_bytes(m), embed_bytes(m)
        resident = torch.cuda.memory_allocated()
        m.trunk = torch.compile(m.trunk, dynamic=False, mode="reduce-overhead")
        m.head = torch.compile(m.head, dynamic=False, mode="reduce-overhead")
        sampler = FMLMSampler(m, fused=True, compile_mode="reduce-overhead")
    except Exception as e:
        rows.append(dict(config=name, steps=0, batch=0, error="deploy: " + repr(e)[:400]))
        save_json("bench.json", rows)
        continue
    log(f"== {name}")
    for B in (1, 16):
        for steps in (1, 4):
            g = torch.Generator(device="cuda").manual_seed(0)
            chunk = max(16, 2048 // B)
            try:
                t0 = time.perf_counter()
                sampler.sample_fast(B, steps, generator=g, chunk=chunk)
                torch.cuda.synchronize()
                first = time.perf_counter() - t0
                for _ in range(3):
                    sampler.sample_fast(B, steps, generator=g, chunk=chunk)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                times = []
                for _ in range(max(5, min(30, 64 // B))):
                    with Timer() as t:
                        sampler.sample_fast(B, steps, generator=g, chunk=chunk)
                    times.append(t.seconds)
                med = statistics.median(times)
                peak = torch.cuda.max_memory_allocated()
                row = dict(config=name, mode="fast", attn="flex", compiled=True, fused=True,
                           cudagraphs=True, steps=steps, batch=B, weight_mib=round(wb / 2**20, 1),
                           embed_mib=round(eb / 2**20, 1), first_call_s=round(first, 2),
                           ms_per_batch=round(med * 1000, 2), ms_per_sample=round(med * 1000 / B, 3),
                           samples_per_s=round(B / med, 2), peak_gib=round(peak / 2**30, 3),
                           activation_gib=round((peak - resident) / 2**30, 3))
            except Exception as e:
                row = dict(config=name, steps=steps, batch=B, error=repr(e)[:400])
            rows.append(row)
            log(row)
            save_json("bench.json", rows)
    del sampler, m
fn.set_compiled_quant(False)
log("CUDAGRAPHS_DONE")
