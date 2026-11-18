"""Job 006: real-kernel efficiency benchmark: weight memory, peak GPU memory, latency and
throughput at 1 and 4 sampling steps, for eager and torch.compile'd execution.

Speed-ups are reported against an *optimised* BF16 baseline (same fast sampler, same fused
FlexAttention, same compilation), so they isolate what quantisation buys."""
import copy
import gc
import statistics
import time

import torch

import fq.model as fm
import fq.nvfp4 as fn
from fq.common import Timer, load_all, log, save_json, setup_torch
from fq.deploy import deploy, weight_bytes
from fq.sampler import FMLMSampler

setup_torch()
base, tok, P = load_all(device="cpu")

OFF = dict(body="official", head="official", embed="official", small="official")
BF = dict(body="bf16", head="bf16", embed="bf16", small="bf16")
F8 = dict(body="fp8", head="fp8", embed="fp8", small="bf16")
MP = dict(body="nvfp4", head="fp8", embed="fp8", small="bf16")
NV = dict(body="nvfp4", head="nvfp4", embed="nvfp4", small="bf16")
I8 = dict(body="int8", head="int8", embed="int8", small="bf16")
CONFIGS = [
    # name, deploy kwargs, sampler, attention, compile, batches
    ("port: paper precision, official sampler, exact attn", OFF, "faithful", "custom", False, (1, 16)),
    ("BF16, fast sampler, exact attn", BF, "fast", "custom", False, (1, 16, 64)),
    ("BF16, fast sampler, FlexAttention", BF, "fast", "flex", False, (1, 16, 64)),
    ("BF16, fast sampler, Flex + compile", BF, "fast", "flex", True, (1, 16, 64)),
    ("W8A8-FP8, Flex", F8, "fast", "flex", False, (1, 16, 64)),
    ("W8A8-FP8, Flex + compile", F8, "fast", "flex", True, (1, 16, 64)),
    ("MP: NVFP4 body + FP8 vocab, Flex", MP, "fast", "flex", False, (1, 16, 64)),
    ("MP: NVFP4 body + FP8 vocab, Flex + compile", MP, "fast", "flex", True, (1, 16, 64)),
    ("W4A4-NVFP4 (all), Flex", NV, "fast", "flex", False, (1, 16, 64)),
    ("W4A4-NVFP4 (all), Flex + compile", NV, "fast", "flex", True, (1, 16, 64)),
    ("W8A8-INT8, Flex", I8, "fast", "flex", False, (1, 16)),
]


def run_once(sampler, mode, B, steps, g):
    if mode == "fast":
        return sampler.sample_fast(B, steps, generator=g, chunk=max(16, 2048 // B))
    return sampler.sample_faithful(B, steps, generator=g)


rows = []
for name, kw, mode, attn, comp, batches in CONFIGS:
    gc.collect()
    torch.cuda.empty_cache()
    torch._dynamo.reset()
    fm.set_attn_backend(attn)
    fn.set_compiled_quant(comp)
    m = copy.deepcopy(base) if kw is OFF else deploy(base, **kw)
    m = m.to("cuda").eval()
    torch.cuda.synchronize()
    wb = weight_bytes(m)
    resident = torch.cuda.memory_allocated()
    if comp:
        m.trunk = torch.compile(m.trunk, dynamic=False)
        m.head = torch.compile(m.head, dynamic=False)
    sampler = FMLMSampler(m)
    log(f"== {name}: weights {wb/2**20:.1f} MiB (resident {resident/2**20:.1f} MiB)")
    for B in batches:
        for steps in (1, 4):
            g = torch.Generator(device="cuda").manual_seed(0)
            try:
                t0 = time.perf_counter()
                run_once(sampler, mode, B, steps, g)
                torch.cuda.synchronize()
                first = time.perf_counter() - t0
                run_once(sampler, mode, B, steps, g)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                reps = max(3, min(20, 64 // B))
                times = []
                for _ in range(reps):
                    with Timer() as t:
                        run_once(sampler, mode, B, steps, g)
                    times.append(t.seconds)
                med = statistics.median(times)
                peak = torch.cuda.max_memory_allocated()
                row = dict(config=name, mode=mode, attn=attn, compiled=comp, steps=steps, batch=B,
                           weight_mib=round(wb / 2**20, 1), first_call_s=round(first, 2),
                           ms_per_batch=round(med * 1000, 2), ms_per_sample=round(med * 1000 / B, 3),
                           samples_per_s=round(B / med, 2), peak_gib=round(peak / 2**30, 3),
                           activation_gib=round((peak - resident) / 2**30, 3))
            except torch.cuda.OutOfMemoryError:
                row = dict(config=name, steps=steps, batch=B, error="OOM")
                torch.cuda.empty_cache()
            except Exception as e:
                row = dict(config=name, steps=steps, batch=B, error=repr(e)[:400])
            rows.append(row)
            log(row)
            save_json("bench.json", rows)
    del sampler, m
fm.set_attn_backend("custom")
save_json("bench.json", rows)
log("BENCH_DONE")
