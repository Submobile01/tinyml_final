"""Job 004g: real-kernel efficiency benchmark, part 2 (appends to results/bench.json).

Adds the configurations the first run could not finish (NVFP4 + torch.compile failed because
the weights were packed on the CPU with the compiled quantiser) and the fused sampler, which
compiles the per-chunk "head -> softcap/softmax -> D @ E -> state update" into one graph.
Every configuration is isolated in try/except so one failure cannot stop the others."""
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
base, tok, P = load_all(device="cpu")
alloc = load_json("screen_alloc.json")
top8 = {n: "fp8" for n in alloc["ranked"][:8]} if alloc else {}

BF = dict(body="bf16", head="bf16", embed="bf16", small="bf16")
F8 = dict(body="fp8", head="fp8", embed="fp8", small="bf16")
MP = dict(body="nvfp4", head="fp8", embed="fp8", small="bf16")
MP8 = dict(body="nvfp4", head="fp8", embed="fp8", small="bf16", per_layer=top8)
NV = dict(body="nvfp4", head="nvfp4", embed="nvfp4", small="bf16")
I8 = dict(body="int8", head="int8", embed="int8", small="bf16")
# name, deploy kwargs, compile, fused sampler, batches
CONFIGS = [
    ("BF16, Flex + compile + fused sampler", BF, True, True, (1, 16, 64)),
    ("W8A8-FP8, Flex + compile + fused sampler", F8, True, True, (1, 16, 64)),
    ("MP: NVFP4 body + FP8 vocab, Flex + compile", MP, True, False, (1, 16, 64)),
    ("MP: NVFP4 body + FP8 vocab, Flex + compile + fused sampler", MP, True, True, (1, 16, 64)),
    ("MP-alloc-top8: NVFP4 body (8 most sensitive linears FP8) + FP8 vocab, Flex + compile + fused",
     MP8, True, True, (1, 16, 64)),
    ("W4A4-NVFP4 (all), Flex", NV, False, False, (1, 16, 64)),
    ("W4A4-NVFP4 (all), Flex + compile + fused sampler", NV, True, True, (1, 16, 64)),
    ("W8A8-INT8, Flex", I8, False, False, (1, 16)),
]

rows = load_json("bench.json") or []
have = {(r.get("config"), r.get("steps"), r.get("batch")) for r in rows if "error" not in r}
fm.set_attn_backend("flex")
for name, kw, comp, fused, batches in CONFIGS:
    if all((name, s, B) in have for B in batches for s in (1, 4)):
        continue
    gc.collect()
    torch.cuda.empty_cache()
    torch._dynamo.reset()
    fn.set_compiled_quant(comp)
    try:
        m = deploy(base, **kw).to("cuda").eval()
        torch.cuda.synchronize()
        wb, eb = weight_bytes(m), embed_bytes(m)
        resident = torch.cuda.memory_allocated()
        if comp:
            m.trunk = torch.compile(m.trunk, dynamic=False)
            m.head = torch.compile(m.head, dynamic=False)
        sampler = FMLMSampler(m, fused=fused)
    except Exception as e:
        row = dict(config=name, steps=0, batch=0, error="deploy: " + repr(e)[:400])
        rows.append(row)
        log(row)
        save_json("bench.json", rows)
        continue
    log(f"== {name}: weights {wb/2**20:.1f} MiB, of which vocab embedding {eb/2**20:.1f} MiB "
        f"(resident {resident/2**20:.1f} MiB)")
    for B in batches:
        for steps in (1, 4):
            g = torch.Generator(device="cuda").manual_seed(0)
            chunk = max(16, 2048 // B)
            try:
                t0 = time.perf_counter()
                sampler.sample_fast(B, steps, generator=g, chunk=chunk)
                torch.cuda.synchronize()
                first = time.perf_counter() - t0
                for _ in range(2):
                    sampler.sample_fast(B, steps, generator=g, chunk=chunk)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                reps = max(3, min(20, 64 // B))
                times = []
                for _ in range(reps):
                    with Timer() as t:
                        sampler.sample_fast(B, steps, generator=g, chunk=chunk)
                    times.append(t.seconds)
                med = statistics.median(times)
                peak = torch.cuda.max_memory_allocated()
                row = dict(config=name, mode="fast", attn="flex", compiled=comp, fused=fused,
                           steps=steps, batch=B, weight_mib=round(wb / 2**20, 1),
                           embed_mib=round(eb / 2**20, 1), first_call_s=round(first, 2),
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
fn.set_compiled_quant(False)
log("BENCH2_DONE")
