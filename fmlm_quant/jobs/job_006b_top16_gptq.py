"""Job 006b: the best mixed-precision point. With RTN, keeping the 16 most sensitive linears
in FP8 (job 006) is as good as top-8 + GPTQ. Combine both: top-16 FP8 + GPTQ NVFP4 for the
other 32 linears. Simulation (1/2/4 steps), real kernels (1/4 steps) and a batch-16 speed run."""
import copy
import gc
import json
import statistics
import time

import torch

import fq.model as fm
import fq.nvfp4 as fn
from fq.common import RESULTS, Timer, load_all, load_json, log, save_json, setup_torch
from fq.deploy import deploy, embed_bytes, weight_bytes
from fq.evaluate import run_eval
from fq.genppl import GenPPL
from fq.gptq import collect_hessians, gptq_select
from fq.plans import C, F8T, NV4, make_plan
from fq.quant import block_linear_names, get_module, model_size_bytes, quantize_model
from fq.sampler import FMLMSampler

setup_torch()
fm.set_attn_backend("flex")
model, tok, P = load_all()
stats = torch.load(RESULTS / "calib_stats.pt", weights_only=False)
ev = GenPPL(P["openai-community/gpt2-large"])
bf16_mb = model_size_bytes(model, {}) / 2**20
body = block_linear_names(model)
alloc = load_json("screen_alloc.json")
top16 = alloc["ranked"][:16]
rest = [n for n in body if n not in top16]

Hs, cnt = collect_hessians(FMLMSampler(model), rest, n_samples=32, steps_list=(1, 2, 4), seed=777)
G, report = gptq_select(model, rest, Hs, stats, log=log)
del Hs
torch.cuda.empty_cache()

done = set()
for line in (RESULTS / "evals.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    if r.get("attn") == "flex" and r.get("gptq") == "v2":
        done.add((r["tag"], r["steps"]))

# ---- simulation -----------------------------------------------------------------------
tag = "MP-alloc-top16FP8-GPTQ"
per = {n: C(F8T, F8T) for n in top16}
plan = make_plan(model, body=C(NV4, NV4), head=C(F8T, F8T), embed=C(F8T, F8T), per_layer=per)
q = copy.deepcopy(model)
quantize_model(q, plan, stats)
for n in rest:
    mod = get_module(q, n)
    mod.Wq.copy_(G[n][0].to(mod.Wq.device, mod.Wq.dtype))
s = FMLMSampler(q)
size_mb = model_size_bytes(model, plan) / 2**20
for steps in (1, 2, 4):
    if (tag, steps) not in done:
        run_eval(s, tok, ev, tag, steps, n=1024, batch=32, seed=1, mode="fast",
                 extra=dict(desc="16 most sensitive linears FP8, other 32 NVFP4 W4A4 with GPTQ; FP8 vocab layers",
                            size_mb=round(size_mb, 1), attn="flex", simulated=True, gptq="v2",
                            compression_vs_bf16=round(bf16_mb / size_mb, 2)))
del q, s
gc.collect()
torch.cuda.empty_cache()

# ---- real kernels: quality + batch-16 speed ----------------------------------------------
fn.set_compiled_quant(True)
base_cpu = copy.deepcopy(model).cpu()
Gc = {n: tuple(t.cpu() if torch.is_tensor(t) else t for t in v) for n, v in G.items()}
del G
model.cpu()                                   # keep only the deployed model on the GPU
gc.collect()
torch.cuda.empty_cache()
kw = dict(body="nvfp4t", head="fp8", embed="fp8", small="bf16", per_layer={n: "fp8" for n in top16})
dtag = "deploy:MP-alloc-top16FP8-GPTQ"
torch._dynamo.reset()
m = deploy(base_cpu, given_w=Gc, **kw).to("cuda").eval()
wb, eb = weight_bytes(m), embed_bytes(m)
m.trunk = torch.compile(m.trunk, dynamic=False)
m.head = torch.compile(m.head, dynamic=False)
smp = FMLMSampler(m, fused=True)
for steps in (1, 4):
    if (dtag, steps) not in done:
        run_eval(smp, tok, ev, dtag, steps, n=1024, batch=32, seed=1, mode="fast",
                 extra=dict(weight_mib=round(wb / 2**20, 1), embed_mib=round(eb / 2**20, 1),
                            real_kernels=True, fused=True, compiled=True, attn="flex",
                            nvfp4_kind="nvfp4t", gptq="v2"))
del ev                                        # GPT-2 Large off the GPU before measuring memory
gc.collect()
torch.cuda.empty_cache()
resident = torch.cuda.memory_allocated()
name = "MP-alloc-top16-T: NVFP4 body (traced; 16 most sensitive linears FP8) + FP8 vocab, Flex + compile + fused"
rows = load_json("bench.json") or []
for B in (1, 16, 64):
    for steps in (1, 4):
        g = torch.Generator(device="cuda").manual_seed(0)
        chunk = max(16, 2048 // B)
        try:
            t0 = time.perf_counter()
            smp.sample_fast(B, steps, generator=g, chunk=chunk)
            torch.cuda.synchronize()
            first = time.perf_counter() - t0
            for _ in range(2):
                smp.sample_fast(B, steps, generator=g, chunk=chunk)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(max(3, min(20, 64 // B))):
                with Timer() as t:
                    smp.sample_fast(B, steps, generator=g, chunk=chunk)
                times.append(t.seconds)
            med = statistics.median(times)
            peak = torch.cuda.max_memory_allocated()
            row = dict(config=name, mode="fast", attn="flex", compiled=True, fused=True, steps=steps, batch=B,
                       weight_mib=round(wb / 2**20, 1), embed_mib=round(eb / 2**20, 1),
                       first_call_s=round(first, 2), ms_per_batch=round(med * 1000, 2),
                       ms_per_sample=round(med * 1000 / B, 3), samples_per_s=round(B / med, 2),
                       peak_gib=round(peak / 2**30, 3), activation_gib=round((peak - resident) / 2**30, 3))
        except Exception as e:
            row = dict(config=name, steps=steps, batch=B, error=repr(e)[:400])
        rows.append(row)
        log(row)
        save_json("bench.json", rows)
fn.set_compiled_quant(False)
log("TOP16_DONE")
