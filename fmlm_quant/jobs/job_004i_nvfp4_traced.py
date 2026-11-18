"""Job 004i: make NVFP4 fast. The graph-break NVFP4 linear (job 004g) runs its activation
quantiser as separate kernels between compiled graphs, which costs more than the FP4 GEMM
saves. NVFP4LinearT wraps only the FP4 GEMM in a custom op, so torch.compile traces the whole
trunk and fuses the quantiser into the neighbouring kernels. This job (1) checks it matches
the reference kernel, (2) benchmarks it (appends to bench.json), (3) measures the real Gen PPL
of the deployed models (appends to evals.jsonl)."""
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
from fq.quant import block_linear_names
from fq.sampler import FMLMSampler

setup_torch()
fm.set_attn_backend("flex")
fn.set_compiled_quant(True)

# ---- 1. correctness of the traceable linear ----------------------------------------------
torch.manual_seed(0)
check = {}
for K, N in ((768, 2304), (3072, 768)):
    W = torch.randn(N, K, device="cuda") * 0.02
    x = torch.randn(4096, K, device="cuda", dtype=torch.bfloat16)
    ref = fn.NVFP4Linear(W)(x).float()
    lt = fn.NVFP4LinearT(W).cuda()
    eag = lt(x).float()
    torch._dynamo.reset()
    comp = torch.compile(lt, dynamic=False)(x).float()
    exact = fn.nvfp4_reference(x.float(), W)
    rel = lambda a, b: float(((a - b).norm() / b.norm()).item())
    check[f"{K}x{N}"] = dict(eager_vs_graphbreak=rel(eag, ref), compiled_vs_graphbreak=rel(comp, ref),
                            compiled_vs_exact_reference=rel(comp, exact))
log("correctness", check)
save_json("nvfp4_traced_check.json", check)

# ---- 2. benchmark ------------------------------------------------------------------------
base, tok, P = load_all(device="cpu")
stats = torch.load(RESULTS / "calib_stats.pt", weights_only=False)
amax = {n: float(stats[n].absmax.max()) for n in block_linear_names(base) if n in stats}
alloc = load_json("screen_alloc.json")
top8 = {n: "fp8" for n in alloc["ranked"][:8]} if alloc else {}
MPT = dict(body="nvfp4t", head="fp8", embed="fp8", small="bf16")
MPS = dict(body="nvfp4s", head="fp8", embed="fp8", small="bf16", act_amax=amax)
MP8 = dict(body="nvfp4t", head="fp8", embed="fp8", small="bf16", per_layer=top8)
NVT = dict(body="nvfp4t", head="nvfp4t", embed="nvfp4t", small="bf16")
CONFIGS = [
    ("MP-T: NVFP4 body (traced) + FP8 vocab, Flex + compile + fused", MPT, "deploy:MP-NVFP4body-FP8vocab-T"),
    ("MP-S: NVFP4 body (traced, static act scale) + FP8 vocab, Flex + compile + fused", MPS,
     "deploy:MP-NVFP4body-FP8vocab-S"),
    ("MP-alloc-top8-T: NVFP4 body (traced; 8 most sensitive linears FP8) + FP8 vocab, Flex + compile + fused",
     MP8, "deploy:MP-alloc-top8FP8-T"),
    ("W4A4-NVFP4-T (all, traced), Flex + compile + fused", NVT, "deploy:W4A4-NVFP4-T"),
]


def build(kw):
    torch._dynamo.reset()
    m = deploy(base, **kw).to("cuda").eval()
    wb, eb = weight_bytes(m), embed_bytes(m)
    m.trunk = torch.compile(m.trunk, dynamic=False)
    m.head = torch.compile(m.head, dynamic=False)
    return m, wb, eb


rows = load_json("bench.json") or []
for name, kw, _ in CONFIGS:
    gc.collect()
    torch.cuda.empty_cache()
    try:
        m, wb, eb = build(kw)
        resident = torch.cuda.memory_allocated()
        sampler = FMLMSampler(m, fused=True)
    except Exception as e:
        row = dict(config=name, steps=0, batch=0, error="deploy: " + repr(e)[:400])
        rows.append(row); log(row); save_json("bench.json", rows)
        continue
    log(f"== {name}: weights {wb/2**20:.1f} MiB (vocab embedding {eb/2**20:.1f} MiB)")
    for B in (1, 16, 64):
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
                times = []
                for _ in range(max(3, min(20, 64 // B))):
                    with Timer() as t:
                        sampler.sample_fast(B, steps, generator=g, chunk=chunk)
                    times.append(t.seconds)
                med = statistics.median(times)
                peak = torch.cuda.max_memory_allocated()
                row = dict(config=name, mode="fast", attn="flex", compiled=True, fused=True,
                           steps=steps, batch=B, weight_mib=round(wb / 2**20, 1),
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

# ---- 3. real quality of the deployed models ------------------------------------------
ev = GenPPL(P["openai-community/gpt2-large"])
done = set()
for line in (RESULTS / "evals.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    done.add((r["tag"], r["steps"]))
for name, kw, tag in CONFIGS:
    if all((tag, s) in done for s in (1, 4)):
        continue
    gc.collect()
    torch.cuda.empty_cache()
    try:
        m, wb, eb = build(kw)
        s = FMLMSampler(m, fused=True)
        for steps in (1, 4):
            if (tag, steps) not in done:
                run_eval(s, tok, ev, tag, steps, n=1024, batch=32, seed=1, mode="fast",
                         extra=dict(weight_mib=round(wb / 2**20, 1), embed_mib=round(eb / 2**20, 1),
                                    real_kernels=True, fused=True, compiled=True, attn="flex",
                                    bench_config=name))
        del m, s
    except Exception as e:
        log(f"[{tag}] FAILED: {e!r}"[:600])
fn.set_compiled_quant(False)
log("NVFP4T_DONE")
