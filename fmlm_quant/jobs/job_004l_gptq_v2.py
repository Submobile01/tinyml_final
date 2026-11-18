"""Job 004l: GPTQ on the NVFP4 grid for the 4-bit layers (v2, replaces job 004j).

v1 built H from the 3072 stored calibration rows, which is too few for the K = 3072 mlp_down
layers: GPTQ over-fitted and several layers got *worse* on held-out inputs. v2 accumulates H
over every token of 32 fresh sampling trajectories per step count and, per layer, keeps RTN or
GPTQ (damping 0.01 / 0.1), whichever has the lower output error on held-out inputs.

The 4-bit body loses ~50 Gen PPL with round-to-nearest (job 004h), and screening shows the
weight error dominates (W4A16 ~ W4A4). GPTQ minimises each layer's output error using the
calibration inputs. The result is still plain NVFP4 (same kernels, same size), so it is
evaluated both in simulation and with the real FP4 kernels."""
import copy
import gc
import json

import torch

import fq.model as fm
import fq.nvfp4 as fn
from fq.common import RESULTS, load_all, load_json, log, save_json, setup_torch
from fq.deploy import deploy, embed_bytes, weight_bytes
from fq.evaluate import run_eval
from fq.genppl import GenPPL
from fq.gptq import collect_hessians, gptq_select
from fq.plans import C, F8T, NV4, make_plan, named_plans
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
top8 = alloc["ranked"][:8] if alloc else []

# ---- 1. GPTQ for every body linear and the output head -----------------------------------
targets = body + ["output_layer.linear"]
Hs, cnt = collect_hessians(FMLMSampler(model), targets, n_samples=32, steps_list=(1, 2, 4), seed=777)
log(f"H collected over {min(cnt.values())}-{max(cnt.values())} tokens per layer")
G, report = gptq_select(model, targets, Hs, stats, log=log)
del Hs
torch.cuda.empty_cache()
save_json("gptq_report.json", report)
red = [r["reduction"] for r in report]
log(f"GPTQ v2: mean held-out output-error reduction {sum(red) / len(red):.1%}; chosen: "
    + str({k: sum(r["chosen"] == k for r in report) for k in set(r["chosen"] for r in report)}))

done = set()
for line in (RESULTS / "evals.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    if r.get("attn") == "flex" and r.get("gptq") == "v2":
        done.add((r["tag"], r["steps"]))


# ---- 2. simulated quantisation with GPTQ weights -------------------------------------------
def sim_eval(name, desc, plan, gptq_names, steps_list):
    if all((name, s) in done for s in steps_list):
        return
    q = copy.deepcopy(model)
    quantize_model(q, plan, stats)
    for n in gptq_names:
        mod = get_module(q, n)
        mod.Wq.copy_(G[n][0].to(mod.Wq.device, mod.Wq.dtype))
    s = FMLMSampler(q)
    size_mb = model_size_bytes(model, plan) / 2**20
    for steps in steps_list:
        if (name, steps) not in done:
            run_eval(s, tok, ev, name, steps, n=1024, batch=32, seed=1, mode="fast",
                     extra=dict(desc=desc, size_mb=round(size_mb, 1), attn="flex", simulated=True,
                                compression_vs_bf16=round(bf16_mb / size_mb, 2), gptq="v2"))
            done.add((name, steps))
    del q, s
    gc.collect()
    torch.cuda.empty_cache()


plans = {n: (d, p) for n, d, p in named_plans(model)}
nv_body = [n for n in body]
sim_eval("MP-NVFP4body-FP8tvocab-GPTQ", "NVFP4 W4A4 body with GPTQ weights; FP8 per-tensor head & embed",
         plans["MP-NVFP4body-FP8tvocab"][1], nv_body, (1, 2, 4))
per = {n: C(F8T, F8T) for n in top8}
plan8 = make_plan(model, body=C(NV4, NV4), head=C(F8T, F8T), embed=C(F8T, F8T), per_layer=per)
sim_eval("MP-alloc-top8FP8-GPTQ", "8 most sensitive linears FP8, other 40 NVFP4 W4A4 with GPTQ; FP8 vocab layers",
         plan8, [n for n in body if n not in top8], (1, 2, 4))
sim_eval("W4A4-NVFP4-GPTQ", "NVFP4 W4A4 everywhere; GPTQ weights for body + head (embed RTN)",
         plans["W4A4-NVFP4"][1], nv_body + ["output_layer.linear"], (1, 2, 4))

# ---- 3. the same models on the real FP4 kernels ---------------------------------------------
chk = load_json("nvfp4_traced_check.json") or {}
bench = load_json("bench.json") or []
traced_ok = bool(chk) and all(v.get("compiled_vs_exact_reference", 1) < 0.02 for v in chk.values()) and any(
    r.get("config", "").startswith("MP-T") and "error" not in r for r in bench)
kind = "nvfp4t" if traced_ok else "nvfp4"
log(f"deploying with kind={kind}")
fn.set_compiled_quant(True)
base_cpu = copy.deepcopy(model).cpu()
Gc = {n: tuple(t.cpu() if torch.is_tensor(t) else t for t in v) for n, v in G.items()}
DEP = [
    ("deploy:MP-NVFP4body-FP8vocab-GPTQ", dict(body=kind, head="fp8", embed="fp8", small="bf16"), body),
    ("deploy:MP-alloc-top8FP8-GPTQ", dict(body=kind, head="fp8", embed="fp8", small="bf16",
                                          per_layer={n: "fp8" for n in top8}), body),
    ("deploy:W4A4-NVFP4-GPTQ", dict(body=kind, head=kind, embed=kind, small="bf16"),
     body + ["output_layer.linear"]),
]
for tag, kw, names in DEP:
    if all((tag, s) in done for s in (1, 4)):
        continue
    try:
        torch._dynamo.reset()
        m = deploy(base_cpu, given_w={n: Gc[n] for n in names}, **kw).to("cuda").eval()
        wb, eb = weight_bytes(m), embed_bytes(m)
        m.trunk = torch.compile(m.trunk, dynamic=False)
        m.head = torch.compile(m.head, dynamic=False)
        s = FMLMSampler(m, fused=True)
        for steps in (1, 4):
            if (tag, steps) not in done:
                run_eval(s, tok, ev, tag, steps, n=1024, batch=32, seed=1, mode="fast",
                         extra=dict(weight_mib=round(wb / 2**20, 1), embed_mib=round(eb / 2**20, 1),
                                    real_kernels=True, fused=True, compiled=True, attn="flex",
                                    nvfp4_kind=kind, gptq="v2"))
        del m, s
    except Exception as e:
        log(f"[{tag}] FAILED: {e!r}"[:600])
    gc.collect()
    torch.cuda.empty_cache()
fn.set_compiled_quant(False)
log("GPTQ2_DONE")
