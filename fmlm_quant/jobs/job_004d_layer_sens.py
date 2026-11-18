"""Job 004d: per-layer NVFP4 sensitivity (48 transformer linears + head + embed, one at a
time) and greedy precision allocation: the k most sensitive linears stay FP8 (per-tensor),
everything else in the body is NVFP4 W4A4; head + embed FP8. Screened by KL."""
import torch

from fq.common import RESULTS, load_all, log, save_json, setup_torch
from fq.plans import C, F8T, NV4, make_plan
from fq.quant import block_linear_names, model_size_bytes
from fq.screen import Screener, screen_plans

setup_torch()
model, tok, P = load_all()
stats = torch.load(RESULTS / "calib_stats.pt", weights_only=False)
scr = Screener(model, B=8)
names = block_linear_names(model)

single = [(n, make_plan(model, None, None, None, {n: C(NV4, NV4)})) for n in names]
rows = screen_plans(model, single, stats, screener=scr)
for r in rows:
    w = model
    for part in r["name"].split("."):
        w = w[int(part)] if part.isdigit() else getattr(w, part)
    r["params"] = w.weight.numel()
    r["score"] = r["kl_1step"] + r["kl_mid"]
save_json("screen_layer_nvfp4.json", rows)
ranked = sorted(rows, key=lambda r: r["score"], reverse=True)
log("most sensitive linears:", [(r["name"], round(r["score"], 4)) for r in ranked[:12]])

body_params = sum(r["params"] for r in rows)
alloc_plans = []
for k in (0, 4, 8, 12, 16, 24):
    fp8 = {r["name"] for r in ranked[:k]}
    per = {n: C(F8T, F8T) for n in fp8}
    plan = make_plan(model, body=C(NV4, NV4), head=C(F8T, F8T), embed=C(F8T, F8T), per_layer=per)
    fp8_params = sum(r["params"] for r in ranked[:k])
    avg_bits = (fp8_params * 8 + (body_params - fp8_params) * 4.5) / body_params
    alloc_plans.append((f"MP-alloc-top{k}FP8", f"{k} most sensitive linears FP8, rest NVFP4; "
                        f"body avg {avg_bits:.2f} bits; FP8 head+embed", plan))
for k in (8,):
    fp8 = {r["name"] for r in ranked[:k]}
    per = {n: C(F8T, F8T) for n in fp8}
    plan = make_plan(model, body=C(NV4, NV4), head=C(NV4, NV4), embed=C(F8T, F8T), per_layer=per)
    alloc_plans.append((f"MP-alloc-top{k}FP8-NVhead", f"as top{k} but NVFP4 head", plan))
arows = screen_plans(model, alloc_plans, stats, screener=scr)
for (name, desc, _), r in zip(alloc_plans, arows):
    r["desc"] = desc
save_json("screen_alloc.json", dict(ranked=[r["name"] for r in ranked], rows=arows))
log("LAYER_SENS_DONE")
