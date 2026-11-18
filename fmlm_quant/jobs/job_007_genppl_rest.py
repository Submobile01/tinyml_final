"""Job 007: the rest of the method comparison.
(a) allocation by layer type (all 12 mlp_up layers in FP8), (b) every remaining named plan at
1 step (plus 4 steps for the informative baselines), (c) 8-step points for the speed/quality
frontier. FlexAttention throughout, same seed / protocol as job 006."""
import copy
import gc
import json

import torch

import fq.model as fm
from fq.common import RESULTS, load_all, load_json, log, setup_torch
from fq.evaluate import run_eval
from fq.genppl import GenPPL
from fq.plans import C, F8T, NV4, make_plan, named_plans
from fq.quant import block_linear_names, model_size_bytes, quantize_model
from fq.sampler import FMLMSampler

setup_torch()
fm.set_attn_backend("flex")
model, tok, P = load_all()
stats = torch.load(RESULTS / "calib_stats.pt", weights_only=False)
ev = GenPPL(P["openai-community/gpt2-large"])
bf16_mb = model_size_bytes(model, {}) / 2**20
done = set()
if (RESULTS / "evals.jsonl").exists():
    for line in (RESULTS / "evals.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("attn") == "flex":          # earlier runs with the exact attention don't count
            done.add((r["tag"], r["steps"]))


def evaluate(name, desc, plan, steps_list):
    if all((name, s) in done for s in steps_list):
        return
    q = copy.deepcopy(model)
    quantize_model(q, plan, stats)
    s = FMLMSampler(q)
    size_mb = model_size_bytes(model, plan) / 2**20
    for steps in steps_list:
        if (name, steps) in done:
            continue
        run_eval(s, tok, ev, name, steps, n=1024, batch=32, seed=1, mode="fast",
                 extra=dict(desc=desc, size_mb=round(size_mb, 1), attn="flex",
                            compression_vs_bf16=round(bf16_mb / size_mb, 2), simulated=True))
        done.add((name, steps))
    del q, s
    gc.collect()
    torch.cuda.empty_cache()


names = block_linear_names(model)
per = {n: C(F8T, F8T) for n in names if n.endswith("mlp.0")}
plan = make_plan(model, body=C(NV4, NV4), head=C(F8T, F8T), embed=C(F8T, F8T), per_layer=per)
evaluate("MP-type-mlpup-FP8", "NVFP4 W4A4 body except all 12 mlp_up layers in FP8; FP8 per-tensor vocab layers",
         plan, (1, 4))

plans = {n: (d, p) for n, d, p in named_plans(model)}
FOUR = {"W4A4-INT4", "W4A4-NVFP4-Had", "W4A4-MXFP4", "W8A8-INT8"}
for name, (desc, plan) in plans.items():
    evaluate(name, desc, plan, (1, 4) if name in FOUR else (1,))

alloc = load_json("screen_alloc.json")
for name in ("W8A8-FP8t",):
    evaluate(name, *plans[name], (8,))
if alloc:
    per = {n: C(F8T, F8T) for n in alloc["ranked"][:8]}
    plan = make_plan(model, body=C(NV4, NV4), head=C(F8T, F8T), embed=C(F8T, F8T), per_layer=per)
    row = next((r for r in alloc["rows"] if r["name"] == "MP-alloc-top8FP8"), {})
    evaluate("MP-alloc-top8FP8", row.get("desc", "top8 sensitive linears FP8, rest NVFP4"), plan, (8,))
log("GENPPL_REST_DONE")
