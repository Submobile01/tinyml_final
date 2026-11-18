"""Job 005: Gen PPL (1024 samples, GPT-2 Large judge) for the key quantisation plans at 1, 2
and 4 sampling steps (same seed for every plan -> paired comparison), including the
sensitivity-guided mixed-precision allocations found by job 004d.

All runs here use FlexAttention (fused softcap attention, ~3x faster generation; relative
difference to the exact attention ~3e-3), and a BF16 reference with the same attention is
evaluated first, so every delta in the quantisation table is computed against it."""
import copy
import gc
import json

import torch

import fq.model as fm
from fq.common import RESULTS, load_all, load_json, log, setup_torch
from fq.evaluate import run_eval
from fq.genppl import GenPPL
from fq.plans import C, F8T, NV4, make_plan, named_plans
from fq.quant import model_size_bytes, quantize_model
from fq.sampler import FMLMSampler

ORDER = ["W8A8-FP8t", "W4A4-NVFP4", "MP-NVFP4body-FP8tvocab", "@8", "@4", "@16",
         "W8A8-INT8-SQ", "W4A4-INT4-AWQ", "W4A16-NVFP4", "W4A16-INT4-AWQ", "MP-NVFP4body-BF16vocab"]
STEPS = (1, 2, 4)
FULL = {"W8A8-FP8t"}            # 2-step points only where the comparison table needs them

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

# ---- BF16 reference with the same attention kernel -----------------------------------
ref = FMLMSampler(model)
for steps in (1, 2, 4, 8):
    if ("bf16_fast_flex", steps) not in done:
        run_eval(ref, tok, ev, "bf16_fast_flex", steps, n=1024, batch=32, seed=1, mode="fast",
                 extra=dict(desc="unquantised (paper precision), fast sampler, FlexAttention",
                            size_mb=round(bf16_mb, 1), compression_vs_bf16=1.0, attn="flex"))
        done.add(("bf16_fast_flex", steps))
del ref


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


plans = {n: (d, p) for n, d, p in named_plans(model)}
alloc = load_json("screen_alloc.json")
for item in ORDER:
    if item.startswith("@"):
        if not alloc:
            continue
        k = int(item[1:])
        per = {n: C(F8T, F8T) for n in alloc["ranked"][:k]}
        plan = make_plan(model, body=C(NV4, NV4), head=C(F8T, F8T), embed=C(F8T, F8T), per_layer=per)
        row = next((r for r in alloc["rows"] if r["name"] == f"MP-alloc-top{k}FP8"), {})
        evaluate(f"MP-alloc-top{k}FP8",
                 row.get("desc", f"NVFP4 W4A4 body with the {k} most sensitive linears in FP8; FP8 vocab"),
                 plan, (1, 4))
    else:
        evaluate(item, *plans[item], STEPS if item in FULL else (1, 4))
log("GENPPL_MAIN_DONE")
