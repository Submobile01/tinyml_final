"""Job 004: data-free calibration + fast deterministic screening of all quantisation plans,
plus a per-layer-group sensitivity analysis (one group at a time in W4A4)."""
import torch

from fq.calib import all_target_names, collect_stats
from fq.common import RESULTS, load_all, log, save_json, setup_torch
from fq.plans import C, I4, NV4, named_plans, sensitivity_plans
from fq.sampler import FMLMSampler
from fq.screen import Screener, screen_plans

setup_torch()
model, tok, P = load_all()
sampler = FMLMSampler(model)

log("collecting calibration statistics from the model's own trajectories (steps 1, 2, 4)")
stats = collect_stats(sampler, all_target_names(model), n_samples=8, steps_list=(1, 2, 4), batch=4)
torch.save(stats, RESULTS / "calib_stats.pt")

summary = {}
for n, st in stats.items():
    am = st.absmax.float()
    med = am.median().item()
    summary[n] = dict(K=am.numel(), absmax_max=round(am.max().item(), 4),
                      absmax_median=round(med, 5),
                      outlier_ratio=round(am.max().item() / max(med, 1e-8), 2),
                      top8_channels=torch.topk(am, min(8, am.numel())).indices.tolist())
save_json("act_stats_summary.json", summary)
for n in list(summary)[:6] + ["output_layer.linear", "vocab_embed"]:
    log(n, summary.get(n))

scr = Screener(model, B=8)
rows = screen_plans(model, named_plans(model), stats, screener=scr)
save_json("screen_named.json", rows)
sens = screen_plans(model, sensitivity_plans(model, C(NV4, NV4)), stats, screener=scr)
save_json("screen_sensitivity_nvfp4.json", sens)
sens_i4 = screen_plans(model, sensitivity_plans(model, C(I4, I4)), stats, screener=scr)
save_json("screen_sensitivity_int4.json", sens_i4)
log("SCREEN_DONE")
