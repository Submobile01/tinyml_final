"""Fast deterministic screening of quantisation plans (teacher-forced KL / top-1 agreement)."""
import copy
import gc

import torch

from .common import log
from .quant import model_size_bytes, quantize_model
from .sampler import FMLMSampler, compare_step


class Screener:
    """Holds a fixed set of inputs: the 1-step input (pure noise) and the inputs the BF16
    model sees at steps 2-4 of a 4-step trajectory."""

    def __init__(self, ref_model, B=8, seed=4321):
        self.ref = ref_model
        self.ref_sampler = FMLMSampler(ref_model)
        dev = self.ref_sampler.device
        self.eta_seed = seed
        g = torch.Generator(device=dev).manual_seed(seed)
        self.eta = torch.randn((B, self.ref_sampler.L, ref_model.hidden_size), device=dev,
                               generator=g)
        self.B = B
        s1 = self.ref_sampler.schedule(1, B)[0]
        self.step0 = (s1["tau_curr"], s1["tau_tilde"])
        rec = []
        g = torch.Generator(device=dev).manual_seed(seed + 1)
        self.ref_sampler.sample_fast(B, 4, generator=g, record=rec)
        self.mid = [(r["x"], r["tau_curr"], r["tau_tilde"]) for r in rec[1:]]

    @torch.no_grad()
    def evaluate(self, q_model):
        qs = FMLMSampler(q_model)
        x_ref = self.eta @ self.ref_sampler.noise_factor()
        x_q = self.eta @ qs.noise_factor()
        kl0, ag0 = compare_step(self.ref, q_model, x_ref, x_q, *self.step0)
        kls, ags = [], []
        for x, tc, tt in self.mid:
            kl, ag = compare_step(self.ref, q_model, x, x, tc, tt)
            kls.append(kl)
            ags.append(ag)
        return dict(kl_1step=round(kl0, 5), agree_1step=round(ag0, 4),
                    kl_mid=round(sum(kls) / len(kls), 5), agree_mid=round(sum(ags) / len(ags), 4))


def screen_plans(ref_model, plans, stats, screener=None, seed=0):
    screener = screener or Screener(ref_model)
    rows = []
    bf16_mb = model_size_bytes(ref_model, {}) / 2**20
    for item in plans:
        name, plan = item[0], item[-1]
        desc = item[1] if len(item) == 3 else ""
        q = copy.deepcopy(ref_model)
        try:
            quantize_model(q, plan, stats, seed=seed)
            m = screener.evaluate(q)
        except Exception as e:  # keep the sweep going
            log(f"[screen] {name} FAILED: {e!r}")
            m = dict(error=repr(e))
        size_mb = model_size_bytes(ref_model, plan) / 2**20
        row = dict(name=name, desc=desc, size_mb=round(size_mb, 1),
                   compression_vs_bf16=round(bf16_mb / size_mb, 2), **m)
        rows.append(row)
        log(f"[screen] {name:32s} size={size_mb:7.1f}MB {m}")
        del q
        gc.collect()
        torch.cuda.empty_cache()
    return rows
