"""Calibration: collect per-input-channel activation statistics of the layers we quantise,
using the model's own sampling trajectories (data-free: no text dataset needed)."""
import torch

from .quant import CalibStats, block_linear_names, get_module


class StatsCollector:
    def __init__(self, model, names, rows_per_call=96, max_rows=4096, max_rows_wide=384):
        self.model = model
        self.names = list(names)
        self.rows_per_call = rows_per_call
        self.max_rows = max_rows
        self.max_rows_wide = max_rows_wide
        self.absmax, self.abssum, self.count, self.samples = {}, {}, {}, {}
        self.handles = []
        for n in self.names:
            mod = model.vocab_embed if n == "vocab_embed" else get_module(model, n)
            self.handles.append(mod.register_forward_pre_hook(self._hook(n)))

    def _hook(self, name):
        def fn(module, inputs):
            x = inputs[0]
            k = x.shape[-1]
            x2 = x.detach().reshape(-1, k).float()
            am = x2.abs().amax(0)
            if name in self.absmax:
                self.absmax[name] = torch.maximum(self.absmax[name], am)
                self.abssum[name] += x2.abs().sum(0)
                self.count[name] += x2.shape[0]
            else:
                self.absmax[name] = am
                self.abssum[name] = x2.abs().sum(0)
                self.count[name] = x2.shape[0]
            cap = self.max_rows_wide if k > 8192 else self.max_rows
            have = sum(t.shape[0] for t in self.samples.get(name, []))
            if have < cap:
                take = min(self.rows_per_call, cap - have, x2.shape[0])
                idx = torch.randperm(x2.shape[0], device=x2.device)[:take]
                self.samples.setdefault(name, []).append(x2[idx].cpu())
        return fn

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def stats(self):
        out = {}
        for n in self.absmax:
            sample = torch.cat(self.samples[n], 0) if n in self.samples else None
            out[n] = CalibStats(absmax=self.absmax[n].cpu(),
                                absmean=(self.abssum[n] / self.count[n]).cpu(),
                                sample=sample)
        return out


@torch.no_grad()
def collect_stats(sampler, names, n_samples=8, steps_list=(1, 4), seed=1234, batch=4):
    """Run the fast sampler on a few trajectories with hooks attached."""
    col = StatsCollector(sampler.model, names)
    try:
        for steps in steps_list:
            g = torch.Generator(device=sampler.device).manual_seed(seed + steps)
            for _ in range(max(1, n_samples // batch)):
                sampler.sample_fast(batch, steps, gamma=1.0, generator=g)
    finally:
        col.remove()
    return col.stats()


def all_target_names(model, include_embed=True, include_head=True):
    names = block_linear_names(model)
    if include_head:
        names.append("output_layer.linear")
    if include_embed:
        names.append("vocab_embed")
    return names
