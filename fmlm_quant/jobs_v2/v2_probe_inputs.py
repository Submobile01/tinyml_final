"""What do the inputs of the linear layers look like, and what do a mean shift and a channel
scaling do to their NVFP4 quantisation error? Layer-level probe on full-precision inputs.

For the inputs x of a layer (rows = tokens of 1-, 2- and 4-step trajectories), mu their
per-channel mean and s = mean|x|^0.5 (normalised):

  dc_share        sum_j mu_j^2 / sum_j E[x_j^2]: how much of the input is a constant
  time_dependence 1 - |mu|^2 / mean_states |m_state|^2: how much that constant moves with time
  act_error       |(Q(x') - x') W'^T| / |x W^T|  for x' = x, x - mu, x / s, (x - mu) / s
                  (W' = W or W s): the output error of quantising the input alone

The shift and the scaling are free on attn_qkv, mlp.0 and output_layer.linear (fq.fold);
attn_out and mlp.2 are listed for comparison only. Writes results_v2/probe_inputs.json.

  python jobs_v2/v2_probe_inputs.py
"""
import json
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from fq.common import load_all, log, setup_torch                 # noqa: E402
from fq.plans import NV4                                         # noqa: E402
from fq.quant import block_linear_names, fake_quant, get_module  # noqa: E402
from fq.sampler import FMLMSampler                               # noqa: E402

setup_torch()
torch.set_num_threads(8)
model, tok, P = load_all()
names = block_linear_names(model) + ["output_layer.linear"]
head = "output_layer.linear"
store = {n: [] for n in names}
handles = [get_module(model, n).register_forward_pre_hook(
    lambda mod, inp, n=n: store[n].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu()))
    for n in names]
s = FMLMSampler(model)
g = torch.Generator(device=s.device).manual_seed(99)
for steps in (1, 2, 4):
    s.sample_fast(2, steps, gamma=1.0, generator=g)
for h in handles:
    h.remove()
# sample_fast calls the head on chunks of 128 tokens: regroup its inputs per network evaluation
per_eval = len(store[head]) // len(store[names[0]])
store[head] = [torch.cat(store[head][i:i + per_eval]) for i in range(0, len(store[head]), per_eval)]


def act_error(xp, Wp, den):
    return ((fake_quant(xp, NV4) - xp) @ Wp.T).pow(2).sum().div(den).sqrt().item()


def scale_of(x):
    sc = x.abs().mean(0).clamp(min=1e-6) ** 0.5
    return sc / (sc.max() * sc.min()).sqrt()


rows = []
for n in names:
    chunks = [c.cuda() for c in store[n]]
    X = torch.cat(chunks)
    W = get_module(model, n).weight.float()
    if W.shape[0] > 2048:                                # head: a random subset of output rows
        W = W[torch.randperm(W.shape[0], device=W.device,
                             generator=torch.Generator(device=W.device).manual_seed(0))[:2048]]
    mu = X.mean(0)
    ms = torch.stack([c.mean(0) for c in chunks])
    den = (X @ W.T).pow(2).sum()
    Xc = X - mu
    s1, s2 = scale_of(X), scale_of(Xc)
    row = dict(layer=n,
               dc_share=round((mu.pow(2).sum() / X.pow(2).mean(0).sum()).item(), 4),
               time_dependence=round(1 - (mu.pow(2).sum() / ms.pow(2).sum(1).mean()).item(), 4),
               act_error=dict(plain=round(act_error(X, W, den), 5),
                              shift=round(act_error(Xc, W, den), 5),
                              scale=round(act_error(X / s1, W * s1, den), 5),
                              shift_scale=round(act_error(Xc / s2, W * s2, den), 5)))
    rows.append(row)
    e = row["act_error"]
    log(f"{n:22s} dc {row['dc_share']:.3f} t-dep {row['time_dependence']:.3f} | plain {e['plain']:.4f} "
        f"shift {e['shift']:.4f} scale {e['scale']:.4f} shift+scale {e['shift_scale']:.4f}")
    del chunks, X, Xc

kinds = ("attn_qkv", "attn_out", "mlp.0", "mlp.2", "output_layer.linear")
mean = {}
for k in kinds:
    sel = [r for r in rows if r["layer"].endswith(k)]
    mean[k] = dict(dc_share=round(sum(r["dc_share"] for r in sel) / len(sel), 4),
                   **{m: round(sum(r["act_error"][m] for r in sel) / len(sel), 5)
                      for m in ("plain", "shift", "scale", "shift_scale")})
    log(f"mean {k:20s} {mean[k]}")
dst = HERE.parent / "results_v2"
dst.mkdir(exist_ok=True)
(dst / "probe_inputs.json").write_text(json.dumps(dict(mean_by_type=mean, layers=rows), indent=1),
                                       encoding="utf-8")
