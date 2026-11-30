"""Why input rotations hurt NVFP4 here: layer-level probe on full-precision inputs.

For the inputs x of every quantised linear (rows = tokens of 1-, 2- and 4-step trajectories),
in three bases - as they are, rotated by a randomised Hadamard matrix inside every block of 16
channels (the NVFP4 block), rotated by a full-width randomised Hadamard matrix:

  act_error     |(Q(x') - x') W'^T| / |x W^T|: output error of quantising the input alone
  weight_error  |x' (Q(W') - W')^T| / |x W^T|: output error of rounding the weight alone (RTN)
  small         share of the entries of x' below 1/12 of their block's maximum: these fall into
                the finest step of the FP4 grid {0, .5, 1, 1.5, 2, 3, 4, 6} / 6 * max

x' = x Q and W' = W Q, so the layer computes the same function in every basis. For the layers
whose constant input part can be folded away, the same with that part removed first.
Writes results_v2/rot_probe.json.

  python jobs_v2/v2_rot_probe.py
"""
import json
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from fq.common import load_all, log, setup_torch                 # noqa: E402
from fq.gptq import rtn_nvfp4                                    # noqa: E402
from fq.plans import NV4                                         # noqa: E402
from fq.quant import (QLinearSim, block_linear_names, fake_quant, get_module,  # noqa: E402
                      random_hadamard)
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

FOLDABLE = ("attn_qkv", "mlp.0", "output_layer.linear")
bq = random_hadamard(16, 7).cuda()
rows = []
for i, n in enumerate(names):
    X = torch.cat(store[n]).cuda()
    if X.shape[0] > 8192:                                # a random subset of the tokens
        X = X[torch.randperm(X.shape[0], device=X.device, generator=torch.Generator(device=X.device).manual_seed(0))[:8192]]
    W = get_module(model, n).weight.float()
    if W.shape[0] > 2048:                                # head: a random subset of output rows
        W = W[torch.randperm(W.shape[0], device=W.device,
                             generator=torch.Generator(device=W.device).manual_seed(0))[:2048]]
    K = X.shape[1]
    had = random_hadamard(K, i).cuda()
    bases = {"plain": lambda t: t, "block16": lambda t: QLinearSim._block_rotate(t, bq), "hadamard": lambda t: t @ had}
    row = dict(layer=n)
    for centred in ((False, True) if n.endswith(FOLDABLE) else (False,)):
        Xc = X - X.mean(0) if centred else X
        den = (Xc @ W.T).pow(2).sum()
        for b, f in bases.items():
            xb, wb = f(Xc), f(W)
            blk = xb.reshape(xb.shape[0], K // 16, 16).abs()
            key = ("dc_" if centred else "") + b
            row[key] = dict(
                act_error=round(((fake_quant(xb, NV4) - xb) @ wb.T).pow(2).sum().div(den).sqrt().item(), 5),
                weight_error=round((xb @ (rtn_nvfp4(wb)[0] - wb).T).pow(2).sum().div(den).sqrt().item(), 5),
                small=round((blk < blk.amax(-1, keepdim=True) / 12).float().mean().item(), 4))
    rows.append(row)
    log(f"{n:22s} " + "  ".join(f"{k}: act {v['act_error']:.4f} w {v['weight_error']:.4f} small {v['small']:.2f}"
                                for k, v in row.items() if k != "layer"))
    del X

kinds = ("attn_qkv", "mlp.0", "output_layer.linear", "attn_out", "mlp.2")
mean = {}
for k in kinds:
    sel = [r for r in rows if r["layer"].endswith(k)]
    mean[k] = {b: {m: round(sum(r[b][m] for r in sel) / len(sel), 5) for m in ("act_error", "weight_error", "small")}
               for b in sel[0] if b != "layer"}
    log(f"mean {k:20s} " + "  ".join(f"{b}: act {v['act_error']:.4f} w {v['weight_error']:.4f} small {v['small']:.2f}"
                                    for b, v in mean[k].items()))
dst = HERE.parent / "results_v2"
(dst / "rot_probe.json").write_text(json.dumps(dict(mean_by_type=mean, layers=rows), indent=1), encoding="utf-8")
