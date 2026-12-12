"""Simulated NVFP4 W4A4 layers and activation-aware channel scaling.

Each 16-element block has an E4M3 scale, with a shared FP32 scale per tensor.
The calibration pass searches for channel scales. In the final model these
scales are folded into the network before sequential GPTQ (see fq.fold).
"""
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

FP4_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
FP4_MIDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
FP8_MAX = 448.0


@dataclass(frozen=True)
class QSpec:
    fmt: str = "none"           # none | nvfp4


def _grid(device, dtype):
    return (torch.tensor(FP4_GRID, device=device, dtype=dtype),
            torch.tensor(FP4_MIDS, device=device, dtype=dtype))


def round_fp4(x):
    """Round to the nearest E2M1 value (|x| is clamped to 6)."""
    grid, mids = _grid(x.device, x.dtype)
    a = x.abs().clamp(max=6.0)
    idx = torch.bucketize(a, mids)
    return torch.sign(x) * grid[idx]


def fake_quant(x, spec: QSpec):
    """Quantise and dequantise along the last dimension in FP32."""
    if spec.fmt == "none":
        return x
    if spec.fmt != "nvfp4":
        raise ValueError(spec.fmt)
    return _fq_nvfp4(x.float()).to(x.dtype)


def _fq_nvfp4(x):
    k = x.shape[-1]
    pad = (-k) % 16
    if pad:
        x = F.pad(x, (0, pad))
    b = x.reshape(*x.shape[:-1], x.shape[-1] // 16, 16)
    g = (x.abs().amax().clamp(min=1e-12) / (FP8_MAX * 6.0))              # per-tensor FP32 scale
    amax_b = b.abs().amax(-1, keepdim=True)
    bs = (amax_b / 6.0 / g).clamp(min=2.0 ** -9, max=FP8_MAX).to(torch.float8_e4m3fn).float()
    q = round_fp4(b / (bs * g))
    out = (q * bs * g).reshape(x.shape)
    return out[..., :k] if pad else out


@dataclass
class LayerCfg:
    w: QSpec = field(default_factory=QSpec)
    a: QSpec = field(default_factory=QSpec)
    transform: str = "none"    # none | awq


@dataclass
class CalibStats:
    absmax: torch.Tensor           # (K,) max |x| per input channel
    absmean: torch.Tensor          # (K,) mean |x| per input channel
    sample: Optional[torch.Tensor]  # (n, K) subsample of rows for searches


class QLinearSim(nn.Module):
    """Simulated quantised linear: y = Q_a(T(x)) Q_w(T(W))^T + b, computed in BF16.

    Works for nn.Linear (weight (N, K)) and for the vocab embedding (weight E (V, d),
    used as x @ E, i.e. W = E^T with K = V).
    """

    def __init__(self, weight_nk, bias, cfg: LayerCfg, stats: Optional[CalibStats] = None,
                 out_fp32=False):
        super().__init__()
        self.cfg = cfg
        self.out_fp32 = out_fp32
        W = weight_nk.detach().float()
        N, K = W.shape
        self.N, self.K = N, K
        self.bias = None if bias is None else nn.Parameter(bias.detach().clone(), requires_grad=False)

        self.register_buffer("smooth", None)
        if cfg.transform == "awq":
            assert stats is not None and stats.sample is not None, "awq needs a calibration sample"
            self.smooth = awq_search(W, stats, cfg)
            W = W * self.smooth[None, :]
        elif cfg.transform != "none":
            raise ValueError(cfg.transform)
        self.register_buffer("Wq", fake_quant(W, cfg.w).to(torch.bfloat16))

    def transform_input(self, x):
        xf = x.float()
        return xf if self.smooth is None else xf / self.smooth

    def quant_input(self, xf):
        return fake_quant(xf, self.cfg.a)

    def forward(self, x):
        xf = self.quant_input(self.transform_input(x))
        with torch.autocast(device_type=x.device.type, enabled=False):
            if self.out_fp32:
                y = F.linear(xf, self.Wq.float(), None if self.bias is None else self.bias.float())
            else:
                y = F.linear(xf.to(torch.bfloat16), self.Wq,
                             None if self.bias is None else self.bias.to(torch.bfloat16))
        return y

    def effective_weight(self):
        """Dequantised weight in the original input basis, shape (N, K) FP32 (for analysis)."""
        W = self.Wq.float()
        if self.smooth is not None:
            W = W / self.smooth[None, :]
        return W


@torch.no_grad()
def awq_search(W, stats: CalibStats, cfg: LayerCfg, n_grid=11):
    """Choose the scaling exponent with the lowest W4A4 output MSE on calibration rows."""
    dev = W.device
    X = stats.sample.to(dev).float()
    if X.shape[0] > 2048:
        X = X[torch.randperm(X.shape[0], device=dev)[:2048]]
    ref = X @ W.T
    xmean = stats.absmean.to(dev).clamp(min=1e-6)
    best_error = float("inf")
    best_scale = None
    for i in range(n_grid):
        alpha = i / (n_grid - 1)
        s = xmean ** alpha
        s = s / (s.max() * s.min()).sqrt()
        Ws = W * s[None, :]
        Xs = X / s
        Xq = fake_quant(Xs, cfg.a)
        Wq = fake_quant(Ws, cfg.w)
        err = (Xq @ Wq.T - ref).pow(2).mean().item()
        if err < best_error:
            best_error, best_scale = err, s.clone()
    return best_scale


def block_linear_names(model):
    names = []
    for i in range(len(model.blocks)):
        for sub in ("attn_qkv", "attn_out", "mlp.0", "mlp.2"):
            names.append(f"blocks.{i}.{sub}")
    return names


def get_module(model, name):
    m = model
    for part in name.split("."):
        m = getattr(m, part) if not part.isdigit() else m[int(part)]
    return m


def set_module(model, name, new):
    parent_name, _, leaf = name.rpartition(".")
    parent = get_module(model, parent_name) if parent_name else model
    if leaf.isdigit():
        parent[int(leaf)] = new
    else:
        setattr(parent, leaf, new)


class QEmbedSim(nn.Module):
    """Quantised vocab embedding: x (B, L, V) @ E (V, d) with W = E^T."""

    def __init__(self, emb_layer, cfg: LayerCfg, stats=None):
        super().__init__()
        E = emb_layer.embedding.detach()
        self.q = QLinearSim(E.T.contiguous(), None, cfg, stats, out_fp32=True)
        self.vocab, self.dim = E.shape

    @property
    def embedding(self):
        return self.q.effective_weight().T     # (V, d) dequantised, original basis

    def forward(self, x):
        return self.q(x).to(torch.float32)


def quantize_model(model, plan: dict, stats: dict = None):
    """Replace layers in-place. plan: {layer_name: LayerCfg}; special names
    'vocab_embed' and 'output_layer.linear' are supported."""
    stats = stats or {}
    for name, cfg in plan.items():
        if cfg is None:
            continue
        if cfg.w.fmt == "none" and cfg.a.fmt == "none" and cfg.transform == "none":
            continue
        if name == "vocab_embed":
            new = QEmbedSim(model.vocab_embed, cfg, stats.get(name))
        else:
            lin = get_module(model, name)
            new = QLinearSim(lin.weight, lin.bias, cfg, stats.get(name))
        set_module(model, name, new)
    return model
