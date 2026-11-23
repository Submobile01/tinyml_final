"""Quantisation formats, transforms and simulated (fake-quant) linear layers.

Formats (applied along the reduction dimension K):
  int8 / int4      symmetric, per-row (per-token / per-output-channel) or per-group
  int4a            asymmetric (zero point) per-group, weights only
  fp8              E4M3 with a per-row / per-group FP32 scale
  nvfp4            E2M1 values, 16-element blocks, E4M3 block scales + FP32 row scale
  mxfp4            E2M1 values, 32-element blocks, power-of-two (E8M0) block scales
Transforms (computed offline from calibration statistics):
  smooth    SmoothQuant per-input-channel scaling  x/s, W*s
  awq       activation-aware scaling search (+ optional weight clipping search)
  hadamard  randomised Hadamard rotation of the input dimension  xQ, WQ
Mixed precision:
  keep_k    the k input channels with the largest calibration activations stay BF16
"""
import math
from dataclasses import dataclass, field, replace
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

FP4_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
FP4_MIDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
FP8_MAX = 448.0


# --------------------------------------------------------------------------------------
# Format specifications
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class QSpec:
    fmt: str = "none"           # none | int8 | int4 | int4a | fp8 | fp8t | nvfp4 | mxfp4
    group: int = 0              # 0 = per-row; otherwise group size along K
    clip: float = 1.0           # weight clipping ratio (applied to the row/group absmax)

    @property
    def bits(self):
        return {"none": 16, "int8": 8, "fp8": 8, "fp8t": 8, "int4": 4, "int4a": 4,
                "nvfp4": 4, "mxfp4": 4}[self.fmt]

    def storage_bits(self, k):
        """Average bits per weight including scale overhead."""
        if self.fmt == "none":
            return 16.0
        if self.fmt == "fp8t":
            return 8.0
        if self.fmt == "nvfp4":
            return 4 + 8 / 16
        if self.fmt == "mxfp4":
            return 4 + 8 / 32
        g = self.group if self.group else k
        extra = 16.0 / g                       # one FP16 scale per group / row
        if self.fmt == "int4a":
            extra += 4.0 / g                    # zero point
        return self.bits + extra

    def tag(self):
        if self.fmt == "none":
            return "16"
        s = self.fmt
        if self.group:
            s += f"g{self.group}"
        if self.clip != 1.0:
            s += f"c{self.clip:g}"
        return s


def _grid(device, dtype):
    return (torch.tensor(FP4_GRID, device=device, dtype=dtype),
            torch.tensor(FP4_MIDS, device=device, dtype=dtype))


def round_fp4(x):
    """Round to the nearest E2M1 value (|x| is clamped to 6)."""
    grid, mids = _grid(x.device, x.dtype)
    a = x.abs().clamp(max=6.0)
    idx = torch.bucketize(a, mids)
    return torch.sign(x) * grid[idx]


def _rows(x, group):
    k = x.shape[-1]
    if group and group < k:
        if k % group:
            raise ValueError(f"K={k} not divisible by group {group}")
        return x.reshape(*x.shape[:-1], k // group, group)
    return x.unsqueeze(-2)


def fake_quant(x, spec: QSpec):
    """Quantise-dequantise x along its last dimension. Computes in FP32."""
    if spec.fmt == "none":
        return x
    shape = x.shape
    xf = x.float()
    if spec.fmt == "fp8t":
        scale = (xf.abs().amax() * spec.clip / FP8_MAX).clamp(min=1e-12)
        out = (xf / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float() * scale
    elif spec.fmt == "nvfp4":
        out = _fq_nvfp4(xf)
    elif spec.fmt == "mxfp4":
        out = _fq_mxfp4(xf)
    else:
        b = _rows(xf, spec.group)
        if spec.fmt in ("int8", "int4"):
            qmax = 127.0 if spec.fmt == "int8" else 7.0
            amax = b.abs().amax(-1, keepdim=True) * spec.clip
            scale = (amax / qmax).clamp(min=1e-10)
            out = torch.round(b / scale).clamp(-qmax, qmax) * scale
        elif spec.fmt == "int4a":
            mn = b.amin(-1, keepdim=True) * spec.clip
            mx = b.amax(-1, keepdim=True) * spec.clip
            scale = ((mx - mn) / 15.0).clamp(min=1e-10)
            zp = torch.round(-mn / scale)
            out = (torch.round(b / scale) + zp).clamp(0, 15)
            out = (out - zp) * scale
        elif spec.fmt == "fp8":
            amax = b.abs().amax(-1, keepdim=True) * spec.clip
            scale = (amax / FP8_MAX).clamp(min=1e-12)
            q = (b / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float()
            out = q * scale
        else:
            raise ValueError(spec.fmt)
    return out.reshape(shape).to(x.dtype)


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


def _fq_mxfp4(x):
    k = x.shape[-1]
    pad = (-k) % 32
    if pad:
        x = F.pad(x, (0, pad))
    b = x.reshape(*x.shape[:-1], x.shape[-1] // 32, 32)
    amax_b = b.abs().amax(-1, keepdim=True).clamp(min=2.0 ** -126)
    s = torch.exp2(torch.floor(torch.log2(amax_b)) - 2.0)                # E8M0, emax(E2M1)=2
    q = round_fp4(b / s)
    out = (q * s).reshape(x.shape)
    return out[..., :k] if pad else out


# --------------------------------------------------------------------------------------
# Hadamard rotations
# --------------------------------------------------------------------------------------
def _sylvester(n):
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h


def _paley12():
    q = 11
    residues = {(i * i) % q for i in range(1, q)}
    chi = [0] + [1 if a in residues else -1 for a in range(1, q)]
    jac = torch.tensor([[chi[(j - i) % q] for j in range(q)] for i in range(q)], dtype=torch.float64)
    s = torch.zeros(12, 12, dtype=torch.float64)
    s[0, 1:] = 1
    s[1:, 0] = -1
    s[1:, 1:] = jac
    h = torch.eye(12, dtype=torch.float64) + s
    assert torch.allclose(h @ h.T, 12 * torch.eye(12, dtype=torch.float64))
    return h


def hadamard(n):
    """Orthonormal Hadamard matrix of size n (n = 2^k or 12 * 2^k)."""
    if n & (n - 1) == 0:
        h = _sylvester(n)
    elif n % 12 == 0 and ((n // 12) & (n // 12 - 1)) == 0:
        h = torch.kron(_paley12(), _sylvester(n // 12))
    else:
        raise ValueError(f"no Hadamard matrix of size {n}")
    h = h / math.sqrt(n)
    assert torch.allclose(h @ h.T, torch.eye(n, dtype=torch.float64), atol=1e-8)
    return h


def random_hadamard(n, seed):
    g = torch.Generator().manual_seed(seed)
    signs = torch.randint(0, 2, (n,), generator=g, dtype=torch.float64) * 2 - 1
    return (signs[:, None] * hadamard(n)).float()        # Q = D H, orthogonal


# --------------------------------------------------------------------------------------
# Layer configuration
# --------------------------------------------------------------------------------------
@dataclass
class LayerCfg:
    w: QSpec = field(default_factory=QSpec)
    a: QSpec = field(default_factory=QSpec)
    transform: str = "none"        # none | smooth | awq | hadamard
    alpha: float = 0.5             # smooth / awq strength
    keep_k: int = 0                # mixed precision: BF16 input channels
    awq_clip: bool = False         # search a weight clipping ratio (AWQ-style)
    block_rot: int = 0             # block-diagonal Hadamard (for very wide K, e.g. vocab)

    def tag(self):
        t = f"W{self.w.tag()}A{self.a.tag()}"
        if self.transform != "none":
            t += f"-{self.transform}"
            if self.transform in ("smooth", "awq"):
                t += f"{self.alpha:g}"
        if self.block_rot:
            t += f"-brot{self.block_rot}"
        if self.keep_k:
            t += f"-keep{self.keep_k}"
        if self.awq_clip:
            t += "-clip"
        return t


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
                 seed=0, out_fp32=False):
        super().__init__()
        self.cfg = cfg
        self.out_fp32 = out_fp32
        dev = weight_nk.device
        W = weight_nk.detach().float()
        N, K = W.shape
        self.N, self.K = N, K
        self.bias = None if bias is None else nn.Parameter(bias.detach().clone(), requires_grad=False)

        # ---- input-channel transform -------------------------------------------------
        self.register_buffer("smooth", None)
        self.register_buffer("rot", None)
        self.block_rot = cfg.block_rot
        if cfg.transform == "smooth":
            assert stats is not None, "smooth needs calibration stats"
            s = (stats.absmax.to(dev).clamp(min=1e-5) ** cfg.alpha
                 / W.abs().amax(0).clamp(min=1e-5) ** (1 - cfg.alpha))
            s = s.clamp(min=1e-4)
            self.smooth = s
            W = W * s[None, :]
        elif cfg.transform == "awq":
            assert stats is not None and stats.sample is not None, "awq needs a calibration sample"
            s, clip = awq_search(W, stats, cfg)
            self.smooth = s
            W = W * s[None, :]
            if clip is not None:
                cfg = replace(cfg, w=replace(cfg.w, clip=clip))
                self.cfg = cfg
        elif cfg.transform == "hadamard":
            Q = random_hadamard(K, seed).to(dev)
            self.rot = Q
            W = W @ Q
        if cfg.block_rot:
            bq = random_hadamard(cfg.block_rot, seed + 7).to(dev)
            self.register_buffer("bq", bq)
            W = self._block_rotate(W, bq)

        # ---- mixed precision: keep the most active input channels in BF16 -------------
        self.register_buffer("keep_idx", None)
        self.register_buffer("rest_idx", None)
        if cfg.keep_k:
            assert cfg.transform != "hadamard" and not cfg.block_rot, \
                "keep_k is defined in the original channel basis (no rotation)"
            assert stats is not None, "keep_k needs calibration stats"
            score = stats.absmax.to(dev)
            if self.smooth is not None:
                score = score / self.smooth
            k_keep = min(cfg.keep_k, K // 4)
            keep = torch.topk(score, k_keep).indices.sort().values
            mask = torch.ones(K, dtype=torch.bool, device=dev)
            mask[keep] = False
            self.keep_idx = keep
            self.rest_idx = mask.nonzero().squeeze(1)

        self.register_buffer("Wq", self._quant_weight(W).to(torch.bfloat16))

    # ------------------------------------------------------------------------------
    @staticmethod
    def _block_rotate(x, q):
        k = x.shape[-1]
        b = q.shape[0]
        pad = (-k) % b
        if pad:
            x = F.pad(x, (0, pad))
        y = (x.reshape(*x.shape[:-1], x.shape[-1] // b, b) @ q).reshape(x.shape)
        return y  # padded width kept (weights and inputs both padded)

    def _quant_weight(self, W):
        spec = self.cfg.w
        if spec.fmt == "none":
            return W
        if self.keep_idx is None:
            return fake_quant_padded(W, spec)
        Wq = W.clone()
        rest = W[:, self.rest_idx]
        Wq[:, self.rest_idx] = fake_quant_padded(rest, spec)
        return Wq

    def transform_input(self, x):
        xf = x.float()
        if self.smooth is not None:
            xf = xf / self.smooth
        if self.rot is not None:
            xf = xf @ self.rot
        if self.block_rot:
            xf = self._block_rotate(xf, self.bq)
        return xf

    def quant_input(self, xf):
        spec = self.cfg.a
        if spec.fmt == "none":
            return xf
        if self.keep_idx is None:
            return fake_quant_padded(xf, spec)
        out = xf.clone()
        out[..., self.rest_idx] = fake_quant_padded(xf[..., self.rest_idx], spec)
        return out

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
        if self.block_rot:
            k_pad = W.shape[1]
            b = self.bq.shape[0]
            W = (W.reshape(W.shape[0], k_pad // b, b) @ self.bq.T).reshape(W.shape)[:, :self.K]
        if self.rot is not None:
            W = W @ self.rot.T
        if self.smooth is not None:
            W = W / self.smooth[None, :]
        return W


def fake_quant_padded(x, spec: QSpec):
    """fake_quant along the last dim, zero-padding K to a multiple of the group size."""
    if spec.fmt == "none":
        return x
    k = x.shape[-1]
    g = spec.group if spec.group else 0
    if g and k % g:
        pad = (-k) % g
        return fake_quant(F.pad(x, (0, pad)), spec)[..., :k]
    return fake_quant(x, spec)


# --------------------------------------------------------------------------------------
# AWQ-style search
# --------------------------------------------------------------------------------------
@torch.no_grad()
def awq_search(W, stats: CalibStats, cfg: LayerCfg, n_grid=11):
    """Grid-search the scaling exponent (and optionally a clip ratio) that minimise
    the output MSE of the quantised layer on calibration rows."""
    dev = W.device
    X = stats.sample.to(dev).float()
    if X.shape[0] > 2048:
        X = X[torch.randperm(X.shape[0], device=dev)[:2048]]
    ref = X @ W.T
    xmean = stats.absmean.to(dev).clamp(min=1e-6)
    best = (float("inf"), None, None)
    clips = [1.0]
    if cfg.awq_clip:
        clips = [1.0, 0.95, 0.9, 0.85, 0.8, 0.75]
    for i in range(n_grid):
        alpha = i / (n_grid - 1)
        s = xmean ** alpha
        s = s / (s.max() * s.min()).sqrt()
        Ws = W * s[None, :]
        Xs = X / s
        Xq = fake_quant_padded(Xs, cfg.a) if cfg.a.fmt != "none" else Xs
        for c in clips:
            Wq = fake_quant_padded(Ws, replace(cfg.w, clip=c))
            err = (Xq @ Wq.T - ref).pow(2).mean().item()
            if err < best[0]:
                best = (err, s.clone(), c)
    _, s, c = best
    return s, (None if c == 1.0 else c)


# --------------------------------------------------------------------------------------
# Model surgery
# --------------------------------------------------------------------------------------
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

    def __init__(self, emb_layer, cfg: LayerCfg, stats=None, seed=0):
        super().__init__()
        E = emb_layer.embedding.detach()
        self.q = QLinearSim(E.T.contiguous(), None, cfg, stats, seed=seed, out_fp32=True)
        self.vocab, self.dim = E.shape

    @property
    def embedding(self):
        return self.q.effective_weight().T     # (V, d) dequantised, original basis

    def forward(self, x):
        return self.q(x).to(torch.float32)


def quantize_model(model, plan: dict, stats: dict = None, seed=0):
    """Replace layers in-place. plan: {layer_name: LayerCfg}; special names
    'vocab_embed' and 'output_layer.linear' are supported."""
    stats = stats or {}
    for idx, (name, cfg) in enumerate(plan.items()):
        if cfg is None:
            continue
        if cfg.w.fmt == "none" and cfg.a.fmt == "none" and cfg.transform == "none":
            continue
        if name == "vocab_embed":
            new = QEmbedSim(model.vocab_embed, cfg, stats.get(name), seed=seed + idx)
        else:
            lin = get_module(model, name)
            new = QLinearSim(lin.weight, lin.bias, cfg, stats.get(name), seed=seed + idx)
        set_module(model, name, new)
    return model


def model_size_bytes(model, plan: dict, base_bits=16):
    """Storage size (bytes) of the weights of the ORIGINAL model under a quantisation plan.

    Parameters not covered by the plan are counted at `base_bits` (16 = BF16 deployment;
    the official checkpoint is FP32 = 32 bits).
    """
    quantized = {}
    for name, cfg in (plan or {}).items():
        if cfg is None or cfg.w.fmt == "none":
            continue
        if name == "vocab_embed":
            quantized["vocab_embed.embedding"] = (cfg, model.vocab_embed.embedding.shape[0])
        else:
            w = get_module(model, name).weight
            quantized[name + ".weight"] = (cfg, w.shape[1])
    bits = 0.0
    for n, p in model.named_parameters():
        if n in quantized:
            cfg, K = quantized[n]
            N = p.numel() // K
            kq = K - cfg.keep_k
            bits += N * kq * cfg.w.storage_bits(kq) + N * cfg.keep_k * 16
            if cfg.transform in ("smooth", "awq"):
                bits += K * 16
        else:
            bits += p.numel() * base_bits
    return bits / 8
