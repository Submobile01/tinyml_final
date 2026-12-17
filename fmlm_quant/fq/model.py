"""Port of the official FMLM DiT backbone (models/dit.py), without flash-attn.

Parameter names match the official checkpoint exactly, so the Hugging Face
`model.safetensors` loads with strict=True. Numerics follow the official
inference path:
  * vocab embedding (B,L,V) @ (V,d) in FP32 (TF32 matmul, as in the official eval),
  * time-embedding MLPs in FP32,
  * transformer blocks + output layer under BF16 autocast, residual stream FP32,
  * attention = flash-attn semantics with logit soft-capping (softcap=50):
    QK^T accumulated in FP32, soft-cap + softmax in FP32, P (BF16) @ V.
"""
import math

import einops
import torch
import torch.nn as nn
import torch.nn.functional as F


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class Rotary(nn.Module):
    def __init__(self, dim, base=10_000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None

    def forward(self, x, seq_dim=1):
        seq_len = x.shape[seq_dim]
        if (seq_len != self.seq_len_cached or self.cos_cached is None
                or self.cos_cached.device != x.device):
            self.seq_len_cached = seq_len
            t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
            freqs = torch.einsum("i,j->ij", t, self.inv_freq.clone())
            emb = torch.cat((freqs, freqs), dim=-1).to(x.device)
            self.cos_cached = emb.cos()[None, :, None, None, :].repeat(1, 1, 3, 1, 1)
            self.sin_cached = emb.sin()[None, :, None, None, :].repeat(1, 1, 3, 1, 1)
            self.cos_cached[:, :, 2, :, :].fill_(1.)
            self.sin_cached[:, :, 2, :, :].fill_(0.)
        return self.cos_cached, self.sin_cached


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_qk(qkv, cos, sin):
    """Equivalent of flash_attn.layers.rotary.apply_rotary_emb_qkv_ (non-interleaved).

    cos/sin are first cast to qkv.dtype (as the official code does), the rotation is
    computed in FP32 and written back in qkv.dtype. v is left unchanged.
    """
    dt = qkv.dtype
    half = cos.shape[-1] // 2
    c = cos[0, :, 0, 0, :half].to(dt).float()
    s = sin[0, :, 0, 0, :half].to(dt).float()
    c = torch.cat([c, c], dim=-1)[None, :, None, :]  # (1, S, 1, D)
    s = torch.cat([s, s], dim=-1)[None, :, None, :]
    q, k, v = qkv.unbind(dim=2)  # (B, S, H, D)
    qf, kf = q.float(), k.float()
    q = (qf * c + rotate_half(qf) * s).to(dt)
    k = (kf * c + rotate_half(kf) * s).to(dt)
    return q, k, v


def softcap_attention(q, k, v, softcap=50.0, q_chunk=256):
    """Non-causal attention with tanh logit soft-capping, flash-attn numerics.

    q, k, v: (B, S, H, D). Returns (B, S, H, D) in v.dtype.
    """
    B, S, H, D = q.shape
    scale = 1.0 / math.sqrt(D)
    qh = q.permute(0, 2, 1, 3)
    kt = k.permute(0, 2, 3, 1).float()          # (B, H, D, S)
    vh = v.permute(0, 2, 1, 3)
    out = torch.empty((B, H, S, D), device=q.device, dtype=v.dtype)
    with torch.autocast(device_type=q.device.type, enabled=False):
        for s0 in range(0, S, q_chunk):
            qs = qh[:, :, s0:s0 + q_chunk].float()
            scores = torch.matmul(qs, kt) * scale
            if softcap > 0:
                scores = softcap * torch.tanh(scores / softcap)
            p = torch.softmax(scores, dim=-1)
            out[:, :, s0:s0 + q_chunk] = torch.matmul(p.to(v.dtype), vh)
    return out.permute(0, 2, 1, 3)


ATTN_BACKEND = "custom"      # "custom" (exact flash-attn emulation) or "flex" (compiled FlexAttention)
_FLEX = None


def set_attn_backend(name):
    global ATTN_BACKEND
    assert name in ("custom", "flex")
    ATTN_BACKEND = name


def _softcap50(score, b, h, q_idx, kv_idx):
    return 50.0 * torch.tanh(score / 50.0)


def flex_softcap_attention(q, k, v):
    """Fused (FlexAttention) soft-capped attention; needs torch.compile (Triton)."""
    global _FLEX
    if _FLEX is None:
        from torch.nn.attention.flex_attention import flex_attention
        _FLEX = torch.compile(flex_attention, dynamic=False)
    o = _FLEX(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), score_mod=_softcap50)
    return o.transpose(1, 2)


class LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones([dim]))
        self.dim = dim

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = F.layer_norm(x.float(), [self.dim])
        return x * self.weight[None, None, :]


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True))
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(-math.log(max_period)
                          * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
                          / half)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        return self.mlp(self.timestep_embedding(t, self.frequency_embedding_size))


class DDiTBlock(nn.Module):
    def __init__(self, dim, n_heads, cond_dim, mlp_ratio=4):
        super().__init__()
        self.n_heads = n_heads
        self.softcap = 50
        self.norm1 = LayerNorm(dim)
        self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.norm2 = LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim, bias=True),
            nn.GELU(approximate='tanh'),
            nn.Linear(mlp_ratio * dim, dim, bias=True))
        self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim)

    def forward(self, x, rotary_cos_sin, c):
        x_skip = x
        x = self.norm1(x)
        (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp,
         gate_mlp) = self.adaLN_modulation(c)[:, None].chunk(6, dim=2)
        x = modulate(x, shift_msa, scale_msa)
        qkv = self.attn_qkv(x)
        qkv = einops.rearrange(qkv, 'b s (three h d) -> b s three h d', three=3, h=self.n_heads)
        cos, sin = rotary_cos_sin
        q, k, v = apply_rotary_qk(qkv, cos, sin)
        if ATTN_BACKEND == "flex":
            x = flex_softcap_attention(q, k, v)
        else:
            x = softcap_attention(q, k, v, softcap=self.softcap)
        x = einops.rearrange(x, 'b s h d -> b s (h d)')
        x = x_skip + gate_msa * self.attn_out(x)
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class EmbeddingLayer(nn.Module):
    """x (B, L, V) continuous input  ->  x @ E  with E of shape (V, d), FP32."""

    def __init__(self, dim, vocab_dim):
        super().__init__()
        self.embedding = nn.Parameter(torch.empty((vocab_dim, dim)))

    def forward(self, x):
        if x.ndim == 2:
            return self.embedding[x]
        return torch.einsum("blv,ve->ble", x.float(), self.embedding.float()).to(x.dtype)


class DDiTFinalLayer(nn.Module):
    def __init__(self, hidden_size, out_channels, cond_dim):
        super().__init__()
        self.norm_final = LayerNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)
        self.adaLN_modulation = nn.Linear(cond_dim, 2 * hidden_size, bias=True)

    def pre_linear(self, x, c):
        x = self.norm_final(x)
        shift, scale = self.adaLN_modulation(c)[:, None].chunk(2, dim=2)
        return modulate(x, shift, scale)

    def forward(self, x, c):
        return self.linear(self.pre_linear(x, c))


class DIT(nn.Module):
    def __init__(self, vocab_size, hidden_size=768, cond_dim=128, n_blocks=12, n_heads=12):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.vocab_embed = EmbeddingLayer(hidden_size, vocab_size)
        self.sigma_map = TimestepEmbedder(cond_dim)
        self.sigma_map_prime = TimestepEmbedder(cond_dim)
        self.rotary_emb = Rotary(hidden_size // n_heads)
        self.blocks = nn.ModuleList([DDiTBlock(hidden_size, n_heads, cond_dim)
                                     for _ in range(n_blocks)])
        self.output_layer = DDiTFinalLayer(hidden_size, vocab_size, cond_dim)

    def cond(self, sigma, sigma_prime=None):
        t_emb = self.sigma_map(sigma)
        if sigma_prime is not None:
            t_emb = t_emb + self.sigma_map_prime(sigma_prime)
        return F.silu(t_emb)

    def trunk(self, x_emb, t_cond):
        """Blocks + final norm/modulation. Returns the (B, L, d) input of the output linear."""
        rotary = self.rotary_emb(x_emb)
        with torch.autocast(device_type=x_emb.device.type, dtype=torch.bfloat16):
            for blk in self.blocks:
                x_emb = blk(x_emb, rotary, t_cond)
            h = self.output_layer.pre_linear(x_emb, t_cond)
        return h

    def head(self, h):
        """Output projection (d -> V), BF16 like the official autocast path."""
        with torch.autocast(device_type=h.device.type, dtype=torch.bfloat16):
            return self.output_layer.linear(h)

    def forward(self, x, sigma, sigma_prime=None):
        x = self.vocab_embed(x)
        t_cond = self.cond(sigma, sigma_prime)
        return self.head(self.trunk(x, t_cond))


def load_fmlm(model_dir, device="cuda"):
    """Load david3684/FMLM-B-OWT (model.safetensors + config.json)."""
    import json
    import pathlib

    from safetensors.torch import load_file

    model_dir = pathlib.Path(model_dir)
    sd = load_file(str(model_dir / "model.safetensors"))
    vocab, hidden = sd["vocab_embed.embedding"].shape
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    mcfg = cfg.get("config", cfg).get("model", {}) if isinstance(cfg, dict) else {}
    n_blocks = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    cond_dim = sd["sigma_map.mlp.2.weight"].shape[0]
    n_heads = int(mcfg.get("n_heads", 12))
    model = DIT(vocab, hidden, cond_dim, n_blocks, n_heads)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        raise RuntimeError(f"state_dict missing keys: {missing}")
    if unexpected:
        print(f"[load_fmlm] ignoring unused checkpoint keys: {unexpected}", flush=True)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
