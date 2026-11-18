"""Real NVFP4 (W4A4) GEMM via torch._scaled_mm block-scaled FP4 (Blackwell).

NVFP4: E2M1 values packed two per byte, one E4M3 scale per 16 contiguous K elements.
Scales are passed in the swizzled 'blocked' layout expected by cuBLASLt.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

FP8 = torch.float8_e4m3fn
_MIDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def round_up(x, m):
    return (x + m - 1) // m * m


def to_blocked(scales):
    """(rows, cols) scale matrix -> flattened blocked layout (128x4 tiles)."""
    rows, cols = scales.shape
    nr, nc = round_up(rows, 128) // 128, round_up(cols, 4) // 4
    padded = scales
    if (nr * 128, nc * 4) != (rows, cols):
        padded = torch.zeros((nr * 128, nc * 4), device=scales.device, dtype=scales.dtype)
        padded[:rows, :cols] = scales
    blocks = padded.view(nr, 128, nc, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten()


def _nvfp4_codes(xf, g):
    """Arithmetic part of NVFP4 quantisation (compile-friendly).
    xf (M, K) fp32, g scalar fp32 -> packed uint8 (M, K//2), block scales E4M3 (M, K//16)."""
    M, K = xf.shape
    xb = xf.reshape(M, K // 16, 16)
    amax = xb.abs().amax(-1, keepdim=True)
    bs = (amax / 6.0 / g).clamp(min=2.0 ** -9, max=448.0).to(FP8)
    y = xb / (bs.float() * g)
    a = y.abs().clamp(max=6.0)
    idx = ((a > 0.25).to(torch.uint8) + (a > 0.75).to(torch.uint8) + (a > 1.25).to(torch.uint8)
           + (a > 1.75).to(torch.uint8) + (a > 2.5).to(torch.uint8) + (a > 3.5).to(torch.uint8)
           + (a > 5.0).to(torch.uint8))                                     # 0..7 (same as bucketize)
    code = (idx | ((y < 0).to(torch.uint8) << 3)).reshape(M, K)
    packed = code[:, 0::2] | (code[:, 1::2] << 4)
    return packed, bs.reshape(M, K // 16)


_CODES_FN = _nvfp4_codes


def set_compiled_quant(on: bool):
    """Use a torch.compile'd (fused Triton) version of the activation quantiser."""
    global _CODES_FN
    _CODES_FN = torch.compile(_nvfp4_codes, dynamic=False) if on else _nvfp4_codes


def quant_nvfp4(x, g=None):
    """Two-level NVFP4: per-tensor FP32 scale g (dynamic if None) + E4M3 scale per 16 elements.

    x (M, K), K % 16 == 0 -> (packed (M, K//2) float4_e2m1fn_x2, blocked E4M3 scales, g).
    The true value of an element is  fp4 * block_scale * g.
    """
    xf = x.float()
    if g is None:
        g = (xf.abs().amax() / (448.0 * 6.0)).clamp(min=1e-12)
    fn = _CODES_FN if xf.is_cuda else _nvfp4_codes      # weights are packed on CPU, eagerly
    packed, bs = fn(xf, g)
    return packed.contiguous().view(torch.float4_e2m1fn_x2), to_blocked(bs), g


def pack_nvfp4_given(W, bs, g):
    """W (N, K) whose values lie on the NVFP4 grid defined by block scales bs (N, K//16; E4M3
    values) and the per-tensor scale g -> (packed float4 (N, K//2), blocked scales, g)."""
    N, K = W.shape
    bsf = bs.float()
    g = torch.as_tensor(g, dtype=torch.float32, device=W.device)
    y = W.float().reshape(N, K // 16, 16) / (bsf[..., None] * g)
    a = y.abs().clamp(max=6.0)
    idx = sum((a > m).to(torch.uint8) for m in _MIDS)
    code = (idx | ((y < 0).to(torch.uint8) << 3)).reshape(N, K)
    packed = code[:, 0::2] | (code[:, 1::2] << 4)
    return packed.contiguous().view(torch.float4_e2m1fn_x2), to_blocked(bsf.to(FP8)), g


def _pack_weight(Wp, given, Np, Kp):
    if given is None:
        return quant_nvfp4(Wp)
    bs, g = given
    bs = bs.float().to(Wp.device)
    bsp = F.pad(bs, (0, Kp // 16 - bs.shape[1], 0, Np - bs.shape[0]), value=1.0)
    return pack_nvfp4_given(Wp, bsp, g)


class NVFP4Linear(nn.Module):
    """W4A4 NVFP4 linear: weights packed offline, activations quantised per call; the two
    per-tensor FP32 scales are applied as one scalar epilogue multiply."""

    def __init__(self, weight, bias=None, given=None):
        super().__init__()
        W = weight.detach().float()
        self.N, self.K = W.shape
        self.Kp = round_up(self.K, 32)
        self.Np = round_up(self.N, 16)
        Wp = F.pad(W, (0, self.Kp - self.K, 0, self.Np - self.N))
        wq, ws, wg = _pack_weight(Wp, given, self.Np, self.Kp)
        self.register_buffer("wq", wq)            # (Np, Kp//2)
        self.register_buffer("ws", ws)
        self.register_buffer("wg", wg.reshape(()).float())
        self.bias = None if bias is None else nn.Parameter(
            F.pad(bias.detach().to(torch.bfloat16), (0, self.Np - self.N)), requires_grad=False)

    @torch.compiler.disable
    def forward(self, x):
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        if self.Kp != self.K:
            x2 = F.pad(x2, (0, self.Kp - self.K))
        xq, xs, xg = quant_nvfp4(x2)
        y = torch._scaled_mm(xq, self.wq.t(), scale_a=xs, scale_b=self.ws, out_dtype=torch.bfloat16)
        y.mul_((xg * self.wg).to(torch.bfloat16))
        if self.bias is not None:
            y.add_(self.bias)
        if self.Np != self.N:
            y = y[:, :self.N]
        return y.reshape(*shp[:-1], self.N)


def nvfp4_reference(x, W):
    """Dequantised reference of exactly the same NVFP4 math (for correctness checks)."""
    def deq(t):
        M, K = t.shape
        tf = t.float()
        g = (tf.abs().amax() / (448.0 * 6.0)).clamp(min=1e-12)
        tb = tf.reshape(M, K // 16, 16)
        amax = tb.abs().amax(-1, keepdim=True)
        bs = (amax / 6.0 / g).clamp(min=2.0 ** -9, max=448.0).to(FP8).float()
        y = tb / (bs * g)
        grid = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), device=t.device)
        mids = torch.tensor(_MIDS, device=t.device)
        q = torch.sign(y) * grid[torch.bucketize(y.abs().clamp(max=6.0), mids)]
        return (q * bs * g).reshape(M, K)
    return deq(x) @ deq(W).T


# ---------------------------------------------------------------------------------------
# Traceable variant: no graph break. The FP4 GEMM is wrapped in a custom op (opaque to
# Inductor, so it never has to handle the float4 dtype), while the activation quantiser,
# the scale swizzle and the epilogue are ordinary tensor code that torch.compile fuses
# with the neighbouring LayerNorm / modulation / GELU / residual kernels.
@torch.library.custom_op("fq::nvfp4_mm", mutates_args=())
def nvfp4_mm(xq: torch.Tensor, xs: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
    """xq (M, K/2) uint8 packed E2M1 + blocked E4M3 scales xs; wq (N, K/2) uint8 + ws.
    Returns the unscaled BF16 product (M, N)."""
    f4 = torch.float4_e2m1fn_x2
    return torch._scaled_mm(xq.view(f4), wq.view(f4).t(), scale_a=xs, scale_b=ws,
                            out_dtype=torch.bfloat16)


@nvfp4_mm.register_fake
def _nvfp4_mm_fake(xq, xs, wq, ws):
    return torch.empty((xq.shape[0], wq.shape[0]), dtype=torch.bfloat16, device=xq.device)


class NVFP4LinearT(nn.Module):
    """Same math as NVFP4Linear, written so torch.compile can trace through it.

    static_amax: optional calibrated |x| max -> fixed per-tensor activation scale (no
    global amax reduction per call); None -> dynamic per-tensor scale (as in simulation)."""

    def __init__(self, weight, bias=None, static_amax=None, given=None):
        super().__init__()
        W = weight.detach().float()
        self.N, self.K = W.shape
        self.Kp = round_up(self.K, 32)
        self.Np = round_up(self.N, 16)
        Wp = F.pad(W, (0, self.Kp - self.K, 0, self.Np - self.N))
        wq, ws, wg = _pack_weight(Wp, given, self.Np, self.Kp)   # packed eagerly (CPU is fine)
        self.register_buffer("wq", wq.view(torch.uint8).contiguous())
        self.register_buffer("ws", ws)
        self.register_buffer("wg", wg.reshape(()).float())
        xg = None if static_amax is None else torch.tensor(
            max(float(static_amax), 1e-6) * 4.0 / (448.0 * 6.0), dtype=torch.float32)
        self.register_buffer("xg", xg)                      # 4x head-room over calibration
        self.bias = None if bias is None else nn.Parameter(
            F.pad(bias.detach().to(torch.bfloat16), (0, self.Np - self.N)), requires_grad=False)

    def forward(self, x):
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        if self.Kp != self.K:
            x2 = F.pad(x2, (0, self.Kp - self.K))
        xf = x2.float()
        if self.xg is not None:
            g = self.xg
        else:
            g = (xf.abs().amax() / (448.0 * 6.0)).clamp(min=1e-12)
        packed, bs = _nvfp4_codes(xf, g)
        y = nvfp4_mm(packed, to_blocked(bs), self.wq, self.ws)
        y = (y.float() * (g * self.wg)).to(torch.bfloat16)
        if self.bias is not None:
            y = y + self.bias
        if self.Np != self.N:
            y = y[:, :self.N]
        return y.reshape(*shp[:-1], self.N)
