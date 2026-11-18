"""Real low-precision GEMM kernels available in PyTorch on this GPU, plus quantisers that
produce their inputs. Every function returns BF16 outputs of x @ W^T (+ bias)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0


def round_up(x, m):
    return (x + m - 1) // m * m


# ---------------------------------------------------------------- FP8 (E4M3) W8A8 -----
def quant_fp8_rowwise(x):
    """Per-row dynamic FP8 quantisation. x (M, K) -> (x_fp8, scale (M,1) fp32)."""
    amax = x.abs().amax(-1, keepdim=True).float().clamp(min=1e-12)
    scale = amax / FP8_MAX
    xq = (x.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    return xq, scale


class FP8Linear(nn.Module):
    """W8A8 FP8 (E4M3) linear on torch._scaled_mm.

    mode="tensor": one dynamic scale for the activation tensor and one for the weight
                   (the scaling cuBLASLt supports natively on sm_120) - no epilogue.
    mode="row":    per-token activation / per-output-channel weight scales, applied in an
                   in-place BF16 epilogue (cuBLASLt row-wise scaling is unavailable here).
    """

    def __init__(self, weight, bias=None, mode="tensor"):
        super().__init__()
        W = weight.detach().float()
        self.N, self.K = W.shape
        self.Kp = round_up(self.K, 16)
        self.Np = round_up(self.N, 16)
        Wp = F.pad(W, (0, self.Kp - self.K, 0, self.Np - self.N))
        self.mode = mode
        if mode == "row":
            wq, ws = quant_fp8_rowwise(Wp)
            self.register_buffer("ws_row", ws.reshape(1, -1).to(torch.bfloat16).contiguous())
            ws_t = torch.ones((), dtype=torch.float32, device=W.device)
        else:
            ws_t = (Wp.abs().amax() / FP8_MAX).clamp(min=1e-12).float()
            wq = (Wp / ws_t).clamp(-FP8_MAX, FP8_MAX).to(FP8)
        self.register_buffer("wq", wq.contiguous())                 # (Np, Kp) row-major
        self.register_buffer("ws", ws_t.reshape(()).contiguous())
        self.register_buffer("one", torch.ones((), dtype=torch.float32, device=W.device))
        self.bias = None if bias is None else nn.Parameter(
            F.pad(bias.detach().to(torch.bfloat16), (0, self.Np - self.N)), requires_grad=False)

    def forward(self, x):
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        if self.Kp != self.K:
            x2 = F.pad(x2, (0, self.Kp - self.K))
        if self.mode == "row":
            xq, xs = quant_fp8_rowwise(x2)
            y = torch._scaled_mm(xq, self.wq.t(), scale_a=self.one, scale_b=self.one,
                                 out_dtype=torch.bfloat16)
            y.mul_(xs.to(torch.bfloat16)).mul_(self.ws_row)
        else:
            xs = (x2.abs().amax().float() / FP8_MAX).clamp(min=1e-12)
            xq = (x2 / xs).clamp(-FP8_MAX, FP8_MAX).to(FP8)
            y = torch._scaled_mm(xq, self.wq.t(), scale_a=xs, scale_b=self.ws,
                                 out_dtype=torch.bfloat16)
        if self.bias is not None:
            y.add_(self.bias)
        if self.Np != self.N:
            y = y[:, :self.N]
        return y.reshape(*shp[:-1], self.N)


# ---------------------------------------------------------------- INT8 W8A8 -----------
def quant_int8_rowwise(x):
    amax = x.abs().amax(-1, keepdim=True).float().clamp(min=1e-12)
    scale = amax / 127.0
    xq = torch.round(x.float() / scale).clamp(-127, 127).to(torch.int8)
    return xq, scale


class Int8Linear(nn.Module):
    """W8A8 INT8 (SmoothQuant-style kernel path): torch._int_mm + FP32 rescale."""

    def __init__(self, weight, bias=None, smooth=None):
        super().__init__()
        W = weight.detach().float()
        if smooth is not None:
            W = W * smooth[None, :]
        self.N, self.K = W.shape
        self.Kp = round_up(self.K, 8)
        self.Np = round_up(self.N, 8)
        Wp = F.pad(W, (0, self.Kp - self.K, 0, self.Np - self.N))
        wq, ws = quant_int8_rowwise(Wp)
        self.register_buffer("wqt", wq.t().contiguous())            # (Kp, Np)
        self.register_buffer("ws", ws.reshape(1, -1).contiguous())
        self.register_buffer("smooth", None if smooth is None else smooth.float())
        self.bias = None if bias is None else nn.Parameter(
            F.pad(bias.detach().float(), (0, self.Np - self.N)), requires_grad=False)

    def forward(self, x):
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        if self.smooth is not None:
            x2 = x2.float() / self.smooth
        if self.Kp != self.K:
            x2 = F.pad(x2, (0, self.Kp - self.K))
        xq, xs = quant_int8_rowwise(x2)
        acc = torch._int_mm(xq, self.wqt)
        y = acc.float() * xs * self.ws
        if self.bias is not None:
            y = y + self.bias
        y = y.to(torch.bfloat16)
        if self.Np != self.N:
            y = y[:, :self.N]
        return y.reshape(*shp[:-1], self.N)


class BF16Linear(nn.Module):
    """Plain BF16 weights (the optimised BF16 baseline: no per-call FP32->BF16 casts)."""

    def __init__(self, weight, bias=None):
        super().__init__()
        self.register_buffer("w", weight.detach().to(torch.bfloat16).contiguous())
        self.bias = None if bias is None else nn.Parameter(bias.detach().to(torch.bfloat16),
                                                           requires_grad=False)
        self.N, self.K = self.w.shape

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return F.linear(x.to(torch.bfloat16), self.w, self.bias)


class LowpEmbed(nn.Module):
    """Vocab embedding x (B, L, V) @ E (V, d) through a low-precision linear (W = E^T)."""

    def __init__(self, emb_layer, kind):
        super().__init__()
        E = emb_layer.embedding.detach()
        Wt = E.T.contiguous()
        self.kind = kind
        if kind in ("fp8", "fp8row"):
            self.lin = FP8Linear(Wt, None, mode="row" if kind == "fp8row" else "tensor")
            sc = self.lin.ws_row.float().reshape(-1, 1) if kind == "fp8row" else self.lin.ws.float()
            deq = (self.lin.wq.float() * sc)[:Wt.shape[0], :Wt.shape[1]]
        elif kind == "int8":
            self.lin = Int8Linear(Wt, None)
            deq = (self.lin.wqt.t().float() * self.lin.ws.reshape(-1, 1))[:Wt.shape[0], :Wt.shape[1]]
        elif kind in ("nvfp4", "nvfp4t"):
            from .nvfp4 import NVFP4Linear, NVFP4LinearT
            from .quant import QSpec, fake_quant
            self.lin = NVFP4Linear(Wt, None) if kind == "nvfp4" else NVFP4LinearT(Wt, None)
            Wp = F.pad(Wt.float(), (0, self.lin.Kp - Wt.shape[1], 0, self.lin.Np - Wt.shape[0]))
            deq = fake_quant(Wp, QSpec("nvfp4"))[:Wt.shape[0], :Wt.shape[1]]
        else:
            self.lin = BF16Linear(Wt, None)
            deq = self.lin.w.float()
        E = deq.T.double()                                          # (V, d) dequantised
        self.register_buffer("gram", (E.T @ E).contiguous())        # (d, d) for the noise factor
        self.vocab, self.dim = E.shape

    def forward(self, x):
        return self.lin(x).float()


# ---------------------------------------------------------------- probes -------------
def probe(device="cuda"):
    """Which low-precision GEMMs work on this GPU/PyTorch build? Returns a dict."""
    res = {}
    M, K, N = 4096, 768, 2304
    a = torch.randn(M, K, device=device)
    b = torch.randn(N, K, device=device)
    ref = (a @ b.t()).float()

    def rel(y):
        return float(((y.float() - ref).norm() / ref.norm()).item())

    try:
        y = FP8Linear(b, None, mode="row")(a)
        res["fp8_row_epilogue"] = f"ok rel_err={rel(y):.4f}"
    except Exception as e:
        res["fp8_row_epilogue"] = f"FAIL {type(e).__name__}: {str(e)[:200]}"
    try:
        y = FP8Linear(b, None, mode="tensor")(a)
        res["fp8_tensorwise"] = f"ok rel_err={rel(y):.4f}"
    except Exception as e:
        res["fp8_tensorwise"] = f"FAIL {type(e).__name__}: {str(e)[:200]}"
    try:
        y = Int8Linear(b, None)(a)
        res["int8"] = f"ok rel_err={rel(y):.4f}"
    except Exception as e:
        res["int8"] = f"FAIL {type(e).__name__}: {str(e)[:200]}"
    # NVFP4 / MXFP4 block-scaled GEMM (needs float4 dtype + cuBLASLt support)
    for name, sdt, blk in (("nvfp4", FP8, 16), ("mxfp4", getattr(torch, "float8_e8m0fnu", None), 32)):
        try:
            f4 = getattr(torch, "float4_e2m1fn_x2")
            a4 = torch.randint(0, 255, (M, K // 2), dtype=torch.uint8, device=device).view(f4)
            b4 = torch.randint(0, 255, (N, K // 2), dtype=torch.uint8, device=device).view(f4)
            sa = torch.ones(round_up(M, 128) * round_up(K // blk, 4), device=device).to(sdt)
            sb = torch.ones(round_up(N, 128) * round_up(K // blk, 4), device=device).to(sdt)
            y = torch._scaled_mm(a4, b4.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
            torch.cuda.synchronize()
            res[name] = f"ok shape={tuple(y.shape)}"
        except Exception as e:
            res[name] = f"FAIL {type(e).__name__}: {str(e)[:200]}"
    return res


@torch.no_grad()
def gemm_bench(device="cuda", M=16384, iters=30):
    """TFLOPS of BF16 / FP8 / INT8 linears at FMLM shapes (M tokens)."""
    shapes = {"qkv": (768, 2304), "attn_out": (768, 768), "mlp_up": (768, 3072),
              "mlp_down": (3072, 768), "head": (768, 50258), "embed(D@E)": (50258, 768)}
    out = {}
    for name, (K, N) in shapes.items():
        Mx = M if name != "embed(D@E)" else M // 8
        x = torch.randn(Mx, K, device=device, dtype=torch.bfloat16)
        W = torch.randn(N, K, device=device) * 0.02
        row = {}
        mods = [("bf16", BF16Linear(W)), ("fp8_tensor", FP8Linear(W, mode="tensor")),
                ("fp8_row", FP8Linear(W, mode="row")), ("int8", Int8Linear(W))]
        try:
            from .nvfp4 import NVFP4Linear
            mods.append(("nvfp4", NVFP4Linear(W)))
        except Exception as e:  # pragma: no cover
            row["nvfp4"] = f"FAIL {e!r}"
        for kind, mod in mods:
            try:
                for _ in range(3):
                    mod(x)
                torch.cuda.synchronize()
                st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                st.record()
                for _ in range(iters):
                    mod(x)
                en.record()
                torch.cuda.synchronize()
                ms = st.elapsed_time(en) / iters
                row[kind] = dict(ms=round(ms, 4), tflops=round(2 * Mx * K * N / ms / 1e9, 1))
            except Exception as e:
                row[kind] = f"FAIL {type(e).__name__}: {str(e)[:120]}"
        out[name] = row
    return out
