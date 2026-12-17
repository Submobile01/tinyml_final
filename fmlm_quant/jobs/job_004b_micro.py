"""Job 004b: GEMM micro-benchmarks at FMLM shapes.

For each linear shape: BF16, FP8 (tensor-wise), FP8 (row scales via epilogue), NVFP4 (W4A4),
INT8 - both the full layer (including on-the-fly activation quantisation) and the GEMM alone
(pre-quantised inputs), so we can see how much of the time is quantisation overhead.
Also checks NVFP4Linear against an exact dequantised reference on the GPU."""
import torch
import torch.nn.functional as F

from fq.common import log, save_json, setup_torch
from fq.kernels import FP8, FP8Linear, Int8Linear, BF16Linear, quant_int8_rowwise
from fq.nvfp4 import NVFP4Linear, nvfp4_reference, quant_nvfp4

setup_torch()
dev = "cuda"


def timeit(fn, iters=30):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        fn()
    en.record()
    torch.cuda.synchronize()
    return st.elapsed_time(en) / iters


# correctness of the real NVFP4 kernel
x = torch.randn(1024, 768, device=dev) * 2
W = torch.randn(2304, 768, device=dev) * 0.03
ref = nvfp4_reference(x, W)
y = NVFP4Linear(W)(x).float()
exact = (x @ W.T)
check = dict(nvfp4_kernel_vs_reference=float(((y - ref).norm() / ref.norm()).item()),
             nvfp4_vs_fp32=float(((y - exact).norm() / exact.norm()).item()),
             fp8t_vs_fp32=float(((FP8Linear(W, mode="tensor")(x).float() - exact).norm() / exact.norm()).item()),
             fp8row_vs_fp32=float(((FP8Linear(W, mode="row")(x).float() - exact).norm() / exact.norm()).item()))
log("correctness:", check)

shapes = {"qkv": (768, 2304), "attn_out": (768, 768), "mlp_up": (768, 3072),
          "mlp_down": (3072, 768), "head(1 chunk)": (768, 50258), "embed D@E (1 chunk)": (50258, 768)}
res = {}
for name, (K, N) in shapes.items():
    M = 16384 if "chunk" not in name else 2048
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    W = torch.randn(N, K, device=dev) * 0.02
    row = {}
    lin = {"bf16": BF16Linear(W), "fp8_tensor": FP8Linear(W, mode="tensor"),
           "fp8_row": FP8Linear(W, mode="row"), "nvfp4": NVFP4Linear(W), "int8": Int8Linear(W)}
    for k, m in lin.items():
        try:
            ms = timeit(lambda: m(x))
            row[k + "_full"] = round(ms, 4)
        except Exception as e:
            row[k + "_full"] = f"FAIL {e!r}"[:160]
    # GEMM only
    try:
        f = lin["fp8_tensor"]
        xp = F.pad(x, (0, f.Kp - K)) if f.Kp != K else x
        xq = (xp.float() / 4).to(FP8)
        one = torch.ones((), device=dev)
        row["fp8_gemm_only"] = round(timeit(lambda: torch._scaled_mm(
            xq, f.wq.t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16)), 4)
    except Exception as e:
        row["fp8_gemm_only"] = f"FAIL {e!r}"[:160]
    try:
        f = lin["nvfp4"]
        xp = F.pad(x, (0, f.Kp - K)) if f.Kp != K else x
        xq, xs, xg = quant_nvfp4(xp)
        row["nvfp4_gemm_only"] = round(timeit(lambda: torch._scaled_mm(
            xq, f.wq.t(), scale_a=xs, scale_b=f.ws, out_dtype=torch.bfloat16)), 4)
        row["nvfp4_actquant_only"] = round(timeit(lambda: quant_nvfp4(xp)), 4)
    except Exception as e:
        row["nvfp4_gemm_only"] = f"FAIL {e!r}"[:160]
    try:
        f = lin["int8"]
        xp = F.pad(x, (0, f.Kp - K)) if f.Kp != K else x
        xq, _ = quant_int8_rowwise(xp)
        row["int8_gemm_only"] = round(timeit(lambda: torch._int_mm(xq, f.wqt)), 4)
    except Exception as e:
        row["int8_gemm_only"] = f"FAIL {e!r}"[:160]
    flops = 2 * M * K * N
    row["bf16_tflops"] = round(flops / row["bf16_full"] / 1e9, 1) if isinstance(row.get("bf16_full"), float) else None
    for k in ("fp8_gemm_only", "nvfp4_gemm_only"):
        if isinstance(row.get(k), float):
            row[k.replace("_gemm_only", "_gemm_tflops")] = round(flops / row[k] / 1e9, 1)
    res[name] = row
    log(name, row)

try:
    import triton  # noqa: F401
    has_triton = True
except Exception:
    has_triton = False
save_json("micro.json", dict(check=check, timings_ms=res, triton=has_triton,
                             torch=torch.__version__))
log("MICRO_DONE")
