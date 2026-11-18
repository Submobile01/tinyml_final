"""GPTQ (Frantar et al., 2022) on the NVFP4 grid.

Round-to-nearest (RTN) quantises every weight independently. GPTQ quantises one input column
at a time and pushes each column's rounding error onto the columns not yet quantised, weighted
by the inverse Hessian H = X^T X of the layer's calibration inputs, so the layer *output* error
||X W^T - X Q^T|| is minimised rather than the weight error.

NVFP4 specifics: blocks of 16 consecutive input channels share one E4M3 scale per output row;
a per-tensor FP32 scale g keeps those block scales in E4M3 range. A block's scale is fixed when
GPTQ reaches the block's first column, from the (already error-updated) weights of that block.
The result lies exactly on the NVFP4 grid, so the real FP4 kernel reproduces it bit for bit.
"""
import torch

from .quant import round_fp4

FP8 = torch.float8_e4m3fn


def _e4m3(x):
    return x.clamp(min=2.0 ** -9, max=448.0).to(FP8).float()


@torch.no_grad()
def gptq_nvfp4(W, X, damp=0.01, blocksize=128):
    """W (N, K) weights, X (n, K) calibration inputs (H = X^T X / n)."""
    X = X.to(W.device).float()
    return gptq_nvfp4_H(W, X.T @ X / X.shape[0], damp=damp, blocksize=blocksize)


@torch.no_grad()
def gptq_nvfp4_H(W, H, damp=0.01, blocksize=128):
    """W (N, K) weights, H (K, K) second moment of the layer inputs.

    Returns Q (N, K) fp32 dequantised weights on the NVFP4 grid, block scales bs (N, K//16)
    (E4M3-representable values, fp32), per-tensor scale g (0-d fp32)."""
    W = W.detach().float().clone()
    N, K = W.shape
    assert K % 16 == 0 and blocksize % 16 == 0
    H = H.to(W.device).float().clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    g = (W.abs().amax() / (448.0 * 6.0)).clamp(min=1e-12)
    H += damp * torch.mean(torch.diag(H)) * torch.eye(K, device=W.device)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    BS = torch.zeros((N, K // 16), device=W.device)
    for i1 in range(0, K, blocksize):
        i2 = min(i1 + blocksize, K)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        E1 = torch.zeros_like(W1)
        Hi = Hinv[i1:i2, i1:i2]
        step = None
        for i in range(i2 - i1):
            if i % 16 == 0:
                bs = _e4m3(W1[:, i:i + 16].abs().amax(1) / 6.0 / g)
                BS[:, (i1 + i) // 16] = bs
                step = bs * g
            w = W1[:, i]
            q = round_fp4(w / step) * step
            Q1[:, i] = q
            err = (w - q) / Hi[i, i]
            W1[:, i:] -= err[:, None] * Hi[i, i:][None, :]
            E1[:, i] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return Q, BS, g


@torch.no_grad()
def rtn_nvfp4(W):
    """Plain round-to-nearest with the same two-level scales (for comparison)."""
    W = W.detach().float()
    N, K = W.shape
    g = (W.abs().amax() / (448.0 * 6.0)).clamp(min=1e-12)
    b = W.reshape(N, K // 16, 16)
    bs = _e4m3(b.abs().amax(-1) / 6.0 / g)
    Q = (round_fp4(b / (bs[..., None] * g)) * bs[..., None] * g).reshape(N, K)
    return Q, bs, g


def output_error(W, Q, X):
    """Relative output error ||X W^T - X Q^T|| / ||X W^T|| on calibration inputs."""
    X = X.to(W.device).float()
    ref = X @ W.float().T
    return float(((X @ Q.float().T - ref).norm() / ref.norm()).item())


@torch.no_grad()
def gptq_layers(model, names, stats, damp=0.01, holdout=0.25, log=None):
    """GPTQ for each named nn.Linear of an *unquantised* model, using the calibration sample
    stored in `stats[name].sample`. A held-out part of the sample (not used to build H) measures
    the output error of RTN vs GPTQ, to check that GPTQ generalises rather than over-fits.
    Returns {name: (Q, bs, g)} and a per-layer error report."""
    from .quant import get_module
    out, report = {}, []
    for n in names:
        lin = get_module(model, n)
        X = stats[n].sample
        gen = torch.Generator().manual_seed(0)
        perm = torch.randperm(X.shape[0], generator=gen)
        n_hold = int(X.shape[0] * holdout)
        Xh, Xc = X[perm[:n_hold]], X[perm[n_hold:]]
        W = lin.weight
        Q, bs, g = gptq_nvfp4(W, Xc, damp=damp)
        Qr, _, _ = rtn_nvfp4(W)
        e_g, e_r = output_error(W, Q, Xh), output_error(W, Qr, Xh)
        report.append(dict(name=n, calib_rows=int(Xc.shape[0]), heldout_rows=int(n_hold),
                           rtn_rel_err=round(e_r, 5), gptq_rel_err=round(e_g, 5),
                           reduction=round(1 - e_g / e_r, 4)))
        if log:
            log(f"[gptq] {n:28s} held-out rel. output error RTN {e_r:.4f} -> GPTQ {e_g:.4f}")
        out[n] = (Q, bs, g)
    return out, report


@torch.no_grad()
def collect_hessians(sampler, names, n_samples=32, steps_list=(1, 2, 4), seed=777, batch=8):
    """H = E[x x^T] of each named linear's input over *every* token of n_samples sampling
    trajectories per step count (~230k tokens per layer), accumulated in FP32 (no TF32).
    A layer with K = 3072 inputs needs far more than the 4096 stored calibration rows."""
    from .quant import get_module
    Hs, cnt, handles = {}, {}, []

    def hook(name):
        def fn(mod, inputs):
            x2 = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()
            if name not in Hs:
                Hs[name] = torch.zeros(x2.shape[1], x2.shape[1], device=x2.device)
                cnt[name] = 0
            Hs[name].addmm_(x2.T, x2)
            cnt[name] += x2.shape[0]
        return fn

    for n in names:
        handles.append(get_module(sampler.model, n).register_forward_pre_hook(hook(n)))
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for steps in steps_list:
            g = torch.Generator(device=sampler.device).manual_seed(seed + steps)
            for _ in range(max(1, n_samples // batch)):
                sampler.sample_fast(batch, steps, gamma=1.0, generator=g)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        for h in handles:
            h.remove()
    return {n: Hs[n] / cnt[n] for n in Hs}, cnt


@torch.no_grad()
def gptq_select(model, names, Hs, val_stats, damps=(0.01, 0.1), log=None):
    """Per layer, choose between RTN and GPTQ (each damping) by the relative output error on
    held-out inputs (the stored calibration rows, drawn with a different seed than H)."""
    from .quant import get_module
    out, report = {}, []
    for n in names:
        W = get_module(model, n).weight
        Xv = val_stats[n].sample
        cands = {"RTN": rtn_nvfp4(W)}
        for d in damps:
            cands[f"GPTQ(damp={d:g})"] = gptq_nvfp4_H(W, Hs[n], damp=d)
        errs = {k: output_error(W, v[0], Xv) for k, v in cands.items()}
        best = min(errs, key=errs.get)
        out[n] = cands[best]
        e_r, e_b = errs["RTN"], errs[best]
        report.append(dict(name=n, chosen=best, rtn_rel_err=round(e_r, 5), gptq_rel_err=round(e_b, 5),
                           reduction=round(1 - e_b / e_r, 4),
                           all_errs={k: round(v, 5) for k, v in errs.items()}))
        if log:
            log(f"[gptq] {n:28s} held-out rel. output error RTN {e_r:.4f} -> {best} {e_b:.4f}")
    return out, report
