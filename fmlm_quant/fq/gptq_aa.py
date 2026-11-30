"""Activation-aware GPTQ on the NVFP4 grid. Extends fq/gptq.py; that file is left unchanged.

fq/gptq.py solves every layer independently on the inputs of the *unquantised* model. The
deployed layer sees something else: inputs that were produced by already-quantised upstream
layers and were then quantised to NVFP4 themselves. This file adds:

1. Sequential solve. Layers are solved in forward order and installed before the statistics of
   the next layer are collected. With X the full-precision input of a layer and Xq the input
   the quantised model actually feeds it, GPTQ uses the Hessian Htt = Xq^T Xq.
2. Error-minimising block scales. fq/gptq.py fixes each 16-element block scale from the block
   maximum. Here the scale is picked from a few smaller candidates by Hessian-weighted error;
   values beyond the grid saturate at 6.
3. Asymmetric target (asym=True; NOT recommended, kept as a documented negative result).
   Minimise  || Xq Q^T - X W^T ||^2  (reproduce the full-precision *output* from the quantised
   *input*). Its unconstrained minimiser is W* = W Cxq Htt^-1 with Cxq = X^T Xq, and for any Q
       || Xq Q^T - X W^T ||^2 = tr((Q - W*) Htt (Q - W*)^T) + const,
   so GPTQ run on W* with Hessian Htt minimises it. It gives the lowest layer error and the
   lowest KL, but W* is a regression from noisy inputs: its outputs are shrunk towards their
   mean. Layer after layer this pulls the logits towards frequent tokens; samples become less
   diverse (lower entropy) and Gen PPL drops for that reason alone. With asym=False the
   target stays W and candidates are selected by the error the weights cause (weight_error).

Everything stays on the plain NVFP4 grid (same kernels, same size as before).
"""
import torch

from .fold import add_bias
from .gptq import _e4m3, rtn_nvfp4
from .quant import get_module, round_fp4

SCALE_GRID = (1.0, 0.94, 0.88, 0.82, 0.76, 0.70, 0.64, 0.58, 0.52)


# --------------------------------------------------------------------------------------
# Block-scale search
# --------------------------------------------------------------------------------------
def _best_block_scale(blk, g, weight, scale_grid):
    """blk (N, 16) weights, weight (16,) per-column error weights. Returns E4M3 scales (N,)
    minimising sum_j weight_j (w_j - q_j)^2 over the candidates max|blk| / 6 / g * c."""
    base = blk.abs().amax(1) / 6.0 / g
    best_bs = _e4m3(base)
    if not scale_grid:
        return best_bs
    best_err = None
    for c in scale_grid:
        bs = _e4m3(base * c)
        step = (bs * g)[:, None]
        err = ((blk - round_fp4(blk / step) * step).pow(2) * weight[None, :]).sum(1)
        if best_err is None:
            best_bs, best_err = bs, err
        else:
            better = err < best_err
            best_bs = torch.where(better, bs, best_bs)
            best_err = torch.where(better, err, best_err)
    return best_bs


@torch.no_grad()
def rtn_nvfp4_mse(W, hdiag=None, scale_grid=SCALE_GRID):
    """Round-to-nearest with error-minimising block scales. `hdiag` (K,) optionally weights the
    columns (diagonal of the input second moment); default is plain weight MSE."""
    W = W.detach().float()
    N, K = W.shape
    assert K % 16 == 0
    g = (W.abs().amax() / (448.0 * 6.0)).clamp(min=1e-12)
    wts = torch.ones(K, device=W.device) if hdiag is None else hdiag.to(W.device).float()
    Q = torch.empty_like(W)
    BS = torch.empty((N, K // 16), device=W.device)
    for b in range(K // 16):
        sl = slice(16 * b, 16 * b + 16)
        bs = _best_block_scale(W[:, sl], g, wts[sl], scale_grid)
        step = (bs * g)[:, None]
        Q[:, sl] = round_fp4(W[:, sl] / step) * step
        BS[:, b] = bs
    return Q, BS, g


@torch.no_grad()
def gptq_nvfp4_H2(W, H, damp=0.01, blocksize=128, scale_grid=None):
    """fq.gptq.gptq_nvfp4_H plus an optional block-scale search. With scale_grid=None the
    result is bit-identical to the original. In the search, column j is weighted by
    1 / Hinv_chol[j, j]^2, the cost GPTQ itself assigns to a rounding error in that column."""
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
        hd = torch.diagonal(Hi)
        step = None
        for i in range(i2 - i1):
            if i % 16 == 0:
                bs = _best_block_scale(W1[:, i:i + 16], g, 1.0 / hd[i:i + 16].pow(2), scale_grid)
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


# --------------------------------------------------------------------------------------
# Paired second moments and the asymmetric objective
# --------------------------------------------------------------------------------------
class PairMoments:
    """First and second moments of paired layer inputs: X (full precision) and Xq (what the
    quantised model feeds the layer). Batch products are FP32, the running sums FP64."""

    def __init__(self, K, device="cpu"):
        z = lambda: torch.zeros((K, K), dtype=torch.float64, device=device)  # noqa: E731
        self._tt, self._xq, self._xx, self.n = z(), z(), z(), 0
        self._sx = torch.zeros(K, dtype=torch.float64, device=device)
        self._sq = torch.zeros(K, dtype=torch.float64, device=device)

    def add(self, X, Xq):
        X = X.reshape(-1, X.shape[-1]).float()
        Xq = Xq.reshape(-1, Xq.shape[-1]).float()
        self._tt += (Xq.T @ Xq).double()
        self._xq += (X.T @ Xq).double()
        self._xx += (X.T @ X).double()
        self._sx += X.double().sum(0)
        self._sq += Xq.double().sum(0)
        self.n += X.shape[0]

    @property
    def mean_x(self):
        return self._sx / self.n

    @property
    def mean_xq(self):
        return self._sq / self.n

    @property
    def Htt(self):
        return self._tt / self.n

    @property
    def Cxq(self):
        return self._xq / self.n

    @property
    def Hxx(self):
        return self._xx / self.n


@torch.no_grad()
def asym_target(W, m: PairMoments, lam=0.03):
    """Ridge least-squares target  W + W (Cxq - Htt) (Htt + lam * mean(diag Htt) * I)^-1.
    lam -> 0 gives the exact minimiser W Cxq Htt^-1, lam -> inf gives W."""
    Wd = W.detach().double()
    Htt = m.Htt.to(Wd.device)
    K = Htt.shape[0]
    A = Htt + lam * torch.diagonal(Htt).mean() * torch.eye(K, dtype=torch.float64, device=Wd.device)
    R = Wd @ (m.Cxq.to(Wd.device) - Htt)                    # (N, K)
    return (Wd + torch.linalg.solve(A, R.T).T).float()      # A is symmetric: R A^-1 = (A^-1 R^T)^T


@torch.no_grad()
def asym_error(W, Q, m: PairMoments):
    """|| Xq Q^T - X W^T || / || X W^T ||  computed from the moments."""
    Wd, Qd = W.detach().double(), Q.detach().double()
    dev = Wd.device
    ref = ((Wd @ m.Hxx.to(dev)) * Wd).sum()
    err = ((Qd @ m.Htt.to(dev)) * Qd).sum() - 2.0 * ((Wd @ m.Cxq.to(dev)) * Qd).sum() + ref
    return float((err.clamp(min=0.0) / ref).sqrt().item())


@torch.no_grad()
def weight_error(W, Q, m: PairMoments):
    """|| Xq (Q - W)^T || / || X W^T ||: the error the weights cause on the quantised inputs.
    Unlike asym_error it does not reward a Q that shrinks towards the mean output."""
    Wd = W.detach().double()
    D = Q.detach().double() - Wd
    dev = Wd.device
    ref = ((Wd @ m.Hxx.to(dev)) * Wd).sum()
    return float((((D @ m.Htt.to(dev)) * D).sum().clamp(min=0.0) / ref).sqrt().item())


# --------------------------------------------------------------------------------------
# Calibration states and paired statistics on the real model
# --------------------------------------------------------------------------------------
@torch.no_grad()
def record_states(sampler, traj_per_steps, seed, batch=8):
    """Network inputs along sampling trajectories of `sampler`'s model.
    traj_per_steps: {steps: number of trajectories}. Returns a list of
    (x (B, L, d) on CPU, tau_curr (B,), tau_tilde (B,))."""
    states = []
    for steps, n_traj in traj_per_steps.items():
        g = torch.Generator(device=sampler.device).manual_seed(seed + steps)
        for _ in range(max(1, n_traj // batch)):
            rec = []
            sampler.sample_fast(batch, steps, gamma=1.0, generator=g, record=rec)
            states += [(r["x"].float().cpu(), r["tau_curr"].cpu(),
                        None if r["tau_tilde"] is None else r["tau_tilde"].cpu()) for r in rec]
    return states


class _Stop(Exception):
    pass


@torch.no_grad()
def _layer_input(model, name, x, tau_curr, tau_tilde):
    """Input of the named linear for network input x; the forward pass stops at that layer."""
    box = {}

    def hook(mod, inputs):
        box["x"] = inputs[0]
        raise _Stop()

    handle = get_module(model, name).register_forward_pre_hook(hook)
    try:
        model.head(model.trunk(x, model.cond(tau_curr, tau_tilde)))
    except _Stop:
        pass
    finally:
        handle.remove()
    return box["x"]


@torch.no_grad()
def to_layer_basis(qmod, W):
    """W (N, K) in the input basis the simulated layer works in: the input transforms of
    fq.quant.QLinearSim (channel scaling, Hadamard rotation, block rotation) applied to the
    weight as its constructor does, so that W x^T = to_layer_basis(W) transform_input(x)^T.
    The identity for a layer without a transform."""
    W = W.detach().float()
    if getattr(qmod, "smooth", None) is not None:
        W = W * qmod.smooth[None, :]
    if getattr(qmod, "rot", None) is not None:
        W = W @ qmod.rot
    if getattr(qmod, "block_rot", 0):
        W = qmod._block_rotate(W, qmod.bq)
    return W


@torch.no_grad()
def collect_pair_moments(ref, q, name, states, device="cuda"):
    """Feed the same network inputs to the full-precision model `ref` and the quantised model
    `q`; accumulate the moments of the named layer's inputs (activation quantisation applied
    on the q side). Both inputs are taken in the basis of the quantised layer: its input
    transform (e.g. a rotation) is applied to the reference input too."""
    qmod = get_module(q, name)
    m = None
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for x, tc, tt in states:
            x, tc = x.to(device), tc.to(device)
            tt = None if tt is None else tt.to(device)      # models with one time input (FLM)
            X = _layer_input(ref, name, x, tc, tt).float()
            xq_raw = _layer_input(q, name, x, tc, tt)
            if hasattr(qmod, "quant_input"):
                X = qmod.transform_input(X).float()
                Xq = qmod.quant_input(qmod.transform_input(xq_raw)).float()
            else:
                Xq = xq_raw.float()
            if m is None:
                m = PairMoments(X.shape[-1], device=device)
            m.add(X, Xq)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    return m


@torch.no_grad()
def solve_layer(W, m_train, m_hold, lams=(0.03, 0.3, 3.0), damp=0.01, scale_grid=SCALE_GRID,
                asym=True):
    """Candidates for one layer; the winner has the lowest asymmetric error on held-out states.
    Returns (winner, (Q, bs, g), {candidate: held-out error}, diag)."""
    Htt = m_train.Htt.float()
    cands = {"RTN": rtn_nvfp4(W)}
    if scale_grid:
        cands["RTN+scale"] = rtn_nvfp4_mse(W, hdiag=torch.diagonal(Htt), scale_grid=scale_grid)
    cands["GPTQ(Htt)"] = gptq_nvfp4_H2(W, Htt, damp=damp, scale_grid=scale_grid)
    if asym:
        for lam in lams:
            cands[f"GPTQ-asym(lam={lam:g})"] = gptq_nvfp4_H2(
                asym_target(W, m_train, lam), Htt, damp=damp, scale_grid=scale_grid)
    errs = {k: asym_error(W, v[0], m_hold) for k, v in cands.items()}
    werrs = {k: weight_error(W, v[0], m_hold) for k, v in cands.items()}
    best = min(errs, key=errs.get) if asym else min(werrs, key=werrs.get)
    # Not candidates, only diagnostics: the error that the quantised *inputs* alone cause with
    # full-precision weights, the floor that continuous (unquantised) weights could reach, and
    # the part of the winner's error that its weights cause.
    diag = {"fp_weights": asym_error(W, W, m_hold),
            "continuous_optimum": asym_error(W, asym_target(W, m_train, 1e-3), m_hold),
            "weight_error": werrs[best]}
    return best, cands[best], errs, diag


@torch.no_grad()
def sequential_gptq(ref, q, names, train_states, hold_states, lams=(0.03, 0.3, 3.0), damp=0.01,
                    scale_grid=SCALE_GRID, asym=True, log=None, device="cuda", bias=None):
    """Solve `names` in forward order on the quantised model `q`, installing each result into
    q before moving on. Returns {name: (Q, bs, g)} and a report.

    `ref` is the full-precision model q was built from with quantize_model (so both use the
    same layer bases; fold any shift / scaling into ref first, see fq.fold).

    Mean correction: pass an empty dict as `bias`. After a layer is solved, its bias is moved by
    delta = E[X] W^T - E[Xq] Q^T, so that its mean output over the calibration tokens equals
    the reference's again (the quantised weights, the activation quantiser and upstream error
    all shift it). The dict is filled with {name: delta}. Biases are not quantised, so this is
    free; a layer without a bias gets one. It moves means only: no variance is shrunk."""
    out, report = {}, []
    for name in names:
        m_tr = collect_pair_moments(ref, q, name, train_states, device)
        m_ho = collect_pair_moments(ref, q, name, hold_states, device)
        qmod = get_module(q, name)
        W = to_layer_basis(qmod, get_module(ref, name).weight)
        best, (Q, bs, g), errs, diag = solve_layer(W, m_tr, m_ho, lams, damp, scale_grid, asym)
        qmod.Wq.copy_(Q.to(qmod.Wq.device, qmod.Wq.dtype))
        if bias is not None:
            delta, diag["mean_shift"] = _mean_delta(W, Q, m_tr)
            add_bias(qmod, delta)
            bias[name] = delta.cpu()
        out[name] = (Q.cpu(), bs.cpu(), g.cpu())
        report.append(dict(name=name, chosen=best, tokens=m_tr.n,
                           errs={k: round(v, 5) for k, v in errs.items()},
                           diag={k: round(v, 5) for k, v in diag.items()}))
        if log:
            log(f"[gptq-aa] {name:22s} RTN {errs['RTN']:.4f} -> {best} {errs[best]:.4f}")
        del m_tr, m_ho
    return out, report


def _mean_delta(W, Q, m: PairMoments):
    """(delta, size): delta = E[X] W^T - E[Xq] Q^T, and its norm relative to the RMS of the
    reference output."""
    dev = W.device
    Wd = W.detach().double()
    delta = Wd @ m.mean_x.to(dev) - Q.detach().to(dev).double() @ m.mean_xq.to(dev)
    size = float(delta.norm() / ((Wd @ m.Hxx.to(dev)) * Wd).sum().sqrt())
    return delta.float(), size


@torch.no_grad()
def mean_correction(ref, q, names, states, log=None, device="cuda"):
    """The mean correction of sequential_gptq on its own, for a model `q` that is already
    quantised by any method: the weights stay, only the biases of `names` move. Forward order,
    so every layer is corrected on inputs that include the corrections before it.
    Returns ({name: delta}, report)."""
    bias, report = {}, []
    for name in names:
        m = collect_pair_moments(ref, q, name, states, device)
        qmod = get_module(q, name)
        delta, size = _mean_delta(to_layer_basis(qmod, get_module(ref, name).weight), qmod.Wq, m)
        add_bias(qmod, delta)
        bias[name] = delta.cpu()
        report.append(dict(name=name, tokens=m.n, mean_shift=round(size, 5)))
        if log:
            log(f"[mean-corr] {name:22s} mean error {size:.4f} of the output RMS")
        del m
    return bias, report
