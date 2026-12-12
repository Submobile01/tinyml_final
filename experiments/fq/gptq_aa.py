"""Sequential symmetric GPTQ for the NVFP4 ablations.

Layers are solved in forward order, with each solution installed before
collecting the next layer's statistics. The Hessian is built from quantised
inputs Xq. The full-precision weights remain the target throughout.
"""
import torch

from .gptq import gptq_nvfp4_H, rtn_nvfp4
from .quant import get_module


class PairMoments:
    """Second moments of paired layer inputs: X (full precision) and Xq (what the
    quantised model feeds the layer). Batch products are FP32, the running sums FP64."""

    def __init__(self, K, device="cpu"):
        self._tt = torch.zeros((K, K), dtype=torch.float64, device=device)
        self._xq = torch.zeros_like(self._tt)
        self._xx = torch.zeros_like(self._tt)
        self.n = 0

    def add(self, X, Xq):
        X = X.reshape(-1, X.shape[-1]).float()
        Xq = Xq.reshape(-1, Xq.shape[-1]).float()
        self._tt += (Xq.T @ Xq).double()
        self._xq += (X.T @ Xq).double()
        self._xx += (X.T @ X).double()
        self.n += X.shape[0]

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
def collect_pair_moments(ref, q, name, states, device="cuda"):
    """Feed the same network inputs to the full-precision model `ref` and the quantised model
    `q`; accumulate the moments of the named layer's inputs (activation quantisation applied
    on the q side). Channel shifts and scalings are already folded into both models."""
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
def solve_layer(W, m_train, m_hold, damp):
    """Select RTN or GPTQ by held-out weight error on quantised inputs."""
    cands = {"RTN": rtn_nvfp4(W),
             "GPTQ(Htt)": gptq_nvfp4_H(W, m_train.Htt.float(), damp=damp)}
    errs = {k: asym_error(W, v[0], m_hold) for k, v in cands.items()}
    werrs = {k: weight_error(W, v[0], m_hold) for k, v in cands.items()}
    best = min(werrs, key=werrs.get)
    # Not candidates, only diagnostics: the error that the quantised *inputs* alone cause with
    # full-precision weights, the floor that continuous (unquantised) weights could reach, and
    # the part of the winner's error that its weights cause.
    diag = {"fp_weights": asym_error(W, W, m_hold),
            "continuous_optimum": asym_error(W, asym_target(W, m_train, 1e-3), m_hold),
            "weight_error": werrs[best]}
    return best, cands[best], errs, diag


@torch.no_grad()
def sequential_gptq(ref, q, names, train_states, hold_states, damp=0.01,
                    scale_grid=None, asym=False, log=None, device="cuda"):
    """Solve `names` in forward order on the quantised model `q`, installing each result into
    q before moving on. Returns {name: (Q, bs, g)} and a report.

    `ref` is the full-precision model q was built from with quantize_model (so both use the
    same layer bases; fold any shift / scaling into ref first, see fq.fold)."""
    if scale_grid is not None or asym:
        raise ValueError("The poster uses symmetric GPTQ with max-absolute block scales.")
    out, report = {}, []
    for name in names:
        m_tr = collect_pair_moments(ref, q, name, train_states, device)
        m_ho = collect_pair_moments(ref, q, name, hold_states, device)
        qmod = get_module(q, name)
        W = get_module(ref, name).weight.detach().float()
        best, (Q, bs, g), errs, diag = solve_layer(W, m_tr, m_ho, damp)
        qmod.Wq.copy_(Q.to(qmod.Wq.device, qmod.Wq.dtype))
        out[name] = (Q.cpu(), bs.cpu(), g.cpu())
        report.append(dict(name=name, chosen=best, tokens=m_tr.n,
                           errs={k: round(v, 5) for k, v in errs.items()},
                           diag={k: round(v, 5) for k, v in diag.items()}))
        if log:
            log(f"[gptq-aa] {name:22s} RTN {errs['RTN']:.4f} -> {best} {errs[best]:.4f}")
        del m_tr, m_ho
    return out, report
