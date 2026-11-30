"""Tests for fq/gptq_aa.py (activation-aware GPTQ on the NVFP4 grid). CPU only, synthetic data.

Run from the fmlm_quant folder:  python -m pytest tests -q
"""
import pytest
import torch

from fq.gptq import gptq_nvfp4_H, rtn_nvfp4
from fq.gptq_aa import (SCALE_GRID, PairMoments, asym_error, asym_target, gptq_nvfp4_H2,
                        rtn_nvfp4_mse, weight_error)
from fq.quant import FP4_GRID, QSpec, fake_quant

NV4 = QSpec("nvfp4")


def _problem(seed, n=4096, N=24, K=64):
    """Correlated inputs with a few outlier channels, heavy-tailed weights."""
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(K, K, generator=g) * 0.3 + torch.eye(K)
    X = torch.randn(n, K, generator=g) @ A
    X[:, :4] *= 6.0
    W = torch.randn(N, K, generator=g) * (0.2 + torch.rand(N, 1, generator=g))
    W[torch.rand(N, K, generator=g) < 0.02] *= 5.0
    return W, X


def _moments(X, Xq):
    m = PairMoments(X.shape[1])
    half = X.shape[0] // 2
    m.add(X[:half], Xq[:half])          # two calls: accumulation must be additive
    m.add(X[half:], Xq[half:])
    return m


def _on_grid(Q, bs, g):
    N, K = Q.shape
    v = (Q.reshape(N, K // 16, 16) / (bs[..., None] * g)).abs()
    grid = torch.tensor(FP4_GRID)
    return (v[..., None] - grid).abs().amin(-1).max().item() < 1e-4


def test_h2_without_scale_search_matches_original_gptq():
    W, X = _problem(0)
    H = X.T @ X / X.shape[0]
    Q0, b0, g0 = gptq_nvfp4_H(W, H)
    Q1, b1, g1 = gptq_nvfp4_H2(W, H, scale_grid=None)
    assert torch.equal(Q0, Q1) and torch.equal(b0, b1) and torch.equal(g0, g1)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rtn_scale_search_never_worse_than_maxabs(seed):
    W, _ = _problem(seed)
    e_max = (W - rtn_nvfp4(W)[0]).pow(2).sum().item()
    e_mse = (W - rtn_nvfp4_mse(W)[0]).pow(2).sum().item()
    assert e_mse <= e_max * (1 + 1e-6)
    assert e_mse < e_max * 0.99          # heavy tails: the search must actually help


def test_outputs_stay_on_the_nvfp4_grid():
    W, X = _problem(1)
    H = X.T @ X / X.shape[0]
    for Q, bs, g in (rtn_nvfp4_mse(W), gptq_nvfp4_H2(W, H, scale_grid=SCALE_GRID)):
        assert _on_grid(Q, bs, g)
        assert torch.equal(bs, bs.to(torch.float8_e4m3fn).float())      # block scales are E4M3


def test_moment_error_equals_direct_error():
    W, X = _problem(1)
    Xq = fake_quant(X, NV4)
    Q = rtn_nvfp4(W)[0]
    direct = ((Xq @ Q.T - X @ W.T).norm() / (X @ W.T).norm()).item()
    assert asym_error(W, Q, _moments(X, Xq)) == pytest.approx(direct, rel=1e-4)


def test_asym_target_is_the_least_squares_solution():
    W, X = _problem(2)
    m = _moments(X, fake_quant(X, NV4))
    Ws = asym_target(W, m, lam=1e-7)
    e_star = asym_error(W, Ws, m)
    assert e_star < asym_error(W, W, m)
    g = torch.Generator().manual_seed(0)
    for _ in range(3):                   # any perturbation of the minimiser is worse
        assert asym_error(W, Ws + 1e-2 * torch.randn(W.shape, generator=g), m) > e_star
    assert torch.allclose(asym_target(W, m, lam=1e9), W, atol=1e-5)     # strong ridge -> W


def test_weight_error_is_the_weight_part_of_the_error():
    W, X = _problem(4)
    Xq = fake_quant(X, NV4)
    m = _moments(X, Xq)
    Q = rtn_nvfp4(W)[0]
    direct = ((Xq @ (Q - W).T).norm() / (X @ W.T).norm()).item()
    assert weight_error(W, Q, m) == pytest.approx(direct, rel=1e-4)
    assert weight_error(W, W, m) == 0.0


def test_asym_target_shrinks_the_output_and_weight_error_does_not_reward_it():
    """The least-squares target predicts the full-precision output from noisy inputs, so its
    outputs have less variance than the true ones (regression to the mean). asym_error prefers
    it; weight_error, the selection criterion of the unbiased mode, prefers W itself."""
    W, X = _problem(5, n=8192)
    Xq = X + 0.5 * X.std() * torch.randn(X.shape, generator=torch.Generator().manual_seed(2))
    m = _moments(X, Xq)
    Ws = asym_target(W, m, lam=1e-7)
    assert (Xq @ Ws.T).var() < 0.95 * (X @ W.T).var()
    assert asym_error(W, Ws, m) < asym_error(W, W, m)
    assert weight_error(W, Ws, m) > weight_error(W, W, m)


def test_asym_gptq_beats_fp_input_gptq_on_held_out_inputs():
    """The original pipeline builds H from full-precision inputs. When the layer really sees
    quantised inputs, targeting the FP output from the quantised inputs must do better."""
    W, X = _problem(3, n=8192)
    Xq = fake_quant(X, NV4)
    tr, ho = slice(0, 6144), slice(6144, None)
    m_tr, m_ho = _moments(X[tr], Xq[tr]), _moments(X[ho], Xq[ho])
    Q_fp = gptq_nvfp4_H2(W, m_tr.Hxx.float())[0]
    Q_aa = gptq_nvfp4_H2(asym_target(W, m_tr, lam=0.03), m_tr.Htt.float())[0]
    assert asym_error(W, Q_aa, m_ho) < asym_error(W, Q_fp, m_ho)
