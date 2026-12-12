"""Tests for fq/gptq_aa.py (activation-aware GPTQ on the NVFP4 grid). CPU only, synthetic data.

Run from the experiments folder:  python -m pytest tests -q
"""
import pytest
import torch

from fq.gptq import gptq_nvfp4_H, rtn_nvfp4
from fq.gptq_aa import PairMoments, asym_error, weight_error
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


def test_outputs_stay_on_the_nvfp4_grid():
    W, X = _problem(1)
    H = X.T @ X / X.shape[0]
    for Q, bs, g in (rtn_nvfp4(W), gptq_nvfp4_H(W, H)):
        assert _on_grid(Q, bs, g)
        assert torch.equal(bs, bs.to(torch.float8_e4m3fn).float())      # block scales are E4M3


def test_moment_error_equals_direct_error():
    W, X = _problem(1)
    Xq = fake_quant(X, NV4)
    Q = rtn_nvfp4(W)[0]
    direct = ((Xq @ Q.T - X @ W.T).norm() / (X @ W.T).norm()).item()
    assert asym_error(W, Q, _moments(X, Xq)) == pytest.approx(direct, rel=1e-4)


def test_weight_error_is_the_weight_part_of_the_error():
    W, X = _problem(4)
    Xq = fake_quant(X, NV4)
    m = _moments(X, Xq)
    Q = rtn_nvfp4(W)[0]
    direct = ((Xq @ (Q - W).T).norm() / (X @ W.T).norm()).item()
    assert weight_error(W, Q, m) == pytest.approx(direct, rel=1e-4)
    assert weight_error(W, W, m) == 0.0
