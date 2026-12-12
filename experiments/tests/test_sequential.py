"""fq.gptq_aa.sequential_gptq end to end on a small random DIT (CPU), without and with input
scalings folded into the model (fq.fold) before calibration."""
import copy

import pytest
import torch

from fq.fold import fold, input_means
from fq.gptq_aa import sequential_gptq
from fq.model import DIT
from fq.plans import NV4, C, make_plan
from fq.quant import FP4_GRID, block_linear_names, get_module, quantize_model

D, V, COND, L = 48, 64, 16, 12


def _model(seed=0):
    torch.manual_seed(seed)
    m = DIT(V, hidden_size=D, cond_dim=COND, n_blocks=2, n_heads=4).eval()
    with torch.no_grad():
        m.vocab_embed.embedding.normal_(0, 0.5)
        for p in m.parameters():
            if p.ndim == 1:
                p.add_(0.3 * torch.randn_like(p))
            p.requires_grad_(False)
    return m


def _states(n, seed):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        x = torch.randn(4, L, D, generator=g)
        x[..., :3] *= 5.0                                 # a few dominant channels
        out.append((x, torch.rand(4, generator=g), torch.rand(4, generator=g)))
    return out


@torch.no_grad()
def _logit_error(ref, q, states):
    num = den = 0.0
    for x, tc, tt in states:
        a = ref.head(ref.trunk(x, ref.cond(tc, tt))).float()
        b = q.head(q.trunk(x, q.cond(tc, tt))).float()
        num += (a - b).pow(2).sum().item()
        den += a.pow(2).sum().item()
    return (num / den) ** 0.5


@pytest.mark.parametrize("folded", [False, True])
def test_sequential_solve_improves_on_rtn(folded):
    original = _model()
    names = block_linear_names(original) + ["output_layer.linear"]
    plan = make_plan(original, C(NV4, NV4), C(NV4, NV4), None)
    train, hold, test = _states(12, 1), _states(3, 2), _states(4, 3)

    ref = original
    if folded:                           # same function, shifted and scaled layer inputs
        g = torch.Generator().manual_seed(5)
        sel = [n for n in names if n.endswith(("mlp.0", "attn_qkv", "output_layer.linear"))]
        shift = input_means(original, sel, train, device="cpu")
        smooth = {n: 0.3 + 3.0 * torch.rand(D, generator=g) for n in sel}
        ref = fold(copy.deepcopy(original), shift, smooth)
    q = copy.deepcopy(ref)
    quantize_model(q, plan)
    e_rtn = _logit_error(original, q, test)

    out, report = sequential_gptq(ref, q, names, train, hold, device="cpu")
    e_seq = _logit_error(original, q, test)

    assert [r["name"] for r in report] == names
    for r in report:
        assert r["chosen"] in {"RTN", "GPTQ(Htt)"}
    assert e_seq < e_rtn
    grid = torch.tensor(FP4_GRID)
    for n in names:
        Q, bs, g = out[n]
        N, K = Q.shape
        v = (Q.reshape(N, K // 16, 16) / (bs[..., None] * g)).abs()
        assert (v[..., None] - grid).abs().amin(-1).max().item() < 1e-4
        assert torch.equal(get_module(q, n).Wq, Q.to(torch.bfloat16))  # installed as returned
