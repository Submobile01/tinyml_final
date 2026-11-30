"""fq.gptq_aa.sequential_gptq end to end on a small random DIT (CPU), without and with input
scalings folded into the model (fq.fold) before calibration."""
import copy

import pytest
import torch

from fq.fold import fold, input_means
from fq.gptq_aa import collect_pair_moments, mean_correction, sequential_gptq, to_layer_basis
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
@pytest.mark.parametrize("asym", [False, True])
def test_sequential_solve_improves_on_rtn(folded, asym):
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

    out, report = sequential_gptq(ref, q, names, train, hold, device="cpu", asym=asym)
    e_seq = _logit_error(original, q, test)

    assert [r["name"] for r in report] == names
    for r in report:
        assert asym or "asym" not in r["chosen"]
        if asym:
            assert r["errs"][r["chosen"]] <= r["errs"]["RTN"]        # held-out selection
    assert e_seq < e_rtn
    grid = torch.tensor(FP4_GRID)
    for n in names:
        Q, bs, g = out[n]
        N, K = Q.shape
        v = (Q.reshape(N, K // 16, 16) / (bs[..., None] * g)).abs()
        assert (v[..., None] - grid).abs().amin(-1).max().item() < 1e-4
        assert torch.equal(get_module(q, n).Wq, Q.to(torch.bfloat16))  # installed as returned


@pytest.mark.parametrize("cfg", [C(NV4, NV4, transform="hadamard"), C(NV4, NV4, block_rot=16)],
                         ids=["hadamard", "block16"])
def test_rotated_layers_are_solved_in_their_own_basis(cfg):
    """With an online rotation of the layer inputs (fq.quant: x Q and W Q), weights and inputs
    of the solver live in the rotated basis: to_layer_basis agrees with the layer's own input
    transform, and the sequential solve still improves on RTN and stays on the NVFP4 grid."""
    original = _model()
    names = block_linear_names(original) + ["output_layer.linear"]
    train, hold, test = _states(12, 1), _states(3, 2), _states(4, 3)
    q = copy.deepcopy(original)
    quantize_model(q, make_plan(original, cfg, cfg, None))
    g = torch.Generator().manual_seed(7)
    for n in names:
        lin, qmod = get_module(original, n), get_module(q, n)
        x = torch.randn(5, 7, lin.weight.shape[1], generator=g)
        W = to_layer_basis(qmod, lin.weight)
        assert torch.allclose(qmod.transform_input(x) @ W.T, x @ lin.weight.T, atol=1e-4), n   # same function
        assert (W - lin.weight).abs().max().item() > 1e-2, n                                   # another basis
    e_rtn = _logit_error(original, q, test)

    out, report = sequential_gptq(original, q, names, train, hold, device="cpu", asym=False)

    assert _logit_error(original, q, test) < e_rtn
    grid = torch.tensor(FP4_GRID)
    for n in names:
        Q, bs, gl = out[n]
        N, K = Q.shape
        v = (Q.reshape(N, K // 16, 16) / (bs[..., None] * gl)).abs()
        assert (v[..., None] - grid).abs().amin(-1).max().item() < 1e-4
        assert torch.equal(get_module(q, n).Wq, Q.to(torch.bfloat16))


def test_mean_correction_restores_the_mean_output():
    """With bias={}, every solved layer's bias is moved so that its mean output over the
    calibration tokens equals the reference's: W E[x] + b = Q E[xq] + b_q."""
    original = _model()
    names = block_linear_names(original) + ["output_layer.linear"]
    plan = make_plan(original, C(NV4, NV4), C(NV4, NV4), None)
    train, hold = _states(12, 1), _states(3, 2)
    q = copy.deepcopy(original)
    quantize_model(q, plan)
    bias = {}
    out, _ = sequential_gptq(original, q, names, train, hold, device="cpu", asym=False, bias=bias)
    assert set(bias) == set(names)
    corrected = []
    for n in names:
        m = collect_pair_moments(original, q, n, train, "cpu")
        W, Q = get_module(original, n).weight.double(), out[n][0].double()
        scale = ((W @ m.Hxx) * W).sum().sqrt()
        left_over = W @ m.mean_x - Q @ m.mean_xq - bias[n].double()
        assert (left_over.norm() / scale).item() < 1e-3, n
        corrected.append((bias[n].double().norm() / scale).item())
        b_ref = get_module(original, n).bias
        b_ref = torch.zeros_like(bias[n]) if b_ref is None else b_ref.float()
        assert torch.allclose(get_module(q, n).bias.float(), b_ref + bias[n], atol=1e-6), n
    assert max(corrected) > 1e-2                     # there was a mean error to remove


def test_mean_correction_alone_moves_only_the_biases():
    """fq.gptq_aa.mean_correction on a model that is already quantised (here RTN): the weights
    stay, and every layer's mean output over the calibration tokens equals the reference's."""
    original = _model()
    names = block_linear_names(original) + ["output_layer.linear"]
    train, test = _states(12, 1), _states(4, 3)
    q = copy.deepcopy(original)
    quantize_model(q, make_plan(original, C(NV4, NV4), C(NV4, NV4), None))
    before = {n: get_module(q, n).Wq.clone() for n in names}
    e_rtn = _logit_error(original, q, test)

    bias, report = mean_correction(original, q, names, train, device="cpu")

    assert [r["name"] for r in report] == names and set(bias) == set(names)
    for n in names:
        assert torch.equal(get_module(q, n).Wq, before[n]), n
        m = collect_pair_moments(original, q, n, train, "cpu")
        W, Q = get_module(original, n).weight.double(), get_module(q, n).Wq.double()
        scale = ((W @ m.Hxx) * W).sum().sqrt()
        left_over = W @ m.mean_x - Q @ m.mean_xq - bias[n].double()
        assert (left_over.norm() / scale).item() < 1e-3, n
        b_ref = get_module(original, n).bias
        b_ref = torch.zeros_like(bias[n]) if b_ref is None else b_ref.float()
        assert torch.allclose(get_module(q, n).bias.float(), b_ref + bias[n], atol=1e-6), n
    assert max(r["mean_shift"] for r in report) > 1e-2
    assert _logit_error(original, q, test) < e_rtn   # held-out inputs: the logits got closer
