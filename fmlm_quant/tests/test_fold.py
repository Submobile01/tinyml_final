"""fq/fold.py: folding an input shift / scaling must not change the function of the network,
and the folded layer must receive exactly (u - mu) / s. Small random DIT, CPU, FP32 (no
autocast)."""
import copy

import pytest
import torch

from fq.fold import fold, fold_input_scaling, fold_input_shift, input_means
from fq.model import DIT
from fq.quant import get_module

D, V, COND = 48, 64, 16
ALL = ["blocks.0.attn_qkv", "blocks.0.mlp.0", "blocks.1.attn_qkv", "blocks.1.mlp.0",
       "output_layer.linear"]


def _model(seed=0):
    torch.manual_seed(seed)
    m = DIT(V, hidden_size=D, cond_dim=COND, n_blocks=2, n_heads=4).eval()
    with torch.no_grad():
        m.vocab_embed.embedding.normal_(0, 0.5)
        for p in m.parameters():
            if p.ndim == 1:                    # LayerNorm gains and biases: make them non-trivial
                p.add_(0.3 * torch.randn_like(p))
            p.requires_grad_(False)
    return m


def _run(m, x, c):
    """Logits plus the inputs of every foldable linear (FP32, no autocast)."""
    seen = {}
    handles = [get_module(m, n).register_forward_pre_hook(
        lambda mod, inp, n=n: seen.__setitem__(n, inp[0].clone())) for n in ALL]
    try:
        rot = m.rotary_emb(x)
        h = x
        for blk in m.blocks:
            h = blk(h, rot, c)
        logits = m.output_layer(h, c)
    finally:
        for hd in handles:
            hd.remove()
    return logits, seen


def _inputs(seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(2, 10, D, generator=g), torch.randn(2, COND, generator=g), g


@pytest.mark.parametrize("names", [
    ["blocks.0.mlp.0", "blocks.1.mlp.0"],
    ["blocks.0.attn_qkv", "blocks.1.mlp.0", "output_layer.linear"],
    ALL,
])
@pytest.mark.parametrize("what", ["scale", "shift", "both"])
def test_folding_keeps_the_function_and_transforms_the_input(names, what):
    m = _model()
    x, c, g = _inputs()
    smooth = {n: 0.2 + 5.0 * torch.rand(D, generator=g) for n in names} if what != "shift" else {}
    shift = {n: 2.0 * torch.randn(D, generator=g) for n in names} if what != "scale" else {}
    ref_logits, ref_in = _run(m, x, c)
    folded = fold(copy.deepcopy(m), shift, smooth)
    new_logits, new_in = _run(folded, x, c)
    assert torch.allclose(new_logits, ref_logits, rtol=1e-4, atol=1e-4)
    for n in ref_in:
        want = ref_in[n]
        if n in shift:
            want = want - shift[n]
        if n in smooth:
            want = want / smooth[n]
        assert torch.allclose(new_in[n], want, rtol=1e-4, atol=1e-5), n


def test_shift_gives_the_bias_free_qkv_a_bias_and_leaves_other_weights_alone():
    m = _model()
    assert m.blocks[0].attn_qkv.bias is None
    mu = torch.randn(D, generator=torch.Generator().manual_seed(3))
    f = fold_input_shift(copy.deepcopy(m), {"blocks.0.attn_qkv": mu})
    assert torch.allclose(f.blocks[0].attn_qkv.bias, m.blocks[0].attn_qkv.weight @ mu, atol=1e-5)
    assert torch.equal(f.blocks[0].attn_qkv.weight, m.blocks[0].attn_qkv.weight)
    assert torch.equal(f.blocks[0].norm1.weight, m.blocks[0].norm1.weight)
    changed = (f.blocks[0].adaLN_modulation.bias != m.blocks[0].adaLN_modulation.bias).nonzero()
    assert changed.max().item() < D                      # only the shift_msa rows moved


def test_input_means_remove_the_mean():
    """After folding the measured means, the inputs of the named layers are zero-mean."""
    m = _model()
    g = torch.Generator().manual_seed(4)
    states = [(torch.randn(3, 10, D, generator=g), torch.rand(3, generator=g),
               torch.rand(3, generator=g)) for _ in range(4)]
    mu = input_means(m, ALL, states, device="cpu")       # model.trunk runs under BF16 autocast
    assert min(v.abs().max().item() for v in mu.values()) > 0.1         # there is a mean
    after = input_means(fold_input_shift(copy.deepcopy(m), mu), ALL, states, device="cpu")
    for n in ALL:
        assert after[n].abs().max().item() < 0.05 * mu[n].abs().max().item(), n


def test_layers_that_cannot_be_folded_are_rejected():
    m = _model()
    for n in ("blocks.0.attn_out", "blocks.0.mlp.2"):
        k = get_module(m, n).weight.shape[1]
        with pytest.raises(ValueError):
            fold_input_scaling(m, {n: torch.ones(k)})
        with pytest.raises(ValueError):
            fold_input_shift(m, {n: torch.zeros(k)})


def test_input_stats_cover_every_state():
    """The calibration rows must come from all states, not from the first ones only."""
    from fq.fold import input_stats
    m = _model()
    g = torch.Generator().manual_seed(6)
    states = [(torch.randn(2, 10, D, generator=g) * (1 + 10 * i), torch.rand(2, generator=g),
               torch.rand(2, generator=g)) for i in range(4)]            # later states are larger
    st = input_stats(m, ALL, states, rows=40, device="cpu")
    for n in ALL:
        s = st[n]
        assert s.sample.shape == (40, D) and s.absmax.shape == (D,) and s.absmean.shape == (D,)
        assert (s.absmax >= s.absmean).all()
    # 10 rows per state: rows 30..39 belong to the last state
    first = input_stats(m, ["blocks.0.attn_qkv"], states[:1], rows=10, device="cpu")
    last = input_stats(m, ["blocks.0.attn_qkv"], states[3:], rows=10, device="cpu")
    both = st["blocks.0.attn_qkv"].sample
    assert both[:10].abs().mean() < 3 * first["blocks.0.attn_qkv"].sample.abs().mean()
    assert torch.isclose(both[30:].abs().mean(), last["blocks.0.attn_qkv"].sample.abs().mean(), rtol=0.5)
