"""Fold per-channel input shifts and scalings into the model: exact reparameterisations.

Three kinds of linear layers receive

    u = LayerNorm(x) * gain * (1 + scale) + shift          (all per channel)

where `gain` is the LayerNorm weight and `scale`, `shift` come from the block's adaLN linear:

    blocks.i.attn_qkv      norm1, adaLN rows [0, d)     (shift_msa)
    blocks.i.mlp.0         norm2, adaLN rows [3d, 4d)   (shift_mlp)
    output_layer.linear    norm_final, adaLN rows [0, d)

For these, W u + b = (W s) ((u - mu) / s) + (b + W mu) for any constant vectors mu and s, and
(u - mu) / s is obtained for free: subtract mu from the bias of the adaLN shift rows, then
divide `gain` and the adaLN shift rows by s. The layer keeps W s and the bias b + W mu.

Why: the activation quantiser (NVFP4, blocks of 16 channels with one scale per block and
token) wastes its range on channels that carry a large constant (mu removes it) or that are
much larger than their neighbours (s equalises them).

After folding, the model is an ordinary FMLM again with the same function: the plain
quantisation plans and fq.deploy.deploy(..., given_w=...) apply unchanged. attn_qkv has no
bias in the checkpoint; a shift gives it one (BF16, 3d values).
Layers fed by an attention output or a GELU (attn_out, mlp.2) are not of this form.
"""
import torch
import torch.nn as nn

from .quant import CalibStats, get_module

FOLDABLE = ("attn_qkv", "mlp.0", "output_layer.linear")


def _site(model, name):
    d = model.hidden_size
    if name == "output_layer.linear":
        return model.output_layer.norm_final, model.output_layer.adaLN_modulation, slice(0, d)
    parts = name.split(".")
    if len(parts) >= 3 and parts[0] == "blocks":
        blk = model.blocks[int(parts[1])]
        leaf = ".".join(parts[2:])
        if leaf == "attn_qkv":
            return blk.norm1, blk.adaLN_modulation, slice(0, d)
        if leaf == "mlp.0":
            return blk.norm2, blk.adaLN_modulation, slice(3 * d, 4 * d)
    raise ValueError(f"{name}: its input is not norm(x) * (1 + scale) + shift, "
                     "so an input shift or scaling cannot be folded")


@torch.no_grad()
def add_bias(layer, delta):
    """layer.bias += delta for an nn.Linear or a fq.quant.QLinearSim, creating the bias if the
    layer has none (attn_qkv and attn_out in the checkpoint)."""
    if layer.bias is None:
        layer.bias = nn.Parameter(delta.detach().float().clone(), requires_grad=False)
    else:
        layer.bias.add_(delta.to(layer.bias.device, layer.bias.dtype))


@torch.no_grad()
def fold_input_shift(model, shift):
    """In place. shift: {layer name: mu (K,)}. Afterwards the named layer receives u - mu and
    its bias holds b + W mu; every other tensor in the network is unchanged.
    Call this before fold_input_scaling."""
    for name, mu in shift.items():
        _, ada, rows = _site(model, name)
        lin = get_module(model, name)
        mu = mu.to(lin.weight.device, torch.float32)
        ada.bias[rows] -= mu
        add_bias(lin, lin.weight.float() @ mu)
    return model


@torch.no_grad()
def fold_input_scaling(model, smooth):
    """In place. smooth: {layer name: s (K,)}. Afterwards the named layer receives its former
    input divided by s and holds W s; every other tensor in the network is unchanged."""
    for name, s in smooth.items():
        norm, ada, rows = _site(model, name)
        lin = get_module(model, name)
        s = s.to(lin.weight.device, torch.float32)
        norm.weight.div_(s)
        ada.weight[rows] = ada.weight[rows] / s[:, None]
        ada.bias[rows] = ada.bias[rows] / s
        lin.weight.mul_(s[None, :])
    return model


@torch.no_grad()
def fold(model, shift=None, smooth=None):
    """Shift, then scale (the order in which the two dictionaries are defined)."""
    fold_input_shift(model, shift or {})
    fold_input_scaling(model, smooth or {})
    return model


@torch.no_grad()
def input_stats(model, names, states, rows=4096, device="cuda", seed=0):
    """fq.quant.CalibStats of the inputs of the named linears over `states` (the format of
    input_means): per-channel maximum and mean magnitude, and `rows` input rows drawn evenly
    from all states. fq.calib.collect_stats fills its rows from the first model calls only,
    which for a many-step sampler means only the earliest steps."""
    absmax, abssum, count, sample = {}, {}, {}, {n: [] for n in names}
    per_state = max(1, rows // max(1, len(states)))
    g = torch.Generator().manual_seed(seed)

    def add(n, t):
        x = t.detach().float().reshape(-1, t.shape[-1])
        a = x.abs()
        absmax[n] = torch.maximum(absmax[n], a.amax(0)) if n in absmax else a.amax(0)
        abssum[n] = abssum.get(n, 0) + a.double().sum(0)
        count[n] = count.get(n, 0) + x.shape[0]
        idx = torch.randperm(x.shape[0], generator=g)[:per_state]
        sample[n].append(x[idx.to(x.device)].cpu())

    head = "output_layer.linear"
    handles = [get_module(model, n).register_forward_pre_hook(
        lambda mod, inputs, n=n: add(n, inputs[0])) for n in names if n != head]
    try:
        for x, tc, tt in states:
            x, tc = x.to(device), tc.to(device)
            tt = None if tt is None else tt.to(device)
            h = model.trunk(x, model.cond(tc, tt))
            if head in sample:
                add(head, h)
    finally:
        for hd in handles:
            hd.remove()
    return {n: CalibStats(absmax=absmax[n].cpu(), absmean=(abssum[n] / count[n]).float().cpu(),
                          sample=torch.cat(sample[n])) for n in names}


@torch.no_grad()
def input_means(model, names, states, device="cuda"):
    """Per-channel mean of the inputs of the named linears over `states`
    (a list of (x (B, L, d), tau_curr, tau_tilde), as fq.gptq_aa.record_states returns)."""
    acc = {n: None for n in names}
    cnt = {n: 0 for n in names}

    def add(n, t):
        x = t.detach().double().reshape(-1, t.shape[-1])
        acc[n] = x.sum(0) if acc[n] is None else acc[n] + x.sum(0)
        cnt[n] += x.shape[0]

    head = "output_layer.linear"
    handles = [get_module(model, n).register_forward_pre_hook(
        lambda mod, inputs, n=n: add(n, inputs[0])) for n in names if n != head]
    try:
        for x, tc, tt in states:
            x, tc = x.to(device), tc.to(device)
            tt = None if tt is None else tt.to(device)  # models with one time input (FLM)
            h = model.trunk(x, model.cond(tc, tt))      # trunk returns the head's input
            if head in acc:
                add(head, h)
    finally:
        for hd in handles:
            hd.remove()
    return {n: (acc[n] / cnt[n]).float().cpu() for n in names}
