"""Convert the FMLM model to real low-precision kernels for speed / memory measurements."""
import copy

import torch

from .kernels import BF16Linear, FP8Linear, Int8Linear, LowpEmbed
from .quant import block_linear_names, get_module, set_module


def _make(kind, lin, amax=None, given=None):
    if kind == "official":
        return lin
    if kind == "bf16":
        return BF16Linear(lin.weight, lin.bias)
    if kind == "fp8":
        return FP8Linear(lin.weight, lin.bias, mode="tensor")
    if kind == "fp8row":
        return FP8Linear(lin.weight, lin.bias, mode="row")
    if kind == "int8":
        return Int8Linear(lin.weight, lin.bias)
    if kind == "nvfp4":
        from .nvfp4 import NVFP4Linear
        return NVFP4Linear(lin.weight, lin.bias, given=given)
    if kind in ("nvfp4t", "nvfp4s"):
        from .nvfp4 import NVFP4LinearT
        return NVFP4LinearT(lin.weight, lin.bias, static_amax=amax if kind == "nvfp4s" else None,
                            given=given)
    raise ValueError(kind)


def deploy(model, body="bf16", head="bf16", embed="bf16", small="bf16", per_layer=None,
           act_amax=None, given_w=None):
    """Return a copy of `model` with real kernels.

    body/head/embed in {official, bf16, fp8, fp8row, int8, nvfp4, nvfp4t}; `small` (adaLN) in
    {official, bf16}. 'official' keeps FP32 weights + BF16 autocast like the paper code.
    nvfp4 = graph-break NVFP4 linear; nvfp4t = traceable NVFP4 linear (custom-op GEMM);
    nvfp4s = traceable with a static calibrated activation scale (act_amax[name]).
    """
    m = copy.deepcopy(model)
    per_layer = per_layer or {}
    act_amax = act_amax or {}
    given_w = given_w or {}               # {name: (Q, bs, g)} pre-quantised NVFP4 weights (GPTQ)

    def conv(name, kind):
        lin = get_module(m, name)
        giv = None
        if name in given_w and kind.startswith("nvfp4"):
            Q, bs, g = given_w[name]
            lin.weight.data.copy_(Q.to(lin.weight.device, lin.weight.dtype))
            giv = (bs, g)
        return _make(kind, lin, act_amax.get(name), giv)

    for name in block_linear_names(m):
        set_module(m, name, conv(name, per_layer.get(name, body)))
    set_module(m, "output_layer.linear", conv("output_layer.linear", head))
    if embed != "official":
        m.vocab_embed = LowpEmbed(m.vocab_embed, embed)
    if small == "bf16":
        names = [f"blocks.{i}.adaLN_modulation" for i in range(len(m.blocks))]
        names += ["output_layer.adaLN_modulation"]
        for n in names:
            set_module(m, n, BF16Linear(get_module(m, n).weight, get_module(m, n).bias))
    torch.cuda.empty_cache()
    return m


def embed_bytes(m):
    """Bytes of the vocab-embedding weights (not needed for 1-step sampling, which only uses
    the 768x768 noise factor C)."""
    emb = m.vocab_embed
    mods = [emb.lin] if hasattr(emb, "lin") else [emb]
    total = 0
    for mod in mods:
        for t in list(mod.parameters()) + list(mod.buffers()):
            if t is not None:
                total += t.numel() * t.element_size()
    return total


def weight_bytes(m):
    """Bytes of all parameters and buffers that hold weights (excludes rotary caches)."""
    total = 0
    seen = set()
    for t in list(m.parameters()) + list(m.buffers()):
        if t is None or id(t) in seen:
            continue
        seen.add(id(t))
        total += t.numel() * t.element_size()
    return total
