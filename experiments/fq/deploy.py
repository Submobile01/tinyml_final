"""Convert the FMLM model to real low-precision kernels for speed / memory measurements."""
import copy

import torch

from .kernels import BF16Linear, LowpEmbed
from .quant import block_linear_names, get_module, set_module


def deploy(model, kind, given_w=None):
    """Deploy the BF16 reference or the folded NVFP4 model with BF16 adaLN."""
    if kind not in ("bf16", "nvfp4t"):
        raise ValueError(kind)
    m = copy.deepcopy(model)
    names = block_linear_names(m) + ["output_layer.linear"]
    for name in names:
        lin = get_module(m, name)
        if kind == "bf16":
            layer = BF16Linear(lin.weight, lin.bias)
        else:
            from .nvfp4 import NVFP4LinearT

            weight, scales, global_scale = given_w[name]
            layer = NVFP4LinearT(weight.to(lin.weight), lin.bias, given=(scales, global_scale))
        set_module(m, name, layer)

    m.vocab_embed = LowpEmbed(m.vocab_embed, kind)
    for block in [*m.blocks, m.output_layer]:
        lin = block.adaLN_modulation
        block.adaLN_modulation = BF16Linear(lin.weight, lin.bias)
    torch.cuda.empty_cache()
    return m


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
