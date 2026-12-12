"""NVFP4 W4A4 on the transformer blocks, output head and vocabulary embedding.

The small adaLN and time-embedding layers retain BF16 compute.
"""
from .quant import LayerCfg, QSpec, block_linear_names

NV4 = QSpec("nvfp4")


def C(w, a, **kw):
    return LayerCfg(w=w, a=a, **kw)


def make_plan(model, body=None, head=None, embed=None, per_layer=None):
    plan = {}
    for n in block_linear_names(model):
        plan[n] = body
    plan["output_layer.linear"] = head
    plan["vocab_embed"] = embed
    if per_layer:
        plan.update(per_layer)
    return plan


def w4a4_plan(model):
    """The shared simulation plan for every quantized row in Figures 1–3."""
    return make_plan(model, C(NV4, NV4), C(NV4, NV4), C(NV4, NV4))
