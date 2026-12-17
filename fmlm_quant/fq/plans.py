"""Named quantisation plans for FMLM.

A plan maps layer names to LayerCfg. Layer groups:
  body  - the 48 transformer linears (qkv, attn_out, mlp_up, mlp_down x 12 blocks)
  head  - output projection d -> V (38.6M params)
  embed - vocab embedding V -> d (38.6M params; its input is the flow state / probs)
adaLN / time-embedding layers (7.6M params, negligible compute) stay BF16.
"""
from .quant import LayerCfg, QSpec, block_linear_names

I8 = QSpec("int8")
F8 = QSpec("fp8")
F8T = QSpec("fp8t")
I4 = QSpec("int4", 128)
I4A = QSpec("int4a", 128)
NV4 = QSpec("nvfp4")
MX4 = QSpec("mxfp4")
NONE = QSpec()


def C(w=NONE, a=NONE, **kw):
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


def named_plans(model):
    """The main sweep: (name, description, plan)."""
    P = []

    def add(name, desc, body, head, embed):
        P.append((name, desc, make_plan(model, body, head, embed)))

    add("W8A8-INT8", "INT8 per-channel/per-token RTN, all layers", C(I8, I8), C(I8, I8), C(I8, I8))
    add("W8A8-FP8", "FP8 E4M3 per-channel/per-token, all layers", C(F8, F8), C(F8, F8), C(F8, F8))
    add("W8A8-FP8t", "FP8 E4M3 per-tensor scales (native sm_120 kernel), all layers",
        C(F8T, F8T), C(F8T, F8T), C(F8T, F8T))
    add("W8A8-INT8-SQ", "INT8 + SmoothQuant(0.5) on body", C(I8, I8, transform="smooth", alpha=0.5),
        C(I8, I8), C(I8, I8))
    add("W4A16-INT4", "INT4 g128 weight-only RTN", C(I4), C(I4), C(I4))
    add("W4A16-INT4-AWQ", "INT4 g128 weight-only AWQ (+clip search)",
        C(I4, transform="awq", awq_clip=True), C(I4, transform="awq", awq_clip=True), C(I4))
    add("W4A16-NVFP4", "NVFP4 weight-only", C(NV4), C(NV4), C(NV4))
    add("W4A8-INT4/FP8", "INT4 g128 weights, FP8 activations", C(I4, F8), C(I4, F8), C(I4, F8))
    add("W4A8-NVFP4/FP8", "NVFP4 weights, FP8 activations", C(NV4, F8), C(NV4, F8), C(NV4, F8))
    add("W4A4-INT4", "INT4 g128 weights+activations RTN", C(I4, I4), C(I4, I4), C(I4, I4))
    add("W4A4-INT4-SQ", "INT4 g128 + SmoothQuant(0.5)", C(I4, I4, transform="smooth", alpha=0.5),
        C(I4, I4, transform="smooth", alpha=0.5), C(I4, I4))
    add("W4A4-INT4-AWQ", "INT4 g128 + AWQ search with activation quant",
        C(I4, I4, transform="awq", awq_clip=True), C(I4, I4, transform="awq", awq_clip=True), C(I4, I4))
    add("W4A4-INT4-Had", "INT4 g128 + randomised Hadamard rotation (QuaRot-style)",
        C(I4, I4, transform="hadamard"), C(I4, I4, transform="hadamard"),
        C(I4, I4, block_rot=64))
    add("W4A4-INT4-keep128", "INT4 g128 + 128 outlier channels kept BF16 (QUIK-style)",
        C(I4, I4, keep_k=128), C(I4, I4, keep_k=128), C(I4, I4))
    add("W4A4-NVFP4", "NVFP4 weights+activations RTN", C(NV4, NV4), C(NV4, NV4), C(NV4, NV4))
    add("W4A4-NVFP4-Had", "NVFP4 + Hadamard rotation", C(NV4, NV4, transform="hadamard"),
        C(NV4, NV4, transform="hadamard"), C(NV4, NV4, block_rot=64))
    add("W4A4-MXFP4", "MXFP4 weights+activations RTN", C(MX4, MX4), C(MX4, MX4), C(MX4, MX4))
    add("W4A4-MXFP4-Had", "MXFP4 + Hadamard rotation", C(MX4, MX4, transform="hadamard"),
        C(MX4, MX4, transform="hadamard"), C(MX4, MX4, block_rot=64))
    # mixed precision: 4-bit body, 8-bit vocab layers
    add("MP-NVFP4body-FP8vocab", "NVFP4 W4A4 body (+Had), FP8 head & embed",
        C(NV4, NV4, transform="hadamard"), C(F8, F8), C(F8, F8))
    add("MP-INT4body-FP8vocab", "INT4 g128 W4A4 body (+Had), FP8 head & embed",
        C(I4, I4, transform="hadamard"), C(F8, F8), C(F8, F8))
    add("MP-NVFP4body-FP8head-NVembed", "NVFP4 body (+Had) and embed, FP8 head",
        C(NV4, NV4, transform="hadamard"), C(F8, F8), C(NV4, NV4, block_rot=64))
    # kernel-deployable mixed precision (no online rotation)
    add("MP-NVFP4body-FP8tvocab", "NVFP4 W4A4 body (RTN), FP8 per-tensor head & embed [real kernels]",
        C(NV4, NV4), C(F8T, F8T), C(F8T, F8T))
    add("MP-NVFP4body-BF16vocab", "NVFP4 W4A4 body (RTN), BF16 head & embed [real kernels]",
        C(NV4, NV4), None, None)
    return P


def sensitivity_plans(model, cfg=None):
    """One group at a time quantised with `cfg` (default NVFP4 W4A4), rest BF16."""
    cfg = cfg or C(NV4, NV4)
    out = []
    names = block_linear_names(model)
    for i in range(len(model.blocks)):
        per = {n: cfg for n in names if n.startswith(f"blocks.{i}.")}
        out.append((f"block{i}", make_plan(model, None, None, None, per)))
    for sub, label in (("attn_qkv", "all_qkv"), ("attn_out", "all_attn_out"),
                       ("mlp.0", "all_mlp_up"), ("mlp.2", "all_mlp_down")):
        per = {n: cfg for n in names if n.endswith(sub)}
        out.append((label, make_plan(model, None, None, None, per)))
    out.append(("head", make_plan(model, None, cfg, None)))
    out.append(("embed", make_plan(model, None, None, cfg)))
    return out
