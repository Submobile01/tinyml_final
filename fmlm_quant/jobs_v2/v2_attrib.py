"""Where does the remaining 4-bit error come from? Partial quantisations.

Each row quantises only part of the model (weights only, activations only, body only, ...) and
reports the screening KL against the BF16 model and, with --genppl N, Gen PPL and entropy of
N samples (seed 1). Weights, where quantised, are a v2 weight set (default: GPTQ-orig); a fold
specification of the variant is folded into the model first. Writes fmlm_quant/results_v2/attribution_<weights>[_genppl<steps>].json.

  python jobs_v2/v2_attrib.py --weights GPTQ-orig --genppl 256 --steps 4
"""
import argparse
import copy
import gc
import json
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from fq.common import load_all, log, setup_torch                # noqa: E402
from fq.evaluate import run_eval                                # noqa: E402
from fq.fold import fold                                        # noqa: E402
from fq.genppl import GenPPL                                    # noqa: E402
from fq.plans import NONE, NV4, C, make_plan                    # noqa: E402
from fq.quant import block_linear_names, get_module, quantize_model  # noqa: E402
from fq.sampler import FMLMSampler                              # noqa: E402
from fq.screen import Screener                                  # noqa: E402
from v2_run import load_weights                                 # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="GPTQ-orig")
ap.add_argument("--genppl", type=int, default=0, help="also score this many samples per row")
ap.add_argument("--steps", type=int, default=4)
args = ap.parse_args()

setup_torch()
torch.set_num_threads(8)
model, tok, P = load_all()
G, spec = load_weights(args.weights)
# The variant's reparameterisation is folded in first (same function), so "weights only" and
# "activations only" refer to the layers of the folded model, which is what would be deployed.
base = fold(copy.deepcopy(model), spec["shift"], spec["smooth"])
body = block_linear_names(model)
scr = Screener(model, B=8)
W4A4, W4, A4 = C(NV4, NV4), C(NV4, NONE), C(NONE, NV4)


def only(sub, cfg):
    return {n: cfg for n in body if n.endswith(sub)}


ROWS = [
    ("all: W4A4 body + head + embed", make_plan(model, W4A4, W4A4, W4A4)),
    ("W4A4 body + head, embed BF16", make_plan(model, W4A4, W4A4, None)),
    ("W4A4 body only", make_plan(model, W4A4, None, None)),
    ("W4A4 head only", make_plan(model, None, W4A4, None)),
    ("W4A4 embed only", make_plan(model, None, None, W4A4)),
    ("weights only (W4A16), body + head", make_plan(model, W4, W4, None)),
    ("activations only (W16A4), body + head", make_plan(model, A4, A4, None)),
    ("weights only, body", make_plan(model, W4, None, None)),
    ("activations only, body", make_plan(model, A4, None, None)),
    ("activations only: attn_qkv inputs", make_plan(model, None, None, None, only("attn_qkv", A4))),
    ("activations only: attn_out inputs", make_plan(model, None, None, None, only("attn_out", A4))),
    ("activations only: mlp.0 inputs", make_plan(model, None, None, None, only("mlp.0", A4))),
    ("activations only: mlp.2 inputs", make_plan(model, None, None, None, only("mlp.2", A4))),
    ("weights only: attn_qkv", make_plan(model, None, None, None, only("attn_qkv", W4))),
    ("weights only: attn_out", make_plan(model, None, None, None, only("attn_out", W4))),
    ("weights only: mlp.0", make_plan(model, None, None, None, only("mlp.0", W4))),
    ("weights only: mlp.2", make_plan(model, None, None, None, only("mlp.2", W4))),
]

ev = GenPPL(P["openai-community/gpt2-large"]) if args.genppl else None
out = []
if ev:                                           # the reference point of the same protocol
    r = run_eval(FMLMSampler(model), tok, ev, "attrib:BF16", args.steps, n=args.genppl, batch=32,
                 seed=1, save_tokens=False)
    out.append(dict(part="none (BF16)", gen_ppl=r["gen_ppl"], entropy=r["entropy"]))
for name, plan in ROWS:
    q = copy.deepcopy(base)
    quantize_model(q, plan)
    for n, cfg in plan.items():
        if cfg is not None and cfg.w.fmt != "none" and n in G:
            mod = get_module(q, n)
            mod.Wq.copy_(G[n].to(mod.Wq.device, mod.Wq.dtype))
    row = dict(part=name, **scr.evaluate(q))
    if ev:                                       # KL does not predict Gen PPL well: measure it
        r = run_eval(FMLMSampler(q), tok, ev, f"attrib:{args.weights}:{name}", args.steps,
                     n=args.genppl, batch=32, seed=1, save_tokens=False)
        row.update(gen_ppl=r["gen_ppl"], entropy=r["entropy"])
    out.append(row)
    log(f"{name:42s} KL 1-step {row['kl_1step']:.4f}  mid {row['kl_mid']:.4f}  "
        f"top-1 {row['agree_1step']:.3f} / {row['agree_mid']:.3f}"
        + (f"  Gen PPL {row['gen_ppl']:.1f}  entropy {row['entropy']:.3f}" if ev else ""))
    del q
    gc.collect()
    torch.cuda.empty_cache()

dst = HERE.parent / "results_v2"
dst.mkdir(exist_ok=True)
tag = f"attribution_{args.weights}" + (f"_genppl{args.steps}" if ev else "")
(dst / f"{tag}.json").write_text(
    json.dumps(dict(weights=args.weights, steps=args.steps if ev else None,
                    samples=args.genppl or None, rows=out), indent=1), encoding="utf-8")
