"""Run a v2 weight set on the real NVFP4 kernels: Gen PPL, speed and memory.

NEEDS A BLACKWELL GPU (sm_120) and the environment of jobs/job_000_setup.py. The v2 work was
done on an RTX 4090, where the FP4 kernel does not exist, so THIS SCRIPT HAS NOT BEEN RUN.
It repeats section 3 of jobs/job_004l_gptq_v2.py with two changes: the weights come from
RESULTS/v2_weights/<variant>.pt, and the per-channel input shifts / scalings of that variant
are folded into the model first (fq.fold), so the kernels are untouched. A shift gives
attn_qkv a bias, which fq.deploy passes on like the biases of the MLP layers.

Build the weight set on the same machine first (a few minutes, simulated quantisation):

  python jobs_v2/v2_run.py build --variants DC+AWQ3+SYM
  python jobs_v2/v2_deploy_blackwell.py --variant DC+AWQ3+SYM
"""
import argparse
import copy
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import fq.model as fm                                           # noqa: E402
import fq.nvfp4 as fn                                           # noqa: E402
from fq.common import load_all, log, setup_torch               # noqa: E402
from fq.deploy import deploy, embed_bytes, weight_bytes         # noqa: E402
from fq.evaluate import run_eval                                # noqa: E402
from fq.fold import add_bias, fold                              # noqa: E402
from fq.quant import get_module                                 # noqa: E402
from fq.genppl import GenPPL                                    # noqa: E402
from fq.sampler import FMLMSampler                              # noqa: E402
from v2_run import load_given_w                                 # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--variant", required=True)
ap.add_argument("--steps", nargs="+", type=int, default=[1, 4])
ap.add_argument("--kind", default="nvfp4t", choices=["nvfp4", "nvfp4t"],
                help="nvfp4t = traceable custom-op GEMM (what job 004l used when its check passed)")
ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()

setup_torch()
fm.set_attn_backend("flex")
model, tok, P = load_all()
ev = GenPPL(P["openai-community/gpt2-large"])
given, spec = load_given_w(args.variant)
log(f"{args.variant}: {len(given)} NVFP4 weight tensors, input shift on {len(spec['shift'])} "
    f"and input scaling on {len(spec['smooth'])} layers")

fn.set_compiled_quant(True)
base = copy.deepcopy(model).cpu()
fold(base, spec["shift"], spec["smooth"])
for name, delta in spec["bias"].items():             # mean corrections of the solved layers
    add_bias(get_module(base, name), delta)
torch._dynamo.reset()
m = deploy(base, body=args.kind, head=args.kind, embed=args.kind, small="bf16",
           given_w=given).to("cuda").eval()
wb, eb = weight_bytes(m), embed_bytes(m)
m.trunk = torch.compile(m.trunk, dynamic=False)
m.head = torch.compile(m.head, dynamic=False)
s = FMLMSampler(m, fused=True)
for steps in args.steps:
    run_eval(s, tok, ev, f"deploy:{args.variant}", steps, n=1024, batch=32, seed=args.seed,
             mode="fast",
             extra=dict(weight_mib=round(wb / 2**20, 1), embed_mib=round(eb / 2**20, 1),
                        real_kernels=True, fused=True, compiled=True, attn="flex",
                        nvfp4_kind=args.kind, variant=args.variant))
fn.set_compiled_quant(False)
log("V2_DEPLOY_DONE")
