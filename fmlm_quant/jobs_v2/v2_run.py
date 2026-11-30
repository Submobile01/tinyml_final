"""v2 experiments for the all-4-bit (W4A4 NVFP4) FMLM-B-OWT: free reparameterisations of the
layer inputs (fq.fold) and a sequential GPTQ on the inputs the quantised model sees (fq.gptq_aa).

Stages (each one is resumable):
  smoke      load everything, time one batch, score 64 samples
  build      build the weight sets of the variants below -> RESULTS/v2_weights/<variant>.pt
  screen     teacher-forced KL, logit spread and predictive entropy of every built variant
  foldcheck  the folded full-precision model is the same function; sensitivity to rounding
  eval       Gen PPL (GPT-2 Large) and entropy per variant x steps x seed -> RESULTS/evals.jsonl
  summary    mean and spread over seeds -> fmlm_quant/results_v2/summary.{json,md}

Large outputs go to FQ_ROOT/results, so point FQ_ROOT at a data drive, and run
jobs/job_001_download.py once with the same FQ_ROOT (it writes results/paths.json).

Everything here is simulated quantisation with the exact attention backend: no torch.compile,
no FlexAttention, no Blackwell kernels. Tested on an RTX 4090 with PyTorch 2.6.

  python jobs_v2/v2_run.py smoke
  python jobs_v2/v2_run.py build --variants GPTQ-orig DC+AWQ3+SYM
  python jobs_v2/v2_run.py screen --variants GPTQ-orig DC+AWQ3+SYM
  python jobs_v2/v2_run.py eval --variants BF16 GPTQ-orig DC+AWQ3+SYM --seeds 1 2 3 --steps 1 2 4 8
  python jobs_v2/v2_run.py summary
  (eval / summary: add --embed bf16 to leave the vocab embedding unquantised, --n 256 for a
   quick look)
"""
import argparse
import copy
import dataclasses
import gc
import json
import math
import pathlib
import sys

import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from fq.calib import all_target_names, collect_stats            # noqa: E402
from fq.common import RESULTS, load_all, log, paths, setup_torch  # noqa: E402
from fq.evaluate import run_eval                                # noqa: E402
from fq.genppl import GenPPL, fmlm_tokenizer                    # noqa: E402
from fq.fold import (add_bias, fold, fold_input_scaling, fold_input_shift, input_means,  # noqa: E402
                     input_stats)
from fq.gptq import collect_hessians, gptq_select, rtn_nvfp4    # noqa: E402
from fq.gptq_aa import (SCALE_GRID, gptq_nvfp4_H2, mean_correction, record_states,  # noqa: E402
                        to_layer_basis,
                        sequential_gptq)
from fq.plans import NV4, C, named_plans                        # noqa: E402
from fq.quant import (block_linear_names, get_module, model_size_bytes, quantize_model,  # noqa: E402
                      round_fp4, set_module)
from fq.sampler import FMLMSampler, compare_step, process_output  # noqa: E402
from fq.screen import Screener                                  # noqa: E402

WDIR = RESULTS / "v2_weights"
REPO_OUT = HERE.parent / "results_v2"
TRAJ = {1: 32, 2: 32, 4: 32}                    # as fq.gptq.collect_hessians in job 004l
HOLD = {1: 8, 2: 8, 4: 8, 8: 8}
FOLD3 = ("mlp.0", "attn_qkv", "output_layer.linear")
ALL5 = ("attn_qkv", "attn_out", "mlp.0", "mlp.2", "output_layer.linear")
# Online rotations of the layer inputs (fq.quant.QLinearSim): x Q and W Q, with Q a randomised
# Hadamard matrix of the full input width, or of 16 channels repeated over the NVFP4 blocks.
# Unlike the folds above they are not free: the layer needs an extra transform at run time.
HAD = dict(mode="hadamard", layers=ALL5)
BR16 = dict(mode="block", size=16, layers=ALL5)
RECOMMENDED = "DC+AWQ3+SYM"
# Model-specific pieces; jobs_v2/v2_flm.py replaces them to run the same pipeline on FLM.
Sampler = FMLMSampler
LOAD = load_all
ORIG_CALIB = dict(n_samples=32, steps_list=(1, 2, 4))            # Hessians of fq.gptq, job 004l
STAT_CALIB = dict(n_samples=8, steps_list=(1, 2, 4), batch=4)    # rows for AWQ / held-out choice
# fq.calib.collect_stats keeps the rows of the first model calls. With a many-step sampler those
# are the earliest steps only, so FLM takes its rows evenly from the recorded states instead.
STATS_FROM_STATES = False

# variant -> (kind, options). Unless noted, everything is W4A4 NVFP4 and the embedding is RTN.
#   dc   remove the per-channel mean of the layer input (x - mu, bias + W mu)       } fq.fold,
#   awq  AWQ-style per-channel input scaling (x / s, W s)                          } free
#   seq  sequential GPTQ on the inputs the quantised model sees (fq.gptq_aa)
VARIANTS = {
    "BF16": ("ref", {}),
    "EMB-only": ("emb_only", {}),               # BF16 body and head, W4A4 embedding
    "RTN": ("rtn", {}),
    "GPTQ-orig": ("orig", dict(scale_grid=None)),            # the pipeline of job 004l
    "SEQ-sym": ("seq", dict(asym=False, scale_grid=None)),
    "DC+AWQ3+RTN": ("fold_rtn", dict(dc=FOLD3, awq=FOLD3)),
    "DC+SYM": ("seq", dict(asym=False, scale_grid=None, dc=FOLD3)),
    "AWQ3+SYM": ("seq", dict(asym=False, scale_grid=None, awq=FOLD3)),
    "DC+AWQ3+SYM": ("seq", dict(asym=False, scale_grid=None, dc=FOLD3, awq=FOLD3)),   # recommended
    # the same recipe built from other calibration seeds: how much does a rebuild move the result?
    "DC+AWQ3+SYM-c2": ("seq", dict(asym=False, scale_grid=None, dc=FOLD3, awq=FOLD3, calib_seed=1)),
    # + mean correction of every solved layer through its (unquantised) bias
    "DC+AWQ3+SYM+BC": ("seq", dict(asym=False, scale_grid=None, dc=FOLD3, awq=FOLD3, bc=True)),
    # the mean correction alone: the weights of GPTQ-orig, only the biases move
    "GPTQ-orig+BC": ("orig", dict(scale_grid=None, bc=True)),
    # rotation methods (rot=...); the fq plan "W4A4-NVFP4-Had" is a Hadamard rotation with RTN
    "HAD+RTN": ("fold_rtn", dict(rot=HAD)),
    "DC+HAD+RTN": ("fold_rtn", dict(dc=FOLD3, rot=HAD)),
    "HAD+SYM": ("seq", dict(asym=False, scale_grid=None, rot=HAD)),
    "DC+HAD+SYM": ("seq", dict(asym=False, scale_grid=None, dc=FOLD3, rot=HAD)),
    "BR16+SYM": ("seq", dict(asym=False, scale_grid=None, rot=BR16)),
    "DC+BR16+SYM": ("seq", dict(asym=False, scale_grid=None, dc=FOLD3, rot=BR16)),
    "DC+AWQ3+BR16+SYM": ("seq", dict(asym=False, scale_grid=None, dc=FOLD3, awq=FOLD3, rot=BR16)),
    # the recommended recipe + a rotation only where nothing can be folded
    "DC+AWQ3+HAD2+SYM": ("seq", dict(asym=False, scale_grid=None, dc=FOLD3, awq=FOLD3,
                                     rot=dict(mode="hadamard", layers=("attn_out", "mlp.2")))),
    # Lower Gen PPL, but by making the samples less diverse (see results_v2/README.md):
    "GPTQ-orig+scale": ("orig", dict(scale_grid=SCALE_GRID)),
    "DC+AWQ3+SYM+scale": ("seq", dict(asym=False, scale_grid=SCALE_GRID, dc=FOLD3, awq=FOLD3)),
    "SEQ-asym": ("seq", dict(asym=True, scale_grid=None)),
    "SEQ-asym+scale": ("seq", dict(asym=True, scale_grid=SCALE_GRID)),
}

class GenPPLRecord(GenPPL):
    """fq.genppl.GenPPL (same scoring, same result) that also keeps, per sample, the NLL sum and
    the number of scored tokens of its last call in `self.last`. Paired bootstrap intervals
    need them; the base class only returns per-sample means."""

    @torch.no_grad()
    def __call__(self, texts, max_length=1024):
        enc = self.tok(texts, return_tensors="pt", return_token_type_ids=False,
                       return_attention_mask=True, truncation=True, padding=True,
                       max_length=max_length)
        samples, attn = enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)
        eos = self.tok.eos_token_id
        bs = min(self.batch_size, samples.shape[0])
        sums, counts = [], []
        for i in range(samples.shape[0] // bs):
            s_all, a_all = samples[i * bs:(i + 1) * bs], attn[i * bs:(i + 1) * bs]
            s_i = torch.zeros(s_all.shape[0], dtype=torch.float64, device=self.device)
            c_i = torch.zeros_like(s_i)
            for sc, ac in zip(torch.split(s_all, 1024, dim=-1), torch.split(a_all, 1024, dim=-1)):
                logits = self.model(sc, attention_mask=ac)[0].transpose(-1, -2)
                nlls = F.cross_entropy(logits[..., :-1], sc[..., 1:], reduction="none")
                valid = ((sc == eos).cumsum(-1) == 1)[..., 1:] + (sc != eos)[..., 1:]
                v = valid.to(torch.float64)
                s_i += (nlls.double() * v).sum(-1)
                c_i += v.sum(-1)
            sums.append(s_i.cpu())
            counts.append(c_i.cpu())
        self.last = (torch.cat(sums), torch.cat(counts))
        ppl = math.exp((self.last[0].sum() / self.last[1].sum()).item())
        return ppl, (self.last[0] / self.last[1].clamp(min=1)).tolist()


def nll_path(tag, steps):
    fname = "".join(c if c.isalnum() or c in "-_.+" else "_" for c in tag)   # as fq.evaluate
    return RESULTS / "nll" / f"{fname}_s{steps}.pt"


# The quantised vocab embedding lowers the entropy of the samples on its own (and Gen PPL with
# it). `--embed bf16` keeps it in BF16, to judge the body / head method without that effect.
EMBED = "nvfp4"


def w4a4_plan(model):
    plan = dict({n: p for n, _, p in named_plans(model)}["W4A4-NVFP4"])
    if EMBED == "bf16":
        plan["vocab_embed"] = None
    return plan


def rot_plan(plan, rot):
    """`plan` with the rotation `rot` (HAD, BR16, ...) on the layers it names; the vocab
    embedding is left as it is."""
    if not rot:
        return plan
    plan = dict(plan)
    for n, cfg in plan.items():
        if cfg is None or n == "vocab_embed" or not n.endswith(tuple(rot["layers"])):
            continue
        plan[n] = (dataclasses.replace(cfg, transform="hadamard") if rot["mode"] == "hadamard"
                   else dataclasses.replace(cfg, block_rot=rot["size"]))
    return plan


def make_q(model, weights=None, spec=None):
    """Simulated W4A4 model. `spec` = dict(shift=..., smooth=..., bias=...): shift and scaling
    are folded into the model first (fq.fold), so the result is what fq.deploy would run;
    `weights` are in the folded basis; `bias` holds the mean corrections of the layers."""
    q = copy.deepcopy(model)
    if spec:
        fold(q, spec.get("shift"), spec.get("smooth"))
    quantize_model(q, rot_plan(w4a4_plan(model), (spec or {}).get("rot")))
    for n, Q in (weights or {}).items():
        mod = get_module(q, n)
        mod.Wq.copy_(Q.to(mod.Wq.device, mod.Wq.dtype))
    for n, d in ((spec or {}).get("bias") or {}).items():
        mod = get_module(q, n)
        add_bias(mod, d.to(mod.Wq.device))
    return q


def suffixed(model, suffixes):
    targets = block_linear_names(model) + ["output_layer.linear"]
    return [n for n in targets if n.endswith(tuple(suffixes))]


def awq_scalings(model, suffixes, seed=0, states=None):
    """AWQ search (fq.quant.awq_search, W4A4 objective) on the layers of `model` whose name ends
    with `suffixes`. Returns {layer: s}. awq_search subsamples its calibration rows with the
    global RNG, which is seeded here so that a rebuild gives the same scalings."""
    names = suffixed(model, suffixes)
    if STATS_FROM_STATES:
        stats = input_stats(model, names, states, seed=seed)
    else:
        stats = collect_stats(Sampler(model), names, seed=1234 + seed, **STAT_CALIB)
    plan = dict(w4a4_plan(model))
    for n in names:
        plan[n] = C(NV4, NV4, transform="awq")
    q = copy.deepcopy(model)
    torch.manual_seed(seed)
    quantize_model(q, plan, stats)
    smooth = {n: get_module(q, n).smooth.detach().cpu() for n in names}
    del q, stats
    return smooth


def folded_model(model, opt, states):
    """Full-precision copy of `model` with the variant's reparameterisations folded in (same
    function), and their specification. The means are taken over `states`; the scalings are
    searched on the already shifted model."""
    F = copy.deepcopy(model)
    spec = dict(shift={}, smooth={})
    if opt.get("dc"):
        spec["shift"] = input_means(F, suffixed(F, opt["dc"]), states)
        fold_input_shift(F, spec["shift"])
    if opt.get("awq"):
        spec["smooth"] = awq_scalings(F, opt["awq"], seed=opt.get("calib_seed", 0), states=states)
        fold_input_scaling(F, spec["smooth"])
    return F, spec


def free():
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------
def calib_states(model, cache, cs=0):
    """(training, held-out) network inputs of the sequential methods; `cs` shifts the seeds."""
    if ("train", cs) not in cache:
        cache["train", cs] = record_states(Sampler(model), TRAJ, seed=777 + cs)
        cache["hold", cs] = record_states(Sampler(model), HOLD, seed=4242 + cs)
    return cache["train", cs], cache["hold", cs]


def build_orig(model, opt, cache, targets):
    """The team recipe: per-layer GPTQ on full-precision inputs. (weights, report)."""
    if "Hs" not in cache:
        cache["Hs"], cnt = collect_hessians(Sampler(model), targets, seed=777, **ORIG_CALIB)
        log(f"H from full-precision inputs: {min(cnt.values())} tokens per layer")
    if opt["scale_grid"] is None:                    # exactly the pipeline of job 004l
        if "val" not in cache and STATS_FROM_STATES:
            hold = record_states(Sampler(model), HOLD, seed=4242)
            cache["val"] = input_stats(model, targets, hold)
        if "val" not in cache:
            cache["val"] = collect_stats(Sampler(model), all_target_names(model), **STAT_CALIB)
        G, report = gptq_select(model, targets, cache["Hs"], cache["val"], log=log)
        return {n: G[n] for n in targets}, report
    W = {n: gptq_nvfp4_H2(get_module(model, n).weight, cache["Hs"][n], damp=0.01,
                          scale_grid=opt["scale_grid"]) for n in targets}
    return W, []


def build(model, variant, cache):
    kind, opt = VARIANTS[variant]
    targets = block_linear_names(model) + ["output_layer.linear"]
    if kind == "orig" and not opt.get("bc"):
        return (*build_orig(model, opt, cache, targets), {})
    if kind == "orig":                               # the weights of GPTQ-orig + mean correction
        if (WDIR / "GPTQ-orig.pt").exists():         # exactly the evaluated ones, if built
            obj = _load("GPTQ-orig")
            sc = "bs" in obj                         # an early file holds the weights only
            W = {n: (obj["W"][n].float(), obj["bs"][n] if sc else None, obj["g"][n] if sc else None)
                 for n in targets}
        else:
            W, _ = build_orig(model, opt, cache, targets)
        q = make_q(model, {n: t[0] for n, t in W.items()})
        bias, report = mean_correction(model, q, targets, calib_states(model, cache)[0], log=log)
        del q
        return W, report, dict(bias=bias)
    train, hold = calib_states(model, cache, opt.get("calib_seed", 0))
    F, spec = folded_model(model, opt, train)
    spec["rot"] = opt.get("rot")
    if kind == "fold_rtn":                           # every layer RTN on the folded model
        q = copy.deepcopy(F)
        quantize_model(q, rot_plan(w4a4_plan(model), spec["rot"]))
        return {n: rtn_nvfp4(to_layer_basis(get_module(q, n), get_module(F, n).weight))
                for n in targets}, [], spec
    if kind == "seq":
        log(f"{variant}: {len(train)} training and {len(hold)} held-out forward passes")
        q = copy.deepcopy(F)
        quantize_model(q, rot_plan(w4a4_plan(model), spec["rot"]))
        spec["bias"] = {} if opt.get("bc") else None
        out, report = sequential_gptq(F, q, targets, train, hold, scale_grid=opt["scale_grid"],
                                      asym=opt["asym"], log=log, bias=spec["bias"])
        del q, F
        return dict(out), report, spec
    raise ValueError(variant)


def _load(variant):
    obj = torch.load(WDIR / f"{variant}.pt", weights_only=True)
    if not isinstance(obj.get("W"), dict):           # first files: a plain {layer: weight}
        return dict(W=obj, spec=dict(shift={}, smooth={}, bias={}))
    obj["spec"] = dict(shift=obj.get("shift") or {}, smooth=obj.get("smooth") or {},
                       bias=obj.get("bias") or {}, rot=obj.get("rot"))
    return obj


NO_FILE = ("ref", "rtn", "emb_only")             # kinds without a weight file


def load_weights(variant):
    """(weights in the folded basis, fold specification); (None, None) without a weight file."""
    if VARIANTS[variant][0] in NO_FILE:
        return None, None
    obj = _load(variant)
    return obj["W"], obj["spec"]


def load_given_w(variant):
    """For fq.deploy.deploy(..., given_w=...): ({layer: (Q, bs, g)}, fold specification).
    Q is snapped back onto the NVFP4 grid (the file stores it in BF16). Apply the specification
    with fq.fold.fold(model, spec["shift"], spec["smooth"]) before calling deploy."""
    obj = _load(variant)
    if obj["spec"].get("rot"):
        raise ValueError(f"{variant} rotates layer inputs at run time; fq.deploy has no kernel for that")
    if not obj.get("bs"):
        raise ValueError(f"{variant}.pt stores no block scales (an early weight file, or built from one); "
                         "rebuild it with `build --force` before deploying")
    given = {}
    for n, w in obj["W"].items():
        bs, g = obj["bs"][n], obj["g"][n]
        N, K = w.shape
        step = bs[..., None] * g
        given[n] = ((round_fp4(w.float().reshape(N, K // 16, 16) / step) * step).reshape(N, K), bs, g)
    return given, obj["spec"]


def sampler_for(model, variant):
    kind = VARIANTS[variant][0]
    if kind == "ref":
        return Sampler(model), None
    if kind == "emb_only":
        q = quantize_model(copy.deepcopy(model), {"vocab_embed": C(NV4, NV4)})
    else:
        q = make_q(model, *load_weights(variant))
    return Sampler(q), q


# ---------------------------------------------------------------------------------------
def stage_smoke(model, tok, P, args):
    s = Sampler(model)
    ev = GenPPL(P["openai-community/gpt2-large"])
    for steps in (1, 4):
        r = run_eval(s, tok, ev, "smoke-BF16", steps, n=64, batch=32, seed=1, save_tokens=False)
        log("smoke", {k: r[k] for k in ("steps", "gen_ppl", "entropy", "gen_seconds", "peak_mem_gb")})
    q = make_q(model)
    r = run_eval(Sampler(q), tok, ev, "smoke-RTN", 1, n=64, batch=32, seed=1, save_tokens=False)
    log("smoke RTN", {k: r[k] for k in ("steps", "gen_ppl", "entropy", "gen_seconds", "peak_mem_gb")})


def stage_build(model, tok, P, args):
    WDIR.mkdir(parents=True, exist_ok=True)
    REPO_OUT.mkdir(exist_ok=True)
    cache = {}
    for v in args.variants:
        if VARIANTS[v][0] in NO_FILE or ((WDIR / f"{v}.pt").exists() and not args.force):
            continue
        log(f"=== building {v}")
        W, report, spec = build(model, v, cache)
        torch.save(dict(W={n: t[0].to(torch.bfloat16).cpu() for n, t in W.items()},
                        bs={n: t[1].float().cpu() for n, t in W.items() if t[1] is not None},
                        g={n: t[2].float().cpu() for n, t in W.items() if t[2] is not None},
                        shift=spec.get("shift", {}), smooth=spec.get("smooth", {}),
                        bias=spec.get("bias") or {}, rot=spec.get("rot")),
                   WDIR / f"{v}.pt")
        if report:                                   # per-layer errors of the GPTQ builds
            (REPO_OUT / f"build_{v}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        del W
        free()
    log("BUILD_DONE")


@torch.no_grad()
def output_stats(m, scr):
    """On the screening states of steps 2-4: mean entropy of the predicted token distribution
    (nats) and mean standard deviation of the logits over the vocabulary."""
    H = S = n = 0.0
    for x, tc, tt in scr.mid:
        h = m.trunk(x, m.cond(tc, tt))
        for s0 in range(0, h.shape[1], 128):
            raw = m.head(h[:, s0:s0 + 128]).float()
            lp = process_output(raw)
            H += -(lp.exp() * lp).sum().item()
            S += raw.std(-1).sum().item()
            n += raw.shape[0] * raw.shape[1]
    return H / n, S / n


def stage_screen(model, tok, P, args):
    """KL / top-1 agreement against the BF16 model, plus two signs of a *biased* model that KL
    does not show: the logit spread relative to BF16 (below 1: the outputs are shrunk towards
    their mean, which lowers the diversity of the samples) and the predictive entropy."""
    REPO_OUT.mkdir(exist_ok=True)
    scr = Screener(model, B=8)
    ref_H, ref_S = output_stats(model, scr)
    rows = [dict(variant="BF16", pred_entropy=round(ref_H, 4), logit_std_ratio=1.0)]
    for v in args.variants:
        if VARIANTS[v][0] == "ref":
            continue
        _, q = sampler_for(model, v)
        H, S = output_stats(q, scr)
        row = dict(variant=v, **scr.evaluate(q), pred_entropy=round(H, 4),
                   logit_std_ratio=round(S / ref_S, 4))
        if VARIANTS[v][0] != "emb_only":             # packed weight size, fq.quant's convention
            row["packed_mib"] = round(model_size_bytes(model, w4a4_plan(model)) / 2 ** 20, 1)
        rows.append(row)
        log("[screen]", row)
        del q
        free()
    name = "screen" + ("" if EMBED == "nvfp4" else "_embBF16")
    (REPO_OUT / f"{name}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


def stage_rank(model, tok, P, args):
    """Leave-one-out sensitivity of a built variant: put one layer, or one whole block, of the
    quantised model back to full precision and measure how much closer the model gets to BF16.
    Layers: screening KL (deterministic). Blocks: also Gen PPL and entropy of --n samples at
    the first of --steps (use --n 256; single layers are below the noise of Gen PPL).
    Writes results_v2/rank_<variant>.json."""
    scr = Screener(model, B=8)
    ev = GenPPL(P["openai-community/gpt2-large"])
    for v in args.variants:
        if VARIANTS[v][0] in NO_FILE:
            continue
        W, spec = load_weights(v)
        base = fold(copy.deepcopy(model), spec["shift"], spec["smooth"])
        q = make_q(model, W, spec)
        names = block_linear_names(model) + ["output_layer.linear"]
        full = scr.evaluate(q)
        layers = []
        for n in names:
            keep = get_module(q, n)
            set_module(q, n, get_module(base, n))
            m = scr.evaluate(q)
            set_module(q, n, keep)
            layers.append(dict(layer=n, kl_1step=m["kl_1step"], kl_mid=m["kl_mid"],
                               gain_1step=round(full["kl_1step"] - m["kl_1step"], 5),
                               gain_mid=round(full["kl_mid"] - m["kl_mid"], 5)))
        layers.sort(key=lambda r: -(r["gain_1step"] + r["gain_mid"]))
        for r in layers[:10]:
            log("[rank]", r)
        groups = [("none", [])] + [(f"block {i}", [n for n in names if n.startswith(f"blocks.{i}.")])
                                   for i in range(len(model.blocks))] + [("head", ["output_layer.linear"])]
        blocks = []
        for label, members in groups:
            keep = {n: get_module(q, n) for n in members}
            for n in members:
                set_module(q, n, get_module(base, n))
            m = scr.evaluate(q)
            r = run_eval(Sampler(q), tok, ev, f"rank:{v}:{label}", args.steps[0], n=args.n,
                         batch=32, seed=1, save_tokens=False)
            for n, mod in keep.items():
                set_module(q, n, mod)
            blocks.append(dict(restored=label, kl_1step=m["kl_1step"], kl_mid=m["kl_mid"],
                               gen_ppl=r["gen_ppl"], entropy=r["entropy"]))
            log("[rank]", blocks[-1])
        REPO_OUT.mkdir(exist_ok=True)
        (REPO_OUT / f"rank_{v}.json").write_text(
            json.dumps(dict(variant=v, embed=EMBED, steps=args.steps[0], samples=args.n,
                            all_quantised=full, layers=layers, blocks=blocks), indent=1),
            encoding="utf-8")
        del q, base
        free()


def stage_foldcheck(model, tok, P, args):
    """Check of fq.fold on the real model, for every variant with a fold specification:
      fp_original_vs_folded   full-precision models (BF16 autocast); must be ~0: same function
      quantised               screening KL of the folded quantised model
      quantised_vs_perturbed  that model against a copy whose fold specification is multiplied
                              by (1 + 2^-9), a change the full-precision function does not see
    The last row is far from 0: a quantised network amplifies rounding-level differences (each
    flipped rounding decision moves an activation by a whole quantisation step). So two correct
    implementations of the same quantised model, e.g. this simulation and the real kernels,
    cannot be expected to agree token by token; compare them on Gen PPL."""
    scr = Screener(model, B=8)

    def kl_mid(a, b):
        r = [compare_step(a, b, x, x, tc, tt) for x, tc, tt in scr.mid]
        return dict(kl=round(sum(p[0] for p in r) / len(r), 6),
                    agree=round(sum(p[1] for p in r) / len(r), 4))

    rows = []
    for v in args.variants:
        if VARIANTS[v][0] in NO_FILE:
            continue
        W, spec = load_weights(v)
        if not (spec["shift"] or spec["smooth"]):
            continue
        fp_fold = fold(copy.deepcopy(model), spec["shift"], spec["smooth"])
        q_fold = make_q(model, W, spec)
        pert = dict(spec, **{k: {n: t * (1 + 2.0 ** -9) for n, t in spec[k].items()}
                             for k in ("shift", "smooth")})
        q_pert = make_q(model, W, pert)
        row = dict(variant=v, fp_original_vs_folded=kl_mid(model, fp_fold),
                   quantised=scr.evaluate(q_fold), quantised_vs_perturbed=kl_mid(q_fold, q_pert))
        rows.append(row)
        log("[foldcheck]", row)
        del fp_fold, q_fold, q_pert
        free()
    REPO_OUT.mkdir(exist_ok=True)
    (REPO_OUT / "foldcheck.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


def stage_eval(model, tok, P, args):
    ev = GenPPLRecord(P["openai-community/gpt2-large"])
    (RESULTS / "nll").mkdir(exist_ok=True)
    path = RESULTS / "evals.jsonl"
    done = set()
    if path.exists() and not args.force:             # --force: run the requested points again
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("n") == args.n:
                done.add((r["tag"], r["steps"]))
    suffix = "" if EMBED == "nvfp4" else ".embBF16"
    for v in args.variants:
        if v in ("BF16", "EMB-only") and suffix:     # the embedding option does not apply
            continue
        tag = lambda sd: f"{v}{suffix}.seed{sd}"  # noqa: E731
        todo = [(sd, st) for sd in args.seeds for st in args.steps if (tag(sd), st) not in done]
        if not todo:
            continue
        s, q = sampler_for(model, v)
        for seed, steps in todo:
            run_eval(s, tok, ev, tag(seed), steps, n=args.n, batch=args.batch, seed=seed,
                     save_tokens=args.n >= 1024,     # 4 MB per run; `paired` reads them
                     extra=dict(variant=v, embed="bf16" if v == "BF16" else EMBED, attn="custom",
                                simulated=v != "BF16", torch=torch.__version__,
                                gpu=torch.cuda.get_device_name(0)))
            if args.n >= 1024:
                torch.save(dict(nll_sum=ev.last[0], count=ev.last[1]), nll_path(tag(seed), steps))
        del s, q
        free()
    log("EVAL_DONE")


def stage_summary(model, tok, P, args):
    rows = [json.loads(l) for l in (RESULTS / "evals.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r.get("variant") in VARIANTS and r.get("n") == args.n
            and (r["variant"] == "BF16" or r.get("embed", "nvfp4") == EMBED)]
    cell = {}
    for r in rows:
        cell.setdefault((r["variant"], r["steps"]), {})[r["seed"]] = (r["gen_ppl"], r["entropy"])
    steps_all = sorted({k[1] for k in cell})
    ref = {s: cell[("BF16", s)] for s in steps_all if ("BF16", s) in cell}
    ref_mean = {s: sum(v[0] for v in d.values()) / len(d) for s, d in ref.items()}

    def equiv_steps(ppl):
        ss = sorted(ref_mean)
        for a, b in zip(ss, ss[1:]):
            pa, pb = ref_mean[a], ref_mean[b]
            if pb <= ppl <= pa:
                return a * (b / a) ** ((math.log(pa) - math.log(ppl)) / (math.log(pa) - math.log(pb)))
        return None

    out = []
    for (v, s), d in sorted(cell.items(), key=lambda kv: (list(VARIANTS).index(kv[0][0]), kv[0][1])):
        ppl = [x[0] for x in d.values()]
        mean = sum(ppl) / len(ppl)
        sd = (sum((p - mean) ** 2 for p in ppl) / (len(ppl) - 1)) ** 0.5 if len(ppl) > 1 else None
        paired = [d[k][0] - ref[s][k][0] for k in d if s in ref and k in ref[s]]
        pm = sum(paired) / len(paired) if paired else None
        psd = ((sum((p - pm) ** 2 for p in paired) / (len(paired) - 1)) ** 0.5
               if len(paired) > 1 else None)
        ent = [d[k][1] - ref[s][k][1] for k in d if s in ref and k in ref[s]]
        eq = equiv_steps(mean)
        out.append(dict(variant=v, steps=s, seeds=sorted(d), gen_ppl_mean=round(mean, 2),
                        gen_ppl_sd=None if sd is None else round(sd, 2),
                        entropy_mean=round(sum(x[1] for x in d.values()) / len(d), 4),
                        delta_vs_bf16_mean=None if pm is None else round(pm, 2),
                        delta_vs_bf16_sd=None if psd is None else round(psd, 2),
                        entropy_delta_vs_bf16=round(sum(ent) / len(ent), 4) if ent else None,
                        bf16_equiv_steps=None if eq is None else round(eq, 2)))
    REPO_OUT.mkdir(exist_ok=True)
    name = "summary" + ("" if EMBED == "nvfp4" else "_embBF16") + ("" if args.n == 1024 else f"_n{args.n}")
    (REPO_OUT / f"{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    f = lambda x, n=1: "-" if x is None else f"{x:.{n}f}"  # noqa: E731
    lines = [f"Vocab embedding: {EMBED}; {args.n} samples per seed. Deltas are paired with the BF16 "
             "run of the same seed.", "",
             "| variant | steps | seeds | Gen PPL mean | sd | paired delta vs BF16 | sd | entropy | "
             "entropy delta vs BF16 | BF16-equivalent steps |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in out:
        lines.append(f"| {r['variant']} | {r['steps']} | {len(r['seeds'])} | {f(r['gen_ppl_mean'])} | "
                     f"{f(r['gen_ppl_sd'])} | {f(r['delta_vs_bf16_mean'])} | {f(r['delta_vs_bf16_sd'])} | "
                     f"{f(r['entropy_mean'], 3)} | {f(r['entropy_delta_vs_bf16'], 3)} | "
                     f"{f(r['bf16_equiv_steps'], 2)} |")
    (REPO_OUT / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def _mean_nll(rec, idx=None):
    """Token-weighted mean NLL of a run (log Gen PPL), or of bootstrap resamples idx (B, n)."""
    s, c = rec["nll_sum"], rec["count"]
    if idx is not None:
        s, c = s[idx], c[idx]
    return s.sum(-1) / c.sum(-1)


def _entropies(tokens):
    out = []
    for row in tokens:
        _, c = torch.unique(row, return_counts=True)
        p = c.double() / c.sum()
        out.append(torch.special.entr(p).sum())
    return torch.stack(out)


def stage_paired(model, tok, P, args):
    """Paired comparison against BF16, as in the A/B report: with the same seed, batch size and
    step count, sample i starts from the same Gaussian noise in every configuration, so the
    configurations are compared sample by sample.

      loss = exp(mean NLL - mean NLL of BF16) - 1, token-weighted (the Gen PPL ratio minus 1);
      95% interval from 2000 bootstrap resamples of the samples (both runs resampled alike).
      The interval covers the choice of generated samples only: not the calibration data, not
      the difference between two correct implementations (see the foldcheck stage).

    Uses RESULTS/nll/*.pt; a run whose record is missing but whose tokens were saved is rescored
    first. Writes results_v2/paired[_embBF16].{json,md}."""
    suffix = "" if EMBED == "nvfp4" else ".embBF16"
    ev = None

    def record(tag, steps):
        nonlocal ev
        path = nll_path(tag, steps)
        tpath = RESULTS / "samples" / (path.stem + ".pt")
        tokens = torch.load(tpath, weights_only=True).long() if tpath.exists() else None
        if tokens is not None and tokens.shape[0] != args.n:
            tokens = None                            # saved by a run with another --n
        if not path.exists():
            if tokens is None:
                return None
            ev = ev or GenPPLRecord(P["openai-community/gpt2-large"])
            ev(tok.batch_decode(tokens))
            path.parent.mkdir(exist_ok=True)
            torch.save(dict(nll_sum=ev.last[0], count=ev.last[1]), path)
            log(f"rescored {path.stem}")
        rec = torch.load(path, weights_only=True)
        if rec["count"].numel() != args.n:
            return None
        rec["entropy"] = None if tokens is None else _entropies(tokens)
        return rec

    def boot(f, n, g):
        idx = torch.randint(n, (2000, n), generator=g)
        v = f(idx)
        return [round(torch.quantile(v, q).item(), 5) for q in (0.025, 0.975)]

    rows = []
    for seed in args.seeds:
        for steps in args.steps:
            ref = record(f"BF16.seed{seed}", steps)
            base = record(f"GPTQ-orig{suffix}.seed{seed}", steps)
            if ref is None:
                continue
            for v in args.variants:
                if v == "BF16" or (v == "EMB-only" and suffix):   # the embedding option does not apply
                    continue
                r = record(f"{v}{suffix}.seed{seed}", steps)
                if r is None:
                    continue
                n = r["count"].numel()
                g = torch.Generator().manual_seed(0)
                nll = _mean_nll
                row = dict(variant=v, embed=EMBED, seed=seed, steps=steps, samples=n,
                           gen_ppl=round(math.exp(nll(r)), 2), bf16_gen_ppl=round(math.exp(nll(ref)), 2),
                           loss=round(math.exp(nll(r) - nll(ref)) - 1, 5),
                           loss_ci=boot(lambda i: torch.exp(nll(r, i) - nll(ref, i)) - 1, n, g))
                if base is not None and v != "GPTQ-orig":
                    row.update(vs_gptq=round(math.exp(nll(r) - nll(base)) - 1, 5),
                               vs_gptq_ci=boot(lambda i: torch.exp(nll(r, i) - nll(base, i)) - 1, n, g))
                rec = record(f"{RECOMMENDED}{suffix}.seed{seed}", steps)
                if rec is not None and v not in (RECOMMENDED, "EMB-only"):
                    row.update(vs_rec=round(math.exp(nll(r) - nll(rec)) - 1, 5),
                               vs_rec_ci=boot(lambda i: torch.exp(nll(r, i) - nll(rec, i)) - 1, n, g))
                if r["entropy"] is not None and ref["entropy"] is not None:
                    e, e0 = r["entropy"], ref["entropy"]
                    row.update(entropy=round(e.mean().item(), 4),
                               entropy_delta=round((e - e0).mean().item(), 4),
                               entropy_delta_ci=boot(lambda i: (e[i] - e0[i]).mean(-1), n, g))
                rows.append(row)
                log("[paired]", row)
    REPO_OUT.mkdir(exist_ok=True)
    name = "paired" + ("" if EMBED == "nvfp4" else "_embBF16")
    (REPO_OUT / f"{name}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    pct = lambda x: f"{100 * x:+.1f}%"  # noqa: E731
    ci = lambda c, s=100: f"[{s * c[0]:+.1f}, {s * c[1]:+.1f}]"  # noqa: E731
    lines = [f"Vocab embedding: {EMBED}. Paired with the BF16 run of the same seed and step count; "
             "95% bootstrap intervals over the generated samples.", "",
             f"| variant | seed | steps | Gen PPL | vs BF16 | 95% | vs GPTQ-orig | 95% | vs {RECOMMENDED} "
             "| 95% | entropy | entropy - BF16 | 95% |",
             "|---|---:|---:|---:|---:|---|---:|---|---:|---|---:|---:|---|"]
    for r in sorted(rows, key=lambda r: (r["seed"], list(VARIANTS).index(r["variant"]), r["steps"])):
        lines.append(
            f"| {r['variant']} | {r['seed']} | {r['steps']} | {r['gen_ppl']:.1f} | {pct(r['loss'])} | "
            f"{ci(r['loss_ci'])} | {pct(r['vs_gptq']) if 'vs_gptq' in r else '-'} | "
            f"{ci(r['vs_gptq_ci']) if 'vs_gptq' in r else '-'} | "
            f"{pct(r['vs_rec']) if 'vs_rec' in r else '-'} | "
            f"{ci(r['vs_rec_ci']) if 'vs_rec' in r else '-'} | "
            + (f"{r['entropy']:.3f} | {r['entropy_delta']:+.3f} | [{r['entropy_delta_ci'][0]:+.3f}, "
               f"{r['entropy_delta_ci'][1]:+.3f}] |" if "entropy" in r else "- | - | - |"))
    (REPO_OUT / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["smoke", "build", "screen", "foldcheck", "rank", "eval",
                                      "summary", "paired"])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--steps", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=32, help="eval: generation batch size")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--embed", choices=["nvfp4", "bf16"], default="nvfp4",
                    help="screen / eval / summary: vocab embedding W4A4 (default) or left in BF16")
    ap.add_argument("--gpu-fraction", type=float, default=None,
                    help="cap this process's share of GPU memory (the allocator otherwise keeps "
                         "far more than it needs; useful when the GPU is shared)")
    args = ap.parse_args()
    global EMBED
    EMBED = args.embed
    setup_torch()
    torch.set_num_threads(8)
    if args.stage == "summary":
        return stage_summary(None, None, None, args)
    if args.gpu_fraction:
        torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    if args.stage == "paired":                       # needs the tokenizer, not the FMLM model
        P = paths()
        return stage_paired(None, fmlm_tokenizer(P["openai-community/gpt2"]), P, args)
    model, tok, P = LOAD()
    log(f"torch {torch.__version__} on {torch.cuda.get_device_name(0)}; results in {RESULTS}")
    globals()[f"stage_{args.stage}"](model, tok, P, args)


if __name__ == "__main__":
    main()
