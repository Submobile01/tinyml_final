"""Simulate the NVFP4 W4A4 quality experiments in poster Figures 1–3.

Run build, eval, then paired under the same FQ_ROOT. The default FMLM sweep
includes the four-step ablation and both methods at 1, 2, 4, 8 and 16 steps.
v2_flm.py configures this pipeline for the 128-step teacher comparison.
"""
import argparse
import copy
import gc
import json
import math
import pathlib
import sys
from tempfile import NamedTemporaryFile

import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from fq.calib import all_target_names, collect_stats
from fq.common import RESULTS, load_all, log, setup_torch
from fq.evaluate import run_eval
from fq.fold import fold, fold_input_scaling, fold_input_shift, input_means, input_stats
from fq.genppl import GenPPL
from fq.gptq import collect_hessians, gptq_select
from fq.gptq_aa import record_states, sequential_gptq
from fq.plans import NV4, C, w4a4_plan
from fq.quant import block_linear_names, get_module, quantize_model, round_fp4
from fq.sampler import FMLMSampler

WDIR = RESULTS / "v2_weights"
N_SAMPLES = 1024
FOLD3 = ("mlp.0", "attn_qkv", "output_layer.linear")

# v2_flm.py overrides the sampling and calibration settings for the teacher.
Sampler = FMLMSampler
LOAD = load_all
TRAJ = {1: 32, 2: 32, 4: 32}
HOLD = {1: 8, 2: 8, 4: 8, 8: 8}
ORIG_CALIB = dict(n_samples=32, steps_list=(1, 2, 4))
STAT_CALIB = dict(n_samples=8, steps_list=(1, 2, 4), batch=4)
STATS_FROM_STATES = False

# Centering and scaling are independent ablations of symmetric sequential GPTQ.
FOLDS = {
    "SEQ-sym": {},
    "AWQ3+SYM": dict(awq=FOLD3),
    "DC+SYM": dict(dc=FOLD3),
    "DC+AWQ3+SYM": dict(dc=FOLD3, awq=FOLD3),
}
COMPARISON = ("BF16", "GPTQ-orig", "DC+AWQ3+SYM")
VARIANTS = ("BF16", "RTN", "GPTQ-orig", *FOLDS)
SETTINGS = {1: COMPARISON, 2: COMPARISON, 4: VARIANTS, 8: COMPARISON, 16: COMPARISON}
BATCH = 32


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


def save_checkpoint(data, path):
    """Keep an interrupted GPU run from leaving a partial checkpoint in the cache."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp_path = pathlib.Path(tmp.name)
    try:
        torch.save(data, temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def make_q(model, variant):
    """Fold the saved shifts and scalings, then install the solved W4A4 weights."""
    q = copy.deepcopy(model)
    if variant == "RTN":
        return quantize_model(q, w4a4_plan(model))
    obj = _load(variant)
    fold(q, obj["spec"]["shift"], obj["spec"]["smooth"])
    quantize_model(q, w4a4_plan(model))
    for name, weight in obj["W"].items():
        mod = get_module(q, name)
        mod.Wq.copy_(weight.to(mod.Wq.device, mod.Wq.dtype))
    return q


def suffixed(model, suffixes):
    targets = block_linear_names(model) + ["output_layer.linear"]
    return [n for n in targets if n.endswith(tuple(suffixes))]


def awq_scalings(model, suffixes, states):
    """AWQ search (fq.quant.awq_search, W4A4 objective) on the layers of `model` whose name ends
    with `suffixes`. Returns {layer: s}. awq_search subsamples its calibration rows with the
    global RNG, which is seeded here so that a rebuild gives the same scalings."""
    names = suffixed(model, suffixes)
    if STATS_FROM_STATES:
        stats = input_stats(model, names, states, seed=0)
    else:
        stats = collect_stats(Sampler(model), names, seed=1234, **STAT_CALIB)
    plan = w4a4_plan(model)
    for n in names:
        plan[n] = C(NV4, NV4, transform="awq")
    q = copy.deepcopy(model)
    torch.manual_seed(0)
    quantize_model(q, plan, stats)
    smooth = {n: get_module(q, n).smooth.detach().cpu() for n in names}
    del q, stats
    return smooth


def folded_model(model, opt, states):
    """Full-precision copy of `model` with the variant's reparameterisations folded in (same
    function), and their specification. The means are taken over `states`; the scalings are
    searched on the already shifted model."""
    ref = copy.deepcopy(model)
    spec = dict(shift={}, smooth={})
    if opt.get("dc"):
        spec["shift"] = input_means(ref, suffixed(ref, opt["dc"]), states)
        fold_input_shift(ref, spec["shift"])
    if opt.get("awq"):
        spec["smooth"] = awq_scalings(ref, opt["awq"], states)
        fold_input_scaling(ref, spec["smooth"])
    return ref, spec


def free():
    gc.collect()
    torch.cuda.empty_cache()


def build(model, variant, cache):
    targets = block_linear_names(model) + ["output_layer.linear"]
    if variant == "GPTQ-orig":
        # Baseline weight fit on full-precision inputs with held-out damping selection.
        hessians, _ = collect_hessians(Sampler(model), targets, seed=777, **ORIG_CALIB)
        if STATS_FROM_STATES:
            hold = record_states(Sampler(model), HOLD, seed=4242)
            val = input_stats(model, targets, hold)
        else:
            val = collect_stats(Sampler(model), all_target_names(model), **STAT_CALIB)
        weights, report = gptq_select(model, targets, hessians, val, log=log)
        return weights, report, {}

    if "train" not in cache:
        cache["train"] = record_states(Sampler(model), TRAJ, seed=777)
        cache["hold"] = record_states(Sampler(model), HOLD, seed=4242)
    train, hold = cache["train"], cache["hold"]
    ref, spec = folded_model(model, FOLDS[variant], train)
    q = quantize_model(copy.deepcopy(ref), w4a4_plan(model))
    weights, report = sequential_gptq(ref, q, targets, train, hold,
                                      scale_grid=None, asym=False, log=log)
    return weights, report, spec


def _load(variant):
    obj = torch.load(WDIR / f"{variant}.pt", weights_only=True)
    if not isinstance(obj.get("W"), dict):           # first files: a plain {layer: weight}
        return dict(W=obj, spec=dict(shift={}, smooth={}, bias={}))
    obj["spec"] = dict(shift=obj.get("shift") or {}, smooth=obj.get("smooth") or {},
                       bias=obj.get("bias") or {}, rot=obj.get("rot"))
    return obj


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


def stage_build(model, args):
    WDIR.mkdir(parents=True, exist_ok=True)
    cache = {}
    for variant in args.variants:
        path = WDIR / f"{variant}.pt"
        if variant in ("BF16", "RTN") or (path.exists() and not args.force):
            continue
        log(f"Building {variant}")
        weights, report, spec = build(model, variant, cache)
        (RESULTS / f"build_{variant}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        save_checkpoint(dict(
            W={n: w.to(torch.bfloat16).cpu() for n, (w, _, _) in weights.items()},
            bs={n: bs.float().cpu() for n, (_, bs, _) in weights.items()},
            g={n: g.float().cpu() for n, (_, _, g) in weights.items()},
            **spec,
        ), path)
        del weights
        free()


def stage_eval(model, tok, paths, args):
    """Evaluate each poster point once and save per-sample NLLs for pairing."""
    ev = GenPPLRecord(paths["openai-community/gpt2-large"])
    (RESULTS / "nll").mkdir(exist_ok=True)
    for variant in args.variants:
        sampler = None
        for steps in args.steps:
            if variant not in SETTINGS[steps]:
                continue
            for seed in args.seeds:
                tag = f"{variant}.seed{seed}"
                path = nll_path(tag, steps)
                if path.exists() and not args.force:
                    cached = torch.load(path, weights_only=True)
                    if cached["count"].numel() == N_SAMPLES and cached.get("batch") == args.batch:
                        continue
                if sampler is None:
                    sampler = Sampler(model if variant == "BF16" else make_q(model, variant))
                run_eval(sampler, tok, ev, tag, steps, n=N_SAMPLES, batch=args.batch, seed=seed,
                         extra=dict(variant=variant, embed="bf16" if variant == "BF16" else "nvfp4",
                                    attn="custom", simulated=variant != "BF16",
                                    torch=torch.__version__, gpu=torch.cuda.get_device_name(0)))
                save_checkpoint(dict(nll_sum=ev.last[0], count=ev.last[1], batch=args.batch), path)
        del sampler
        free()


def _mean_nll(rec, idx=None):
    """Token-weighted mean NLL of a run (log Gen PPL), or of bootstrap resamples idx (B, n)."""
    s, c = rec["nll_sum"], rec["count"]
    if idx is not None:
        s, c = s[idx], c[idx]
    return s.sum(-1) / c.sum(-1)


def stage_paired(args):
    """Paired 95% intervals over generated samples, conditional on the calibration.

    Each pair uses the same seed, step count and batch size. Bootstrap the two
    token-weighted mean NLLs with identical indices and exponentiate the difference.
    """
    def record(variant, seed, steps):
        path = nll_path(f"{variant}.seed{seed}", steps)
        if not path.exists():
            raise FileNotFoundError(f"Run eval first for {path.stem}")
        rec = torch.load(path, weights_only=True)
        if rec["count"].numel() != N_SAMPLES:
            raise ValueError(f"Expected {N_SAMPLES} samples in {path}")
        return rec

    rows = []
    for seed in args.seeds:
        for steps in args.steps:
            selected = [v for v in args.variants if v != "BF16" and v in SETTINGS[steps]]
            if not selected:
                continue
            ref = record("BF16", seed, steps)
            for variant in selected:
                quant = record(variant, seed, steps)
                if quant.get("batch") != ref.get("batch"):
                    raise ValueError(f"Batch mismatch for {variant} and BF16 at {steps} steps")
                gen = torch.Generator().manual_seed(0)
                idx = torch.randint(N_SAMPLES, (2000, N_SAMPLES), generator=gen)
                ratio = torch.exp(_mean_nll(quant, idx) - _mean_nll(ref, idx))
                ci = [round(torch.quantile(ratio - 1, q).item(), 5) for q in (0.025, 0.975)]
                row = dict(variant=variant, embed="nvfp4", seed=seed, steps=steps, samples=N_SAMPLES,
                           gen_ppl=round(math.exp(_mean_nll(quant)), 2),
                           bf16_gen_ppl=round(math.exp(_mean_nll(ref)), 2),
                           loss=round(math.exp(_mean_nll(quant) - _mean_nll(ref)) - 1, 5),
                           loss_ci=ci)
                rows.append(row)
                log("[paired]", row)
    if not rows:
        raise ValueError("Select at least one quantized variant for comparison with BF16")
    (RESULTS / "paired.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["build", "eval", "paired"])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--steps", nargs="+", type=int, choices=list(SETTINGS), default=list(SETTINGS))
    parser.add_argument("--batch", type=int, default=BATCH, help="Generation batch size")
    parser.add_argument("--force", action="store_true", help="Rebuild weights or recompute cached NLLs")
    args = parser.parse_args()
    if args.batch <= 0 or N_SAMPLES % args.batch:
        parser.error(f"--batch must divide {N_SAMPLES} evenly")
    args.variants = [v for v in args.variants if any(v in SETTINGS[s] for s in args.steps)]
    if not args.variants:
        parser.error("No selected variant appears at the requested step count")
    setup_torch()
    torch.set_num_threads(8)
    if args.stage == "paired":
        return stage_paired(args)
    model, tok, paths = LOAD()
    log(f"torch {torch.__version__} on {torch.cuda.get_device_name(0)}; results in {RESULTS}")
    if args.stage == "build":
        stage_build(model, args)
    else:
        stage_eval(model, tok, paths, args)


if __name__ == "__main__":
    main()
