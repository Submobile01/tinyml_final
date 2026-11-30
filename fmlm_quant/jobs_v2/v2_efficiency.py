"""Memory and latency of the best model (poster section 5), on one GPU, one inference stack.

Every configuration runs on the inference stack of fmlm_quant/REPORT.md ("速度从哪里来"): the
sampler that never builds a (B, L, V) tensor, FlexAttention, torch.compile and the fused
"head -> softmax -> D @ E" vocab step. Configurations:

  fmlm-bf16      FMLM-B-OWT, BF16.
  fmlm-nvfp4     FMLM-B-OWT, W4A4 NVFP4 in every linear layer and the vocab embedding; adaLN and
                 time embeddings stay BF16. These are the kernels of "NVFP4 + GPTQ": GPTQ only
                 changes the weight values, so speed and memory are the same (the weights here
                 are plain round-to-nearest).
  fmlm-nvfp4-cs  The best model: NVFP4 + centering + scaling (variant DC+AWQ3+SYM). The per-channel
                 means and scales are folded into the LayerNorm gains and adaLN shift rows
                 (fq.fold) and the saved GPTQ weights are loaded, so the kernels are those of
                 fmlm-nvfp4; the only addition is a BF16 bias on attn_qkv.
  flm-bf16       FLM-B-OWT (the 128-step teacher), BF16, same stack. FLM's Euler update
                 z <- z + dt (p - z) / (1 - t) is linear in z and z only enters the network as
                 z @ E, so it runs in embedding space like the FMLM sampler (FLMFastSampler).
                 `genppl --configs flm-bf16` checks it against the full-state sampler's Gen PPL.
  flm-nvfp4      FLM-B-OWT, plain NVFP4 kernels (for the same comparison at 4 bits).

The NVFP4 configurations need a Blackwell GPU: torch._scaled_mm with float4_e2m1fn_x2, i.e.
torch >= 2.8 built for CUDA >= 12.8 on sm_100 (B200) or sm_120 (RTX PRO / RTX 50). Elsewhere they
are skipped. FlexAttention and torch.compile need Triton (on Windows, run it in WSL).

  python jobs_v2/v2_efficiency.py bench                       # every configuration this GPU can run
  python jobs_v2/v2_efficiency.py bench --configs fmlm-bf16 flm-bf16 --batches 1 32
  python jobs_v2/v2_efficiency.py genppl --configs fmlm-nvfp4-cs --steps 4     # real-kernel quality
  python jobs_v2/v2_efficiency.py genppl --configs flm-bf16 --steps 128        # FLMFastSampler check
  python jobs_v2/v2_efficiency.py table                       # markdown tables of all result files
  python jobs_v2/v2_efficiency.py plot --gpu B200             # poster figure from one result file

Inputs (FQ_ROOT, as for v2_run.py): results/paths.json with david3684/FMLM-B-OWT,
openai-community/gpt2 and gpt2-large (and david3684/FLM-B-OWT, or set FLM_ROOT to a root whose
paths.json has it), and results/v2_weights/DC+AWQ3+SYM.pt from `v2_run.py build`.
Results: fmlm_quant/results_v2/efficiency/<gpu>.json, one row per (config, steps, batch).

Measurement (as jobs/job_004g_bench2.py): the first call compiles, two more calls warm up, then
the peak-memory counter is reset and the median of max(3, min(20, 64 // B)) timed calls is kept.
Weight MiB counts every parameter and buffer of the deployed model (rotary caches excluded).
"""
import argparse
import copy
import gc
import json
import os
import pathlib
import statistics
import sys
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import fq.model as fm                                           # noqa: E402
from fq.common import Timer, load_all, log, paths, setup_torch  # noqa: E402
from fq.deploy import deploy, embed_bytes, weight_bytes         # noqa: E402
from fq.sampler import FMLMSampler                              # noqa: E402

OUT = HERE.parent / "results_v2" / "efficiency"
BEST = "DC+AWQ3+SYM"
FLM_REPO = "david3684/FLM-B-OWT"
BF = dict(body="bf16", head="bf16", embed="bf16", small="bf16")
NV = dict(body="nvfp4t", head="nvfp4t", embed="nvfp4t", small="bf16")
CONFIGS = {   # name: (model, deploy kwargs, label)
    "fmlm-bf16": ("fmlm", BF, "FMLM, BF16"),
    "fmlm-nvfp4": ("fmlm", NV, "FMLM, NVFP4 W4A4 (kernels of NVFP4 + GPTQ)"),
    "fmlm-nvfp4-cs": ("fmlm", NV, "FMLM, NVFP4 + centering + scaling (best model)"),
    "flm-bf16": ("flm", BF, "FLM, BF16"),
    "flm-nvfp4": ("flm", NV, "FLM, NVFP4 W4A4"),
}
DEFAULT_STEPS = {"fmlm": [1, 4], "flm": [128]}


class FLMFastSampler(FMLMSampler):
    """FLM's Euler sampler in embedding space. With x = z @ E the update becomes
    x <- (1 - a) x + a (p @ E), a = dt / (1 - t + 1e-5), the same form as the FMLM vocab step with
    no noise, and x_0 = z_0 @ E ~ N(0, E^T E) is drawn as eta @ C (FMLMSampler.noise_embed).
    The last step returns argmax p. Same distribution as v2_flm.FLMSampler, no (B, L, V) tensor."""

    @torch.no_grad()
    def sample_fast(self, B, steps, gamma=None, generator=None, chunk=128, record=None):
        model = self.model
        x = self.noise_embed(B, generator)
        tau = torch.linspace(0, 1, steps + 1, device=self.device)
        times = self.tm.tau_to_t(tau)
        tokens = torch.empty((B, self.L), dtype=torch.long, device=self.device)
        zero = torch.zeros((B, 1, 1), device=self.device)
        vupd, amax = self._fused_fns()
        for i in range(steps):
            h = model.trunk(x, model.cond(tau[i].expand(B)))
            if i == steps - 1:
                for s0 in range(0, self.L, chunk):
                    tokens[:, s0:s0 + chunk] = amax(h[:, s0:s0 + chunk].contiguous())
                break
            a = ((times[i + 1] - times[i]) / (1 - times[i] + 1e-5)).expand(B).reshape(B, 1, 1)
            w_z, w_D = 1.0 - a, a
            x_next = torch.empty_like(x)
            for s0 in range(0, self.L, chunk):
                xc = x[:, s0:s0 + chunk].contiguous()
                x_next[:, s0:s0 + chunk] = vupd(h[:, s0:s0 + chunk].contiguous(), xc, xc,
                                                w_z, w_D, zero)      # noise term: 0 * xc
            x = x_next
        return tokens


def gpu_slug():
    name = torch.cuda.get_device_name(0)
    for drop in ("NVIDIA ", "GeForce ", "Generation"):
        name = name.replace(drop, "")
    return "_".join(name.split())


def nvfp4_available():
    """(ok, reason): can this torch build run the block-scaled FP4 GEMM on this GPU?"""
    if not hasattr(torch, "float4_e2m1fn_x2"):
        return False, f"torch {torch.__version__} has no float4 dtype (needs >= 2.8, CUDA >= 12.8)"
    cap = torch.cuda.get_device_capability(0)
    if cap[0] < 10:
        return False, f"GPU sm_{cap[0]}{cap[1]} has no FP4 tensor cores (needs Blackwell)"
    try:
        from fq.kernels import probe
        res = probe("cuda").get("nvfp4", "missing")
        return res.startswith("ok"), f"FP4 GEMM probe: {res}"
    except Exception as e:                                       # noqa: BLE001
        return False, f"probe failed: {e!r}"[:300]


def flm_folder():
    p = paths()
    if FLM_REPO in p:
        return pathlib.Path(p[FLM_REPO])
    root = os.environ.get("FLM_ROOT")
    if not root:
        raise SystemExit(f"{FLM_REPO} is not in $FQ_ROOT/results/paths.json; set FLM_ROOT to the FLM "
                         "run root (the FQ_ROOT used for `v2_flm.py download`)")
    return pathlib.Path(json.loads((pathlib.Path(root) / "results" / "paths.json")
                                   .read_text(encoding="utf-8"))[FLM_REPO])


def load_flm_cpu():
    """FLM-B-OWT on the CPU (as v2_flm.load_flm: same DIT, no second time embedding)."""
    from safetensors.torch import load_file
    folder = flm_folder()
    sd = load_file(str(folder / "model.safetensors"))
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    cfg = cfg.get("config", cfg).get("model", {})
    vocab, hidden = sd["vocab_embed.embedding"].shape
    n_blocks = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    model = fm.DIT(vocab, hidden, sd["sigma_map.mlp.2.weight"].shape[0], n_blocks,
                   int(cfg.get("n_heads", 12)))
    model.sigma_map_prime = None
    model.load_state_dict(sd, strict=True)
    return model.eval().requires_grad_(False)


class Models:
    """Base models on the CPU, loaded once."""

    def __init__(self):
        self._fmlm = self._flm = self.tok = None

    def get(self, which):
        if which == "fmlm":
            if self._fmlm is None:
                self._fmlm, self.tok, _ = load_all(device="cpu")
            return self._fmlm
        if self._flm is None:
            self._flm = load_flm_cpu()
        return self._flm


def build(name, models):
    """(compiled sampler, deployed model, info) for one configuration."""
    import fq.nvfp4 as fn
    which, kw, _ = CONFIGS[name]
    base = models.get(which)
    given = None
    if name == "fmlm-nvfp4-cs":
        from fq.fold import add_bias, fold
        from fq.quant import get_module
        from v2_run import load_given_w
        given, spec = load_given_w(BEST)
        base = copy.deepcopy(base)
        fold(base, spec["shift"], spec["smooth"])
        for lname, delta in spec["bias"].items():
            add_bias(get_module(base, lname), delta)
        log(f"{BEST}: {len(given)} NVFP4 weight tensors, input shift on {len(spec['shift'])} and "
            f"input scaling on {len(spec['smooth'])} layers, folded")
    fn.set_compiled_quant(kw["body"].startswith("nvfp4"))
    torch._dynamo.reset()
    m = deploy(base, **kw, given_w=given).to("cuda").eval()
    torch.cuda.synchronize()
    info = dict(weight_mib=round(weight_bytes(m) / 2**20, 1), embed_mib=round(embed_bytes(m) / 2**20, 1),
                resident_mib=round(torch.cuda.memory_allocated() / 2**20, 1))
    m.trunk = torch.compile(m.trunk, dynamic=False)
    m.head = torch.compile(m.head, dynamic=False)
    sampler = (FLMFastSampler if which == "flm" else FMLMSampler)(m, fused=True)
    return sampler, m, info


def time_one(sampler, B, steps):
    g = torch.Generator(device="cuda").manual_seed(0)
    chunk = max(16, 2048 // B)
    t0 = time.perf_counter()
    sampler.sample_fast(B, steps, generator=g, chunk=chunk)
    torch.cuda.synchronize()
    first = time.perf_counter() - t0
    for _ in range(2):
        sampler.sample_fast(B, steps, generator=g, chunk=chunk)
    torch.cuda.synchronize()
    base_alloc = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    reps = max(3, min(20, 64 // B))
    times = []
    for _ in range(reps):
        with Timer() as t:
            sampler.sample_fast(B, steps, generator=g, chunk=chunk)
        times.append(t.seconds)
    med = statistics.median(times)
    peak = torch.cuda.max_memory_allocated()
    return dict(first_call_s=round(first, 2), reps=reps, ms_per_batch=round(med * 1000, 2),
                ms_per_sample=round(med * 1000 / B, 3), samples_per_s=round(B / med, 2),
                peak_gib=round(peak / 2**30, 3), activation_gib=round((peak - base_alloc) / 2**30, 3),
                spread_pct=round(100 * (max(times) - min(times)) / med, 1))


def out_file():
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / f"{gpu_slug()}.json"


def load_rows(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def save_row(path, row, key):
    rows = [r for r in load_rows(path) if tuple(r.get(k) for k in key) != tuple(row.get(k) for k in key)]
    rows.append(row)
    path.write_text(json.dumps(rows, indent=1), encoding="utf-8")


def environment():
    import platform
    return dict(gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                torch=torch.__version__, cuda=torch.version.cuda, platform=platform.platform())


def selected(args):
    ok, why = nvfp4_available()
    log(f"GPU {torch.cuda.get_device_name(0)}; NVFP4 kernels: {ok} ({why})")
    names = args.configs or list(CONFIGS)
    keep = []
    for n in names:
        if n not in CONFIGS:
            raise SystemExit(f"unknown config {n}; choose from {list(CONFIGS)}")
        if CONFIGS[n][1]["body"].startswith("nvfp4") and not ok:
            log(f"skip {n}: {why}")
            continue
        keep.append(n)
    return keep


def cmd_bench(args):
    path, models, env = out_file(), Models(), environment()
    for name in selected(args):
        which = CONFIGS[name][0]
        gc.collect()
        torch.cuda.empty_cache()
        sampler, m, info = build(name, models)
        log(f"== {name}: weights {info['weight_mib']} MiB (vocab embedding {info['embed_mib']} MiB), "
            f"resident {info['resident_mib']} MiB")
        for steps in args.steps or DEFAULT_STEPS[which]:
            for B in args.batches:
                row = dict(config=name, label=CONFIGS[name][2], model=which, steps=steps, batch=B, **info)
                try:
                    row.update(time_one(sampler, B, steps))
                except torch.cuda.OutOfMemoryError:
                    row["error"] = "OOM"
                    torch.cuda.empty_cache()
                row.update(attn="flex", compiled=True, fused=True, **env)
                save_row(path, row, ("config", "steps", "batch", "kind"))   # kind: None = timing
                log({k: row.get(k) for k in ("config", "steps", "batch", "ms_per_sample", "ms_per_batch",
                                             "peak_gib", "spread_pct", "error")})
        del sampler, m
    log(f"wrote {path}")
    log("V2_EFFICIENCY_BENCH_DONE")


def cmd_genppl(args):
    from fq.evaluate import run_eval
    from fq.genppl import GenPPL
    path, models, env = out_file(), Models(), environment()
    models.get("fmlm")                                           # tokenizer
    ev = GenPPL(paths()["openai-community/gpt2-large"])
    for name in selected(args):
        which = CONFIGS[name][0]
        sampler, m, info = build(name, models)
        for steps in args.steps or DEFAULT_STEPS[which]:
            res = run_eval(sampler, models.tok, ev, f"eff:{name}", steps, n=args.n, batch=args.batch,
                           seed=args.seed, mode="fast", extra=dict(real_kernels=True, **info))
            row = dict(config=name, label=CONFIGS[name][2], model=which, steps=steps, kind="genppl",
                       n=args.n, batch=args.batch, seed=args.seed, gen_ppl=res["gen_ppl"],
                       entropy=res["entropy"], **info, **env)
            save_row(path, row, ("config", "steps", "kind", "seed"))
        del sampler, m
        gc.collect()
        torch.cuda.empty_cache()
    log("V2_EFFICIENCY_GENPPL_DONE")


def cmd_table(args):
    files = sorted(OUT.glob("*.json"))
    if not files:
        raise SystemExit(f"no result files in {OUT}")
    for f in files:
        rows = load_rows(f)
        timing = [r for r in rows if r.get("kind") != "genppl" and "error" not in r]
        quality = {(r["config"], r["steps"]): r for r in rows if r.get("kind") == "genppl"}
        if not timing:
            continue
        env = timing[0]
        print(f"\n### {env['gpu']} (torch {env['torch']}, CUDA {env['cuda']})\n")
        batches = sorted({r["batch"] for r in timing})
        big = max(batches)
        head = ["config", "steps", "weights MiB", f"peak GiB (B={big})", f"ms/sample (B={big})"]
        head += [f"latency ms (B={b})" for b in batches if b != big] + ["Gen PPL (this GPU)"]
        print("| " + " | ".join(head) + " |")
        print("|" + "|".join([" :--- "] + [" ---: "] * (len(head) - 1)) + "|")
        order = {n: i for i, n in enumerate(CONFIGS)}
        keys = sorted({(r["config"], r["steps"]) for r in timing}, key=lambda k: (order.get(k[0], 99), k[1]))
        by = {(r["config"], r["steps"], r["batch"]): r for r in timing}
        for c, s in keys:
            rb = by.get((c, s, big))
            any_r = rb or next(r for r in timing if r["config"] == c and r["steps"] == s)
            cells = [CONFIGS.get(c, (None, None, c))[2], str(s), f"{any_r['weight_mib']:.1f}",
                     f"{rb['peak_gib']:.2f}" if rb else "-", f"{rb['ms_per_sample']:.2f}" if rb else "-"]
            for b in batches:
                if b != big:
                    r = by.get((c, s, b))
                    cells.append(f"{r['ms_per_batch']:.1f}" if r else "-")
            q = quality.get((c, s))
            cells.append(f"{q['gen_ppl']:.1f}" if q else "-")
            print("| " + " | ".join(cells) + " |")
        f4 = by.get(("fmlm-bf16", 4, big)) or by.get(("fmlm-nvfp4-cs", 4, big))
        l128 = by.get(("flm-bf16", 128, big))
        if f4 and l128:
            print(f"\nFLM 128 steps / FMLM 4 steps, ms per sample at B={big}: "
                  f"{l128['ms_per_sample'] / f4['ms_per_sample']:.1f}x ({f4['config']})")


def cmd_plot(args):
    """Poster figure: weights and time per sample (largest batch) for FLM 128 steps, FMLM 4 steps
    BF16 and, when measured, FMLM 4 steps NVFP4 (+ centering + scaling). Colours of the poster."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = OUT / f"{args.gpu}.json" if args.gpu else max(OUT.glob("*.json"), key=lambda p: p.stat().st_mtime)
    rows = [r for r in load_rows(f) if r.get("kind") != "genppl" and "error" not in r]
    big = max(r["batch"] for r in rows)
    by = {(r["config"], r["steps"]): r for r in rows if r["batch"] == big}
    want = [("flm-bf16", 128, "FLM · 128 steps\nBF16", "#7f8c8d"),
            ("fmlm-bf16", 4, "FMLM · 4 steps\nBF16", "#3274a1"),
            ("fmlm-nvfp4", 4, "FMLM · 4 steps\nNVFP4 + GPTQ", "#3274a1"),
            ("fmlm-nvfp4-cs", 4, "FMLM · 4 steps\n+ centering + scaling", "#00876c")]
    have = [(by[(c, s)], lab, col) for c, s, lab, col in want if (c, s) in by]
    if not have:
        raise SystemExit(f"nothing to plot in {f}")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 0.62 * len(have) + 1.1), sharey=True)
    y = list(range(len(have)))[::-1]
    for ax, key, title, fmt in ((axes[0], "weight_mib", "Weights (MiB)", "{:.0f}"),
                                (axes[1], "ms_per_sample", f"Time per sample (ms, batch {big})", "{:.1f}")):
        vals = [r[key] for r, _, _ in have]
        ax.barh(y, vals, color=[c for _, _, c in have], height=0.62)
        for yi, v in zip(y, vals):
            ax.text(v + 0.015 * max(vals), yi, fmt.format(v), va="center", fontsize=11, fontweight="bold")
        ax.set_title(title, fontsize=12, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(0, max(vals) * 1.22)
    axes[0].set_yticks(y, [lab for _, lab, _ in have], fontsize=11)
    env = have[0][0]
    fig.text(0.99, 0.01, f"{env['gpu']}, torch {env['torch']}; FlexAttention + torch.compile; median of timed calls",
             ha="right", fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = OUT / f"fig_efficiency_{f.stem}.png"
    fig.savefig(out, dpi=220)
    fig.savefig(out.with_suffix(".pdf"))
    log(f"wrote {out} (+ .pdf)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["bench", "genppl", "table", "plot"])
    ap.add_argument("--gpu", help="plot: result file stem, e.g. RTX_4090 (default: newest)")
    ap.add_argument("--configs", nargs="+")
    ap.add_argument("--steps", nargs="+", type=int, help="default: FMLM 1 4, FLM 128")
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 32], help="bench batch sizes")
    ap.add_argument("--n", type=int, default=1024, help="genppl: samples")
    ap.add_argument("--batch", type=int, default=32, help="genppl: generation batch size")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    if args.cmd in ("table", "plot"):
        return {"table": cmd_table, "plot": cmd_plot}[args.cmd](args)
    setup_torch()
    fm.set_attn_backend("flex")
    {"bench": cmd_bench, "genppl": cmd_genppl}[args.cmd](args)


if __name__ == "__main__":
    main()
