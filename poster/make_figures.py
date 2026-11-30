"""Poster figures, drawn at print size (48 x 36 in poster, 14.7 in columns) from the result files.

  python poster/make_figures.py        (from the repo root; writes poster/figures/*.pdf and .png previews)

Numbers: fmlm_quant/results_v2/paired.json (FMLM, seed 1, 1024 samples, paired 95% bootstrap
intervals), fmlm_quant/results_v2_flm_h200/paired.json (FLM, same protocol), and
fmlm_quant/results_v2/efficiency/RTX_4090.json (timing). The NVFP4 weight size is the byte count of
the deployed model (fq.deploy, all parameters and buffers), computed for DC+AWQ3+SYM.
"""
import json
import pathlib
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib import font_manager                 # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
FQ = REPO / "fmlm_quant"
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)


def font_file(name):
    """Fira Sans (same face as the poster text): poster/fonts/ if present, else the TeX installation."""
    local = HERE / "fonts" / name
    if local.exists():
        return str(local)
    try:
        found = subprocess.run(["kpsewhich", name], capture_output=True, text=True).stdout.strip()
        return found or None
    except OSError:
        return None


FONTS = [font_file(f"FiraSans-{f}.otf") for f in ("Regular", "Medium", "SemiBold", "Bold")]
for path in filter(None, FONTS):
    font_manager.fontManager.addfont(path)
if not all(FONTS):
    print("Fira Sans not found (put FiraSans-*.otf in poster/fonts/ or install TeX Live's fira); "
          "using matplotlib's default font")
INK, MUTED, GRID = "#1f2a37", "#5b6675", "#e3e7ec"
BLUE, TEAL, GRAY = "#3274a1", "#00876c", "#8a959f"
plt.rcParams.update({
    "font.family": "Fira Sans" if all(FONTS) else "sans-serif", "font.size": 27, "pdf.fonttype": 42,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": "#9aa4af", "axes.linewidth": 1.6, "xtick.major.width": 1.6, "ytick.major.width": 1.6,
    "xtick.major.size": 7, "ytick.major.size": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 28, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.transparent": True,
})


def rows(path):
    return json.loads((FQ / path).read_text(encoding="utf-8"))


def pick(rs, variant, steps, seed=1):
    r = next(r for r in rs if r["variant"] == variant and r["steps"] == steps and r["seed"] == seed)
    return 100 * r["loss"], [100 * r["loss_ci"][0], 100 * r["loss_ci"][1]], r["bf16_gen_ppl"]


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=60)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


FM = rows("results_v2/paired.json")
FL = rows("results_v2_flm_h200/paired.json")


def err(v, ci):
    return [[v - ci[0]], [ci[1] - v]]


# ---------------------------------------------------------------- Figure 1: FLM vs FMLM
def fig1():
    groups = [("FLM", FL, 128), ("FMLM", FM, 4)]
    fig, ax = plt.subplots(figsize=(13.6, 7.3))
    w = 0.36
    for gi, (name, rs, steps) in enumerate(groups):
        for k, (variant, col) in enumerate((("GPTQ-orig", BLUE), ("DC+AWQ3+SYM", TEAL))):
            v, ci, bf = pick(rs, variant, steps)
            x = gi + (k - 0.5) * w * 1.06
            ax.bar(x, v, w, color=col, zorder=2)
            ax.errorbar(x, v, yerr=err(v, ci), color=INK, capsize=8, lw=2.2, capthick=2.2, zorder=3)
            ax.text(x, ci[1] + 1.6, f"+{v:.1f}%", ha="center", va="bottom", fontsize=32, fontweight="bold",
                    color=col)
    labels = []
    for name, rs, steps in groups:
        bf = pick(rs, "GPTQ-orig", steps)[2]
        labels.append(f"{name} · {steps} steps\nBF16 Gen PPL {bf:.1f}")
    ax.set_xticks([0, 1], labels, fontsize=28)
    ax.tick_params(axis="x", length=0, pad=14)
    ax.set_ylabel("Gen PPL increase (%)")
    ax.set_ylim(0, 80)
    ax.set_xlim(-0.6, 1.6)
    ax.grid(axis="y", color=GRID, lw=1.4, zorder=0)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, TEAL)]
    ax.legend(h, ["NVFP4 + GPTQ", "+ centering + scaling"], loc="upper right", fontsize=27,
              handlelength=1.4, borderaxespad=0.2)
    fig.tight_layout()
    save(fig, "fig1_flm_vs_fmlm")


# ---------------------------------------------------------------- Figure 2: ablation
def fig2():
    items = [("RTN", "RTN", GRAY), ("GPTQ", "GPTQ-orig", BLUE), ("Sequential GPTQ", "SEQ-sym", BLUE),
             ("+ scaling", "AWQ3+SYM", BLUE), ("+ centering", "DC+SYM", BLUE),
             ("+ centering + scaling", "DC+AWQ3+SYM", TEAL)]
    fig, ax = plt.subplots(figsize=(13.6, 6.6))
    for i, (label, variant, col) in enumerate(items):
        v, ci, _ = pick(FM, variant, 4)
        y = len(items) - 1 - i
        ax.barh(y, v, 0.66, color=col, zorder=2)
        ax.errorbar(v, y, xerr=err(v, ci), color=INK, capsize=7, lw=2, capthick=2, zorder=3)
        ax.text(ci[1] + 1.0, y, f"+{v:.1f}%", va="center", fontsize=29,
                fontweight="bold" if col == TEAL else "medium", color=TEAL if col == TEAL else INK)
    ax.set_yticks(range(len(items)), [t[0] for t in items][::-1], fontsize=28)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.tick_params(axis="y", length=0, pad=10)
    ax.set_xlabel("Gen PPL increase vs BF16 (%), FMLM 4 steps")
    ax.set_xlim(0, 60)
    ax.grid(axis="x", color=GRID, lw=1.4, zorder=0)
    ax.axhline(3.5, color="#c4cbd3", lw=1.6, ls=(0, (4, 4)), xmin=0, xmax=1, zorder=1)
    fig.tight_layout()
    save(fig, "fig2_ablation")


# ---------------------------------------------------------------- Figure 3: steps
def fig3():
    steps = [1, 2, 4, 8, 16]
    fig, ax = plt.subplots(figsize=(13.6, 6.0))
    for variant, col, lab, dy in (("GPTQ-orig", BLUE, "NVFP4 + GPTQ", 1), ("DC+AWQ3+SYM", TEAL, "+ centering + scaling", -1)):
        vals = [pick(FM, variant, s) for s in steps]
        v = [a for a, _, _ in vals]
        lo = [c[0] for _, c, _ in vals]
        hi = [c[1] for _, c, _ in vals]
        ax.fill_between(steps, lo, hi, color=col, alpha=0.18, lw=0, zorder=1)
        ax.plot(steps, v, "-o", color=col, lw=4, ms=13, label=lab, zorder=3)
        for s, a, l, h in zip(steps, v, lo, hi):
            ax.text(s, (h + 1.2) if dy > 0 else (l - 1.2), f"{a:.1f}", ha="center",
                    va="bottom" if dy > 0 else "top", fontsize=26, fontweight="bold", color=col)
    ax.set_xscale("log", base=2)
    ax.set_xticks(steps, [str(s) for s in steps])
    ax.minorticks_off()
    ax.set_xlim(0.8, 20)
    ax.set_ylim(-4.5, 39)
    ax.set_yticks([0, 10, 20, 30])
    ax.spines["left"].set_bounds(0, 39)
    ax.set_xlabel("Sampling steps")
    ax.set_ylabel("Gen PPL increase (%)")
    ax.grid(axis="y", color=GRID, lw=1.4, zorder=0)
    ax.legend(loc="upper left", fontsize=27, handlelength=1.6)
    fig.tight_layout()
    save(fig, "fig3_steps")


# ---------------------------------------------------------------- Figure 4: memory and latency
def fig4():
    eff = json.loads((FQ / "results_v2/efficiency/RTX_4090.json").read_text(encoding="utf-8"))
    t = {(r["config"], r["steps"]): r for r in eff if r.get("kind") != "genppl" and r.get("batch") == 32}
    flm, fmlm = t[("flm-bf16", 128)], t[("fmlm-bf16", 4)]
    nv_mib = 106.16                       # fq.deploy byte count of DC+AWQ3+SYM (NVFP4 W4A4, adaLN BF16)
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.6, 4.25), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.55))
    for ax, vals, labels, cols, title, fmt, note in (
            (a, [flm["ms_per_sample"], fmlm["ms_per_sample"]], ["FLM · 128", "FMLM · 4"], [GRAY, BLUE],
             "Time per sample (ms)", "{:.1f}", f"{flm['ms_per_sample'] / fmlm['ms_per_sample']:.1f}× faster"),
            (b, [fmlm["weight_mib"], nv_mib], ["BF16", "NVFP4"], [BLUE, TEAL],
             "Weights (MiB)", "{:.0f}", f"{fmlm['weight_mib'] / nv_mib:.1f}× smaller")):
        y = [1, 0]
        ax.barh(y, vals, 0.62, color=cols, zorder=2)
        for yi, v in zip(y, vals):
            ax.text(v + 0.03 * max(vals), yi, fmt.format(v), va="center", fontsize=29, fontweight="bold")
        ax.set_yticks(y, labels, fontsize=28)
        ax.tick_params(axis="y", length=0, pad=10)
        ax.set_xlim(0, max(vals) * 1.32)
        ax.grid(axis="x", color=GRID, lw=1.4, zorder=0)
        ax.set_title(title, pad=16)
        ax.text(1.0, -0.42, note, transform=ax.transAxes, ha="right", fontsize=27, fontweight="bold",
                color=TEAL)
        ax.tick_params(axis="x", labelsize=23)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.84, bottom=0.27)
    save(fig, "fig4_efficiency")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
