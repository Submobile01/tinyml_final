"""Draw the four result figures from the section CSV files using the poster style."""
import argparse
import csv
import os
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib import font_manager                 # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
BASELINE = "GPTQ-orig"
BEST = "DC+AWQ3+SYM"
INK, GRID = "#1f2a37", "#e3e7ec"
BLUE, TEAL, GRAY = "#3378A8", "#008879", "#8a959f"


def font_file(name):
    for folder in (os.environ.get("FIRA_DIR"), HERE / "fonts"):
        if folder and (Path(folder) / name).exists():
            return str(Path(folder) / name)
    try:
        return subprocess.run(["kpsewhich", name], capture_output=True, text=True).stdout.strip() or None
    except OSError:
        return None


FONTS = [font_file(f"FiraSans-{w}.otf") for w in ("Regular", "Medium", "SemiBold", "Bold")]
for f in filter(None, FONTS):
    font_manager.fontManager.addfont(f)
if not all(FONTS):
    print("Fira Sans not found; using DejaVu Sans")
plt.rcParams.update({
    "font.family": "Fira Sans" if all(FONTS) else "DejaVu Sans", "font.size": 27, "pdf.fonttype": 42,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": "#9aa4af", "axes.linewidth": 1.6, "xtick.major.width": 1.6, "ytick.major.width": 1.6,
    "xtick.major.size": 7, "ytick.major.size": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 28, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.transparent": True,
})


def read_csv(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def estimate(row):
    return tuple(float(row[key]) for key in ("penalty_pct", "ci_low_pct", "ci_high_pct"))


def fig1_comparison():
    rows = read_csv("section2_comparison.csv")
    by_model = {(row["model"], row["variant"]): row for row in rows}
    labels = []
    fig, ax = plt.subplots(figsize=(13.6, 7.3))
    w = 0.36
    for gi, model in enumerate(("FLM-B", "FMLM-B")):
        ref = by_model[model, BASELINE]
        label = f"{model[:-2]} · {ref['steps']} steps"
        labels.append(f"{label}\nBF16 Gen PPL {float(ref['bf16_gen_ppl']):.1f}")
        for k, (key, col) in enumerate(((BASELINE, BLUE), (BEST, TEAL))):
            v, lo, hi = estimate(by_model[model, key])
            x = gi + (k - 0.5) * w * 1.06
            ax.bar(x, v, w, color=col, zorder=2)
            ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], color=INK, capsize=8, lw=2.2, capthick=2.2, zorder=3)
            ax.text(x, hi + 1.6, f"+{v:.1f}%", ha="center", va="bottom", fontsize=32,
                    fontweight="bold", color=col)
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
    return fig


def fig2_ablation():
    rows = {row["variant"]: row for row in read_csv("section3_ablation.csv")}
    methods = {
        "RTN": "RTN",
        BASELINE: "GPTQ",
        "SEQ-sym": "Sequential GPTQ",
        "AWQ3+SYM": "+ scaling",
        "DC+SYM": "+ centering",
        BEST: "+ centering + scaling",
    }
    n = len(methods)
    fig, ax = plt.subplots(figsize=(13.6, 6.6))
    for i, method in enumerate(methods):
        v, lo, hi = estimate(rows[method])
        col = {"RTN": GRAY, BEST: TEAL}.get(method, BLUE)
        y = n - 1 - i
        ax.barh(y, v, 0.66, color=col, zorder=2)
        ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], color=INK, capsize=7, lw=2, capthick=2, zorder=3)
        ax.text(hi + 1.0, y, f"+{v:.1f}%", va="center", fontsize=29,
                fontweight="bold" if col == TEAL else "medium", color=TEAL if col == TEAL else INK)
    ax.set_yticks(range(n), list(methods.values())[::-1], fontsize=28)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.tick_params(axis="y", length=0, pad=10)
    ax.set_xlabel("Gen PPL increase vs BF16 (%), FMLM 4 steps")
    ax.set_xlim(0, 62)
    ax.grid(axis="x", color=GRID, lw=1.4, zorder=0)
    ax.axhline(n - 2.5, color="#c4cbd3", lw=1.6, ls=(0, (4, 4)), zorder=1)   # baselines | sequential family
    fig.tight_layout()
    return fig


def fig3_steps():
    rows = read_csv("section4_steps.csv")
    fig, ax = plt.subplots(figsize=(13.6, 6.0))
    for key, col, lab, up in ((BASELINE, BLUE, "NVFP4 + GPTQ", True),
                              (BEST, TEAL, "+ centering + scaling", False)):
        series = {int(r["steps"]): estimate(r) for r in rows if r["variant"] == key}
        steps = sorted(series)
        v, lo, hi = zip(*(series[step] for step in steps))
        ax.fill_between(steps, lo, hi, color=col, alpha=0.18, lw=0, zorder=1)
        ax.plot(steps, v, "-o", color=col, lw=4, ms=13, label=lab, zorder=3)
        for s, a, l, h in zip(steps, v, lo, hi):
            ax.text(s, h + 1.2 if up else l - 1.2, f"{a:.1f}", ha="center", va="bottom" if up else "top",
                    fontsize=26, fontweight="bold", color=col)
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
    return fig


def fig4_efficiency():
    rows = read_csv("section5_efficiency.csv")
    times = {r["model"]: float(r["ms_per_sample"]) for r in rows if r["gpu"] == "RTX 4090"}
    real = {r["variant"]: r for r in rows if r["gpu"] == "RTX PRO 4500"}
    weights = [float(real[v]["weight_mib"]) for v in ("BF16", BEST)]
    kernels = [float(real[v]["ms_per_sample"]) for v in ("BF16", BEST)]
    sampling = [times["FLM-B"], times["FMLM-B"]]
    panels = [
        ("Time / sample (ms)", sampling, ["FLM · 128", "FMLM · 4"], [GRAY, BLUE],
         ".1f", f"{sampling[0] / sampling[1]:.1f}× faster"),
        ("Weights (MiB)", weights, ["BF16", "NVFP4"], [BLUE, TEAL],
         ".0f", f"{weights[0] / weights[1]:.1f}× smaller"),
        ("Real FP4 (ms)", kernels, ["BF16", "NVFP4"], [BLUE, TEAL],
         ".1f", f"{kernels[0] / kernels[1]:.2f}× faster"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.25), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    for ax, (title, vals, labels, colors, fmt, note), tick in zip(axes, panels, (300, 250, 15)):
        ax.barh([1, 0], vals, 0.62, color=colors, zorder=2)
        for y, value in zip([1, 0], vals):
            ax.text(value + 0.03 * max(vals), y, format(value, fmt), va="center",
                    fontsize=23, fontweight="bold")
        ax.set_yticks([1, 0], labels, fontsize=21)
        ax.tick_params(axis="y", length=0, pad=8)
        ax.tick_params(axis="x", labelsize=19)
        ax.set_xticks([0, tick])
        ax.set_xlim(0, max(vals) * 1.43)
        ax.grid(axis="x", color=GRID, lw=1.4, zorder=0)
        ax.set_title(title, fontsize=23, pad=16)
        ax.text(1, -0.42, note, transform=ax.transAxes, ha="right", fontsize=21,
                fontweight="bold", color=TEAL)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.84, bottom=0.27, wspace=0.83)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "build")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    for draw in (fig1_comparison, fig2_ablation, fig3_steps, fig4_efficiency):
        figure = draw()
        path = out / f"{draw.__name__}.pdf"
        figure.savefig(path)
        plt.close(figure)
        print(path)
