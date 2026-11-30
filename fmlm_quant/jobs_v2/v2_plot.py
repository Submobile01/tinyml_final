"""Figures for results_v2/README.md, from results_v2/paired.json (v2_run.py paired).

  fig_steps.png     Gen PPL increase over BF16 against the number of sampling steps
  fig_ablation.png  the same at 4 steps for each ingredient of the recommended recipe

The mixed-precision points are not runs of this folder: they are the "Mixed: top-16 layers FP8
+ GPTQ" row of the team's A/B report (same sampler, seed, batch size and sample count, run on
an L40S), shown for reference.

  python jobs_v2/v2_plot.py
"""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent.parent / "results_v2"
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, YELLOW, VIOLET, GREY = "#2a78d6", "#eda100", "#6250d6", "#8a8984"
MIXED_AB_REPORT = {1: 3.3, 2: 4.6, 4: 8.0, 8: 10.4}       # % over BF16, A/B report table 1

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "savefig.facecolor": SURFACE})
rows = [r for r in json.loads((OUT / "paired.json").read_text(encoding="utf-8")) if r["seed"] == 1]


def series(variant):
    pts = sorted((r for r in rows if r["variant"] == variant), key=lambda r: r["steps"])
    x = [r["steps"] for r in pts]
    y = [100 * r["loss"] for r in pts]
    err = [[100 * (r["loss"] - r["loss_ci"][0]) for r in pts],
           [100 * (r["loss_ci"][1] - r["loss"]) for r in pts]]
    return x, y, err


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


# ---- loss against steps -----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.4, 3.5), dpi=200)
style(ax)
lines = [("GPTQ-orig", "All 4-bit, GPTQ (team recipe)", BLUE, "o"),
         ("DC+AWQ3+SYM", "All 4-bit, this work", VIOLET, "s")]
ends = []
for variant, label, colour, marker in lines:
    x, y, err = series(variant)
    ax.errorbar(x, y, yerr=err, color=colour, marker=marker, markersize=5.5, linewidth=2,
                capsize=2.5, elinewidth=1, markeredgecolor=SURFACE, markeredgewidth=1, label=label)
    ends.append((x[-1], y[-1], label, colour))
mx = sorted(MIXED_AB_REPORT)
ax.plot(mx, [MIXED_AB_REPORT[k] for k in mx], color=YELLOW, marker="D", markersize=5, linewidth=2,
        linestyle=(0, (4, 2)), markeredgecolor=SURFACE, markeredgewidth=1,
        label="Mixed 4/8-bit, GPTQ (A/B report)")
ends.append((mx[-1], MIXED_AB_REPORT[mx[-1]], "Mixed 4/8-bit, GPTQ (A/B report)", YELLOW))
ax.axhline(0, color=GREY, linewidth=1)
ax.set_xscale("log", base=2)
steps = sorted({r["steps"] for r in rows})
ax.set_xticks(steps)
ax.set_xticklabels([str(s) for s in steps])
ax.minorticks_off()
ax.set_xlim(steps[0] / 1.25, steps[-1] * 1.25)
ax.set_ylim(-1, max(e[1] for e in ends) + 6)
ax.set_xlabel("sampling steps")
ax.set_ylabel("Gen PPL increase over BF16 (%)")
ax.set_title("Quality cost of 4-bit quantization (FMLM-B, 1024 samples)", fontsize=10, loc="left",
             color=INK)
handles, labels = ax.get_legend_handles_labels()
order = [labels.index(e[2]) for e in ends]          # as drawn: team recipe, this work, mixed
ax.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False, fontsize=8,
          loc="upper left", labelcolor=INK)
fig.tight_layout()
fig.savefig(OUT / "fig_steps.png")
plt.close(fig)

# ---- ablation at 4 steps -----------------------------------------------------------------
ABL = [("RTN", "RTN"),
       ("DC+AWQ3+RTN", "RTN + shift + scaling"),
       ("GPTQ-orig", "GPTQ (team recipe)"),
       ("SEQ-sym", "sequential GPTQ"),
       ("AWQ3+SYM", "sequential GPTQ + scaling"),
       ("DC+SYM", "sequential GPTQ + shift"),
       ("DC+AWQ3+SYM", "sequential GPTQ + shift + scaling")]
at4 = {r["variant"]: r for r in rows if r["steps"] == 4}
items = [(label, at4[v]) for v, label in ABL if v in at4]
fig, ax = plt.subplots(figsize=(5.8, 0.42 * len(items) + 1.1), dpi=200)
ax.grid(axis="x", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.tick_params(length=0)
ypos = list(range(len(items)))[::-1]
vals = [100 * r["loss"] for _, r in items]
errs = [[100 * (r["loss"] - r["loss_ci"][0]) for _, r in items],
        [100 * (r["loss_ci"][1] - r["loss"]) for _, r in items]]
colours = [VIOLET if "shift + scaling" in label and "sequential" in label else BLUE
           for label, _ in items]
ax.barh(ypos, vals, height=0.56, color=colours, xerr=errs,
        error_kw=dict(ecolor=INK, elinewidth=1, capsize=2.5))
for y, v, e in zip(ypos, vals, errs[1]):
    ax.text(v + e + 0.8, y, f"+{v:.1f}%", va="center", fontsize=8, color=INK)
ax.set_yticks(ypos)
ax.set_yticklabels([label for label, _ in items], color=INK)
ax.set_xlim(0, max(vals) * 1.16)
ax.set_xlabel("Gen PPL increase over BF16 at 4 steps (%), all layers 4-bit")
ax.set_title("What each ingredient buys", fontsize=10, loc="left", color=INK)
fig.tight_layout()
fig.savefig(OUT / "fig_ablation.png")
plt.close(fig)
print("wrote", OUT / "fig_steps.png", "and", OUT / "fig_ablation.png")
