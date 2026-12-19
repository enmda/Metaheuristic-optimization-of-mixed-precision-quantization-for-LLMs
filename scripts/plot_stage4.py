"""Stage 4 figures: progress, final and pareto plots in results/.

Usage: python scripts/plot_stage4.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

R = Path("results")
BUDGETS = (3.5, 3.0)
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, NEUTRAL = "#257de0", "#f47230", "#00b894", "#b4b2a9"
# color = algorithm, line style = start (solid: greedy-seeded, dashed: random)
COLOR = {"ga": BLUE, "sa": ORANGE, "random": AQUA}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})


def style(ax):
    ax.grid(True, which="major", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def greedy_result(b):
    return json.load(open(R / "greedy" / ("best.json" if b == 3.5 else f"best_b{b}.json")))


def runs(b):
    """(label, algo, init, evals-df, best.json) for every search run at budget b."""
    out = []
    for algo in ("ga", "sa"):
        for init in ("greedy", "random"):
            d = R / algo / f"b{b}_{init}_s0"
            name = f"{algo.upper()} ({'greedy start' if init == 'greedy' else 'random start'})"
            out.append((name, algo, init, pd.read_csv(d / "evals.csv"),
                        json.load(open(d / "best.json"))))
    d = R / "random" / f"b{b}_s0"
    out.append(("Random search", "random", "random", pd.read_csv(d / "evals.csv"),
                json.load(open(d / "best.json"))))
    return out


# ---- 1. progress -------------------------------------------------------------
# top row: all runs (log scale); bottom row: zoom on the greedy-start runs
fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), dpi=200,
                         gridspec_kw={"height_ratios": [1.3, 1]})
for col, b in enumerate(BUDGETS):
    g = greedy_result(b)
    top, zoom = axes[0, col], axes[1, col]
    for name, algo, init, df, _ in runs(b):
        ls = "-" if init == "greedy" else (0, (4, 2))
        top.step(df["eval"], df["best_ppl"], where="post", color=COLOR[algo],
                 linewidth=2, linestyle=ls, label=name)
        if init == "greedy":
            zoom.step(df["eval"], df["best_ppl"], where="post", color=COLOR[algo],
                      linewidth=2, label=name)
    for ax in (top, zoom):
        ax.axhline(g["best_ppl_search"], color=MUTED, linewidth=1, linestyle=":", zorder=0)
        ax.set_xlim(0, 205)
        style(ax)
    zoom.text(4, g["best_ppl_search"], f"greedy {g['best_ppl_search']:.2f}", va="bottom",
              fontsize=8, color=MUTED)
    top.set_yscale("log")
    top.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    top.set_title(f"Budget {b} avg bits: all runs", loc="left", fontsize=10)
    zoom.set_title(f"Budget {b}: zoom on greedy-start runs (linear)", loc="left", fontsize=10)
    zoom.set_xlabel("Evaluations")
axes[0, 0].set_ylim(14, 5000)
axes[0, 1].set_ylim(30, 40000)
axes[1, 0].set_ylim(14.9, 15.4)
axes[1, 1].set_ylim(33, 38)
axes[0, 0].set_ylabel("Best subset PPL so far (log)")
axes[1, 0].set_ylabel("Best subset PPL so far")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=8,
           bbox_to_anchor=(0.5, -0.01))
fig.suptitle("Stage 4 search progress (solid = greedy start, dashed = random start, "
             "dotted = greedy alone)", x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(R / "stage4_progress.png", facecolor="white", bbox_inches="tight")
plt.close(fig)

# ---- 2. final full perplexity ---------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=200)
for ax, b in zip(axes, BUDGETS):
    rows = [(n, r["best_ppl_full"]) for n, *_, r in runs(b)]
    rows.append(("Greedy", greedy_result(b)["best_ppl_full"]))
    rows.sort(key=lambda x: -x[1])  # best at the top
    names, vals = zip(*rows)
    best = min(vals)
    ax.barh(names, vals, height=0.7, color=[BLUE if v == best else NEUTRAL for v in vals],
            edgecolor="white", linewidth=2)
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:.2f}", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, max(vals) * 1.15)
    ax.set_title(f"Budget {b} avg bits", loc="left", fontsize=10)
    ax.set_xlabel("Full-test perplexity (lower is better)")
    style(ax)
    ax.grid(False, axis="y")
fig.suptitle("Final quality of each method's best configuration (WikiText-2 full test)",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(R / "stage4_final.png", facecolor="white", bbox_inches="tight")
plt.close(fig)

# ---- 3. pareto (full perplexity) ------------------------------------------------
uni = pd.read_csv(R / "uniform" / "results.csv")
uni = uni[uni["bits"].isin([3, 4, 8])].sort_values("size_gib")
fig, ax = plt.subplots(figsize=(7, 4.4), dpi=200)
mk = dict(markersize=8, markeredgecolor="white", markeredgewidth=1.5)
ax.plot(uni["size_gib"], uni["ppl_full"], "o-", color=BLUE, linewidth=2, label="uniform", **mk)
for _, r in uni.iterrows():
    ax.annotate(f"{int(r['bits'])}-bit", (r["size_gib"], r["ppl_full"]),
                textcoords="offset points", xytext=(7, 4), fontsize=8)
for i, b in enumerate(BUDGETS):
    g = greedy_result(b)
    best = min(runs(b), key=lambda x: x[4]["best_ppl_full"])
    ax.plot(g["size_gib"], g["best_ppl_full"], "s", color=AQUA,
            label="greedy" if i == 0 else None, **mk)
    ax.plot(best[4]["size_gib"], best[4]["best_ppl_full"], "D", color=ORANGE,
            label="best metaheuristic" if i == 0 else None, **mk)
    ax.annotate(f"greedy @{b}: {g['best_ppl_full']:.2f}", (g["size_gib"], g["best_ppl_full"]),
                textcoords="offset points", xytext=(10, 4), fontsize=8, color=MUTED)
    ax.annotate(f"{best[0]} @{b}: {best[4]['best_ppl_full']:.2f}",
                (best[4]["size_gib"], best[4]["best_ppl_full"]),
                textcoords="offset points", xytext=(10, -12), fontsize=8)
ax.set_yscale("log")
ax.set_yticks([12, 15, 20, 30, 40, 50], ["12", "15", "20", "30", "40", "50"])
ax.set_ylim(11, 55)
ax.set_xlim(0.86, 1.75)
ax.set_xlabel("Model size (GiB)")
ax.set_ylabel("Full-test perplexity (log, lower is better)")
ax.set_title("Quality vs size (greedy and best metaheuristic share the size at each budget)", loc="left", fontsize=10)
style(ax)
ax.legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(R / "stage4_pareto.png", facecolor="white", bbox_inches="tight")
plt.close(fig)
print("saved results/stage4_progress.png, stage4_final.png, stage4_pareto.png")
