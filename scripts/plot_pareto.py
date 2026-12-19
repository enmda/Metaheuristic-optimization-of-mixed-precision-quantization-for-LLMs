"""Quality vs size for all methods (subset perplexity, same 32 windows).

Usage: python scripts/plot_pareto.py [--out results/pareto.png]
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="results/pareto.png")
args = parser.parse_args()

INK, MUTED, GRID, AXIS = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})

uni = pd.read_csv("results/uniform/results.csv")
uni = uni[uni["bits"].isin([3, 4, 8])].sort_values("size_gib")
greedy = pd.read_csv("results/greedy/budgets.csv").sort_values("size_gib")
rnd = [json.load(open(p)) for p in sorted(Path("results/random").glob("*/best.json"))]

fig, ax = plt.subplots(figsize=(7, 4.4), dpi=200)
mk = dict(markersize=7, markeredgecolor="white", markeredgewidth=1.5, linewidth=2)
ax.plot(uni["size_gib"], uni["ppl_search"], "o-", color=BLUE, label="uniform", **mk)
ax.plot(greedy["size_gib"], greedy["ppl_search"], "s-", color=AQUA, label="greedy", **mk)
ax.plot([r["size_gib"] for r in rnd], [r["best_ppl_search"] for r in rnd], "D",
        color=ORANGE, label="random (best of 100)", markersize=8,
        markeredgecolor="white", markeredgewidth=1.5)

for _, r in uni.iterrows():
    ax.annotate(f"{int(r['bits'])}-bit", (r["size_gib"], r["ppl_search"]),
                textcoords="offset points", xytext=(6, 6), fontsize=8, color=INK)
for _, r in greedy.iterrows():
    ax.annotate(f"{r['budget']:g}", (r["size_gib"], r["ppl_search"]),
                textcoords="offset points", xytext=(-4, -14), fontsize=8, color=MUTED)

ax.axvline(greedy.loc[greedy["budget"] == 3.5, "size_gib"].item(), color=MUTED,
           linestyle=":", linewidth=1, zorder=0)
ax.set_yscale("log")
ax.set_xlabel("Model size (GiB)")
ax.set_ylabel("Subset perplexity (log scale, lower is better)")
ax.set_title("Quality vs size at different budgets (greedy labels = avg-bit budget)",
             loc="left", color=INK, fontsize=10)
ax.grid(True, which="both", color=GRID, linewidth=0.5)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(frameon=False, fontsize=9)
ax.set_xlim(0.86, 1.25)
ax.set_ylim(10, 50)
ax.set_yticks([10, 12, 15, 20, 30, 40, 50], ["10", "12", "15", "20", "30", "40", "50"])

fig.tight_layout()
fig.savefig(args.out, facecolor="white")
print(f"saved {args.out}")
