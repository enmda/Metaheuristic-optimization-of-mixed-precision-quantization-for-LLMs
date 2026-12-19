"""Search progress: every evaluation + best-so-far curve.

Usage: python scripts/plot_search.py results/random/b3.5_s0/evals.csv [more.csv ...]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("runs", nargs="+")
parser.add_argument("--uniform", default="results/uniform/results.csv")
parser.add_argument("--out")
args = parser.parse_args()

INK, MUTED, GRID, AXIS = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # fixed categorical order
plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})

fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
for color, path in zip(SERIES, args.runs):
    d = pd.read_csv(path)
    name = f"{d['method'].iloc[0]} ({Path(path).parent.name})"
    ax.scatter(d["eval"], d["ppl"], s=14, color=color, alpha=0.35, linewidths=0)
    ax.step(d["eval"], d["best_ppl"], where="post", color=color, linewidth=2,
            label=f"{name}: best so far")

# uniform references on the same subset
u = pd.read_csv(args.uniform).set_index("bits")
for bits in (3, 4):
    y = u.loc[bits, "ppl_search"]
    ax.axhline(y, color=MUTED, linewidth=1, linestyle="--", zorder=0)
    ax.text(1.0, y, f" uniform {bits}-bit ({u.loc[bits, 'avg_bits']:.2f} bits)  {y:.1f}",
            transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=INK)

ax.set_yscale("log")
ax.set_xlabel("Evaluations")
ax.set_ylabel("Subset perplexity (log scale, lower is better)")
ax.set_title("Search progress at 3.5 avg-bit budget (dots = individual evaluations)",
             loc="left", color=INK, fontsize=10)
ax.grid(True, which="major", color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(frameon=False, loc="upper right", fontsize=8)

out = Path(args.out) if args.out else Path(args.runs[0]).with_name("progress.png")
fig.tight_layout()
fig.savefig(out, facecolor="white", bbox_inches="tight")
print(f"saved {out}")
