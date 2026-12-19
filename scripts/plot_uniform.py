"""Plot uniform-quantization results: perplexity vs model size.

Usage: python scripts/plot_uniform.py [--results results/uniform/results.csv]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--results", default="results/uniform/results.csv")
parser.add_argument("--metric", default="ppl_full", choices=["ppl_full", "ppl_search"])
args = parser.parse_args()

df = pd.read_csv(args.results).dropna(subset=[args.metric]).sort_values("size_gib")

INK, MUTED, GRID, AXIS, SERIES = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7", "#2a78d6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})

fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
ax.plot(df["size_gib"], df[args.metric], color=SERIES, linewidth=2,
        marker="o", markersize=7, markeredgecolor="white", markeredgewidth=2, zorder=3)

for _, r in df.iterrows():
    v = r[args.metric]
    label = f"{v:.2f}" if v < 1000 else f"{v / 1e6:.2f}M" if v >= 1e6 else f"{v / 1e3:.1f}k"
    ax.annotate(f"{int(r['bits'])}-bit  {label}",
                (r["size_gib"], r[args.metric]), textcoords="offset points",
                xytext=(8, 6), fontsize=9, color=INK)

ax.set_yscale("log")
ax.set_xlabel("Model size (GiB)")
ax.set_ylabel("WikiText-2 perplexity (log scale, lower is better)")
ax.set_title("Qwen2.5-1.5B, uniform RTN quantization (g128)", loc="left", color=INK)
ax.grid(True, which="major", color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.set_xlim(df["size_gib"].min() * 0.9, df["size_gib"].max() * 1.12)

out = Path(args.results).with_name(f"ppl_vs_size_{args.metric}.png")
fig.tight_layout()
fig.savefig(out, facecolor="white")
print(f"saved {out}")
