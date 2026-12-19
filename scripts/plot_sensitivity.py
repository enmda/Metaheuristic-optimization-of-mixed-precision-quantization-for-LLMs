"""Heatmap of per-unit sensitivity: blocks (x) x {attn, mlp} (y), one panel per bit-width.

Usage: python scripts/plot_sensitivity.py [--results results/sensitivity/sensitivity.csv]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm

parser = argparse.ArgumentParser()
parser.add_argument("--results", default="results/sensitivity/sensitivity.csv")
args = parser.parse_args()

d = pd.read_csv(args.results)
bits_list = sorted(d["bits"].unique(), reverse=True)  # 4, 3, 2
FLOOR = 0.005  # deltas below this (incl. small negatives) are within noise

INK, MUTED = "#0b0b0b", "#898781"
# single-hue sequential ramp (light -> dark), magnitude = sensitivity
cmap = LinearSegmentedColormap.from_list(
    "seq", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
norm = LogNorm(vmin=FLOOR, vmax=d["delta_ppl"].max())

fig, axes = plt.subplots(len(bits_list), 1, figsize=(10, 4.6), dpi=200,
                         sharex=True, constrained_layout=True)
for ax, bits in zip(axes, bits_list):
    grid = (d[d["bits"] == bits]
            .pivot(index="kind", columns="block", values="delta_ppl")
            .loc[["attn", "mlp"]].clip(lower=FLOOR))
    im = ax.imshow(grid.values, cmap=cmap, norm=norm, aspect="auto")
    ax.set_yticks([0, 1], ["attention", "MLP"], color=INK)
    ax.set_title(f"{bits}-bit", loc="left", fontsize=10, color=INK)
    # direct-label only the standout cells
    for (i, j), v in pd.DataFrame(grid.values).stack().items():
        if v >= 0.5 * grid.values.max():
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=MUTED)

axes[-1].set_xticks(range(28), range(28))
axes[-1].set_xlabel("Decoder block", color=INK)
cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.01)
cb.set_label("Perplexity increase (log scale)", color=INK)
cb.outline.set_visible(False)
fig.suptitle("Qwen2.5-1.5B: sensitivity when only one unit is quantized",
             x=0.01, ha="left", color=INK)

out = Path(args.results).with_name("sensitivity_heatmap.png")
fig.savefig(out, facecolor="white")
print(f"saved {out}")
