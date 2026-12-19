"""Stage 3c: sensitivity-based greedy search.

Usage: python scripts/greedy_search.py [--budgets 3.0 3.25 3.5 3.75 4.0 4.25]
"""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd
import torch
import yaml

from quantmh.eval import load_model, load_wikitext_tokens, perplexity, spread_windows
from quantmh.quantize import MixedPrecisionQuantizer
from quantmh.search import (
    SearchProblem, damage_table, decode, encode, greedy_allocate, predicted_ppl,
)

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/default.yaml")
parser.add_argument("--sensitivity", default="results/sensitivity/sensitivity.csv")
parser.add_argument("--budgets", type=float, nargs="+",
                    default=[3.0, 3.25, 3.5, 3.75, 4.0, 4.25])
parser.add_argument("--full-at", type=float, nargs="+", help="budgets for full eval (default: main)")
args = parser.parse_args()

cfg = yaml.safe_load(open(args.config))
main_budget = cfg["search"]["budget"]
out = Path("results/greedy")
out.mkdir(parents=True, exist_ok=True)
shutil.copy(args.config, out / "config.yaml")
torch.manual_seed(cfg["seed"])

model, tok = load_model(**cfg["model"])
tokens = load_wikitext_tokens(tok, cfg["eval"]["subset"], cfg["eval"]["split"])
seq_len = cfg["eval"]["seq_len"]
search_ids = spread_windows(tokens.numel() // seq_len, cfg["eval"]["search_windows"])
qz = MixedPrecisionQuantizer(model, cfg["quant"]["group_size"], cfg["quant"]["skip"])

problem = SearchProblem(
    qz, lambda: perplexity(model, tokens, seq_len, window_ids=search_ids),
    max(args.budgets), cfg["quant"]["bit_choices"], log_path=out / "evals.csv")
if (out / "evals.csv").exists():
    problem.preload(pd.read_csv(out / "evals.csv").to_dict("records"))

damage = damage_table(problem, pd.read_csv(args.sensitivity))
BASE = 11.193  # fp16 subset perplexity (same 32 windows as the 3a scan)

rows = []
for b in args.budgets:
    g = greedy_allocate(problem, damage, b)
    ppl = problem.evaluate(g, method="greedy")
    pred = predicted_ppl(BASE, damage, g)
    counts = {bits: g.count(bits) for bits in problem.choices}
    rows.append({"budget": b, "avg_bits": problem.avg_bits(g),
                 "size_gib": qz.size_bytes(qz.expand(dict(zip(problem.units, g)))) / 2**30,
                 "ppl_search": ppl, "ppl_predicted": pred, "ratio_actual_to_pred": ppl / pred,
                 **{f"n_{bits}bit": c for bits, c in counts.items()}, "genome": encode(g)})
    print(f"budget {b:.2f}: avg {rows[-1]['avg_bits']:.3f} | ppl {ppl:8.3f} | "
          f"predicted {pred:8.3f} | units at 2/3/4/8/16: "
          f"{'/'.join(str(counts[x]) for x in problem.choices)}", flush=True)
    pd.DataFrame(rows).to_csv(out / "budgets.csv", index=False)

# Full test on selected budgets (best.json = main budget, best_b{B}.json otherwise)
for fb in args.full_at or [main_budget]:
    name = "best.json" if fb == main_budget else f"best_b{fb}.json"
    if (out / name).exists():
        print(f"{name} exists, skipping full eval")
        continue
    row = next(r for r in rows if r["budget"] == fb)
    g = decode(row["genome"])
    qz.apply(qz.expand(dict(zip(problem.units, g))))
    ppl_full = perplexity(model, tokens, seq_len, cfg["eval"]["max_samples"])
    result = {
        "method": "greedy", "budget": fb,
        "n_evals_search": 1, "n_evals_sensitivity": 168,
        "best_ppl_search": row["ppl_search"], "best_ppl_full": ppl_full,
        "ppl_predicted": row["ppl_predicted"], "avg_bits": row["avg_bits"],
        "size_gib": row["size_gib"], "genome": dict(zip(problem.units, g)),
    }
    json.dump(result, open(out / name, "w"), indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "genome"}, indent=2))
