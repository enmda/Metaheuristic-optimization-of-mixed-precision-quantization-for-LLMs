"""Stage 3b: random search under an average-bit budget.

Usage: python scripts/random_search.py [--budget 3.5] [--evals 100] [--seed 0]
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
from quantmh.search import SearchProblem, decode, random_search

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/default.yaml")
parser.add_argument("--budget", type=float)
parser.add_argument("--evals", type=int)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

cfg = yaml.safe_load(open(args.config))
budget = args.budget or cfg["search"]["budget"]
n_evals = args.evals or cfg["search"]["n_evals"]
out = Path(f"results/random/b{budget}_s{args.seed}")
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
    budget, cfg["quant"]["bit_choices"], log_path=out / "evals.csv")
if (out / "evals.csv").exists():
    problem.preload(pd.read_csv(out / "evals.csv").to_dict("records"))
    print(f"resuming with {problem.n_evals} evaluations done")

print(f"budget {budget} avg bits | {n_evals} evals | seed {args.seed}")
best = random_search(problem, n_evals, args.seed, log=lambda s: print(s, flush=True))

# Final verdict: full test split on the best configuration
g = decode(best["genome"])
qz.apply(qz.expand(dict(zip(problem.units, g))))
ppl_full = perplexity(model, tokens, seq_len, cfg["eval"]["max_samples"])
result = {
    "method": "random", "budget": budget, "seed": args.seed, "n_evals": problem.n_evals,
    "search_time_s": problem.history[-1]["elapsed_s"],
    "best_ppl_search": best["ppl"], "best_ppl_full": ppl_full,
    "avg_bits": problem.avg_bits(g),
    "size_gib": qz.size_bytes(qz.expand(dict(zip(problem.units, g)))) / 2**30,
    "genome": dict(zip(problem.units, g)),
}
json.dump(result, open(out / "best.json", "w"), indent=2)
print(json.dumps({k: v for k, v in result.items() if k != "genome"}, indent=2))
