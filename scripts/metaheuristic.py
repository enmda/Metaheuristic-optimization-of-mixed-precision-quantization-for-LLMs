"""Stage 4: GA / SA under an average-bit budget.

Usage: python scripts/metaheuristic.py --algo ga|sa --budget 3.5 --init random|greedy
"""

import argparse
import json
import random
import shutil
from pathlib import Path

import pandas as pd
import torch
import yaml

from quantmh.eval import load_model, load_wikitext_tokens, perplexity, spread_windows
from quantmh.metaheuristics import genetic_algorithm, initial_population, simulated_annealing
from quantmh.quantize import MixedPrecisionQuantizer
from quantmh.search import SearchProblem, damage_table, decode, greedy_allocate, random_fill

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/default.yaml")
parser.add_argument("--algo", choices=["ga", "sa"], required=True)
parser.add_argument("--budget", type=float, required=True)
parser.add_argument("--init", choices=["random", "greedy"], required=True)
parser.add_argument("--evals", type=int, default=200)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--pop", type=int, default=16, help="GA population size")
parser.add_argument("--sensitivity", default="results/sensitivity/sensitivity.csv")
parser.add_argument("--no-full", action="store_true", help="skip final full eval (smoke tests)")
args = parser.parse_args()

cfg = yaml.safe_load(open(args.config))
out = Path(f"results/{args.algo}/b{args.budget}_{args.init}_s{args.seed}")
out.mkdir(parents=True, exist_ok=True)
shutil.copy(args.config, out / "config.yaml")
json.dump(vars(args), open(out / "args.json", "w"), indent=2)
torch.manual_seed(cfg["seed"])

model, tok = load_model(**cfg["model"])
tokens = load_wikitext_tokens(tok, cfg["eval"]["subset"], cfg["eval"]["split"])
seq_len = cfg["eval"]["seq_len"]
search_ids = spread_windows(tokens.numel() // seq_len, cfg["eval"]["search_windows"])
qz = MixedPrecisionQuantizer(model, cfg["quant"]["group_size"], cfg["quant"]["skip"])

problem = SearchProblem(
    qz, lambda: perplexity(model, tokens, seq_len, window_ids=search_ids),
    args.budget, cfg["quant"]["bit_choices"], log_path=out / "evals.csv")
if (out / "evals.csv").exists():
    problem.preload(pd.read_csv(out / "evals.csv").to_dict("records"))
    print(f"resuming: {problem.n_evals} cached evaluations will be replayed")

seed_genome = None
if args.init == "greedy":
    damage = damage_table(problem, pd.read_csv(args.sensitivity))
    seed_genome = greedy_allocate(problem, damage, args.budget)

log = lambda s: print(s, flush=True)
init_rng = random.Random(args.seed + 1000)
print(f"{args.algo.upper()} | budget {args.budget} | init {args.init} | "
      f"{args.evals} evals | seed {args.seed}", flush=True)
if args.algo == "sa":
    start = seed_genome or random_fill(problem, init_rng)
    best = simulated_annealing(problem, start, args.evals, args.seed, log=log)
else:
    pop = initial_population(problem, args.pop, init_rng, seed_genome)
    best = genetic_algorithm(problem, pop, args.evals, args.seed, log=log)

# Final verdict on the full test split
if args.no_full:
    raise SystemExit(f"best subset ppl {best['ppl']:.3f} (full eval skipped)")
g = decode(best["genome"])
config = qz.expand(dict(zip(problem.units, g)))
qz.apply(config)
ppl_full = perplexity(model, tokens, seq_len, cfg["eval"]["max_samples"])
result = {
    "method": f"{args.algo}-{args.init}", "budget": args.budget, "seed": args.seed,
    "n_evals": problem.n_evals,
    "search_time_s": sum(r["eval_s"] for r in problem.history),  # resume-safe
    "best_found_at_eval": int(best["eval"]),
    "best_ppl_search": best["ppl"], "best_ppl_full": ppl_full,
    "avg_bits": problem.avg_bits(g), "size_gib": qz.size_bytes(config) / 2**30,
    "genome": dict(zip(problem.units, g)),
}
json.dump(result, open(out / "best.json", "w"), indent=2)
print(json.dumps({k: v for k, v in result.items() if k != "genome"}, indent=2))
