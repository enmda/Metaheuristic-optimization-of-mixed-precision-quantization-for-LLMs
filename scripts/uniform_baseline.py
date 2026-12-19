"""Stage 2: uniform quantization baselines.

Usage: python scripts/uniform_baseline.py [--bits 16 8 4 3 2] [--no-full]
"""

import argparse
import shutil
import time
from pathlib import Path

import pandas as pd
import torch
import yaml

from quantmh.eval import load_model, load_wikitext_tokens, perplexity, spread_windows
from quantmh.quantize import MixedPrecisionQuantizer

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/default.yaml")
parser.add_argument("--out", default="results/uniform")
parser.add_argument("--bits", type=int, nargs="+", default=[16, 8, 4, 3, 2])
parser.add_argument("--no-full", action="store_true", help="skip full-split eval")
args = parser.parse_args()

cfg = yaml.safe_load(open(args.config))
torch.manual_seed(cfg["seed"])
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
shutil.copy(args.config, out / "config.yaml")

model, tok = load_model(**cfg["model"])
tokens = load_wikitext_tokens(tok, cfg["eval"]["subset"], cfg["eval"]["split"])
seq_len = cfg["eval"]["seq_len"]
search_ids = spread_windows(tokens.numel() // seq_len, cfg["eval"]["search_windows"])
qz = MixedPrecisionQuantizer(model, cfg["quant"]["group_size"], cfg["quant"]["skip"])

# Resume: keep rows already saved and skip those bit-widths.
csv_path = out / "results.csv"
rows = pd.read_csv(csv_path).to_dict("records") if csv_path.exists() else []
done = {int(r["bits"]) for r in rows}
if done:
    print(f"resuming, already done: {sorted(done)}")

for bits in (b for b in args.bits if b not in done):
    config = qz.uniform(bits)
    t0 = time.perf_counter()
    qz.apply(config)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    ppl_search = perplexity(model, tokens, seq_len, window_ids=search_ids)
    t2 = time.perf_counter()
    ppl_full = None if args.no_full else perplexity(
        model, tokens, seq_len, cfg["eval"]["max_samples"])
    t3 = time.perf_counter()

    rows.append({
        "bits": bits,
        "avg_bits": qz.avg_bits(config),
        "size_gib": qz.size_bytes(config) / 2**30,
        "ppl_search": ppl_search,
        "ppl_full": ppl_full,
        "apply_s": t1 - t0,
        "search_eval_s": t2 - t1,
        "full_eval_s": t3 - t2,
    })
    print(f"{bits:>2}-bit | size {rows[-1]['size_gib']:.3f} GiB | "
          f"ppl search {ppl_search:.3f} | ppl full {ppl_full}", flush=True)
    pd.DataFrame(rows).to_csv(csv_path, index=False)  # save as we go

print(pd.DataFrame(rows).to_string(index=False))
