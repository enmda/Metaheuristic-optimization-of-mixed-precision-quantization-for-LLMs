"""Stage 3a: sensitivity of each unit, quantized alone.

Usage: python scripts/sensitivity.py [--bits 4 3 2]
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
parser.add_argument("--out", default="results/sensitivity")
parser.add_argument("--bits", type=int, nargs="+", default=[4, 3, 2])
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
evaluate = lambda: perplexity(model, tokens, seq_len, window_ids=search_ids)

csv_path = out / "sensitivity.csv"
rows = pd.read_csv(csv_path).to_dict("records") if csv_path.exists() else []
done = {(r["unit"], int(r["bits"])) for r in rows}

base_ppl = evaluate()  # fp16 reference on the same subset
print(f"fp16 subset ppl: {base_ppl:.4f}; units: {len(qz.units)}; done: {len(done)}")

todo = [(u, b) for b in args.bits for u in qz.units if (u, b) not in done]
for k, (unit, bits) in enumerate(todo, 1):
    unit_cfg = {u: 16 for u in qz.units}
    unit_cfg[unit] = bits
    qz.apply(qz.expand(unit_cfg))  # re-quantizes only the units that changed
    t = time.perf_counter()
    ppl = evaluate()
    rows.append({
        "unit": unit,
        "block": int(unit[1:].split(".")[0]),
        "kind": unit.split(".")[1],
        "bits": bits,
        "params": qz.unit_params(unit),
        "ppl": ppl,
        "delta_ppl": ppl - base_ppl,
        "eval_s": time.perf_counter() - t,
    })
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"[{k}/{len(todo)}] {unit:>8} @ {bits}-bit: ppl {ppl:.4f} "
          f"(+{ppl - base_ppl:.4f})", flush=True)

qz.restore()
print("done")
