# Metaheuristic Optimization of Mixed-Precision Quantization for LLMs

UFAZ research project (Elvin Mahmudzada). We search for per-component weight
bit-widths for **Qwen2.5-1.5B** under an average-bit budget and compare uniform
quantization, random search, sensitivity-based greedy allocation, a Genetic
Algorithm (GA) and Simulated Annealing (SA). Proposal: `docs/proposal.pdf`.

## Setup in brief

- **Model:** Qwen2.5-1.5B. The 196 linear layers are grouped into 56 **units**
  (attention and MLP of each of the 28 decoder blocks). Embedding/`lm_head` stay FP16.
- **Quantization:** simulated, weight-only, asymmetric round-to-nearest, group size 128.
  Bit choices per unit: {2, 3, 4, 8, 16}.
- **Objective:** WikiText-2 perplexity. Search uses 32 evenly spaced 512-token
  windows; the best configuration of each method is re-evaluated on the full test set.
- **Budgets:** average 3.5 and 3.0 bits per weight (including scale/zero overhead).
- **Search cost:** 200 evaluations per GA/SA run, 100 for random search, one seed.

## Results (full-test perplexity, lower is better)

| Method                     | Evaluations | 3.5 bits  | 3.0 bits  |
|----------------------------|------------:|----------:|----------:|
| Random search              | 100         | 43.84     | 158.34    |
| GA, random start           | 200         | 19.98     | 59.88     |
| SA, random start           | 200         | 18.99     | 80.54     |
| Greedy (sensitivity-based) | 168 + 1     | 16.56     | 40.86     |
| GA, greedy start           | 369         | **16.39** | 40.00     |
| SA, greedy start           | 369         | 16.56     | **36.94** |

References: FP16 12.26 (2.88 GiB), uniform 4-bit 13.87 (1.07 GiB), uniform 3-bit
29.94 (0.92 GiB). All configurations at 3.5 bits take 0.97 GiB, at 3.0 bits 0.89 GiB.

Main findings:
- Per-unit damage adds up near 4 bits but compounds below, so greedy allocation
  is strong at 3.5 bits and weak at 3.0 bits.
- Started from the greedy solution, SA lowers perplexity by 9.6% at 3.0 bits
  with no change in size; at 3.5 bits the gain is at most 1%.
- From random starts, GA and SA beat random search but stay behind greedy
  within 200 evaluations.

## Installation

```bash
conda activate research-ufaz-quantization-metaheuristics   # Python 3.12
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e .
python scripts/check_env.py
```

Tested on a GTX 1650 Mobile (4 GB) with 15 GB RAM. Weights are stored in FP16 and
matmuls run in FP32 (`compute_dtype` in the config), which is faster on this GPU.

## Reproducing the experiments

Run in this order; each script writes to `results/`. One subset evaluation takes
about 45 s and a full-test evaluation about 12 min on the GPU above.

```bash
# Stage 1: FP16 baseline (perplexity, memory, speed)
python scripts/baseline_fp16.py

# Stage 2: uniform quantization
python scripts/uniform_baseline.py --bits 16 8 4 3 2
python scripts/plot_uniform.py

# Stage 3: sensitivity scan, random search, greedy
python scripts/sensitivity.py --bits 4 3 2
python scripts/plot_sensitivity.py
python scripts/random_search.py --budget 3.5
python scripts/random_search.py --budget 3.0
python scripts/greedy_search.py --full-at 3.5 3.0

# Stage 4: GA and SA, random and greedy starts, at both budgets (~2.5 h each)
for b in 3.5 3.0; do
  for algo in ga sa; do
    for init in greedy random; do
      python scripts/metaheuristic.py --algo $algo --budget $b --init $init
    done
  done
done
python scripts/plot_stage4.py
```

Interrupted runs can be restarted with the same command: completed evaluations
are read back from the run's CSV in `results/` and skipped. Keep the laptop on AC power and
prevent sleep during long runs, e.g. `systemd-inhibit --what=sleep:idle <command>`.

## Layout

```
configs/      experiment config (model, evaluation, quantization, search)
docs/         proposal
paper/        LaTeX paper and its figures
scripts/      entry points for each stage and the plots
src/quantmh/  library code
  eval.py             model loading, perplexity, memory and speed
  quantize.py         simulated quantization and size accounting
  search.py           search problem, greedy, random search, repair
  metaheuristics.py   simulated annealing and genetic algorithm
results/      experiment outputs (git-ignored)
```
