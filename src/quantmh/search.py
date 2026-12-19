"""Search problem definition (shared by all methods) and simple search strategies."""

from __future__ import annotations

import random
import time
from pathlib import Path

import pandas as pd

from quantmh.quantize import MixedPrecisionQuantizer

Genome = tuple[int, ...]  # one bit-width per unit, in self.units order


class SearchProblem:
    """Minimize subset perplexity s.t. average bits <= budget (cached, logged)."""

    def __init__(self, qz: MixedPrecisionQuantizer, evaluate, budget: float,
                 bit_choices, log_path: Path | None = None):
        self.qz = qz
        self.evaluate_fn = evaluate  # () -> perplexity of the model as it is now
        self.budget = budget
        self.choices = sorted(bit_choices)
        self.units = list(qz.units)
        self.n = len(self.units)
        self.cost = [{b: sum(qz.layer_bits(layer, b) for layer in qz.units[u])
                      for b in self.choices} for u in self.units]
        self.total_params = sum(qz.unit_params(u) for u in self.units)
        self.log_path = log_path
        self.cache: dict[Genome, float] = {}
        self.history: list[dict] = []
        self.t0 = time.perf_counter()

    # ---- constraint -------------------------------------------------------
    def avg_bits(self, g: Genome) -> float:
        return sum(self.cost[i][b] for i, b in enumerate(g)) / self.total_params

    def feasible(self, g: Genome) -> bool:
        return self.avg_bits(g) <= self.budget + 1e-9

    def uniform(self, bits: int) -> Genome:
        return (bits,) * self.n

    # ---- objective --------------------------------------------------------
    @property
    def n_evals(self) -> int:
        return len(self.history)

    @property
    def best(self) -> dict | None:
        return min(self.history, key=lambda r: r["ppl"]) if self.history else None

    def evaluate(self, g: Genome, method: str = "") -> float:
        g = tuple(g)
        if g in self.cache:
            return self.cache[g]
        assert self.feasible(g), "infeasible genome evaluated"
        self.qz.apply(self.qz.expand(dict(zip(self.units, g))))
        t = time.perf_counter()
        ppl = self.evaluate_fn()
        self.cache[g] = ppl
        best = min(ppl, self.best["ppl"]) if self.history else ppl
        self.history.append({
            "eval": self.n_evals + 1,
            "method": method,
            "ppl": ppl,
            "best_ppl": best,
            "avg_bits": self.avg_bits(g),
            "eval_s": time.perf_counter() - t,
            "elapsed_s": time.perf_counter() - self.t0,
            "genome": encode(g),
        })
        if self.log_path is not None:
            pd.DataFrame(self.history).to_csv(self.log_path, index=False)
        return ppl

    def preload(self, rows: list[dict]) -> None:
        """Resume: restore history and cache from a previous run's log."""
        self.history = rows
        for r in rows:
            self.cache[decode(r["genome"])] = r["ppl"]


def encode(g: Genome) -> str:
    return "-".join(map(str, g))


def decode(s: str) -> Genome:
    return tuple(int(x) for x in s.split("-"))


# ---- greedy search ----------------------------------------------------------
def damage_table(problem: SearchProblem, sens: pd.DataFrame) -> list[dict[int, float]]:
    """Per-unit damage per bit-width from the sensitivity scan (8+ bits = 0, monotonic)."""
    lookup = {(r.unit, int(r.bits)): max(r.delta_ppl, 0.0) for r in sens.itertuples()}
    table = []
    for u in problem.units:
        d, worst = {}, 0.0
        for b in sorted(problem.choices, reverse=True):  # 16, 8, 4, 3, 2
            worst = max(worst, lookup.get((u, b), 0.0) if b < 8 else 0.0)
            d[b] = worst
        table.append(d)
    return table


def greedy_allocate(problem: SearchProblem, damage: list[dict[int, float]],
                    budget: float) -> Genome:
    """Lower the cheapest unit (damage per bit saved) until within budget, then spend leftover bits."""
    levels = problem.choices
    g = [levels[-1]] * problem.n
    avg = lambda: problem.avg_bits(tuple(g))

    while avg() > budget + 1e-9:
        best, best_key = None, None
        for i in range(problem.n):
            k = levels.index(g[i])
            if k == 0:
                continue
            cur, new = levels[k], levels[k - 1]
            saved = problem.cost[i][cur] - problem.cost[i][new]
            ratio = (damage[i][new] - damage[i][cur]) / saved
            key = (ratio, -saved)  # cheapest per bit; ties -> bigger saving
            if best_key is None or key < best_key:
                best, best_key = (i, new), key
        g[best[0]] = best[1]

    while True:
        best, best_gain = None, 0.0
        for i in range(problem.n):
            k = levels.index(g[i])
            if k + 1 == len(levels):
                continue
            cur, new = levels[k], levels[k + 1]
            trial = g.copy()
            trial[i] = new
            if problem.avg_bits(tuple(trial)) > budget + 1e-9:
                continue
            gain = (damage[i][cur] - damage[i][new]) / (problem.cost[i][new] - problem.cost[i][cur])
            if gain > best_gain:
                best, best_gain = (i, new), gain
        if best is None:
            return tuple(g)
        g[best[0]] = best[1]


def predicted_ppl(base_ppl: float, damage, g: Genome) -> float:
    """Additive prediction: base perplexity + sum of individual damages."""
    return base_ppl + sum(damage[i][b] for i, b in enumerate(g))


# ---- random search ----------------------------------------------------------
def random_fill(problem: SearchProblem, rng: random.Random) -> Genome:
    """Random feasible genome: start at the lowest bits, raise random units while it fits."""
    return fill_up(problem, [problem.choices[0]] * problem.n, rng)


def repair(problem: SearchProblem, g, rng: random.Random, frozen=()) -> Genome:
    """Lower random genes until feasible, then fill_up. `frozen` genes are never lowered."""
    levels = problem.choices
    g = list(g)
    while not problem.feasible(tuple(g)):
        lowerable = [i for i in range(problem.n)
                     if i not in frozen and levels.index(g[i]) > 0]
        i = rng.choice(lowerable)
        g[i] = levels[levels.index(g[i]) - 1]
    return fill_up(problem, g, rng)


def fill_up(problem: SearchProblem, g, rng: random.Random) -> Genome:
    """Raise randomly chosen genes one level while the budget allows."""
    levels = problem.choices
    g = list(g)
    while True:
        movable = []
        for i in range(problem.n):
            k = levels.index(g[i])
            if k + 1 < len(levels):
                trial = g.copy()
                trial[i] = levels[k + 1]
                if problem.feasible(tuple(trial)):
                    movable.append(i)
        if not movable:
            return tuple(g)
        i = rng.choice(movable)
        g[i] = levels[levels.index(g[i]) + 1]


def random_search(problem: SearchProblem, n_evals: int, seed: int, log=print):
    """Evaluate `n_evals` random feasible genomes (deterministic for a seed)."""
    rng = random.Random(seed)
    genomes = [random_fill(problem, rng) for _ in range(n_evals)]
    for k, g in enumerate(genomes, 1):
        cached = g in problem.cache
        ppl = problem.evaluate(g, method="random")
        if not cached:
            log(f"[{k}/{n_evals}] ppl {ppl:10.3f} | best {problem.best['ppl']:.3f} "
                f"| avg bits {problem.avg_bits(g):.3f}")
    return problem.best
