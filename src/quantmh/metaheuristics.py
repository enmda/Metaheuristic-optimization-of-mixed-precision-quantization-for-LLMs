"""Simulated Annealing and Genetic Algorithm minimizing log(subset perplexity)."""

from __future__ import annotations

import math
import random

from quantmh.search import Genome, SearchProblem, fill_up, random_fill, repair

LOG = print


def _fitness(problem: SearchProblem, g: Genome, method: str) -> float:
    return math.log(problem.evaluate(g, method=method))


# ---- Simulated Annealing ----------------------------------------------------
def sa_neighbor(problem: SearchProblem, g: Genome, rng: random.Random) -> Genome:
    """Move one level between two units (one up, one down); repair if no swap fits."""
    levels = problem.choices
    lvl = lambda x: levels.index(x)
    up = [i for i in range(problem.n) if lvl(g[i]) + 1 < len(levels)]
    down = [j for j in range(problem.n) if lvl(g[j]) > 0]
    for _ in range(200):
        i, j = rng.choice(up), rng.choice(down)
        if i == j:
            continue
        cand = list(g)
        cand[i], cand[j] = levels[lvl(g[i]) + 1], levels[lvl(g[j]) - 1]
        if problem.feasible(tuple(cand)):
            cand = fill_up(problem, cand, rng)
            if cand != g:
                return cand
    i = rng.choice(up)
    cand = list(g)
    cand[i] = levels[lvl(g[i]) + 1]
    return repair(problem, cand, rng, frozen={i})


def simulated_annealing(problem: SearchProblem, start: Genome, n_evals: int,
                        seed: int, t0: float = 0.01, t_end: float = 0.0005,
                        log=LOG) -> dict:
    """Accept worse moves with probability exp(-delta/T); T cools from t0 to t_end."""
    rng = random.Random(seed)
    cur = start
    f_cur = _fitness(problem, cur, "sa")
    steps = 0
    while problem.n_evals < n_evals and steps < 20 * n_evals:
        steps += 1
        frac = min(problem.n_evals / max(n_evals - 1, 1), 1.0)
        temp = t0 * (t_end / t0) ** frac
        cand = sa_neighbor(problem, cur, rng)
        known = cand in problem.cache
        f_cand = _fitness(problem, cand, "sa")
        delta = f_cand - f_cur
        accept = delta <= 0 or rng.random() < math.exp(-delta / temp)
        if accept:
            cur, f_cur = cand, f_cand
        if not known:
            log(f"[{problem.n_evals}/{n_evals}] T={temp:.4f} cand {math.exp(f_cand):9.3f} "
                f"{'ACCEPT' if accept else 'reject'} | cur {math.exp(f_cur):.3f} "
                f"| best {problem.best['ppl']:.3f}")
    return problem.best


# ---- Genetic Algorithm --------------------------------------------------------
def mutate(problem: SearchProblem, g, rng: random.Random, rate: float) -> list[int]:
    """Each gene moves one level up or down with probability `rate`."""
    levels = problem.choices
    g = list(g)
    for i in range(problem.n):
        if rng.random() < rate:
            k = levels.index(g[i]) + rng.choice((-1, 1))
            g[i] = levels[min(max(k, 0), len(levels) - 1)]
    return g


def block_crossover(p1: Genome, p2: Genome, rng: random.Random) -> list[int]:
    """Child takes each block's (attn, mlp) pair from one parent."""
    child = []
    for b in range(0, len(p1), 2):
        src = p1 if rng.random() < 0.5 else p2
        child += src[b:b + 2]
    return child


def genetic_algorithm(problem: SearchProblem, init_pop: list[Genome], n_evals: int,
                      seed: int, tournament: int = 3, elite: int = 2,
                      mut_rate: float = 2 / 56, log=LOG) -> dict:
    """Tournament selection, block crossover, mutation, repair, elitism."""
    rng = random.Random(seed)
    pop_size = len(init_pop)
    pop = [(g, _fitness(problem, g, "ga")) for g in init_pop]
    gen = 0
    while problem.n_evals < n_evals and gen < 10 * n_evals:
        gen += 1
        pop.sort(key=lambda x: x[1])
        new = pop[:elite]  # elitism: best survive unchanged
        seen = {g for g, _ in new}

        def select():
            return min(rng.sample(pop, tournament), key=lambda x: x[1])[0]

        while len(new) < pop_size and problem.n_evals < n_evals:
            child = repair(problem, mutate(problem, block_crossover(select(), select(), rng),
                                           rng, mut_rate), rng)
            if child in seen:  # avoid duplicates inside a generation
                child = repair(problem, mutate(problem, child, rng, 3 * mut_rate), rng)
            seen.add(child)
            new.append((child, _fitness(problem, child, "ga")))
        pop = new
        fits = sorted(math.exp(f) for _, f in pop)
        log(f"gen {gen:3d} | evals {problem.n_evals}/{n_evals} | best {problem.best['ppl']:.3f} "
            f"| pop median {fits[len(fits) // 2]:.3f} | distinct {len({g for g, _ in pop})}")
    return problem.best


def initial_population(problem: SearchProblem, size: int, rng: random.Random,
                       seed_genome: Genome | None = None) -> list[Genome]:
    """Random population, or (hybrid) the seed genome + mutated copies of it."""
    if seed_genome is None:
        return [random_fill(problem, rng) for _ in range(size)]
    pop = [seed_genome]
    while len(pop) < size:
        g = repair(problem, mutate(problem, seed_genome, rng, 4 / problem.n), rng)
        if g not in pop:
            pop.append(g)
    return pop
