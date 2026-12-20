"""
Can the design list be trusted as a search result? Three questions about results/design_pareto.csv.

1. How much does one short search (80 alloys, 60 generations) depend on its random start?
2. Do eight other random starts, with the settings of design_nsga2.py, give the same list?
3. Does a method without a genetic algorithm find anything better? It draws random allowed alloys and
   improves them with small random steps.

This checks the search, not the model: every method here maximises the same predictions.

Run (web venv, about three minutes): python scripts/design_search_check.py > results/design_search_check.txt
"""
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import design_nsga2 as design  # noqa: E402

JOBS = max(1, (os.cpu_count() or 2) - 2)
CLIMBERS, SECONDS = 300, 25


def steps_of(problem, X):
    """(VEC to 0.01, lower bound, allowed?) of each alloy."""
    goals, limits = problem.evaluate(X, return_values_of=["F", "G"])
    return np.round(goals[:, 1], 2), -goals[:, 0], (limits <= 1e-9).all(1)


class List:
    """The best lower bound a list offers at a VEC or below."""

    def __init__(self, vec, lower):
        order = np.argsort(vec)
        self.vec, self.best = vec[order], np.maximum.accumulate(lower[order])

    def at(self, vec):
        return self.best[np.clip(np.searchsorted(self.vec, vec + 1e-9) - 1, 0, None)]


def first_to_test(model, X):
    """Same rule as design_nsga2.py: VEC 4.5 to 4.6, closest to an alloy tested at 900 C or above."""
    middle = [design.to_fractions(x) for x in X if 4.5 < round(float(x @ design.VALENCE), 2) < 4.6]
    return min(middle, key=lambda f: model.doa_distance(f, hot=True))


def follows_rules(problem, X):
    """The rules that are quick to check: 4-6 elements, 5-35 at.% each, sum 100 and no excluded pair."""
    n = (X > 0).sum(1)
    return (((X == 0) | ((X >= 0.05) & (X <= 0.35))).all(1) & (n >= 4) & (n <= 6) & np.isclose(X.sum(1), 1)
            & (X[:, design.PAIR_I] * X[:, design.PAIR_J] <= problem.caps + 1e-12).all(1))


def climb(problem, known, seed):
    """(random alloys scored, steps scored, gain of each climber over the list)"""
    rng, n, pool = np.random.default_rng(seed), 0, []

    def gain_of(X):
        vec, lower, allowed = steps_of(problem, X)
        return np.where(allowed, lower - known.at(vec), -9)

    stop = time.time() + SECONDS
    while time.time() < stop:
        present = rng.random((60000, 9)).argsort(1).argsort(1) < rng.integers(4, 7, (60000, 1))
        X = rng.dirichlet(np.ones(9), 60000) * present
        X = np.round(X / X.sum(1, keepdims=True), 3)
        X = X[follows_rules(problem, X)]
        if len(X):
            gain = gain_of(X)
            n, keep = n + len(X), np.argsort(-gain)[:40]
            pool += list(zip(gain[keep], X[keep]))
    pool = sorted(pool, key=lambda p: -p[0])[:CLIMBERS]
    gain, X = np.array([p[0] for p in pool]), np.array([p[1] for p in pool])
    stop, tried, rows = time.time() + SECONDS, 0, np.arange(len(X))
    while time.time() < stop:  # move a little of one element to another and keep every improvement
        new, size = X.copy(), rng.choice([0.001, 0.002, 0.005, 0.01, 0.02], len(X))
        new[rows, rng.integers(0, 9, len(X))] += size
        new[rows, rng.integers(0, 9, len(X))] -= size
        new = np.round(new, 3)
        i = np.where(follows_rules(problem, new))[0]
        if len(i):
            g = gain_of(new[i])
            up = g > gain[i]
            X[i[up]], gain[i[up]], tried = new[i[up]], g[up], tried + len(i)
    return n, tried, gain


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    d, X = design.sm.load()
    model = design.HybridPredictor(d, X)
    caps = design.pair_caps(design.label_alloys(os.path.join("data", "external", "mpea", "MPEA_dataset.csv")))
    problem = design.Problem(model, caps)
    parallel = Parallel(n_jobs=JOBS)

    table = pd.read_csv(os.path.join("results", "design_pareto.csv"))
    read = [dict(re.findall(r"([A-Z][a-z]?)([\d.]+)", a)) for a in table.alloy]
    saved = np.array([[float(f.get(e, 0)) / 100 for e in design.EL] for f in read])
    vec, lower, allowed = steps_of(problem, saved)
    assert allowed.all(), "an alloy in results/design_pareto.csv breaks a rule"
    known = List(vec, lower)

    short = parallel(delayed(design.search)(model, caps, "full", s, 80, 60) for s in range(1, 7))
    best = [steps_of(problem, x)[1].max() for x in short]
    print(f"1. Best lower bound of six short searches: {min(best):.3f} to {max(best):.3f} GPa cm3/g")

    other = np.array(design.merge(problem, parallel(delayed(design.search)(model, caps, "full", s) for s in range(9, 17))))
    v, b, _ = steps_of(problem, other)
    grid = np.arange(4.2, min(v.max(), vec.max()), 0.1)
    gap = np.abs(List(v, b).at(grid) - known.at(grid)).max()
    name = lambda f: "".join(f"{e}{100 * c:.1f}" for e, c in f.items())  # noqa: E731
    print(f"2. Best lower bound: {lower.max():.4f} in the list, {b.max():.4f} with eight other starts; "
          f"largest difference at VEC {grid[0]:.1f}, {grid[1]:.1f} ... {grid[-1]:.1f}: {gap:.4f}")
    print(f"   First alloy to test: {name(first_to_test(model, saved))} in the list, {name(first_to_test(model, other))} with the other starts")

    runs = parallel(delayed(climb)(problem, known, s) for s in range(JOBS))
    gain = np.concatenate([r[2] for r in runs])
    print(f"3. {sum(r[0] for r in runs):,} random alloys and {sum(r[1] for r in runs):,} small steps from the best {len(gain):,}: "
          f"the largest gain over the list is {gain.max():.4f} GPa cm3/g")


if __name__ == "__main__":
    main()
