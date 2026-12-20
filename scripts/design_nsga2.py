"""
Multi-objective design of single-phase BCC refractory alloys (NSGA-II).

Space: Ti, Zr, Hf, V, Nb, Ta, Cr, Mo, W; 4-6 elements present, each 5-35 at.%.
Objectives:
  1. maximise the lower 90% conformal bound of yield strength at 1000 C divided by
     rule-of-mixtures density (GPa cm3/g), using the hybrid model of strength_models.py
     refitted on all single-phase BCC data (train + future, after validation);
  2. minimise VEC, a ductility proxy: Sheikh et al., J. Appl. Phys. 120 (2016) 164902
     found ductile RHEAs at VEC <= 4.4 and brittle ones at VEC >= 4.6.
Constraints:
  - size misfit delta = sqrt(sum c dV^2) / (3 V) <= 6.6 % (volume form, Baruffi et al. 2022);
  - domain of applicability: standardised Magpie distance to the nearest measured alloy no
    larger than the 95th percentile of leave-one-alloy-out nearest-neighbour distances;
  - phase stability: no element pair at a concentration product above that of any alloy
    reported as single-phase BCC (metaforge/phase.py; validated in scripts/phase_domain.py).
    The edge theory rewards large misfit, so an unconstrained search picks Zr with W, Mo
    and V, which form Laves phases;
  - high-temperature domain: the same distance limit, measured to alloys tested at >= 900 C.
    Ti-Zr-V alloys soften abruptly above ~600 C (NbTiVZr: 834 MPa at 600 C, 58 MPa at 1000 C),
    and the hybrid over-predicts such alloys 6-7x at 1000 C when their system is held out.

One short search is not enough here. With 80 alloys and 60 generations, six random starts gave
best lower bounds from 0.099 to 0.121, so the answer depended on the start. The script runs 8
longer searches (200 alloys, 400 generations), merges them and keeps the best candidate in every
0.01 step of VEC. scripts/design_search_check.py tests this: two separate sets of 8 starts agree to
within 0.001, and a search that does not use a genetic algorithm finds nothing better by more than 0.003.

Candidates predicted above the strongest alloy measured at >= 900 C are flagged, because the
model is then extrapolating in strength as well as in composition.

Run (web venv, two to three minutes): python scripts/design_nsga2.py
Writes results/design_pareto.csv
Options: --constraints phase (no high-temperature domain) or composition (no phase rule
either) write results/design_pareto_phase_only.csv and results/design_pareto_no_phase.csv.
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matminer.featurizers.composition import ElementProperty
from pymatgen.core import Composition, Element
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem as PymooProblem
from pymoo.core.repair import Repair
from pymoo.optimize import minimize
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from metaforge.composition import VEC, round_on_bounded_simplex  # noqa: E402
from metaforge.phase import PAIRS, label_alloys, pair_caps, violating_pairs  # noqa: E402
from metaforge.strength_edge import (ALPHA, ELEMENTS_LEE2021, GPA_A3_TO_EV, isotropic_moduli,  # noqa: E402
                                     predict_rom, yield_stress)
import strength_models as sm  # noqa: E402

warnings.filterwarnings("ignore")
EL = sm.ELEMENTS
AMU_PER_A3_TO_G_CM3 = 1.66053906660
ep = ElementProperty.from_preset("magpie")
STARTS, POPULATION, GENERATIONS = 8, 200, 400


def density(f):
    m = sum(c * Element(e).atomic_mass for e, c in f.items())
    v = sum(c * ELEMENTS_LEE2021[e][0] for e, c in f.items())
    return float(m / v * AMU_PER_A3_TO_G_CM3)


def misfit_delta(f):
    v = {e: ELEMENTS_LEE2021[e][0] for e in f}
    vm = sum(c * v[e] for e, c in f.items())
    return float(np.sqrt(sum(c * (v[e] - vm) ** 2 for e, c in f.items())) / (3 * vm))


def vec(f):
    return float(sum(c * VEC[e] for e, c in f.items()))


def to_fractions(x):
    return {e: float(c) for e, c in zip(EL, x) if c > 0}


# The same quantities for many alloys at once (one row per alloy, columns in the order of EL).
# They make a search about 100 times faster; tests/test_design_search.py compares them with the
# one-alloy functions.
VOLUME, C11, C12, C44 = np.array([ELEMENTS_LEE2021[e] for e in EL]).T
MASS = np.array([float(Element(e).atomic_mass) for e in EL])
VALENCE = np.array([VEC[e] for e in EL], dtype=float)
MAGPIE = np.array([[ep.data_source.get_elemental_property(Element(e), p) for p in ep.features] for e in EL], dtype=float)
PAIR_I, PAIR_J = np.array([(EL.index(a), EL.index(b)) for a, b in PAIRS]).T


def magpie_many(C):
    """Magpie descriptors: minimum, maximum, range, mean, average deviation, mode of 22 properties."""
    present, out = C > 0, []
    most = present & np.isclose(C, C.max(1, keepdims=True))
    for q in MAGPIE.T:
        low, high = np.where(present, q, np.inf).min(1), np.where(present, q, -np.inf).max(1)
        mean = C @ q
        out += [low, high, high - low, mean, (C * np.abs(q - mean[:, None])).sum(1), np.where(most, q, np.inf).min(1)]
    return np.column_stack(out)


def physics_many(C, T_C):
    """(edge-theory strength in MPa, size misfit, density in g/cm3)."""
    v, c11, c12, c44 = C @ VOLUME, C @ C11, C @ C12, C @ C44
    b = np.sqrt(3.0) / 2.0 * (2.0 * v) ** (1.0 / 3.0)
    mu, nu = isotropic_moduli(c11, c12, c44)
    spread = (C * (VOLUME - v[:, None]) ** 2).sum(1)
    q, g = spread / b ** 6, (1.0 + nu) / (1.0 - nu)
    tau0 = 0.040 * ALPHA ** (-1.0 / 3.0) * mu * g ** (4.0 / 3.0) * q ** (2.0 / 3.0)
    barrier = 2.00 * ALPHA ** (1.0 / 3.0) * mu * b ** 3 * g ** (2.0 / 3.0) * q ** (1.0 / 3.0) * GPA_A3_TO_EV
    return 1000 * yield_stress(tau0, barrier, T_C + 273.15), np.sqrt(spread) / (3 * v), (C @ MASS) / v * AMU_PER_A3_TO_G_CM3


class BoundedRepair(Repair):
    """Keep 4-6 elements (largest), projected into [0.05, 0.35] summing to 1, in steps of 0.1 at.%."""

    def _do(self, problem, X, **kwargs):
        X = np.asarray(X, dtype=float)
        rank = np.argsort(np.argsort(-X, axis=1), axis=1)
        keep = rank < np.clip((X >= 0.05).sum(1), 4, 6)[:, None]
        # Euclidean projection: clip(x - t, 0.05, 0.35), with t found by bisection so that the sum is 1
        low, high = np.where(keep, X, np.inf).min(1) - 1.35, np.where(keep, X, -np.inf).max(1) + 0.95
        for _ in range(60):
            t = (low + high) / 2
            too_much = (np.clip(X - t[:, None], 0.05, 0.35) * keep).sum(1) > 1
            low, high = np.where(too_much, t, low), np.where(too_much, high, t)
        Y = np.clip(X - t[:, None], 0.05, 0.35)
        out = np.zeros_like(X)
        for i, k in enumerate(keep):
            out[i, k] = round_on_bounded_simplex(Y[i, k])
        return out


class HybridPredictor:
    """Hybrid model refitted on all single-phase BCC data, with conformalized quantile
    intervals calibrated once (out-of-fold, grouped by alloy) so that any new prediction
    and its 90% interval cost only a few model evaluations."""

    def __init__(self, d, X, alpha=0.10):
        y, p, g = d.YS_MPa.values, d.physics.values, d.key.values
        r = y - p
        self.res = sm.gbm().fit(X, r)
        self.q_lo = sm.gbm(quantile=0.05).fit(X, r)
        self.q_hi = sm.gbm(quantile=0.95).fit(X, r)
        from sklearn.model_selection import GroupKFold
        scores = np.empty(len(r))
        for a, b in GroupKFold(n_splits=5).split(X, groups=g):
            lo, hi = sm._quantile_band(X[a], r[a], X[b])
            scores[b] = np.maximum(lo - r[b], r[b] - hi)
        n = len(scores)
        self.qhat = float(np.quantile(scores, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)))
        self.scaler = StandardScaler().fit(X[:, :-2])
        alloys = d.drop_duplicates("key")
        Z = self.scaler.transform(X[alloys.index, :-2])
        dist = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
        np.fill_diagonal(dist, np.inf)
        self.Z = Z
        self.doa_threshold = float(np.percentile(dist.min(1), 95))
        # alloys tested at >= 900 C: the only ones that show where a chemistry softens
        self.Z_hot = Z[alloys.key.isin(set(d.key[d.T_C >= 900])).values]

    @staticmethod
    def magpie(f):
        return np.array(ep.featurize(Composition(f)))

    def predict(self, f, T_C, mag=None):
        """(point, lower, upper, physics) in MPa for a compression test at T_C. The point is floored
        at zero; the bounds are not, because the search ranks alloys by the lower one."""
        mag = self.magpie(f) if mag is None else mag
        xf = np.concatenate([mag, [T_C, 0.0]])[None, :]
        phys = 1000 * float(predict_rom(f, T_C + 273.15))
        point = max(phys + float(self.res.predict(xf)[0]), 0.0)
        lo = phys + float(self.q_lo.predict(xf)[0]) - self.qhat
        hi = phys + float(self.q_hi.predict(xf)[0]) + self.qhat
        return point, lo, hi, phys

    def doa_distance(self, f, mag=None, hot=False):
        mag = self.magpie(f) if mag is None else mag
        z = self.scaler.transform(mag[None, :])
        return float(np.sqrt((((self.Z_hot if hot else self.Z) - z) ** 2).sum(1)).min())


class Problem(PymooProblem):
    def __init__(self, model, caps, constraints="full"):
        self.n_con = {"composition": 2, "phase": 3, "full": 4}[constraints]
        super().__init__(n_var=len(EL), n_obj=2, n_ieq_constr=self.n_con, xl=0.0, xu=0.35)
        self.m = model
        self.caps = caps

    def _evaluate(self, X, out, *args, **kwargs):
        mag = magpie_many(X)
        physics, misfit, rho = physics_many(X, 1000.0)
        features = np.column_stack([mag, np.full(len(X), 1000.0), np.zeros(len(X))])  # 1000 C, compression
        lower = physics + self.m.q_lo.predict(features) - self.m.qhat
        z = self.m.scaler.transform(mag)

        def distance(known):
            return np.sqrt(((z[:, None, :] - known[None, :, :]) ** 2).sum(-1)).min(1)

        out["F"] = np.column_stack([-(lower / 1000.0) / rho, X @ VALENCE])
        out["G"] = np.column_stack([misfit - 0.066, distance(self.m.Z) - self.m.doa_threshold,
                                    (X[:, PAIR_I] * X[:, PAIR_J] - self.caps).max(1),
                                    distance(self.m.Z_hot) - self.m.doa_threshold])[:, :self.n_con]


def search(model, caps, constraints, seed, population=POPULATION, generations=GENERATIONS):
    """Non-dominated alloys of one search, as rows of atomic fractions."""
    res = minimize(Problem(model, caps, constraints),
                   NSGA2(pop_size=population, repair=BoundedRepair(), eliminate_duplicates=True),
                   ("n_gen", generations), seed=seed, verbose=False)
    return np.empty((0, len(EL))) if res.X is None else np.round(np.atleast_2d(res.X), 3)


def merge(problem, searches):
    """The best alloy in every 0.01 step of VEC, from the alloys no other candidate beats on both goals."""
    X = np.unique(np.vstack(searches), axis=0)
    goals = problem.evaluate(X, return_values_of=["F"])
    best, record = {}, np.inf
    for i in np.lexsort((goals[:, 0], goals[:, 1])):  # from low to high VEC
        if goals[i, 0] < record:                      # a higher lower bound than every alloy before it
            record = goals[i, 0]
            best[round(float(goals[i, 1]), 2)] = X[i]
    return list(best.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--constraints", choices=["full", "phase", "composition"], default="full")
    constraints = ap.parse_args().constraints
    out_name = {"full": "design_pareto.csv", "phase": "design_pareto_phase_only.csv",
                "composition": "design_pareto_no_phase.csv"}[constraints]
    d, X = sm.load()
    model = HybridPredictor(d, X)
    caps = pair_caps(label_alloys(os.path.join("data", "external", "mpea", "MPEA_dataset.csv")))
    ys_max_hot = float(d.YS_MPa[d.T_C >= 900].max())
    print(f"DoA threshold {model.doa_threshold:.2f}; conformal margin {model.qhat:.0f} MPa; "
          f"max measured YS at >= 900 C {ys_max_hot:.0f} MPa", flush=True)
    searches = Parallel(n_jobs=max(1, (os.cpu_count() or 2) - 2))(
        delayed(search)(model, caps, constraints, seed) for seed in range(1, STARTS + 1))
    rows = []
    for x in merge(Problem(model, caps, constraints), searches):
        f = to_fractions(x)
        r = {"alloy": "".join(f"{e}{100 * c:.1f}" for e, c in f.items()), "n_el": len(f), "VEC": round(vec(f), 2),
             "density": round(density(f), 2), "delta_pct": round(100 * misfit_delta(f), 2),
             "doa_dist": round(model.doa_distance(f), 2), "doa_hot_dist": round(model.doa_distance(f, hot=True), 2),
             "phase_violations": " ".join(violating_pairs(f, caps))}
        for T in (25.0, 1000.0, 1200.0):
            s, lo, hi, phys = model.predict(f, T)
            r.update({f"YS_{int(T)}C": round(s), f"lo_{int(T)}C": round(lo),
                      f"hi_{int(T)}C": round(hi), f"physics_{int(T)}C": round(phys)})
        r["spec_lcb_1000C"] = round(r["lo_1000C"] / 1000 / r["density"], 4)
        r["beyond_measured_1000C"] = r["YS_1000C"] > ys_max_hot
        rows.append(r)
    P = pd.DataFrame(rows).sort_values("VEC")
    os.makedirs("results", exist_ok=True)
    P.to_csv(os.path.join("results", out_name), index=False)
    pd.set_option("display.width", 200)
    print(P.to_string(index=False))
    if constraints == "full":
        # Sheikh et al.: ductile up to 4.4, brittle from 4.6. In between, take the best-supported candidate.
        first = P[(P.VEC > 4.5) & (P.VEC < 4.6)].nsmallest(1, "doa_hot_dist").iloc[0]
        print(f"First to test (VEC 4.5 to 4.6, closest to an alloy tested at >= 900 C): {first.alloy}")


if __name__ == "__main__":
    main()
