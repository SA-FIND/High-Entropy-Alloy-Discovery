"""
Second opinion on the main numbers, written from the method description and not from the other scripts.

Nothing is imported from metaforge/ or from the other scripts. This file has its own formula reader, its
own filter and repeat removal, its own edge theory in SI units (Pa, m, J), its own Magpie statistics, fold
assignment and scores. It starts from the raw MPEA file, then compares with results/. From other people it
uses only scikit-learn's gradient boosting and the Magpie table of element properties.

What to expect: the counts and the theory agree exactly. The machine-learning scores agree to about 0.02
in R2 (0.03 for the ML-only model), because tree splits depend on the last decimals of the descriptors,
and this script does not round the compositions to four decimals as the processed file does.

Run (web venv, about a minute): python scripts/independent_check.py
Needs data/external/mpea/MPEA_dataset.csv (scripts/train_measured_strength.py downloads it).
"""
import csv
import hashlib
import math
import os
import re
import sys
import urllib.request

import numpy as np
from joblib import Parallel, delayed
from matminer.utils.data import MagpieData
from pymatgen.core import Element
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "external", "mpea", "MPEA_dataset.csv")
RES = os.path.join(ROOT, "results")
URL = "https://raw.githubusercontent.com/CitrineInformatics/MPEA_dataset/master/MPEA_dataset.csv"
NINE = {"Ti", "Zr", "Hf", "V", "Nb", "Ta", "Cr", "Mo", "W"}
failed = []


def check(what, here, there, tol=0.0, digits=3):
    ok = abs(here - there) <= tol
    if not ok:
        failed.append(what)
    print(f"  {what:44s} {here:>10.{digits}f} {there:>10.{digits}f}   {'ok' if ok else 'DIFFERENT'}")


# ---------------------------------------------------------------- data
def read_formula(text):
    text = text.replace(" ", "")
    parts = re.findall(r"([A-Z][a-z]?)(\d*\.?\d*)", text)
    if "".join(a + b for a, b in parts) != text:
        raise ValueError(text)
    amount = {}
    for el, n in parts:
        amount[el] = amount.get(el, 0.0) + (float(n) if n else 1.0)
    total = math.fsum(amount.values())
    return {e: v / total for e, v in amount.items() if v > 0}


def number(x):
    try:
        return float(x)
    except ValueError:
        return None


def label(f):
    return " ".join(f"{e}{f[e]:.3f}" for e in sorted(f))


def load():
    """(measurements kept, all refractory rows, number of repeats removed)"""
    rows = []
    with open(RAW, encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        col = {h.split(": ", 1)[-1]: h for h in reader.fieldnames}
        for n, r in enumerate(reader):
            f = read_formula(r[col["FORMULA"]])
            if not set(f) <= NINE | {"Al", "Re"}:
                continue
            rows.append({"n": n, "f": f, "alloy": label(f), "ys": number(r[col["YS (MPa)"]]),
                         "t": number(r[col["Test temperature ($^\\circ$C)"]]), "year": number(r[col["year"]]) or 9999,
                         "test": r[col["Type of test"]], "phase": r[col["Microstructure"]], "doi": r[col["doi"]]})
    tested = [r for r in rows if r["ys"] is not None]
    first = {}
    for r in tested:
        first[r["alloy"]] = min(first.get(r["alloy"], 9999), r["year"])
    bcc = [r for r in tested if r["t"] is not None and r["phase"] == "BCC" and set(r["f"]) <= NINE]
    seen, keep = set(), []
    for r in sorted(bcc, key=lambda r: (r["year"], r["n"])):  # the earliest source is kept
        tag = (r["alloy"], 25.0 if 15 <= r["t"] <= 30 else r["t"], math.floor(r["ys"] + 0.5), r["test"])
        if tag not in seen:
            seen.add(tag)
            keep.append({**r, "late": first[r["alloy"]] >= 2019})
    return sorted(keep, key=lambda r: (r["alloy"], r["t"], r["ys"])), rows, len(bcc) - len(keep)


# ---------------------------------------------------------------- edge-dislocation theory, SI units
# atomic volume (A^3), C11, C12, C44 (GPa): Lee et al., Nat. Commun. 12 (2021) 5474, Supp. Table 2
BCC = {"Cr": (12.321, 339.8, 58.6, 99.0), "Hf": (22.528, 131.0, 103.0, 45.0), "Mo": (15.524, 450.02, 172.92, 125.03),
       "Nb": (17.952, 252.7, 133.2, 30.97), "Ta": (17.985, 266.32, 158.16, 87.36), "Ti": (17.387, 134.0, 110.0, 36.0),
       "V": (14.020, 232.4, 119.36, 45.95), "W": (15.807, 532.55, 204.95, 163.13), "Zr": (23.02, 104.0, 93.0, 38.0)}


def theory(f, celsius, rate=1e-3):
    """Yield strength in MPa."""
    vol = {e: BCC[e][0] * 1e-30 for e in f}
    c11, c12, c44 = (math.fsum(x * BCC[e][k] * 1e9 for e, x in f.items()) for k in (1, 2, 3))
    mean = math.fsum(x * vol[e] for e, x in f.items())
    b = math.sqrt(3) / 2 * (2 * mean) ** (1 / 3)
    shear = math.sqrt(c44 * (c11 - c12) / 2)
    bulk = (c11 + 2 * c12) / 3
    nu = (3 * bulk - 2 * shear) / (2 * (3 * bulk + shear))
    g = (1 + nu) / (1 - nu)
    misfit = math.fsum(x * (vol[e] - mean) ** 2 for e, x in f.items()) / b ** 6
    stress = 0.040 * 12 ** (1 / 3) * shear * g ** (4 / 3) * misfit ** (2 / 3)
    barrier = 2.00 * 12 ** (-1 / 3) * shear * b ** 3 * g ** (2 / 3) * misfit ** (1 / 3)
    x = 1.380649e-23 * (celsius + 273.15) * math.log(1e4 / rate) / barrier
    left = 1 - x ** (2 / 3)
    if left < 0.5:
        left = math.exp(-x / 0.55)
    return 3.067 * stress * left / 1e6


# ---------------------------------------------------------------- descriptors
PROPS = ["Number", "MendeleevNumber", "AtomicWeight", "MeltingT", "Column", "Row", "CovalentRadius",
         "Electronegativity", "NsValence", "NpValence", "NdValence", "NfValence", "NValence", "NsUnfilled", "NpUnfilled",
         "NdUnfilled", "NfUnfilled", "NUnfilled", "GSvolume_pa", "GSbandgap", "GSmagmom", "SpaceGroupNumber"]
_table = MagpieData()
ELEMENT = {(e, p): float(_table.get_elemental_property(Element(e), p)) for e in NINE for p in PROPS}


def descriptors(f):
    w, out = np.array(list(f.values())), []
    for p in PROPS:
        q = np.array([ELEMENT[e, p] for e in f])
        mean = float(w @ q)
        out += [q.min(), q.max(), q.max() - q.min(), mean, float(w @ np.abs(q - mean)), q[np.isclose(w, w.max())].min()]
    return out


# ---------------------------------------------------------------- models
SETTINGS = dict(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=10, random_state=0)


def boosted(X, y, new, quantile=None):
    kind = {} if quantile is None else {"loss": "quantile", "quantile": quantile}
    return HistGradientBoostingRegressor(**SETTINGS, **kind).fit(X, y).predict(new)


def folds(names, k=5):
    """Whole groups into k folds: the largest group goes to the emptiest fold."""
    group, size = np.unique(names, return_counts=True)
    load_, where = [0] * k, {}
    for i in np.argsort(size)[::-1]:
        j = int(np.argmin(load_))
        load_[j] += size[i]
        where[group[i]] = j
    return np.array([where[x] for x in names])


def interval(X, r, names, new):
    """90% conformalized quantile band for the residual at the new points."""
    fold, miss = folds(names), np.empty(len(r))
    for j in range(5):
        a, b = fold != j, fold == j
        miss[b] = np.maximum(boosted(X[a], r[a], X[b], .05) - r[b], r[b] - boosted(X[a], r[a], X[b], .95))
    extra = float(np.quantile(miss, min(1, math.ceil((len(r) + 1) * .9) / len(r))))
    return boosted(X, r, new, .05) - extra, boosted(X, r, new, .95) + extra


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print("1. Raw data")
    mine = hashlib.sha256(open(RAW, "rb").read()).hexdigest()
    try:
        public = hashlib.sha256(urllib.request.urlopen(URL, timeout=30).read()).hexdigest()
        print("  the raw file is", "identical to the public MPEA file" if mine == public else "NOT the same as the public MPEA file")
        if mine != public:
            failed.append("raw file")
    except OSError:
        print("  no internet: raw file not compared with the public one")
    rows, every, repeats = load()
    f, y, t = [r["f"] for r in rows], np.array([r["ys"] for r in rows]), np.array([r["t"] for r in rows])
    late, tension = np.array([r["late"] for r in rows]), np.array([r["test"] == "T" for r in rows], float)
    names = np.array([r["alloy"] for r in rows])
    with open(os.path.join(ROOT, "data", "processed", "rhea_strength.csv"), encoding="utf-8") as fh:
        table = [r for r in csv.DictReader(fh) if r["physics_domain"] == "True"]
    print(f"  {'':44s} {'here':>10s} {'project':>10s}")
    check("measurements", len(rows), len(table), digits=0)
    check("alloys", len(set(names)), len({r["key"] for r in table}), digits=0)
    check("training measurements", int((~late).sum()), sum(r["holdout"] == "train" for r in table), digits=0)
    check("2019 measurements", int(late.sum()), sum(r["holdout"] == "future" for r in table), digits=0)
    a = sorted((r["alloy"], r["t"], r["ys"], r["doi"], r["late"]) for r in rows)
    b = sorted((r["key"], float(r["T_C"]), float(r["YS_MPa"]), r["doi"], r["holdout"] == "future") for r in table)
    check("rows that differ in any value", sum(u != v for u, v in zip(a, b)), 0, digits=0)
    print(f"  repeats removed: {repeats}; strongest at or above 900 °C: {y[t >= 900].max():.0f} MPa; "
          f"alloys tested there: {len(set(names[t >= 900]))}")

    print("\n2. Edge theory")
    phys = np.array([theory(c, T) for c, T in zip(f, t)])
    with open(os.path.join(RES, "strength_predictions.csv"), encoding="utf-8") as fh:
        pred = [r for r in csv.DictReader(fh) if r["model"] == "physics" and r["split"] in ("grouped", "future")]
    four = {(r["alloy"], r["t"], r["ys"]): theory({e: round(x, 4) / sum(round(v, 4) for v in r["f"].values())
                                                   for e, x in r["f"].items()}, r["t"]) for r in rows}
    worst = max(abs(four[r["key"], float(r["T_C"]), float(r["YS_MPa"])] - float(r["physics"])) for r in pred)
    check(f"largest difference over {len(pred)} tests (MPa)", worst, 0, tol=0.01)

    print("\n3. Scores (R2 unless stated)")
    X = np.column_stack([[descriptors(c) for c in f], t, tension])
    system = np.array(["-".join(sorted(c)) for c in f])
    train, test = np.where(~late)[0], np.where(late)[0]
    jobs = [("grouped", train[k != j], train[k == j]) for k in [folds(names[train])] for j in range(5)]
    jobs += [("system", train[k != j], train[k == j]) for k in [folds(system[train])] for j in range(5)]
    jobs += [("future", train, test)]

    def one(split, a, b):
        line = np.polyfit(phys[a], y[a], 1)
        lo, hi = interval(X[a], y[a] - phys[a], names[a], X[b])
        return split, b, {"physics": phys[b], "physics_lin": np.polyval(line, phys[b]), "ml": boosted(X[a], y[a], X[b]),
                          "hybrid": np.maximum(phys[b] + boosted(X[a], y[a] - phys[a], X[b]), 0)}, (phys[b] + lo, phys[b] + hi)
    with open(os.path.join(RES, "design_pareto.csv"), encoding="utf-8") as fh:
        design = list(csv.DictReader(fh))
    comps = [{e: float(x) / 100 for e, x in re.findall(r"([A-Z][a-z]?)([\d.]+)", r["alloy"])} for r in design]
    base = np.array([theory(c, 1000) for c in comps])
    Z = np.column_stack([[descriptors(c) for c in comps], np.full(len(comps), 1000.0), np.zeros(len(comps))])
    work = [delayed(interval)(X, y - phys, names, Z)] + [delayed(one)(*j) for j in jobs]
    (lo_design, _), *done = Parallel(n_jobs=min(6, os.cpu_count()))(work)
    with open(os.path.join(RES, "strength_models.csv"), encoding="utf-8") as fh:
        file = {(r["split"], r["model"]): float(r["R2"]) for r in csv.DictReader(fh)}
    title = {"grouped": "unseen alloys", "system": "unseen systems", "future": "2019 alloys"}
    kind = {"physics": "theory", "physics_lin": "theory, rescaled", "ml": "ML only", "hybrid": "hybrid"}
    for split in title:
        part = [d for d in done if d[0] == split]
        i = np.concatenate([d[1] for d in part])
        for m in kind:
            e = np.concatenate([d[2][m] for d in part]) - y[i]
            r2 = 1 - float(e @ e) / float(((y[i] - y[i].mean()) ** 2).sum())
            check(f"{title[split]}, {kind[m]}", r2, file[split, m], tol={"ml": .03, "hybrid": .02}.get(m, .001))
        lo, hi = (np.concatenate([d[3][k] for d in part]) for k in (0, 1))
        check(f"{title[split]}, share inside the 90% range", float(((y[i] >= lo) & (y[i] <= hi)).mean()),
              file[split, "hybrid_PI90_coverage"], tol=.03)

    print("\n4. Design table (results/design_pareto.csv)")
    phases = {}
    for r in every:
        if set(r["f"]) <= NINE and r["phase"]:
            phases.setdefault(r["alloy"], (r["f"], set()))[1].add(r["phase"])
    cap = {}
    for c, seen in phases.values():
        if seen == {"BCC"}:
            for p in c:
                for q in c:
                    if p < q:
                        cap[p, q] = max(cap.get((p, q), 0.0), c[p] * c[q])
    electrons = {"Ti": 4, "Zr": 4, "Hf": 4, "V": 5, "Nb": 5, "Ta": 5, "Cr": 6, "Mo": 6, "W": 6}
    mass = {"Ti": 47.867, "Zr": 91.224, "Hf": 178.486, "V": 50.9415, "Nb": 92.90637, "Ta": 180.94788, "Cr": 51.9961,
            "Mo": 95.95, "W": 183.84}
    broken = sum(abs(sum(c.values()) - 1) > .0015 or not 4 <= len(c) <= 6 or min(c.values()) < .0499 or max(c.values()) > .3501
                 or any(c[p] * c[q] > cap.get((p, q), 0) + 2e-4 for p in c for q in c if p < q) for c in comps)
    check("alloys that break a composition or phase rule", broken, 0, digits=0)
    vec = [sum(x * electrons[e] for e, x in c.items()) for c in comps]
    dens = [sum(x * mass[e] for e, x in c.items()) / sum(x * BCC[e][0] for e, x in c.items()) * 1.66053906660 for c in comps]
    check("largest VEC difference", max(abs(v - float(r["VEC"])) for v, r in zip(vec, design)), 0, tol=.0075, digits=4)
    check("largest density difference (g/cm3)", max(abs(v - float(r["density"])) for v, r in zip(dens, design)), 0, tol=.0075, digits=4)
    mu, sd = X[:, :-2].mean(0), X[:, :-2].std(0)
    scale = lambda A: (A[:, :-2] - mu) / np.where(sd > 0, sd, 1)  # noqa: E731
    hot = scale(X[np.isin(names, names[t >= 900])])
    near = [np.sqrt(((hot - z) ** 2).sum(1)).min() for z in scale(Z)]
    check("largest difference in distance to a hot test", max(abs(v - float(r["doa_hot_dist"])) for v, r in zip(near, design)), 0, tol=.05)
    strength = np.maximum(base + boosted(X, y - phys, Z), 0)
    for what, v, name, tol in (("strength", strength, "YS_1000C", 40), ("lower bound", base + lo_design, "lo_1000C", 60)):
        d = v - np.array([float(r[name]) for r in design])
        check(f"typical {what} difference at 1000 °C (MPa)", float(np.median(np.abs(d))), 0, tol=tol, digits=0)
    print("\nRESULT:", "everything agrees" if not failed else f"{len(failed)} to look at: " + "; ".join(failed))
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
