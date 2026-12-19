"""
Do the conclusions depend on how the folds happen to be drawn? Training alloys only.

1. Repeated cross-validation: the grouped and system splits of strength_models.py with 10
   random assignments of alloys (or systems) to five folds -> results/repeated_cv.csv
2. Ti-Zr-V stress test: every training alloy containing Ti, Zr and V is left out together
   and predicted from the rest -> results/tizrv_holdout.csv

Run (web venv): python scripts/robustness_checks.py
"""
import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import strength_models as sm  # noqa: E402

MODELS = ["physics", "physics_lin", "ml", "hybrid"]


def one_repeat(X, y, p, groups, split, seed):
    pred = {m: np.empty(len(y)) for m in MODELS}
    for a, b in GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, groups=groups):
        for m in MODELS:
            pred[m][b] = sm.fit_predict(m, X[a], y[a], p[a], X[b], p[b])
    return [{"split": split, "seed": seed, "model": m, "R2": sm.metrics(y, pred[m])["R2"],
             "MAE": sm.metrics(y, pred[m])["MAE"]} for m in MODELS]


def main():
    d, X = sm.load()
    tr = (d.holdout == "train").values
    d, X = d[tr].reset_index(drop=True), X[tr]
    y, p = d.YS_MPa.values, d.physics.values
    jobs = [(g, s, k) for s, g in (("grouped", d.key.values), ("system", d.system.values)) for k in range(10)]
    out = Parallel(n_jobs=4)(delayed(one_repeat)(X, y, p, g, s, k) for g, s, k in jobs)
    R = pd.DataFrame([r for o in out for r in o])
    R.to_csv(os.path.join("results", "repeated_cv.csv"), index=False)
    print(R.groupby(["split", "model"])[["R2", "MAE"]].agg(["mean", "min", "max"]).round(3).to_string())
    w = R.pivot(index=["split", "seed"], columns="model", values="R2")
    print("repeats in which the hybrid is best:", (w.idxmax(axis=1) == "hybrid").groupby("split").sum().to_dict())

    out = d.fractions.map(lambda f: {"Ti", "Zr", "V"} <= set(f)).values
    q = d.loc[out, ["key", "T_C", "YS_MPa", "physics"]].copy()
    for m in ("ml", "hybrid"):
        q[m] = sm.fit_predict(m, X[~out], y[~out], p[~out], X[out], p[out])
    q["lo90"], q["hi90"] = sm.interval(X[~out], y[~out], p[~out], X[out], p[out], d.key.values[~out])
    q["hybrid_over_measured"] = q.hybrid / q.YS_MPa
    q.round(2).to_csv(os.path.join("results", "tizrv_holdout.csv"), index=False)
    print(q.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
