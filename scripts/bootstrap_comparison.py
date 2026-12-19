"""
How certain is the ranking of the strength models? Bootstrap over alloys.

Measurements of one alloy are not independent, so whole alloys are resampled (5000 times)
from the saved predictions; the models are not refitted.

Run (any env with pandas): python scripts/bootstrap_comparison.py
Writes results/strength_bootstrap.csv: 95% intervals of R2 and of the hybrid's R2 lead.
"""
import os

import numpy as np
import pandas as pd

MODELS = ["physics", "physics_lin", "ml", "hybrid"]
N = 5000


def main():
    P = pd.read_csv(os.path.join("results", "strength_predictions.csv"))
    rng = np.random.default_rng(0)
    rows = []
    for split in ("grouped", "system", "future"):
        q = P[(P.split == split) & P.model.isin(MODELS)]
        w = q.pivot(index="row", columns="model", values="pred")[MODELS]
        info = q.drop_duplicates("row").set_index("row").loc[w.index]
        y = info.YS_MPa.values
        t = pd.DataFrame((w.values - y[:, None]) ** 2, columns=MODELS)
        t["n"], t["y"], t["yy"], t["key"] = 1.0, y, y ** 2, info.key.values
        g = t.groupby("key").sum()
        s = g.values[rng.integers(0, len(g), (N, len(g)))].sum(1)  # sums over resampled alloys
        sst = s[:, 6] - s[:, 5] ** 2 / s[:, 4]
        r2 = 1 - s[:, :4] / sst[:, None]
        for i, m in enumerate(MODELS):
            lead = r2[:, 3] - r2[:, i]
            rows.append({"split": split, "model": m, "R2_lo95": np.percentile(r2[:, i], 2.5),
                         "R2_hi95": np.percentile(r2[:, i], 97.5),
                         "hybrid_lead_lo95": np.percentile(lead, 2.5) if m != "hybrid" else np.nan,
                         "hybrid_lead_hi95": np.percentile(lead, 97.5) if m != "hybrid" else np.nan,
                         "share_hybrid_better": (lead > 0).mean() if m != "hybrid" else np.nan})
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join("results", "strength_bootstrap.csv"), index=False)
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
