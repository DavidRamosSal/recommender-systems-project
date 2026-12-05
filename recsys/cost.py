"""Part 3, Track A: who bears the accuracy cost of MMR (report Section 3.4).

Compares every test user's seed-averaged values at the selected lambda with the
base ranking (lambda = 1), using results/part3/intermediate/per-user-test.csv:

* hit groups   users with and without a hit in the BPR top 10 (base NDCG@10 > 0)
* quartiles    users split into quartiles of the BPR list's intra-list diversity
               (Q1 = most uniform genre mix, Q4 = most varied)

For each group: number of users, mean base NDCG@10, mean change in NDCG@10 with a
95 % user-bootstrap interval (1,000 samples, seed 42), relative change, users who
lose / gain, and the mean change in ILD and calibration error.

Called by scripts/run_part3.py; on saved results it can also run on its own:

    uv run --locked python -m recsys.cost
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .stats import bootstrap_interval

QUARTILES = ("ILD Q1 (most uniform)", "ILD Q2", "ILD Q3", "ILD Q4 (most varied)")


def cost_by_user_group(per_user: pd.DataFrame, lam: float, *, samples: int = 1000,
                       seed: int = 42) -> pd.DataFrame:
    """One row per user group: how the change from lambda = 1 to ``lam`` is distributed."""
    base = per_user[np.isclose(per_user["lambda"], 1.0)].set_index("user_id")
    chosen = per_user[np.isclose(per_user["lambda"], lam)].set_index("user_id")
    users = pd.DataFrame({
        "base_ndcg": base["ndcg"], "base_ild": base["ild"],
        "ndcg_change": chosen["ndcg"] - base["ndcg"],
        "ild_change": chosen["ild"] - base["ild"],
        "calibration_change": chosen["calibration"] - base["calibration"],
    }).dropna(subset=["ndcg_change"])

    groups = {"all users": users.index,
              "BPR top 10 has a hit": users.index[users["base_ndcg"] > 0],
              "BPR top 10 has no hit": users.index[users["base_ndcg"] == 0]}
    quartile = pd.qcut(users["base_ild"], 4, labels=QUARTILES)
    for label in QUARTILES:
        groups[label] = users.index[quartile == label]

    rows = []
    for name, index in groups.items():
        g = users.loc[index]
        mean, low, high = bootstrap_interval(g["ndcg_change"], samples=samples, seed=seed)
        rows.append({
            "group": name, "lambda": lam, "users": len(g),
            "base_ild": g["base_ild"].mean(), "base_ndcg@10": g["base_ndcg"].mean(),
            "ndcg@10_change": mean, "ndcg@10_change_ci_low": low,
            "ndcg@10_change_ci_high": high,
            "ndcg@10_relative_change": mean / g["base_ndcg"].mean() if g["base_ndcg"].mean() else np.nan,
            "users_losing": int((g["ndcg_change"] < 0).sum()),
            "users_gaining": int((g["ndcg_change"] > 0).sum()),
            "ild@10_change": g["ild_change"].mean(),
            "calibration@10_change": g["calibration_change"].mean(),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import json
    part3 = Path(__file__).resolve().parents[1] / "results/part3"
    lam = json.loads((part3 / "selected.json").read_text())["lambda"]
    table = cost_by_user_group(pd.read_csv(part3 / "intermediate/per-user-test.csv"), lam)
    table.to_csv(part3 / "intermediate/cost-by-user-group.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 4):
        print(table.to_string(index=False))
