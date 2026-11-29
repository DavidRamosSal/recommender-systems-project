"""Beyond-accuracy metrics for Part 3, Track A (Lecture 5.1, slide 7).

Every metric receives the recommended lists ``top`` (users x k catalogue
indices) and a ``ListContext``. Register it in one of the two dictionaries at
the bottom and scripts/run_part3.py evaluates it at every lambda, adds
intervals (per-user metrics) or seed intervals (system metrics), writes it to
the result tables and draws it in figures - no other change is needed.

* PER_USER  metric(top, ctx) -> array with one value per user (row of top);
            reported as the mean over users, e.g. intra-list diversity,
            calibration error. NaN marks a user for whom the metric is
            undefined; such users are left out of that metric's mean.
* SYSTEM    metric(top, ctx) -> one float for all lists together,
            e.g. catalogue coverage, Gini.

Template column names (Part 3A tab): "ild", "coverage", "gini", "calibration".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .rerank import unit_rows


@dataclass
class ListContext:
    """What a metric may use besides the lists themselves."""
    features: np.ndarray        # catalogue x 18 multi-hot genre vectors
    catalogue: np.ndarray       # item IDs, column order of every matrix
    users: np.ndarray           # user IDs, row order of top
    history: pd.DataFrame       # ratings the base model was trained on
    seen: np.ndarray            # users x catalogue, 1 = rated in history


def intra_list_diversity(top: np.ndarray, ctx: ListContext) -> np.ndarray:
    """Mean pairwise distance (1 - cosine on genre vectors) within each list."""
    unit = unit_rows(ctx.features)[top]                     # users x k x d
    k = top.shape[1]
    similarity = np.einsum("ukd,ujd->ukj", unit, unit)
    pairs = np.triu_indices(k, 1)
    return 1.0 - similarity[:, pairs[0], pairs[1]].mean(axis=1)


def catalogue_coverage(top: np.ndarray, ctx: ListContext) -> float:
    """Share of the catalogue recommended to at least one user (Lecture 3.1, slide 9)."""
    return np.unique(top).size / len(ctx.catalogue)


def exposure_gini(top: np.ndarray, ctx: ListContext) -> float:
    """Gini of how often each catalogue item appears in the lists (Lecture 5.1, slide 7).

    Counts appearances at every rank over all lists, including zero counts for
    items never recommended. 0 = every item shown equally often, close to 1 =
    all exposure on a few items. (David Ramos, presentation/figures.)
    """
    counts = np.sort(np.bincount(top.ravel(), minlength=len(ctx.catalogue)))
    ranks = np.arange(1, len(counts) + 1)
    return float(np.dot(2 * ranks - len(counts) - 1, counts) / (len(counts) * counts.sum()))


def _entropy(distribution: np.ndarray) -> np.ndarray:
    log_prob = np.log2(np.where(distribution > 0, distribution, 1.0))
    return -(distribution * log_prob).sum(axis=1)


def genre_profiles(ctx: ListContext, positive_threshold: int = 4) -> np.ndarray:
    """Each user's genre distribution over their liked movies (rating >= 4).

    Every liked movie contributes total mass one, split evenly over its genre
    tags. Rows of users without any like are NaN.
    """
    share = ctx.features / ctx.features.sum(axis=1, keepdims=True)
    likes = ctx.history[(ctx.history["rating"] >= positive_threshold)
                        & ctx.history["user_id"].isin(ctx.users)]
    profiles = np.zeros((len(ctx.users), ctx.features.shape[1]))
    np.add.at(profiles, pd.Index(ctx.users).get_indexer(likes["user_id"]),
              share[pd.Index(ctx.catalogue).get_indexer(likes["item_id"])])
    totals = profiles.sum(axis=1, keepdims=True)
    return np.divide(profiles, totals, out=np.full_like(profiles, np.nan), where=totals > 0)


def calibration_error(top: np.ndarray, ctx: ListContext) -> np.ndarray:
    """Base-2 Jensen-Shannon divergence between list and user genre mix (slides 7, 11).

    0 = the list's genre mix equals the user's liked-genre mix, 1 = disjoint
    genres. NaN for users without likes in their history. (David Ramos,
    presentation/figures.)
    """
    share = ctx.features / ctx.features.sum(axis=1, keepdims=True)
    recommended = share[top].mean(axis=1)
    profiles = genre_profiles(ctx)
    eligible = ~np.isnan(profiles).any(axis=1)
    profiles = np.nan_to_num(profiles)
    midpoint = (recommended + profiles) / 2
    divergence = _entropy(midpoint) - (_entropy(profiles) + _entropy(recommended)) / 2
    return np.where(eligible, divergence, np.nan)


PER_USER = {
    "ild": intra_list_diversity,
    "calibration": calibration_error,
}
SYSTEM = {
    "coverage": catalogue_coverage,
    "gini": exposure_gini,
}
