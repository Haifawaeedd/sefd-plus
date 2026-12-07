"""Statistical comparisons between two systems evaluated on the same transactions."""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.stats import binomtest

from .evaluation import CostModel, counts_from_zones, metrics_from_counts


def mcnemar_exact(correct_a, correct_b) -> Dict:
    """Exact McNemar test for two classifiers judged on the same items.

    Use it for paired data (both systems decide on the same test transactions);
    Fisher's exact test assumes independent samples and is not appropriate here.
    """
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("Inputs must have the same shape.")
    only_a = int(np.sum(a & ~b))
    only_b = int(np.sum(~a & b))
    discordant = only_a + only_b
    p = 1.0 if discordant == 0 else float(binomtest(min(only_a, only_b), discordant, 0.5).pvalue)
    return {"only_a_correct": only_a, "only_b_correct": only_b, "p_value": p}


def paired_bootstrap(zones_a, zones_b, y, cost: CostModel, metric: str = "cost_per_1000_transactions",
                     n_boot: int = 1000, seed: int = 0, confidence: float = 0.95) -> Dict:
    """Bootstrap confidence interval for metric(B) - metric(A) on the same test transactions.

    Test rows are resampled with replacement; both systems are re-scored on the
    same resample, so the comparison stays paired. Models are not retrained.
    """
    zones_a = np.asarray(zones_a).astype(int)
    zones_b = np.asarray(zones_b).astype(int)
    y = np.asarray(y).astype(int)
    counts_from_zones(zones_a, y)  # validates inputs
    counts_from_zones(zones_b, y)
    code_a = zones_a * 2 + y
    code_b = zones_b * 2 + y
    n = len(y)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        ma = metrics_from_counts(np.bincount(code_a[idx], minlength=6).reshape(3, 2), cost)[metric]
        mb = metrics_from_counts(np.bincount(code_b[idx], minlength=6).reshape(3, 2), cost)[metric]
        if ma is not None and mb is not None:
            diffs.append(mb - ma)
    observed_a = metrics_from_counts(counts_from_zones(zones_a, y), cost)[metric]
    observed_b = metrics_from_counts(counts_from_zones(zones_b, y), cost)[metric]
    alpha = 1 - confidence
    diffs = np.asarray(diffs, dtype=float)
    return {
        "metric": metric,
        "a": observed_a,
        "b": observed_b,
        "difference_b_minus_a": None if observed_a is None or observed_b is None else observed_b - observed_a,
        "ci_low": float(np.quantile(diffs, alpha / 2)) if len(diffs) else None,
        "ci_high": float(np.quantile(diffs, 1 - alpha / 2)) if len(diffs) else None,
        "n_boot": int(len(diffs)),
        "confidence": confidence,
    }
