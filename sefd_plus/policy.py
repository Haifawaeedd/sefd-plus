"""Three-zone triage policy and threshold selection on validation data."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .evaluation import CostModel, evaluate_zones

SAFE, GRAY, FLAGGED = 0, 1, 2
ZONE_NAMES = {SAFE: "SAFE", GRAY: "GRAY", FLAGGED: "FLAGGED"}


@dataclass(frozen=True)
class TriagePolicy:
    """Route each transaction to one of three zones.

    * FLAGGED (auto-block):   score >= ``block_at`` and uncertainty < ``max_uncertainty``
    * SAFE (auto-approve):    score <= ``approve_at`` and uncertainty < ``max_uncertainty``
    * GRAY (human review):    everything else, i.e. the ensemble disagrees, or the
      score falls between the two thresholds.

    A transaction is never approved automatically just because the ensemble is
    confident: its score must also be low.
    """

    approve_at: float
    block_at: float
    max_uncertainty: float = math.inf

    def __post_init__(self):
        if not (0.0 <= self.approve_at < self.block_at <= 1.0):
            raise ValueError("Need 0 <= approve_at < block_at <= 1.")
        if not self.max_uncertainty > 0:
            raise ValueError("max_uncertainty must be positive (use math.inf to ignore it).")

    def assign(self, scores, uncertainty=None) -> np.ndarray:
        scores = np.asarray(scores, dtype=float)
        if uncertainty is None:
            uncertainty = np.zeros_like(scores)
        uncertainty = np.asarray(uncertainty, dtype=float)
        if uncertainty.shape != scores.shape:
            raise ValueError("scores and uncertainty must have the same shape.")
        confident = uncertainty < self.max_uncertainty
        zones = np.full(scores.shape, GRAY, dtype=int)
        zones[confident & (scores <= self.approve_at)] = SAFE
        zones[confident & (scores >= self.block_at)] = FLAGGED
        return zones

    def to_dict(self) -> Dict:
        d = asdict(self)
        if math.isinf(d["max_uncertainty"]):
            d["max_uncertainty"] = None  # JSON has no infinity
        return d


def binary_zones(scores, threshold: float) -> np.ndarray:
    """A plain classifier with no review step: block if score >= threshold, else approve."""
    scores = np.asarray(scores, dtype=float)
    return np.where(scores >= threshold, FLAGGED, SAFE).astype(int)


def _candidate_thresholds(scores: np.ndarray, n: int = 200) -> np.ndarray:
    q = np.quantile(scores, np.linspace(0.0, 1.0, n + 1))
    return np.unique(np.concatenate([[0.0], q, [1.0]]))


def select_threshold(scores, y, cost: CostModel, candidates: Optional[Sequence[float]] = None) -> Tuple[float, Dict]:
    """Choose the single block threshold that minimises cost on validation data (no review)."""
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y).astype(int)
    cands = np.asarray(candidates, dtype=float) if candidates is not None else _candidate_thresholds(scores)
    order = np.argsort(scores)
    s_sorted, y_sorted = scores[order], y[order]
    # Number of fraud / legitimate rows with score >= t, for every candidate t.
    start = np.searchsorted(s_sorted, cands, side="left")
    fraud_suffix = np.concatenate([np.cumsum(y_sorted[::-1])[::-1], [0]])
    legit_suffix = np.concatenate([np.cumsum((1 - y_sorted)[::-1])[::-1], [0]])
    blocked_fraud = fraud_suffix[start]
    blocked_legit = legit_suffix[start]
    missed = y.sum() - blocked_fraud
    total = cost.missed_fraud * missed + cost.false_block * blocked_legit
    best = int(np.argmin(total))
    t = float(cands[best])
    return t, evaluate_zones(binary_zones(scores, t), y, cost)


def select_policy(
    scores,
    uncertainty,
    y,
    cost: CostModel,
    max_review_rate: float = 0.10,
    use_uncertainty: bool = True,
    uncertainty_quantiles: Sequence[float] = (0.50, 0.75, 0.90, 0.95, 0.98, 0.99),
    n_thresholds: int = 200,
) -> Tuple[TriagePolicy, Dict]:
    """Choose (approve_at, block_at, max_uncertainty) that minimise expected cost
    on validation data, with at most ``max_review_rate`` of transactions sent to review.

    With ``use_uncertainty=False`` the policy uses the score alone (a
    probability-band triage). Comparing both settings on the test set shows
    whether ensemble disagreement adds anything beyond the score.

    The search always includes "ignore uncertainty" as an option, so the chosen
    ``max_uncertainty`` reports whether uncertainty helped on validation data.
    """
    scores = np.asarray(scores, dtype=float)
    uncertainty = np.asarray(uncertainty, dtype=float)
    y = np.asarray(y).astype(int)
    if not 0.0 <= max_review_rate <= 1.0:
        raise ValueError("max_review_rate must be between 0 and 1.")
    n = len(y)
    n_fraud = int(y.sum())
    n_legit = n - n_fraud
    max_reviews = max_review_rate * n

    cands = _candidate_thresholds(scores, n_thresholds)
    thetas = [math.inf]
    if use_uncertainty:
        q = np.quantile(uncertainty, uncertainty_quantiles)
        thetas += sorted({float(v) for v in q if v > 0})

    r = cost.reviewer_recall
    f = cost.reviewer_false_block_rate
    best = None
    for theta in thetas:
        conf = uncertainty < theta
        s_c, y_c = scores[conf], y[conf]
        order = np.argsort(s_c)
        s_sorted, y_sorted = s_c[order], y_c[order]
        # SAFE(a): confident rows with score <= a  -> prefix counts
        end_a = np.searchsorted(s_sorted, cands, side="right")
        fraud_prefix = np.concatenate([[0], np.cumsum(y_sorted)])
        legit_prefix = np.concatenate([[0], np.cumsum(1 - y_sorted)])
        fraud_safe = fraud_prefix[end_a][:, None]
        legit_safe = legit_prefix[end_a][:, None]
        # FLAGGED(b): confident rows with score >= b -> suffix counts
        start_b = np.searchsorted(s_sorted, cands, side="left")
        fraud_flag = (fraud_prefix[-1] - fraud_prefix[start_b])[None, :]
        legit_flag = (legit_prefix[-1] - legit_prefix[start_b])[None, :]

        fraud_gray = n_fraud - fraud_safe - fraud_flag
        legit_gray = n_legit - legit_safe - legit_flag
        reviews = fraud_gray + legit_gray
        total = (
            cost.missed_fraud * (fraud_safe + (1 - r) * fraud_gray)
            + cost.false_block * (legit_flag + f * legit_gray)
            + cost.review * reviews
        ).astype(float)
        valid = (cands[:, None] < cands[None, :]) & (reviews <= max_reviews)
        total[~valid] = np.inf
        if not np.isfinite(total).any():
            continue
        i, j = np.unravel_index(np.argmin(total), total.shape)
        key = (total[i, j], reviews[i, j])
        if best is None or key < best[0]:
            best = (key, float(cands[i]), float(cands[j]), theta)

    if best is None:
        raise RuntimeError("No policy satisfies the review budget; raise max_review_rate.")
    _, a, b, theta = best
    policy = TriagePolicy(approve_at=a, block_at=b, max_uncertainty=theta)
    return policy, evaluate_zones(policy.assign(scores, uncertainty), y, cost)
