"""Evaluate a triage decision on labelled data, including the human-review step."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional

import numpy as np

_SAFE, _GRAY, _FLAGGED = 0, 1, 2


@dataclass(frozen=True)
class CostModel:
    """Costs and reviewer assumptions. All values are assumptions: state them when reporting.

    Args:
        missed_fraud: Cost of a fraud that is approved (automatically or by a reviewer).
        false_block: Cost of blocking a legitimate transaction.
        review: Cost of one human review.
        reviewer_recall: Share of fraud in the GRAY zone that reviewers catch.
        reviewer_false_block_rate: Share of legitimate GRAY transactions that
            reviewers wrongly block.
    """

    missed_fraud: float = 500.0
    false_block: float = 100.0
    review: float = 20.0
    reviewer_recall: float = 0.9
    reviewer_false_block_rate: float = 0.0

    def __post_init__(self):
        for name in ("missed_fraud", "false_block", "review"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative.")
        for name in ("reviewer_recall", "reviewer_false_block_rate"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1.")

    def to_dict(self) -> Dict:
        return asdict(self)


def _ratio(a: float, b: float) -> Optional[float]:
    return float(a) / float(b) if b else None


def _f_beta(tp: float, fp: float, fn: float, beta: float = 2.0) -> Optional[float]:
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    if precision is None or recall is None or precision + recall == 0:
        return None
    b2 = beta * beta
    return (1 + b2) * precision * recall / (b2 * precision + recall)


def counts_from_zones(zones, y) -> np.ndarray:
    """Counts as a (3, 2) array: rows SAFE/GRAY/FLAGGED, columns legitimate/fraud."""
    zones = np.asarray(zones).astype(int)
    y = np.asarray(y).astype(int)
    if zones.shape != y.shape:
        raise ValueError("zones and y must have the same shape.")
    if not np.isin(zones, (_SAFE, _GRAY, _FLAGGED)).all():
        raise ValueError("zones must contain only 0 (SAFE), 1 (GRAY) and 2 (FLAGGED).")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y must contain only 0 and 1.")
    return np.bincount(zones * 2 + y, minlength=6).reshape(3, 2)


def metrics_from_counts(counts: np.ndarray, cost: CostModel) -> Dict:
    """All reported metrics, computed from zone-by-label counts."""
    (legit_safe, fraud_safe), (legit_gray, fraud_gray), (legit_flag, fraud_flag) = counts.tolist()
    n_fraud = fraud_safe + fraud_gray + fraud_flag
    n_legit = legit_safe + legit_gray + legit_flag
    n = n_fraud + n_legit
    reviews = fraud_gray + legit_gray

    # Expected outcomes after human review of the GRAY zone.
    missed = fraud_safe + (1 - cost.reviewer_recall) * fraud_gray
    caught = n_fraud - missed
    false_blocks = legit_flag + cost.reviewer_false_block_rate * legit_gray
    total_cost = cost.missed_fraud * missed + cost.false_block * false_blocks + cost.review * reviews

    def zone(legit, fraud):
        return {"count": int(legit + fraud), "fraud": int(fraud), "legitimate": int(legit),
                "fraud_rate": _ratio(fraud, legit + fraud)}

    gray_rate = _ratio(fraud_gray, reviews)
    base_rate = _ratio(n_fraud, n)
    return {
        "n": int(n),
        "n_fraud": int(n_fraud),
        "n_legitimate": int(n_legit),
        "zones": {
            "SAFE": zone(legit_safe, fraud_safe),
            "GRAY": zone(legit_gray, fraud_gray),
            "FLAGGED": zone(legit_flag, fraud_flag),
        },
        "review_rate": _ratio(reviews, n),
        "automation_rate": _ratio(n - reviews, n),
        # Automated mistakes (no assumption about reviewers needed).
        "fraud_auto_approved": int(fraud_safe),
        "legitimate_auto_blocked": int(legit_flag),
        # End-to-end outcomes (depend on the reviewer assumptions in the cost model).
        "recall_end_to_end": _ratio(caught, n_fraud),
        "false_block_rate_end_to_end": _ratio(false_blocks, n_legit),
        "f2_end_to_end": _f_beta(caught, false_blocks, missed),
        "expected_missed_fraud": float(missed),
        "expected_false_blocks": float(false_blocks),
        "reviews": int(reviews),
        "total_cost": float(total_cost),
        "cost_per_1000_transactions": _ratio(1000 * total_cost, n),
        "gray_enrichment": _ratio(gray_rate, base_rate) if gray_rate is not None else None,
        "flagged_precision": _ratio(fraud_flag, fraud_flag + legit_flag),
    }


def evaluate_zones(zones, y, cost: CostModel) -> Dict:
    """Evaluate zone assignments against true labels.

    Every transaction is counted: GRAY transactions are not dropped. Their outcome
    follows the reviewer assumptions in ``cost``.
    """
    return metrics_from_counts(counts_from_zones(zones, y), cost)
