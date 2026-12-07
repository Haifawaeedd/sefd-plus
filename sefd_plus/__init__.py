"""SEFD-Plus: uncertainty-aware fraud triage with human review."""

from .evaluation import CostModel, evaluate_zones
from .model import SEFDPlus
from .policy import FLAGGED, GRAY, SAFE, ZONE_NAMES, TriagePolicy, binary_zones, select_policy, select_threshold
from .stats import mcnemar_exact, paired_bootstrap

__version__ = "0.2.0"

__all__ = [
    "SEFDPlus",
    "CostModel",
    "TriagePolicy",
    "select_policy",
    "select_threshold",
    "binary_zones",
    "evaluate_zones",
    "mcnemar_exact",
    "paired_bootstrap",
    "SAFE",
    "GRAY",
    "FLAGGED",
    "ZONE_NAMES",
]
