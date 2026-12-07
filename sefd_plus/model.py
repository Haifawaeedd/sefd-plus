"""Ensemble model: a fraud score and how much the ensemble members disagree."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Union

import numpy as np
import xgboost as xgb

DEFAULT_SEEDS = (42, 123, 456, 789, 1011)

DEFAULT_XGB_PARAMS: Dict = {
    "n_estimators": 100,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "tree_method": "hist",
}


def _take_rows(X, idx: np.ndarray):
    """Select rows from a NumPy array or a pandas DataFrame."""
    if hasattr(X, "iloc"):
        return X.iloc[idx]
    return np.asarray(X)[idx]


class SEFDPlus:
    """Ensemble of XGBoost classifiers.

    For each transaction it returns:

    * ``score``: the mean fraud score across ensemble members, and
    * ``uncertainty``: the standard deviation of the members' scores.

    The score is a ranking score, not a calibrated probability: class
    weighting (``scale_pos_weight``) shifts scores upward. Decision thresholds
    must therefore be chosen on held-out validation data (see
    :func:`sefd_plus.select_policy`), never fixed in advance.

    Args:
        n_models: Number of ensemble members (at least 2).
        random_seeds: One seed per member. Defaults to five fixed seeds.
        xgb_params: XGBoost parameters. Defaults to :data:`DEFAULT_XGB_PARAMS`.
        scale_pos_weight: ``"auto"`` sets it to (#legitimate / #fraud) in the
            training data; a number uses that value; ``None`` disables it.
        bootstrap: If True, each member is trained on a class-stratified
            bootstrap resample of the training data. This gives the ensemble
            more diversity than changing the seed alone.
        n_jobs: Threads per XGBoost model (``None`` lets XGBoost decide).
    """

    def __init__(
        self,
        n_models: int = 5,
        random_seeds: Optional[Sequence[int]] = None,
        xgb_params: Optional[Dict] = None,
        scale_pos_weight: Union[str, float, None] = "auto",
        bootstrap: bool = False,
        n_jobs: Optional[int] = None,
    ):
        if n_models < 2:
            raise ValueError("n_models must be at least 2 to measure disagreement.")
        seeds = list(random_seeds) if random_seeds is not None else list(DEFAULT_SEEDS)
        if len(seeds) < n_models:
            rng = np.random.default_rng(seeds[-1] if seeds else 0)
            while len(seeds) < n_models:
                candidate = int(rng.integers(1, 2**31 - 1))
                if candidate not in seeds:
                    seeds.append(candidate)
        if scale_pos_weight is not None and scale_pos_weight != "auto":
            if float(scale_pos_weight) <= 0:
                raise ValueError("scale_pos_weight must be positive, 'auto' or None.")

        self.n_models = n_models
        self.random_seeds = seeds[:n_models]
        self.xgb_params = dict(xgb_params) if xgb_params is not None else dict(DEFAULT_XGB_PARAMS)
        self.scale_pos_weight = scale_pos_weight
        self.bootstrap = bootstrap
        self.n_jobs = n_jobs
        self.models_ = []

    def fit(self, X, y) -> "SEFDPlus":
        """Train the ensemble members on (X, y). Labels: 0 = legitimate, 1 = fraud."""
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must be one-dimensional with one label per row of X.")
        if not np.isin(y, (0, 1)).all():
            raise ValueError("y must contain only 0 (legitimate) and 1 (fraud).")
        y = y.astype(int)
        n_fraud = int(y.sum())
        if n_fraud == 0 or n_fraud == len(y):
            raise ValueError("Training data must contain both fraud and legitimate rows.")

        if self.scale_pos_weight == "auto":
            spw = (len(y) - n_fraud) / n_fraud
        else:
            spw = self.scale_pos_weight

        pos_idx = np.flatnonzero(y == 1)
        neg_idx = np.flatnonzero(y == 0)

        self.models_ = []
        for seed in self.random_seeds:
            params = {**self.xgb_params, "random_state": seed}
            if spw is not None:
                params["scale_pos_weight"] = float(spw)
            if self.n_jobs is not None:
                params["n_jobs"] = self.n_jobs
            model = xgb.XGBClassifier(**params)
            if self.bootstrap:
                rng = np.random.default_rng(seed)
                idx = np.concatenate([
                    rng.choice(pos_idx, size=len(pos_idx), replace=True),
                    rng.choice(neg_idx, size=len(neg_idx), replace=True),
                ])
                model.fit(_take_rows(X, idx), y[idx])
            else:
                model.fit(X, y)
            self.models_.append(model)

        self.scale_pos_weight_ = spw
        self.n_features_in_ = X.shape[1]
        return self

    def _check_fitted(self):
        if not self.models_:
            raise RuntimeError("Call fit() before predicting.")

    def predict_members(self, X) -> np.ndarray:
        """Scores from every member, shape (n_models, n_samples)."""
        self._check_fitted()
        return np.vstack([m.predict_proba(X)[:, 1] for m in self.models_])

    def predict_with_uncertainty(self, X):
        """Return (mean score, standard deviation across members) per row."""
        members = self.predict_members(X)
        return members.mean(axis=0), members.std(axis=0)

    def predict_score(self, X) -> np.ndarray:
        """Mean fraud score per row."""
        return self.predict_members(X).mean(axis=0)
