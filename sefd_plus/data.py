"""Loading the IEEE-CIS Fraud Detection data and splitting it by time."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

TARGET = "isFraud"
ID_COL = "TransactionID"
TIME_COL = "TransactionDT"


def load_ieee_cis(data_dir: Union[str, Path], nrows: Optional[int] = None) -> pd.DataFrame:
    """Read ``train_transaction.csv`` (and ``train_identity.csv`` if present) and merge them.

    Only the labelled Kaggle training files are used. Rows are sorted by
    ``TransactionDT`` so that later splits respect time order.

    Args:
        data_dir: Folder containing the Kaggle CSV files.
        nrows: Read only the first ``nrows`` transactions (for quick runs).
    """
    data_dir = Path(data_dir)
    trans_path = data_dir / "train_transaction.csv"
    if not trans_path.exists():
        raise FileNotFoundError(f"{trans_path} not found. See data/README.md for download steps.")
    df = pd.read_csv(trans_path, nrows=nrows)
    missing = {TARGET, ID_COL, TIME_COL} - set(df.columns)
    if missing:
        raise ValueError(f"train_transaction.csv is missing columns: {sorted(missing)}")

    ident_path = data_dir / "train_identity.csv"
    if ident_path.exists():
        ident = pd.read_csv(ident_path)
        if ID_COL not in ident.columns:
            raise ValueError("train_identity.csv has no TransactionID column.")
        df = df.merge(ident, on=ID_COL, how="left", validate="one_to_one")

    return df.sort_values(TIME_COL, kind="mergesort").reset_index(drop=True)


def temporal_split(df: pd.DataFrame, train_frac: float = 0.6, val_frac: float = 0.2,
                   time_col: str = TIME_COL) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by time: earliest rows for training, then validation, then test.

    Fraud patterns drift over time, so a random split lets the model see the
    "future" and gives optimistic results.
    """
    if not (0 < train_frac < 1 and 0 < val_frac < 1 and train_frac + val_frac < 1):
        raise ValueError("Need 0 < train_frac, val_frac and train_frac + val_frac < 1.")
    df = df.sort_values(time_col, kind="mergesort").reset_index(drop=True)
    n = len(df)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    return df.iloc[:n_train], df.iloc[n_train:n_train + n_val], df.iloc[n_train + n_val:]


class CategoryEncoder:
    """Turn text columns into integer codes, learned from the training split only.

    Values not seen in training, and missing values, become NaN, which XGBoost
    treats as missing.
    """

    def __init__(self):
        self.categories_: Dict[str, List] = {}

    def fit(self, df: pd.DataFrame) -> "CategoryEncoder":
        self.categories_ = {}
        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
                values = df[col].dropna().astype(str).unique().tolist()
                self.categories_[col] = sorted(values)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col, cats in self.categories_.items():
            if col not in out.columns:
                continue
            mapping = {c: float(i) for i, c in enumerate(cats)}
            out[col] = np.array(
                [np.nan if pd.isna(v) else mapping.get(str(v), np.nan) for v in out[col].astype(object)],
                dtype=float,
            )
        return out


def features_and_labels(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    """Drop the label, the ID and the raw timestamp; return (X, y)."""
    y = df[TARGET].to_numpy().astype(int)
    X = df.drop(columns=[c for c in (TARGET, ID_COL, TIME_COL) if c in df.columns])
    return X, y


def prepare_splits(df: pd.DataFrame, train_frac: float = 0.6, val_frac: float = 0.2) -> Dict:
    """Temporal split, then category encoding fitted on the training split only."""
    train_df, val_df, test_df = temporal_split(df, train_frac, val_frac)
    X_train, y_train = features_and_labels(train_df)
    X_val, y_val = features_and_labels(val_df)
    X_test, y_test = features_and_labels(test_df)
    encoder = CategoryEncoder().fit(X_train)
    X_train, X_val, X_test = (encoder.transform(X).astype(np.float32) for X in (X_train, X_val, X_test))

    def info(part, y):
        return {"rows": int(len(part)), "fraud": int(y.sum()), "fraud_rate": float(y.mean()),
                "time_start": float(part[TIME_COL].min()), "time_end": float(part[TIME_COL].max())}

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "encoder": encoder,
        "summary": {"train": info(train_df, y_train), "validation": info(val_df, y_val),
                    "test": info(test_df, y_test), "n_features": int(X_train.shape[1]),
                    "categorical_features": sorted(encoder.categories_)},
    }
