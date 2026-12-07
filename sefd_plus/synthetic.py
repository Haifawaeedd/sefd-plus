"""Small synthetic data in the IEEE-CIS column layout, for tests and quick demos.

The numbers it produces say nothing about real fraud detection performance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_transactions(n: int = 20000, seed: int = 0, with_identity: bool = False):
    """Return a transaction table (and optionally an identity table) shaped like IEEE-CIS."""
    rng = np.random.default_rng(seed)
    risk = rng.normal(size=n)
    fraud = rng.random(n) < 1 / (1 + np.exp(-(-4.3 + 1.6 * risk)))

    trans = pd.DataFrame({
        "TransactionID": np.arange(3_000_000, 3_000_000 + n),
        "isFraud": fraud.astype(int),
        "TransactionDT": np.sort(rng.integers(86_400, 86_400 * 180, n)),
        "TransactionAmt": np.round(rng.lognormal(3.5 + 0.4 * risk, 0.8), 2),
        "ProductCD": rng.choice(list("WCRHS"), n, p=[0.6, 0.15, 0.1, 0.1, 0.05]),
        "card4": rng.choice(["visa", "mastercard", "discover", "american express"], n),
    })
    trans.loc[rng.random(n) < 0.05, "card4"] = None
    for i in range(1, 6):
        trans[f"C{i}"] = np.round(risk * rng.uniform(0.3, 1.0) + rng.normal(scale=1.0, size=n), 3)
    for i in range(1, 11):
        col = rng.normal(size=n) + (0.5 * risk if i <= 3 else 0.0)
        col[rng.random(n) < 0.3] = np.nan
        trans[f"V{i}"] = col
    trans["M1"] = np.where(risk + rng.normal(size=n) > 1, "F", "T")
    trans.loc[rng.random(n) < 0.2, "M1"] = None

    if not with_identity:
        return trans
    has_id = rng.random(n) < 0.3
    ident = pd.DataFrame({
        "TransactionID": trans.loc[has_id, "TransactionID"].to_numpy(),
        "id_01": rng.normal(size=has_id.sum()),
        "DeviceType": rng.choice(["mobile", "desktop"], has_id.sum()),
    })
    return trans, ident
