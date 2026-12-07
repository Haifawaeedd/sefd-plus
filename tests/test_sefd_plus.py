import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sefd_plus import (  # noqa: E402
    FLAGGED,
    GRAY,
    SAFE,
    CostModel,
    SEFDPlus,
    TriagePolicy,
    binary_zones,
    evaluate_zones,
    mcnemar_exact,
    paired_bootstrap,
    select_policy,
    select_threshold,
)
from sefd_plus.data import CategoryEncoder, load_ieee_cis, prepare_splits, temporal_split  # noqa: E402
from sefd_plus.synthetic import make_synthetic_transactions  # noqa: E402

FAST_XGB = {"n_estimators": 15, "max_depth": 3, "learning_rate": 0.3, "subsample": 0.8,
            "colsample_bytree": 0.8, "objective": "binary:logistic", "tree_method": "hist"}


# ---------- triage policy ----------

def test_confident_high_score_is_never_auto_approved():
    # Regression test: the original rule approved any confident transaction with score <= 0.9.
    policy = TriagePolicy(approve_at=0.3, block_at=0.9)
    zones = policy.assign([0.85, 0.10, 0.95], [0.0, 0.0, 0.0])
    assert zones.tolist() == [GRAY, SAFE, FLAGGED]


def test_uncertain_transactions_go_to_review():
    policy = TriagePolicy(approve_at=0.3, block_at=0.9, max_uncertainty=0.1)
    zones = policy.assign([0.05, 0.99, 0.05], [0.2, 0.2, 0.01])
    assert zones.tolist() == [GRAY, GRAY, SAFE]


def test_policy_rejects_overlapping_thresholds():
    with pytest.raises(ValueError):
        TriagePolicy(approve_at=0.9, block_at=0.5)


def test_binary_zones():
    assert binary_zones([0.2, 0.5, 0.7], 0.5).tolist() == [SAFE, FLAGGED, FLAGGED]


# ---------- evaluation ----------

def test_evaluate_counts_every_transaction_and_cost():
    zones = np.array([SAFE, SAFE, GRAY, GRAY, FLAGGED, FLAGGED])
    y = np.array([0, 1, 0, 1, 0, 1])
    cost = CostModel(missed_fraud=500, false_block=100, review=20, reviewer_recall=0.5,
                     reviewer_false_block_rate=0.0)
    m = evaluate_zones(zones, y, cost)
    assert m["n"] == 6 and m["n_fraud"] == 3
    assert m["fraud_auto_approved"] == 1
    assert m["legitimate_auto_blocked"] == 1
    assert m["reviews"] == 2
    assert m["expected_missed_fraud"] == pytest.approx(1.5)  # 1 in SAFE + half of the 1 in GRAY
    assert m["total_cost"] == pytest.approx(500 * 1.5 + 100 * 1 + 20 * 2)
    assert m["recall_end_to_end"] == pytest.approx(1.5 / 3)
    json.dumps(m)  # must be valid JSON (no NaN / inf)


def test_evaluate_rejects_bad_labels():
    with pytest.raises(ValueError):
        evaluate_zones([0, 1], [0, 2], CostModel())


# ---------- threshold selection ----------

@pytest.fixture(scope="module")
def scored():
    rng = np.random.default_rng(1)
    n = 5000
    y = (rng.random(n) < 0.05).astype(int)
    scores = np.clip(rng.normal(0.2 + 0.5 * y, 0.15), 0, 1)
    unc = np.abs(rng.normal(0.02, 0.01, n))
    return scores, unc, y


def test_select_policy_respects_review_budget(scored):
    scores, unc, y = scored
    policy, m = select_policy(scores, unc, y, CostModel(), max_review_rate=0.05)
    assert m["review_rate"] <= 0.05 + 1e-12
    assert policy.approve_at < policy.block_at


def test_triage_is_not_worse_than_single_threshold_on_selection_data(scored):
    scores, unc, y = scored
    cost = CostModel()
    _, m_bin = select_threshold(scores, y, cost)
    _, m_tri = select_policy(scores, unc, y, cost, max_review_rate=0.10)
    assert m_tri["total_cost"] <= m_bin["total_cost"] + 1e-6


def test_score_only_policy_ignores_uncertainty(scored):
    scores, unc, y = scored
    policy, _ = select_policy(scores, unc, y, CostModel(), use_uncertainty=False)
    assert math.isinf(policy.max_uncertainty)
    assert policy.to_dict()["max_uncertainty"] is None


def test_select_policy_matches_brute_force():
    rng = np.random.default_rng(3)
    n = 400
    y = (rng.random(n) < 0.1).astype(int)
    scores = np.clip(rng.normal(0.3 + 0.4 * y, 0.2), 0, 1)
    unc = np.abs(rng.normal(0.05, 0.03, n))
    cost = CostModel()
    policy, m = select_policy(scores, unc, y, cost, max_review_rate=0.2, n_thresholds=20)
    # The reported metrics must equal a direct evaluation of the chosen policy.
    direct = evaluate_zones(policy.assign(scores, unc), y, cost)
    assert direct["total_cost"] == pytest.approx(m["total_cost"])
    # And no candidate policy on the same grid is cheaper.
    cands = np.unique(np.concatenate([[0.0], np.quantile(scores, np.linspace(0, 1, 21)), [1.0]]))
    thetas = [math.inf] + sorted({float(v) for v in np.quantile(unc, (0.5, 0.75, 0.9, 0.95, 0.98, 0.99)) if v > 0})
    best = math.inf
    for th in thetas:
        for a in cands:
            for b in cands:
                if a >= b:
                    continue
                mm = evaluate_zones(TriagePolicy(a, b, th).assign(scores, unc), y, cost)
                if mm["review_rate"] <= 0.2:
                    best = min(best, mm["total_cost"])
    assert m["total_cost"] == pytest.approx(best)


# ---------- model ----------

@pytest.fixture(scope="module")
def small_splits():
    return prepare_splits(make_synthetic_transactions(6000, seed=2))


def test_model_outputs(small_splits):
    s = small_splits
    model = SEFDPlus(n_models=3, xgb_params=FAST_XGB).fit(s["X_train"], s["y_train"])
    members = model.predict_members(s["X_val"])
    assert members.shape == (3, len(s["y_val"]))
    score, unc = model.predict_with_uncertainty(s["X_val"])
    assert np.all((score >= 0) & (score <= 1))
    assert np.all(unc >= 0)
    assert model.scale_pos_weight_ == pytest.approx((s["y_train"] == 0).sum() / s["y_train"].sum())


def test_bootstrap_members_differ(small_splits):
    s = small_splits
    model = SEFDPlus(n_models=3, xgb_params=FAST_XGB, bootstrap=True).fit(s["X_train"], s["y_train"])
    members = model.predict_members(s["X_val"])
    assert not np.allclose(members[0], members[1])


def test_fit_requires_both_classes():
    X = np.random.default_rng(0).normal(size=(50, 3))
    with pytest.raises(ValueError):
        SEFDPlus(n_models=2, xgb_params=FAST_XGB).fit(X, np.zeros(50))


def test_predict_before_fit_fails():
    with pytest.raises(RuntimeError):
        SEFDPlus().predict_score(np.zeros((2, 3)))


# ---------- data ----------

def test_temporal_split_respects_time():
    df = make_synthetic_transactions(1000, seed=4).sample(frac=1, random_state=0)
    tr, va, te = temporal_split(df)
    assert tr["TransactionDT"].max() <= va["TransactionDT"].min()
    assert va["TransactionDT"].max() <= te["TransactionDT"].min()
    assert len(tr) + len(va) + len(te) == 1000


def test_category_encoder_learns_from_train_only():
    train = pd.DataFrame({"card4": ["visa", "mastercard", None], "amt": [1.0, 2.0, 3.0]})
    test = pd.DataFrame({"card4": ["visa", "unknown_brand", None], "amt": [4.0, 5.0, 6.0]})
    enc = CategoryEncoder().fit(train)
    out = enc.transform(test)
    assert list(enc.categories_) == ["card4"]
    assert out["card4"].iloc[0] == enc.categories_["card4"].index("visa")
    assert np.isnan(out["card4"].iloc[1]) and np.isnan(out["card4"].iloc[2])
    assert out["amt"].tolist() == [4.0, 5.0, 6.0]


def test_load_ieee_cis_merges_identity(tmp_path):
    trans, ident = make_synthetic_transactions(500, seed=5, with_identity=True)
    trans.sample(frac=1, random_state=1).to_csv(tmp_path / "train_transaction.csv", index=False)
    ident.to_csv(tmp_path / "train_identity.csv", index=False)
    df = load_ieee_cis(tmp_path)
    assert len(df) == 500
    assert "DeviceType" in df.columns
    assert df["TransactionDT"].is_monotonic_increasing
    splits = prepare_splits(df)
    assert "TransactionID" not in splits["X_train"].columns
    assert "TransactionDT" not in splits["X_train"].columns
    assert all(pd.api.types.is_numeric_dtype(t) for t in splits["X_train"].dtypes)


def test_load_ieee_cis_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_ieee_cis(tmp_path)


# ---------- statistics ----------

def test_mcnemar():
    same = np.array([True, False, True])
    assert mcnemar_exact(same, same)["p_value"] == 1.0
    a = np.array([True] * 20 + [False] * 0)
    b = np.array([False] * 20)
    res = mcnemar_exact(a, b)
    assert res["only_a_correct"] == 20 and res["p_value"] < 1e-5


def test_paired_bootstrap_identical_systems():
    rng = np.random.default_rng(0)
    y = (rng.random(300) < 0.1).astype(int)
    zones = rng.integers(0, 3, 300)
    res = paired_bootstrap(zones, zones, y, CostModel(), n_boot=50)
    assert res["difference_b_minus_a"] == 0
    assert res["ci_low"] == 0 and res["ci_high"] == 0


# ---------- end to end ----------

def test_experiment_script_runs(tmp_path):
    sys.path.insert(0, str(ROOT / "experiments"))
    import run_experiments

    results = run_experiments.main([
        "--synthetic", "6000", "--n_models", "3", "--n_estimators", "15",
        "--n_boot", "50", "--output_dir", str(tmp_path),
    ])
    assert (tmp_path / "results.json").exists()
    assert (tmp_path / "results.md").exists()
    assert set(results["systems"]) == {"B0_single_model_0.5", "B1_cost_threshold", "B2_score_triage", "SEFD_plus"}
    for r in results["systems"].values():
        assert r["test"]["n"] == results["data"]["splits"]["test"]["rows"]
    json.loads((tmp_path / "results.json").read_text())
