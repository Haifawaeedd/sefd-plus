"""Run the SEFD-Plus evaluation end to end.

Protocol
--------
1. Temporal split of the labelled IEEE-CIS data: 60% train, 20% validation, 20% test.
2. Train the ensemble on the training split only.
3. Choose every threshold on the validation split only.
4. Report everything on the test split, which is used once.

Systems compared (all evaluated on the same test transactions):

* ``B0_single_model_0.5``  - one XGBoost model, block if score >= 0.5, no review.
* ``B1_cost_threshold``    - ensemble score, one threshold chosen to minimise cost, no review.
* ``B2_score_triage``      - three zones from the score alone (no uncertainty), same review budget.
* ``SEFD_plus``            - three zones from score and ensemble disagreement, same review budget.

B2 is the key ablation: if SEFD-Plus does not beat B2, ensemble disagreement adds
nothing beyond the score itself.

Usage
-----
    python experiments/run_experiments.py --data_dir data/
    python experiments/run_experiments.py --synthetic 20000   # quick smoke test, not real results
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sefd_plus import (  # noqa: E402
    CostModel,
    SEFDPlus,
    binary_zones,
    evaluate_zones,
    mcnemar_exact,
    paired_bootstrap,
    select_policy,
    select_threshold,
)
from sefd_plus.data import load_ieee_cis, prepare_splits  # noqa: E402
from sefd_plus.model import DEFAULT_XGB_PARAMS  # noqa: E402
from sefd_plus.policy import FLAGGED  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run the SEFD-Plus evaluation.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--data_dir", type=str, help="Folder with train_transaction.csv (+ train_identity.csv).")
    src.add_argument("--synthetic", type=int, metavar="N", help="Use N synthetic rows (smoke test only).")
    p.add_argument("--nrows", type=int, default=None, help="Read only the first N transactions.")
    p.add_argument("--output_dir", type=str, default="results")
    p.add_argument("--max_review_rate", type=float, default=0.10)
    p.add_argument("--cost_missed_fraud", type=float, default=500.0)
    p.add_argument("--cost_false_block", type=float, default=100.0)
    p.add_argument("--cost_review", type=float, default=20.0)
    p.add_argument("--reviewer_recall", type=float, default=0.9)
    p.add_argument("--reviewer_false_block_rate", type=float, default=0.0)
    p.add_argument("--n_models", type=int, default=5)
    p.add_argument("--n_estimators", type=int, default=DEFAULT_XGB_PARAMS["n_estimators"])
    p.add_argument("--bootstrap", action="store_true", help="Train each member on a bootstrap resample.")
    p.add_argument("--n_boot", type=int, default=1000, help="Bootstrap resamples for confidence intervals.")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def _fmt(v, pct=False, digits=3):
    if v is None:
        return "n/a"
    return f"{100 * v:.2f}%" if pct else f"{v:,.{digits}f}"


def write_markdown(results, path: Path):
    rows = [
        "| System | Review rate | Fraud caught (end-to-end) | Legit blocked (end-to-end) "
        "| Fraud auto-approved | Legit auto-blocked | F2 | Cost / 1,000 txns |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in results["systems"].items():
        m = r["test"]
        rows.append(
            f"| {name} | {_fmt(m['review_rate'], True)} | {_fmt(m['recall_end_to_end'], True)} "
            f"| {_fmt(m['false_block_rate_end_to_end'], True)} | {m['fraud_auto_approved']:,} "
            f"| {m['legitimate_auto_blocked']:,} | {_fmt(m['f2_end_to_end'])} "
            f"| {_fmt(m['cost_per_1000_transactions'], digits=1)} |"
        )
    cmp_rows = ["| Comparison | Cost / 1,000 difference (B - A) | 95% CI |", "|---|---|---|"]
    for name, c in results["comparisons"]["cost_bootstrap"].items():
        cmp_rows.append(f"| {name} | {_fmt(c['difference_b_minus_a'], digits=1)} "
                        f"| [{_fmt(c['ci_low'], digits=1)}, {_fmt(c['ci_high'], digits=1)}] |")
    c = results["cost_model"]
    text = "\n".join([
        "# SEFD-Plus results",
        "",
        f"Data: {results['data']['source']}. Generated {results['generated_at']}.",
        "",
        f"Test split: {results['data']['splits']['test']['rows']:,} transactions, "
        f"fraud rate {_fmt(results['data']['splits']['test']['fraud_rate'], True)}. "
        f"Review budget: at most {_fmt(results['settings']['max_review_rate'], True)} of transactions "
        "(enforced on the validation split, so the test review rate can differ slightly).",
        "",
        f"Assumptions: missed fraud = {c['missed_fraud']}, false block = {c['false_block']}, "
        f"review = {c['review']}; reviewers catch {_fmt(c['reviewer_recall'], True)} of fraud in GRAY "
        f"and wrongly block {_fmt(c['reviewer_false_block_rate'], True)} of legitimate GRAY transactions.",
        "",
        *rows,
        "",
        "Paired bootstrap on the test set (negative = SEFD-Plus is cheaper):",
        "",
        *cmp_rows,
        "",
        f"Chosen SEFD-Plus policy: {results['systems']['SEFD_plus']['policy']}",
        "",
    ])
    path.write_text(text, encoding="utf-8")


def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        from sefd_plus.synthetic import make_synthetic_transactions
        df = make_synthetic_transactions(args.synthetic, seed=args.seed)
        source = f"synthetic ({args.synthetic} rows) - smoke test only, not real results"
    else:
        df = load_ieee_cis(args.data_dir, nrows=args.nrows)
        source = "IEEE-CIS Fraud Detection (Kaggle), labelled training files"
        if args.nrows:
            source += f", first {args.nrows} rows"

    splits = prepare_splits(df)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]
    print("Splits:", json.dumps({k: v for k, v in splits["summary"].items() if k != "categorical_features"}))

    cost = CostModel(
        missed_fraud=args.cost_missed_fraud,
        false_block=args.cost_false_block,
        review=args.cost_review,
        reviewer_recall=args.reviewer_recall,
        reviewer_false_block_rate=args.reviewer_false_block_rate,
    )

    xgb_params = {**DEFAULT_XGB_PARAMS, "n_estimators": args.n_estimators}
    print(f"Training {args.n_models} ensemble members...")
    model = SEFDPlus(n_models=args.n_models, xgb_params=xgb_params, bootstrap=args.bootstrap).fit(X_train, y_train)

    val_members = model.predict_members(X_val)
    test_members = model.predict_members(X_test)
    s_val, u_val = val_members.mean(0), val_members.std(0)
    s_test, u_test = test_members.mean(0), test_members.std(0)

    # B0: a single model at the default 0.5 threshold.
    if args.bootstrap:
        import xgboost as xgb
        single = xgb.XGBClassifier(**xgb_params, random_state=model.random_seeds[0],
                                   scale_pos_weight=model.scale_pos_weight_)
        single.fit(X_train, y_train)
        single_test = single.predict_proba(X_test)[:, 1]
    else:
        single_test = test_members[0]  # member 0 is a plain model trained on all training data
    zones = {"B0_single_model_0.5": binary_zones(single_test, 0.5)}
    systems = {"B0_single_model_0.5": {"policy": {"block_at": 0.5}}}

    t, val_metrics = select_threshold(s_val, y_val, cost)
    zones["B1_cost_threshold"] = binary_zones(s_test, t)
    systems["B1_cost_threshold"] = {"policy": {"block_at": t}, "validation": val_metrics}

    pol_b2, val_b2 = select_policy(s_val, u_val, y_val, cost, args.max_review_rate, use_uncertainty=False)
    zones["B2_score_triage"] = pol_b2.assign(s_test, u_test)
    systems["B2_score_triage"] = {"policy": pol_b2.to_dict(), "validation": val_b2}

    pol, val_sefd = select_policy(s_val, u_val, y_val, cost, args.max_review_rate, use_uncertainty=True)
    zones["SEFD_plus"] = pol.assign(s_test, u_test)
    systems["SEFD_plus"] = {"policy": pol.to_dict(), "validation": val_sefd,
                            "uncertainty_used": pol.to_dict()["max_uncertainty"] is not None}

    for name in systems:
        systems[name]["test"] = evaluate_zones(zones[name], y_test, cost)

    cost_cmp = {
        f"SEFD_plus vs {name}": paired_bootstrap(zones[name], zones["SEFD_plus"], y_test, cost,
                                                 n_boot=args.n_boot, seed=args.seed)
        for name in ("B0_single_model_0.5", "B1_cost_threshold", "B2_score_triage")
    }
    correct_b0 = (zones["B0_single_model_0.5"] == FLAGGED) == (y_test == 1)
    correct_b1 = (zones["B1_cost_threshold"] == FLAGGED) == (y_test == 1)

    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": {"source": source, "splits": splits["summary"]},
        "settings": {**vars(args), "xgb_params": xgb_params, "random_seeds": model.random_seeds,
                     "scale_pos_weight": model.scale_pos_weight_},
        "cost_model": cost.to_dict(),
        "systems": systems,
        "comparisons": {
            "cost_bootstrap": cost_cmp,
            "mcnemar_B0_vs_B1": mcnemar_exact(correct_b0, correct_b1),
        },
        "uncertainty_summary_test": {
            "mean": float(u_test.mean()),
            "median": float(np.median(u_test)),
            "p95": float(np.quantile(u_test, 0.95)),
            "max": float(u_test.max()),
        },
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    }
    try:
        import pandas, sklearn, xgboost  # noqa: E401
        results["environment"].update(pandas=pandas.__version__, sklearn=sklearn.__version__,
                                      xgboost=xgboost.__version__)
    except ImportError:
        pass

    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_markdown(results, out_dir / "results.md")
    print((out_dir / "results.md").read_text(encoding="utf-8"))
    return results


if __name__ == "__main__":
    main()
