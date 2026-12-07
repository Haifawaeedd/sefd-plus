# SEFD-Plus: Uncertainty-Aware Fraud Detection with Human-in-the-Loop Governance

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

SEFD-Plus decides what to do with each transaction:

- **SAFE**: approve automatically
- **GRAY**: send to a human reviewer
- **FLAGGED**: block automatically

It uses an ensemble of XGBoost models. The ensemble gives a fraud score and a measure of how much its members disagree. Thresholds are chosen on validation data to minimise the expected cost of missed fraud, wrongly blocked customers and review effort, while keeping the share of transactions sent to review under a budget you set.

**Author:** Haifaa Owayed

---

## Project status (December 2026)

SEFD-Plus is an independent open-source project under active revision.

Results published in earlier versions of this repository have been **withdrawn**: they could not be reproduced from the code, and some of the reported figures were inconsistent with each other. The code has been rewritten with the corrected evaluation protocol described below. New results will be published here once they are generated with this code on the full dataset, together with the exact command used.

---

## How it works

1. **Ensemble.** Five XGBoost models are trained on the same data with different random seeds (optionally each on a bootstrap resample, `bootstrap=True`, for more diversity).
2. **Score and uncertainty.** For each transaction: `score` = mean of the members' outputs; `uncertainty` = their standard deviation.
3. **Triage rule.**

   | Zone | Rule |
   |---|---|
   | FLAGGED | `score >= block_at` and `uncertainty < max_uncertainty` |
   | SAFE | `score <= approve_at` and `uncertainty < max_uncertainty` |
   | GRAY | everything else: the members disagree, or the score is between the two thresholds |

   A transaction is approved automatically only when its score is low **and** the ensemble agrees.
4. **Threshold selection.** `approve_at`, `block_at` and `max_uncertainty` are chosen together on the validation split to minimise expected cost, subject to the review budget. "Ignore uncertainty" is always one of the options, so the chosen policy shows whether disagreement actually helped.

The score is a ranking score, not a calibrated probability (class weighting shifts it upward), which is why thresholds are never fixed in advance.

---

## Evaluation protocol

- **Data:** IEEE-CIS Fraud Detection, labelled training files (590,540 transactions). See [data/README.md](data/README.md).
- **Split by time:** earliest 60% train, next 20% validation, last 20% test. The test split is used once.
- **Every transaction is counted.** GRAY transactions are not dropped from the metrics. Their outcome follows explicit reviewer assumptions (by default reviewers catch 90% of fraud in GRAY and wrongly block none of the legitimate ones; both are settings).
- **Costs are assumptions** and are reported with every result (defaults: missed fraud 500, wrongly blocked transaction 100, review 20).
- **Systems compared on the same test transactions:**

  | System | What it is |
  |---|---|
  | `B0_single_model_0.5` | One XGBoost model, block if score >= 0.5, no review |
  | `B1_cost_threshold` | Ensemble score, one cost-optimal threshold, no review |
  | `B2_score_triage` | Three zones from the score alone, same review budget |
  | `SEFD_plus` | Three zones from score and uncertainty, same review budget |

  `B2` is the key ablation: SEFD-Plus only adds value if it beats `B2`.
- **Statistics:** paired bootstrap confidence intervals for cost differences (same test rows for both systems), and an exact McNemar test for paired binary decisions.

---

## Installation

```bash
git clone https://github.com/Haifawaeedd/sefd-plus.git
cd sefd-plus
pip install -e .            # or: pip install -r requirements.txt
pip install -r requirements-dev.txt   # to run the tests
```

## Usage

```python
from sefd_plus import SEFDPlus, CostModel, select_policy, evaluate_zones

cost = CostModel(missed_fraud=500, false_block=100, review=20)

model = SEFDPlus(n_models=5).fit(X_train, y_train)

# Choose thresholds on validation data
score_val, unc_val = model.predict_with_uncertainty(X_val)
policy, _ = select_policy(score_val, unc_val, y_val, cost, max_review_rate=0.10)

# Apply to new transactions
score, unc = model.predict_with_uncertainty(X_new)
zones = policy.assign(score, unc)   # 0 = SAFE, 1 = GRAY, 2 = FLAGGED

# If labels are available
print(evaluate_zones(zones, y_new, cost))
```

## Running the evaluation

```bash
# Quick check that everything runs (synthetic data; the numbers mean nothing)
python experiments/run_experiments.py --synthetic 20000 --output_dir results_smoke

# Full evaluation (after downloading the data, see data/README.md)
python experiments/run_experiments.py --data_dir data --output_dir results
```

Outputs: `results/results.json` (all numbers, settings, split sizes and package versions) and `results/results.md` (summary tables). Run `python experiments/run_experiments.py --help` for every option (costs, reviewer assumptions, review budget, ensemble size, bootstrap).

## Tests

```bash
pytest
```

---

## Repository structure

```
sefd-plus/
├── sefd_plus/
│   ├── model.py        # SEFDPlus ensemble: score and uncertainty
│   ├── policy.py       # TriagePolicy, threshold selection on validation data
│   ├── evaluation.py   # CostModel and metrics (every transaction counted)
│   ├── stats.py        # paired bootstrap, exact McNemar test
│   ├── data.py         # IEEE-CIS loading, time-based split, category encoding
│   └── synthetic.py    # small synthetic data for tests and demos
├── experiments/
│   └── run_experiments.py
├── tests/
│   └── test_sefd_plus.py
├── data/
│   └── README.md       # how to get the dataset
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── CITATION.cff
└── LICENSE
```

---

## Limitations

- **Reviewer behaviour is assumed, not measured.** End-to-end numbers depend on the reviewer settings in `CostModel`.
- **Fixed costs per error.** Real fraud losses depend on the transaction amount.
- **Limited ensemble diversity.** Members that differ only by seed may disagree little; `bootstrap=True` and stronger uncertainty methods are on the roadmap.
- **One dataset so far.** A cross-dataset check is planned.

## Roadmap

1. Publish results on the full IEEE-CIS data with this code.
2. Stronger uncertainty estimates and a comparison against conformal methods.
3. Cross-dataset check (for example the ULB credit-card dataset).
4. Interactive demo.

---

## Citation

If you use SEFD-Plus, please cite the software (see [CITATION.cff](CITATION.cff)):

```bibtex
@software{owayed_sefdplus,
  author = {Owayed, Haifaa},
  title  = {SEFD-Plus: Uncertainty-Aware Fraud Detection with Human-in-the-Loop Governance},
  url    = {https://github.com/Haifawaeedd/sefd-plus},
  version = {0.2.0},
  year   = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE).

## Contact

**Haifaa Owayed**

- Email: haifawaeed2015@gmail.com
- University: howay035@uottawa.ca
- LinkedIn: [linkedin.com/in/haifaa-owayed-765297132](https://linkedin.com/in/haifaa-owayed-765297132)
- GitHub: [@Haifawaeedd](https://github.com/Haifawaeedd)
