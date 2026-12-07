# SEFD-Plus results



Data: IEEE-CIS Fraud Detection (Kaggle), labelled training files. Generated 2026-12-07T19:51:43+00:00.



Test split: 118,108 transactions, fraud rate 3.44%. Review budget: at most 10.00% of transactions (enforced on the validation split, so the test review rate can differ slightly).



Assumptions: missed fraud = 500.0, false block = 100.0, review = 20.0; reviewers catch 90.00% of fraud in GRAY and wrongly block 0.00% of legitimate GRAY transactions.



| System | Review rate | Fraud caught (end-to-end) | Legit blocked (end-to-end) | Fraud auto-approved | Legit auto-blocked | F2 | Cost / 1,000 txns |

|---|---|---|---|---|---|---|---|

| B0_single_model_0.5 | 0.00% | 66.73% | 9.36% | 1,352 | 10,675 | 0.457 | 14,761.9 |

| B1_cost_threshold | 0.00% | 48.87% | 2.62% | 2,078 | 2,987 | 0.468 | 11,326.1 |

| B2_score_triage | 10.13% | 64.67% | 0.58% | 1,302 | 658 | 0.672 | 8,662.2 |

| SEFD_plus | 10.13% | 64.67% | 0.58% | 1,302 | 658 | 0.672 | 8,662.2 |



Paired bootstrap on the test set (negative = SEFD-Plus is cheaper):



| Comparison | Cost / 1,000 difference (B - A) | 95% CI |

|---|---|---|

| SEFD_plus vs B0_single_model_0.5 | -6,099.7 | [-6,253.4, -5,914.5] |

| SEFD_plus vs B1_cost_threshold | -2,663.8 | [-2,859.9, -2,464.7] |

| SEFD_plus vs B2_score_triage | 0.0 | [0.0, 0.0] |



Chosen SEFD-Plus policy: {'approve_at': 0.48553462862968444, 'block_at': 0.8622365057468414, 'max_uncertainty': None}
