# Data

SEFD-Plus is evaluated on the **IEEE-CIS Fraud Detection** dataset (Vesta Corporation and the IEEE Computational Intelligence Society, Kaggle, 2019). The data is not included in this repository.

## Download

1. Sign in to [Kaggle](https://www.kaggle.com/) and accept the competition rules at <https://www.kaggle.com/c/ieee-fraud-detection/rules>.
2. Download the data from <https://www.kaggle.com/c/ieee-fraud-detection/data>.
3. Put these two files in this folder:

```
data/
├── train_transaction.csv   # required (590,540 labelled transactions)
└── train_identity.csv      # optional, merged on TransactionID when present
```

Only the labelled `train_*` files are used. Kaggle's `test_*` files have no labels.

## How the code uses the data

`sefd_plus.data.prepare_splits` does the following:

- Merges the identity table into the transaction table (left join on `TransactionID`).
- Sorts all rows by `TransactionDT` and splits them **by time**: the earliest 60% for training, the next 20% for validation (threshold selection), and the last 20% for testing.
- Drops `isFraud` (the label), `TransactionID` and the raw `TransactionDT` from the features.
- Converts text columns (for example `ProductCD`, `card4`, `P_emaildomain`, `M1`-`M9`, `DeviceInfo`) to integer codes learned from the training split only. Values not seen in training become missing.
- Leaves missing values as they are; XGBoost handles them natively.

No other feature engineering is applied.

## Terms of use

The dataset is governed by Kaggle's competition rules. Check them before using the data, or models trained on it, outside research (for example in a commercial product).

## Citation

```
Vesta Corporation and IEEE Computational Intelligence Society.
IEEE-CIS Fraud Detection. Kaggle competition, 2019.
https://www.kaggle.com/c/ieee-fraud-detection
```
