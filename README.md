# Bank Marketing: Predicting Term-Deposit Subscriptions

CSCI 3345 Machine Learning — Fall 2026

**Team Members:** Hiram Chen, Patrick Liong, Braden Johnsen

## Project Overview

This project investigates whether machine-learning models can predict customer subscriptions to bank term deposits using information available before a marketing call. We compare logistic regression and decision trees, examine the effect of target leakage from call duration, and evaluate generalization across time periods.

## Dataset

We use the UCI Bank Marketing dataset (`bank-additional-full.csv`), containing 41,188 observations, 20 input variables, and a binary subscription target.

Dataset: https://doi.org/10.24432/C5K306

## Methods

- Majority-class baseline
- L2-regularized logistic regression
- Depth-tuned decision tree
- Duration leakage ablation
- Random versus chronological splitting

Our primary metric is PR-AUC (average precision), with ROC-AUC used for comparisons across time periods.

## Reproducing Results

The dataset is publicly available through the UCI Machine Learning Repository.

Install the dependencies (`pip install -r requirements.txt`). Each notebook can be run from the repository root or from `src/`, in Jupyter or headless:

```bash
jupyter nbconvert --to notebook --execute --inplace src/03_logistic_regression.ipynb
```

| Notebook | What it does |
|---|---|
| `src/01_data_pipeline.ipynb` | Cleans the CSV and writes the frozen random split to `data/processed/`. The arrays are already tracked, so running it is optional; it overwrites them. |
| `src/02_baseline.ipynb` | Majority-class baseline. |
| `src/03_logistic_regression.ipynb` | Tunes C on validation, with and without `duration`; saves runs to `results/runs/`. |
| `src/04_decision_tree.ipynb` | Tunes depth and leaf size, with and without `duration`; saves runs to `results/runs/`. |
| `src/05_duration_ablation.ipynb` | Q2: PR-AUC inflation from `duration` for every saved model. |
| `src/06_threshold_topk.ipynb` | Tunes the max-F1 threshold on validation, freezes it in `results/frozen_thresholds.json`, and reports top-10% precision, recall, and lift. |
| `src/07_time_split.ipynb` | Q3: chronological 70/15/15 split vs the random split (ROC-AUC). |
| `src/08_bootstrap_intervals.ipynb` | Bootstrap intervals (`model_utils.bootstrap_ci`). |
| `src/09_final_test_evaluation.ipynb` | One-time test evaluation of every frozen run. |

Run them in numeric order. `05` and `06` only read the saved runs, so re-run them after `04` saves the decision-tree runs, and re-run `06` before `09` so a threshold is frozen for every model. Shared code lives in `src/model_utils.py`.

See `data/README.md` for the cleaning decisions and split, and `results/README.md` for the current validation results. The test set was already inspected in earlier versions of the notebooks and must not be used to select model settings. Notebooks `03` to `08` report training and validation only.

## Team Responsibilities

- **Hiram Chen:** Data pipeline, cleaning, splits, preprocessing fitted on training rows, majority baseline.
- **Braden Johnsen:** Logistic regression, duration ablation, threshold and top-10% metrics.
- **Patrick Liong:** Decision tree, time-split ablation, bootstrap intervals.
- **All Members:** Final test evaluation and the report.
