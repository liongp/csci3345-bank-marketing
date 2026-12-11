# Bank Marketing: Predicting Term-Deposit Subscriptions

CSCI 3345 Machine Learning — Fall 2026

**Team Members:** Hiram Chen, Patrick Liong, Braden Johnsen

## Project Overview

This project investigates whether machine-learning models can predict customer subscriptions to bank term deposits using information available before a marketing call. We compare logistic regression and decision trees, examine the effect of target leakage from call duration, and evaluate generalization across time periods.

- **Q1 (main):** With `duration` removed, does a depth-tuned decision tree reach a higher test PR-AUC than L2-regularized logistic regression?
- **Q2:** How much does adding `duration` inflate PR-AUC for each model?
- **Q3:** How much does performance drop when we train on earlier calls and test on later ones instead of using a random split?

## Main Results (test set, run once)

| | Logistic regression | Decision tree |
|---|---|---|
| Test PR-AUC, without duration | 0.458 [0.423, 0.496] | 0.463 [0.428, 0.500] |
| Test PR-AUC, with duration | 0.592 [0.558, 0.632] | 0.600 [0.565, 0.639] |
| Test ROC-AUC, random split → time split (no duration) | 0.802 → 0.593 | 0.798 → 0.557 |

Majority baseline: PR-AUC 0.113, ROC-AUC 0.500. Brackets are 95% bootstrap intervals.

- **Q1:** No detectable difference: tree − logistic regression = +0.006 PR-AUC [−0.013, +0.022]. Both models miss the same subscribers, who look like non-subscribers on every pre-call input.
- **Q2:** `duration` adds about +0.135 PR-AUC to both models (both intervals exclude 0); about 28% of the with-duration lift over the baseline is leakage. The tree does not gain more than logistic regression (+0.002 [−0.031, +0.038]).
- **Q3:** Training on the earliest 70% of calls and testing on the last 15% drops ROC-AUC by 0.21 to 0.36 for every model; without duration both models are close to chance on the later block.
- Calling the top 10% of clients ranked by the pre-call models reaches about 46% of subscribers at about 51% precision (lift 4.6).

Full tables and discussion: [`results/README.md`](results/README.md).

## Dataset

We use the UCI Bank Marketing dataset (`bank-additional-full.csv`), containing 41,188 observations, 20 input variables, and a binary subscription target (11.3% "yes").

Dataset: Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

**Obtaining the data.** The CSV is already in the repository at `data/bank-additional-full.csv`, so no download is needed. To fetch it yourself, download the dataset zip from the link above, open the inner `bank-additional.zip`, and copy `bank-additional/bank-additional-full.csv` (semicolon-separated) to `data/`. See `data/README.md` for the cleaning decisions and split.

## Methods

- Majority-class baseline
- L2-regularized logistic regression (C tuned on validation)
- Entropy decision tree (`max_depth` and `min_samples_leaf` tuned on validation)
- Duration leakage ablation: every model is trained and tuned with and without `duration`
- Random (stratified 70/15/15, seed 42) versus chronological (first 70% / next 15% / last 15% of calls) splitting
- Validation-tuned max-F1 threshold and top-10% precision, recall, and lift
- Stratified percentile bootstrap intervals, paired for model differences

Our primary metric is PR-AUC (average precision). ROC-AUC is used to compare split types because the yes-rate differs sharply between time blocks. All hyperparameters and thresholds were chosen on validation; the test sets are scored only in `09_final_test_evaluation.ipynb`.

## Reproducing Results

**Dependencies.** Python 3.14 and the pinned packages in `requirements.txt` (main ones: scikit-learn 1.9.1, numpy 2.5.4, pandas 3.1.1, matplotlib 3.11.2, joblib 1.6.0, jupyter/nbconvert). Everything runs on a laptop CPU in a few minutes.

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

To reproduce every result from the raw CSV, run all nine notebooks in order from the repository root (about two minutes on a laptop CPU):

```bash
for nb in src/0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace "$nb" || break; done
```

To rerun a single notebook, for example only the final test evaluation:

```bash
jupyter nbconvert --to notebook --execute --inplace src/09_final_test_evaluation.ipynb
```

| Notebook | What it does | Owner |
|---|---|---|
| `src/01_data_pipeline.ipynb` | Cleans the CSV and writes the frozen random split to `data/processed/`. The arrays are already tracked, so running it is optional; rerunning reproduces the same arrays. | Hiram Chen |
| `src/02_baseline.ipynb` | Majority-class baseline. | Hiram Chen |
| `src/03_logistic_regression.ipynb` | Tunes C on validation, with and without `duration`; saves runs to `results/runs/`. | Braden Johnsen |
| `src/04_decision_tree.ipynb` | Tunes depth and leaf size, with and without `duration`; feature importances; saves runs to `results/runs/`. | Patrick Liong |
| `src/05_duration_ablation.ipynb` | Q2 on validation: PR-AUC inflation from `duration` for every saved model. | Braden Johnsen |
| `src/06_threshold_topk.ipynb` | Tunes the max-F1 threshold on validation, freezes it in `results/frozen_thresholds.json`, and reports top-10% precision, recall, and lift. | Braden Johnsen |
| `src/07_time_split.ipynb` | Q3 on validation: chronological 70/15/15 split, both models retuned; saves time-split runs. | Patrick Liong |
| `src/08_bootstrap_intervals.ipynb` | Bootstrap intervals on validation, single-model and paired. | Patrick Liong |
| `src/09_final_test_evaluation.ipynb` | One-time test evaluation of every frozen run; answers Q1 to Q3 with bootstrap intervals. | All members |
| `src/model_utils.py` | Shared loading, metrics, tuning, run storage, time split, and bootstrap helpers (see `src/README.md`). | All members |

`05`, `06`, and `08` only read the saved runs, and `09` reads the saved runs and frozen thresholds, so the numeric order is the dependency order. Outputs go to `results/` (tables, figures, runs); `results/README.md` collects them.

We reran `01` to `09` from the raw CSV in a clean copy of the repository. Every table and frozen threshold matched the committed versions to within 1e-7 (floating-point noise from the `lbfgs` solver).

**Test-set discipline.** Notebooks `03` to `08` use training and validation rows only. `09` checks that every saved model reproduces its saved validation scores, then scores each test set once with the frozen settings. Earlier versions of the notebooks inspected the test set; in the final pipeline every hyperparameter and threshold is selected on validation (`03`, `04`, `06`, `07`), and apart from the constant majority baseline in `02`, `09` is the only notebook that scores a model on test rows.

## Team Responsibilities

- **Hiram Chen:** Data pipeline, cleaning, splits, preprocessing fitted on training rows, majority baseline (`01`, `02`, `data/`).
- **Braden Johnsen:** Logistic regression, duration ablation, threshold and top-10% metrics (`03`, `05`, `06`).
- **Patrick Liong:** Repository setup, decision tree, time-split ablation, bootstrap intervals (`04`, `07`, `08`).
- **All Members:** Final test evaluation (`09`), shared helpers (`model_utils.py`), and the presentation.
- **Report writing:** Each member wrote the method and results text for their own notebooks; the abstract, introduction, related work, and conclusion were written jointly.

## Report

The final report is in `report/` (`main.tex`, `main.bib`, and the compiled `main.pdf`). It uses the CVPR author-kit style (`cvpr.sty`, camera-ready rather than review). The figures are read from `../results/figures/`, so keep `results/` next to `report/` when compiling, including on Overleaf. From the `report/` directory:

```bash
pdflatex main.tex
```

```bash
bibtex main
```

```bash
pdflatex main.tex
```

```bash
pdflatex main.tex
```

## Presentation

The slides from the in-class presentation are in `presentation/csci3345-final-presentation.pdf`.

## AI Disclosure

We used AI tools to help write documentation and README files, format code, and check code for bugs. All AI-generated content was reviewed and edited by the team, and we verified the code, analysis, and claims ourselves.
