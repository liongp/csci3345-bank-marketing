# Shared helpers for the modeling notebooks.
#
# Sections:
#   1. Loading the frozen random split
#   2. Preprocessing definitions (mirror 01_data_pipeline.ipynb)
#   3. Metrics: ranking, fixed threshold, tuned threshold, top-k%
#   4. Validation tuning (used by logistic regression and the decision tree)
#   5. Saving / loading fitted runs so later notebooks can compare models
#   6. Time split and bootstrap intervals

from pathlib import Path
import math
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# 1. Loading the frozen random split
# ---------------------------------------------------------------------------

def load_random_split(path, include_duration=False):
    """Load the pipeline's already-preprocessed random split."""
    suffix = "with" if include_duration else "no"
    with np.load(path, allow_pickle=False) as data:
        return {
            split: (data[f"X_{split}_{suffix}"], data[f"y_{split}"])
            for split in ("train", "val", "test")
        }


def validate_splits(splits, names=("train", "val", "test")):
    """Check that the prepared splits can be compared with the same model."""
    n_features = None
    for name in names:
        X, y = splits[name]
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
            raise ValueError(
                f"{name}: expected a 2D feature matrix and one label per row"
            )
        if set(np.unique(y)) != {0, 1}:
            raise ValueError(f"{name}: both classes (0 and 1) are required for ROC-AUC")
        if n_features is None:
            n_features = X.shape[1]
        elif X.shape[1] != n_features:
            raise ValueError(
                f"{name}: feature columns do not match the training matrix"
            )


# ---------------------------------------------------------------------------
# 2. Preprocessing definitions (same choices as 01_data_pipeline.ipynb)
# ---------------------------------------------------------------------------

CATEGORICAL = [
    "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "poutcome",
]
NUMERIC_BASE = [
    "age", "campaign", "pdays", "previous",
    "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed",
    "pdays_never_contacted",
]
DURATION_COL = ["duration"]


def load_clean_frame(csv_path):
    """Raw CSV -> deduplicated frame in the original (chronological) row order.

    Returns (X, y) where X holds every feature column including duration.
    """
    df = pd.read_csv(csv_path, sep=";").drop_duplicates().reset_index(drop=True)
    df["pdays_never_contacted"] = (df["pdays"] == 999).astype(int)
    y = (df["y"] == "yes").astype(int)
    return df[CATEGORICAL + NUMERIC_BASE + DURATION_COL], y


def feature_columns(include_duration):
    return CATEGORICAL + NUMERIC_BASE + (DURATION_COL if include_duration else [])


def make_preprocessor(include_duration):
    numeric = NUMERIC_BASE + (DURATION_COL if include_duration else [])
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
            ("num", StandardScaler(), numeric),
        ],
        remainder="drop",
    )


def random_split_feature_names(csv_path, arrays_path, include_duration=False):
    """Column names for the saved random-split matrices.

    The pickled preprocessors in data/processed/ were written with an older
    scikit-learn and do not load under 1.9, so this refits the identical
    preprocessor on the identical training rows and checks the result matches
    the saved matrix before returning names.
    """
    X, y = load_clean_frame(csv_path)
    X_trainval, _, y_trainval, _ = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=RANDOM_STATE
    )
    X_train, _, _, _ = train_test_split(
        X_trainval, y_trainval, test_size=0.15 / 0.85,
        stratify=y_trainval, random_state=RANDOM_STATE,
    )
    prep = make_preprocessor(include_duration)
    rebuilt = prep.fit_transform(X_train[feature_columns(include_duration)])
    saved = load_random_split(arrays_path, include_duration)["train"][0]
    if rebuilt.shape != saved.shape or not np.allclose(rebuilt, saved):
        raise RuntimeError("Rebuilt training matrix does not match data/processed/arrays.npz")
    return [name.split("__", 1)[1] for name in prep.get_feature_names_out()]


# ---------------------------------------------------------------------------
# 3. Metrics
# ---------------------------------------------------------------------------

def positive_scores(model, X):
    """Predicted probability of the positive class (y = 1)."""
    positive_index = np.flatnonzero(model.classes_ == 1).item()
    return model.predict_proba(X)[:, positive_index]


def score_metrics(y, scores, threshold=0.5):
    """Ranking metrics plus classification metrics at one threshold."""
    y = np.asarray(y)
    scores = np.asarray(scores)
    predictions = (scores >= threshold).astype(int)
    return {
        "n": len(y),
        "positive_rate": float(np.mean(y)),
        "average_precision": average_precision_score(y, scores),
        "roc_auc": roc_auc_score(y, scores),
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
    }


def evaluate(model, X, y, threshold=0.5):
    """Return ranking and threshold-based metrics for the positive class."""
    return score_metrics(y, positive_scores(model, X), threshold)


def threshold_metrics(y, scores, threshold):
    """Confusion counts and precision/recall/F1 when flagging scores >= threshold."""
    y = np.asarray(y).astype(int)
    flagged = np.asarray(scores) >= threshold
    tp = int(np.sum(flagged & (y == 1)))
    fp = int(np.sum(flagged & (y == 0)))
    fn = int(np.sum(~flagged & (y == 1)))
    tn = int(np.sum(~flagged & (y == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(threshold),
        "flagged_rate": float(flagged.mean()),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def choose_threshold(y, scores):
    """Threshold that maximizes F1 on the given (validation) labels and scores.

    Candidate thresholds are the distinct scores, so "flag scores >= t" matches
    precision_recall_curve. Ties go to the higher threshold (fewer calls).
    """
    precision, recall, thresholds = precision_recall_curve(y, scores)
    precision, recall = precision[:-1], recall[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    best = np.flatnonzero(f1 == f1.max()).max()
    return float(thresholds[best])


def top_fraction_metrics(y, scores, fraction=0.10):
    """Precision, recall, and lift among the top `fraction` of scored clients.

    k = ceil(fraction * n). Clients are ranked by score; ties at the cutoff are
    broken by row order (stable sort), so a constant scorer behaves like a
    random ranking. Lift = precision@k / base rate.
    """
    y = np.asarray(y).astype(int)
    scores = np.asarray(scores)
    n = len(y)
    k = max(1, math.ceil(fraction * n))
    order = np.argsort(-scores, kind="stable")
    hits = int(y[order[:k]].sum())
    base_rate = y.mean()
    precision = hits / k
    return {
        "fraction": fraction,
        "k": k,
        "hits": hits,
        "precision_at_k": precision,
        "recall_at_k": hits / y.sum(),
        "lift_at_k": precision / base_rate,
        "score_cutoff": float(scores[order[k - 1]]),
    }


def gains_curve(y, scores):
    """Cumulative recall as a function of the fraction of clients contacted."""
    y = np.asarray(y).astype(int)
    order = np.argsort(-np.asarray(scores), kind="stable")
    contacted = np.arange(1, len(y) + 1) / len(y)
    recall = np.cumsum(y[order]) / y.sum()
    return np.concatenate([[0.0], contacted]), np.concatenate([[0.0], recall])


# ---------------------------------------------------------------------------
# 4. Validation tuning
# ---------------------------------------------------------------------------

LOGREG_C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


def make_logreg(C, random_state=RANDOM_STATE):
    """L2-regularized logistic regression used throughout the project."""
    return LogisticRegression(C=C, solver="lbfgs", max_iter=5000, random_state=random_state)

depths = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]
leaf_sizes = [100, 50, 20, 10, 5]

TREE_GRID = []

for d in depths:
    for m in leaf_sizes:
        TREE_GRID.append({
            "max_depth": d,
            "min_samples_leaf": m
        })


def make_tree(max_depth, min_samples_leaf):
    return DecisionTreeClassifier(
        criterion="entropy",
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=RANDOM_STATE
    )


def tune_on_validation(make_model, param_grid, train, val,
                       selection_metric="average_precision", threshold=0.5):
    """Fit one model per parameter setting on `train`, pick the best on `val`.

    make_model : callable(**params) -> unfitted estimator with predict_proba
    param_grid : list of dicts, ordered from simplest to most complex.
                 Ties on the selection metric go to the earlier (simpler) setting.
    train, val : (X, y) tuples. The test split is never touched here.

    Returns (selected_model, selected_params, table), where `table` has one row
    per setting with training and validation metrics. The selected model is
    not refit on validation rows.
    """
    if selection_metric not in ("average_precision", "roc_auc"):
        raise ValueError("selection_metric must be average_precision or roc_auc")
    X_train, y_train = train
    X_val, y_val = val

    models, rows = [], []
    for order, params in enumerate(param_grid):
        model = make_model(**params)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(X_train, y_train)
        train_scores = positive_scores(model, X_train)
        val_metrics = score_metrics(y_val, positive_scores(model, X_val), threshold)
        models.append(model)
        rows.append({
            "grid_order": order,
            **params,
            "train_average_precision": average_precision_score(y_train, train_scores),
            "train_roc_auc": roc_auc_score(y_train, train_scores),
            **{f"val_{k}": v for k, v in val_metrics.items() if k not in ("n", "positive_rate")},
        })

    table = pd.DataFrame(rows)
    best = table.sort_values([f"val_{selection_metric}", "grid_order"],
                             ascending=[False, True]).iloc[0]
    best_order = int(best["grid_order"])
    table["selected"] = table["grid_order"] == best_order
    return models[best_order], dict(param_grid[best_order]), table.drop(columns="grid_order")


# ---------------------------------------------------------------------------
# 5. Saving / loading fitted runs
# ---------------------------------------------------------------------------
# One file per (model, split scheme, feature set), e.g.
#   results/runs/logreg_random_no_duration.joblib
# Each holds the fitted model, its selected params, and its validation scores,
# so the ablation and threshold notebooks never refit or touch the test set.

def run_name(model, split_scheme, include_duration):
    return f"{model}_{split_scheme}_{'with' if include_duration else 'no'}_duration"


def save_run(directory, *, model_key, model_label, split_scheme, include_duration,
             model, params, val_scores, y_val):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = run_name(model_key, split_scheme, include_duration)
    joblib.dump({
        "name": name,
        "model_key": model_key,
        "model_label": model_label,
        "split_scheme": split_scheme,
        "include_duration": bool(include_duration),
        "features": "with duration" if include_duration else "without duration",
        "params": dict(params),
        "model": model,
        "val_scores": np.asarray(val_scores, dtype=float),
        "y_val": np.asarray(y_val, dtype=int),
    }, directory / f"{name}.joblib")
    return directory / f"{name}.joblib"


def load_runs(directory, split_scheme=None):
    """Load saved runs, optionally filtered to one split scheme. Sorted by name."""
    runs = [joblib.load(p) for p in sorted(Path(directory).glob("*.joblib"))]
    if split_scheme is not None:
        runs = [r for r in runs if r["split_scheme"] == split_scheme]
    return runs


# ---------------------------------------------------------------------------
# 6. Time split and bootstrap intervals
# ---------------------------------------------------------------------------

def make_time_split(csv_path, include_duration=False,
                    fractions=(0.70, 0.15, 0.15)):
    """Chronological train/validation/test split (Q3).

    The CSV rows are in date order (May 2008 to November 2010), so the first
    70% of the deduplicated rows train, the next 15% validate, and the last
    15% test. Nothing is shuffled. A fresh preprocessor (same columns and
    encoders as the random split) is fitted on the time-train block only.

    Returns {"train": (X, y), "val": (X, y), "test": (X, y)} with numpy arrays,
    the same shape of dict as `load_random_split`.
    """

    X, y = load_clean_frame(csv_path)

    n = len(y)
    train_end = int(n * fractions[0])
    val_end = int(n * (fractions[0] + fractions[1]))

    columns = feature_columns(include_duration)

    X_train = X[columns].iloc[:train_end]
    X_val = X[columns].iloc[train_end:val_end]
    X_test = X[columns].iloc[val_end:]

    y_train = y.iloc[:train_end].to_numpy()
    y_val = y.iloc[train_end:val_end].to_numpy()
    y_test = y.iloc[val_end:].to_numpy()

    prep = make_preprocessor(include_duration)

    X_train = prep.fit_transform(X_train)
    X_val = prep.transform(X_val)
    X_test = prep.transform(X_test)

    return {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test)
    }


def bootstrap_ci(y, scores, metric_fn, n_boot=1000,
                 alpha=0.05, random_state=RANDOM_STATE,
                 stratified=True):
    """Percentile bootstrap interval for metric_fn(y, scores).

    y          : 0/1 labels, shape (n,)
    scores     : shape (n,) for one model, or (n, m) for m models scored on the
                 same rows. Rows are resampled together, so with a 2D `scores`
                 and a metric_fn that returns a difference between columns the
                 interval is *paired*.
    metric_fn  : callable(y, scores) -> float
    stratified : resample positives and negatives separately, so every draw
                 keeps the original class counts (and base rate). This keeps
                 PR-AUC comparable across draws and guarantees both classes.

    Returns {"estimate", "low", "high", "n_boot"}; `estimate` is the metric on
    the original rows and (low, high) is the central 1 - alpha interval.
    """

    y = np.asarray(y)
    scores = np.asarray(scores)

    rng = np.random.RandomState(random_state)

    boot_scores = []

    positive = np.where(y == 1)[0]
    negative = np.where(y == 0)[0]

    for i in range(n_boot):

        if stratified:
            pos_idx = rng.choice(
                positive, len(positive), replace=True
            )

            neg_idx = rng.choice(
                negative, len(negative), replace=True
            )

            idx = np.concatenate((pos_idx, neg_idx))
            rng.shuffle(idx)

        else:
            idx = rng.choice(
                len(y), len(y), replace=True
            )

        value = metric_fn(y[idx], scores[idx])
        boot_scores.append(value)

    return {
        "estimate": metric_fn(y, scores),
        "low": np.percentile(boot_scores, 100 * alpha / 2),
        "high": np.percentile(boot_scores, 100 * (1 - alpha / 2)),
        "n_boot": n_boot
    }


def bootstrap_ci_independent(first, second, metric_fn, n_boot=1000,
                             alpha=0.05, random_state=RANDOM_STATE,
                             stratified=True):
    """Bootstrap interval for metric(first) - metric(second) on different rows.

    first, second : (y, scores) pairs evaluated on *different* row sets (e.g.
                    the random-split test set and the chronological test
                    block), so they cannot be paired. Each draw resamples the
                    two sets independently, with the same stratification rule
                    as `bootstrap_ci`.

    Returns {"estimate", "low", "high", "n_boot"} for the difference.
    """
    rng = np.random.RandomState(random_state)

    def draw(y):
        if stratified:
            pos = np.flatnonzero(y == 1)
            neg = np.flatnonzero(y == 0)
            return np.concatenate((rng.choice(pos, len(pos), replace=True),
                                   rng.choice(neg, len(neg), replace=True)))
        return rng.choice(len(y), len(y), replace=True)

    (y1, s1), (y2, s2) = [(np.asarray(y), np.asarray(s)) for y, s in (first, second)]
    diffs = []
    for _ in range(n_boot):
        i, j = draw(y1), draw(y2)
        diffs.append(metric_fn(y1[i], s1[i]) - metric_fn(y2[j], s2[j]))
    return {
        "estimate": metric_fn(y1, s1) - metric_fn(y2, s2),
        "low": np.percentile(diffs, 100 * alpha / 2),
        "high": np.percentile(diffs, 100 * (1 - alpha / 2)),
        "n_boot": n_boot,
    }
