Notebooks run in numeric order; see the table in the top-level `README.md`.

`model_utils.py` is shared by every modeling notebook:

- Loading: `load_random_split`, `validate_splits`, `load_clean_frame`, `make_preprocessor`, `random_split_feature_names`
- Metrics: `score_metrics` / `evaluate` (ranking metrics plus a fixed threshold), `threshold_metrics`, `choose_threshold` (max F1), `top_fraction_metrics` (top-k% precision, recall, lift), `gains_curve`
- Tuning: `tune_on_validation` (any model and grid; ties go to the simpler setting), `make_logreg`, `LOGREG_C_GRID`
- Runs: `save_run` / `load_runs`. Each selected model and its validation scores go to `results/runs/<model>_<split>_<with|no>_duration.joblib`, which is how `05`, `06`, and `09` see every model without refitting.
- TODO: `make_time_split`, `bootstrap_ci`. The docstrings describe the intended contracts.

The pickled preprocessors in `data/processed/` were saved with scikit-learn 1.6 and do not load under 1.9.1 (the pinned version). `random_split_feature_names` refits the identical preprocessor on the identical training rows and checks it against `arrays.npz`, so nothing depends on those pickles.
