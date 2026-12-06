Notebooks run in numeric order; see the table in the top-level `README.md`.

`model_utils.py` is shared by every modeling notebook:

- Loading: `load_random_split`, `validate_splits`, `load_clean_frame`, `make_preprocessor`, `random_split_feature_names`
- Metrics: `score_metrics` / `evaluate` (ranking metrics plus a fixed threshold), `threshold_metrics`, `choose_threshold` (max F1), `top_fraction_metrics` (top-k% precision, recall, lift), `gains_curve`
- Tuning: `tune_on_validation` (any model and grid; ties go to the simpler setting), `make_logreg` / `LOGREG_C_GRID`, `make_tree` / `TREE_GRID`
- Runs: `save_run` / `load_runs`. Each selected model and its validation scores go to `results/runs/<model>_<split>_<with|no>_duration.joblib`, which is how `05`, `06`, `08`, and `09` see every model without refitting.
- Time split and intervals: `make_time_split` (chronological 70/15/15, preprocessor fitted on the earliest block), `bootstrap_ci` (stratified percentile bootstrap; pass a 2D score matrix for paired differences), `bootstrap_ci_independent` (difference between two metrics computed on different row sets, used for random-vs-time).
