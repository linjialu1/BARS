# Experiment Results

Per-stream and aggregated results for Tables 2-8 and Appendices A, C, and F (`n = 8` paired streams per unit).

## Root Files

- `paper_tables_summary.json`: aggregated metrics for Table 2 (1D-CNN primary benchmarks), Table 3 (CfC primary benchmarks), Table 6 (storage and runtime), Table 7 (CWRU 10-condition diagnosis), and CWRU offline `Joint-CNN`.
- `bars_ridge_test_runs.csv`: per-run (`run = 1..8`) test metrics for `BARS`, `BARS (w/o bal.)`, `Rigid`, `Neural-Rigid`, `FeTrIL`, `BARS-Perm`, `Diag-Gauss`, `Diag-GNB`, and `Oracle-72D`.
- `unified_baselines_test_runs.csv`: per-run test metrics and persistent storage for `EWC`, `ER`, `PASS`, `DT2W`, `CMD-PCL`, and `FeCAM`.
- `joint_cnn_reference_runs.csv`: per-run offline `Joint-CNN` accuracies on all four benchmarks.
- `val_sensitivity.json`: one-factor-at-a-time validation sweep around `kappa = 5`, `clip = [0.33, 3.0]`, and `gamma = 3e-4` (Appendix C).

## Controlled Study (`controlled/`)

- `summary.csv`: eight-unit summary for `BARS`, `Shift`, and `Multi` (Table 5 and Appendix F).
- `performance.csv`: per-stream macro accuracy and forgetting for all 25 frozen-space configurations (Table 4 and Appendix A).
- `paired_scope.csv` and `validation_grid.csv`: validation grids and test results comparing fixed settings with per-unit validation tuning (Appendix C.1).
- `family.csv`: six-test primary family and exploratory Holm-adjusted Wilcoxon tests (Appendix A.1).
- `metrics.csv`, `cm.csv`, and `error_counts.csv`: stage-wise CWRU metrics, confusion matrices, and window-level error counts (Tables 7-8 and Appendix E).
- `search.csv` and `streams.csv`: hill-climbing search logs and per-stream `BARS`/`Shift`/`Multi` results (Appendix F).

Print Tables 2-8 and Appendix C summaries from these files:

```bash
python scripts/print_paper_tables.py
```
