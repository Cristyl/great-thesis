# Dry run, November 2026 (one seed)

First run of the whole grid on the local GPU (RTX 4060, 8 GB), **seed 42 only**:
indicative numbers, without a standard deviation.

- Datasets: `credit_g` (550 training rows) and `in_vehicle_coupon` (6 975), whole train set.
- 1 000 synthetic rows per run; metrics on the real test set, holdout rows as reference.
- Methods: GReaT with LoRA for 20 and 1 epochs, zero-shot, few-shot (5 examples),
  CTGAN / TVAE / CopulaGAN (SDV, 200 epochs).
- Limits: 1 h of training and 1 h of sampling per run. On `in_vehicle_coupon` the
  1B models stopped before 20 epochs: see the column `epochs done`.

| File | Content |
|---|---|
| `results_table.md`, `results_table.csv` | all runs, all metrics |
| `results_excel.tsv` | the same as plain numbers (tab-separated, decimal comma) |
| `results_excel_<dataset>_ml.tsv` | per dataset, with a row for the ML utility of the original data |
| `dcr_<dataset>.png` | DCR histograms, one panel per model and method, holdout as benchmark |

Produced by `scripts/summarize_results.py`.
