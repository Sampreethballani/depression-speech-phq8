# Nested-CV model search - PHQ-8 from speech

- Generated: `2026-11-03T22:34:17+0530`
- Sessions with audio and labels: **57** (6 from the official dev split, the rest train)
- Participants: 57 (grouped folds, no leakage)
- Features: 209
- Target: mean 8.04, sd 5.78, range 0-23, 22 at/above 10
- CV: 5-fold outer / 3-fold inner, grouped by participant
- Runtime: 327.6 s

| Model | MAE (mean ± sd) | ΔMAE vs mean baseline | folds better | AUC (≥10) | RMSE | R² | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| elasticnet_select25 | 4.004 ± 0.844 | -0.672 | 5/5 | 0.753 | 5.145 | 0.193 | 0.062 |
| ridge_select25 | 4.051 ± 0.932 | -0.625 | 5/5 | 0.760 | 5.185 | 0.180 | 0.062 |
| ridge_select10 | 4.178 ± 0.858 | -0.498 | 5/5 | 0.709 | 5.292 | 0.146 | 0.062 |
| elasticnet | 4.295 ± 0.686 | -0.380 | 5/5 | 0.679 | 5.526 | 0.069 | 0.062 |
| extra_trees | 4.349 ± 0.795 | -0.327 | 4/5 | 0.661 | 5.513 | 0.073 | 0.125 |
| random_forest | 4.433 ± 0.878 | -0.242 | 4/5 | 0.645 | 5.540 | 0.065 | 0.312 |
| hist_gbm | 4.494 ± 0.503 | -0.182 | 3/5 | 0.670 | 5.646 | 0.028 | 0.312 |
| baseline_median | 4.548 ± 0.519 | -0.127 | 3/5 | n/a | 5.820 | -0.033 | 0.312 |
| ridge | 4.655 ± 0.781 | -0.021 | 2/5 | 0.629 | 6.039 | -0.112 | 1.000 |
| baseline_mean | 4.676 ± 0.546 | +0.000 | 0/5 | 0.465 | 5.833 | -0.037 | 1.000 |

Positive ΔMAE means the model is *worse* than predicting the mean.
A model is only worth shipping if it beats the baseline on a majority of
outer folds and the paired difference is not explainable by fold noise.
