# Training report - Depression Severity Prediction from Speech Signals

Generated: `2026-11-04T10:02:35+0530` (bundle) / recomputed by `scripts/analysis.py`.

## What was actually run

- Dataset: DAIC-WOZ sessions with local audio and PHQ-8 labels: **57** labeled (0 more audio files without labels).
- Official partitions: train **51**, held-out dev **6**.
- Final fit used the **training partition only** (51 participants). The dev partition was excluded from imputation, scaling, feature selection, model fitting and hyper-parameter search.
- Model: ElasticNet inside a median-impute + standardise pipeline, alpha=1.0, l1_ratio=0.5, seed 42, 209 features.

## Model selection (participant-grouped CV, training partition only)

| Fold | Test participants | Model MAE | Mean-baseline MAE |
|---|---|---|---|
| 1 | 11 | 4.504 | 5.116 |
| 2 | 10 | 3.192 | 4.671 |
| 3 | 10 | 3.399 | 3.700 |
| 4 | 10 | 4.060 | 4.500 |
| 5 | 10 | 2.408 | 4.010 |

- Mean CV MAE, model: **3.512**
- Mean CV MAE, mean baseline: **4.399**
- The model was better than the mean baseline in 5 of 5 folds.

## Held-out (dev) evaluation, n = 6

| Predictor | MAE | 95% bootstrap interval |
|---|---|---|
| ElasticNet (selected) | 6.611 | 2.23 - 11.61 |
| Mean baseline | 6.464 | 2.67 - 10.80 |
| Median baseline (median = 7.0) | 6.667 | 2.67 - 11.00 |

Difference (model - mean baseline): +0.147 PHQ-8 points, 95% interval -0.72 to +1.06.

- RMSE 8.978, R² -0.543 (negative R² means the model is worse than predicting the mean of this particular set), Pearson r -0.527.
- Screening accuracy at PHQ-8 >= 10 on the held-out set: 0.5, F1 0.0 (n = 6); ROC AUC not computable with one class in the predictions.

## Honest reading

- CV and held-out results disagree: yes (CV 3.51 vs baseline 4.40; held-out 6.61 vs 6.46).
- The held-out set has 6 participants. It cannot confirm or refute generalisation; it can only show that a good CV score does not transfer automatically.
- The 95% interval of the model-minus-baseline difference (-0.72 to +1.06) includes zero.
- A Wilcoxon signed-rank test on 5 CV folds gave p = 0.062 in the earlier experiment report; that is not significant, and 5 folds is too few for a stable test.
- Predictions are compressed toward the mean (out-of-fold regression slope 0.30), so severe cases are underestimated. All numbers describe a research prototype and are not a diagnosis.

Out-of-fold scatter: `artifacts/reports/oof_predicted_vs_true.svg`.
