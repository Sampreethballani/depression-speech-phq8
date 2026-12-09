# Depression Severity Prediction from Speech Signals

**B.Tech CSE end-semester major project report**

| | |
|---|---|
| Team | Sampreeth B (BL.SC.U4CSE24104), Charan B (BL.SC.U4CSE24105), Surya Suhaas D (BL.SC.U4CSE24111) |
| Guide | Bharath K.P |
| Department | CSE B, Amrita Vishwa Vidyapeetham |

> Research and education prototype. The system estimates a PHQ-8 questionnaire
> score from acoustic features of a recording. It is not a medical device and
> does not diagnose depression.

---

## 1. Abstract

Depression is commonly screened with the PHQ-8, an eight-item self-report
questionnaire whose total score runs from 0 to 24. Speech carries measurable
acoustic properties - spectral envelope, loudness dynamics, pitch behaviour and
pausing - that differ statistically between groups of speakers with different
symptom levels in interview corpora. This project builds a small, inspectable
pipeline that estimates the PHQ-8 total score from one recording of a clinical
interview, using 209 acoustic features computed with Librosa and an ElasticNet
regression model trained on 51 participants of the DAIC-WOZ corpus.

Model selection uses nested participant-grouped cross-validation on the training
partition only. The selected model reaches a cross-validated mean absolute error
(MAE) of 3.51 PHQ-8 points against 4.40 for a mean baseline, in five of five
folds. On six held-out participants the model reaches MAE 6.61 against 6.46 for
the same baseline, so the held-out result does **not** confirm the CV result.
The report states this disagreement plainly, gives bootstrap intervals for the
difference, and shows that predictions shrink toward the middle of the range, so
severe cases are underestimated. The deliverable is a documented research
prototype with a command-line interface, a Streamlit web application, a test
suite and a deployment configuration - not a screening tool.

## 2. Introduction

Speech-based health estimation is an active research area. Public interview
corpora such as DAIC-WOZ pair recorded clinical interviews with questionnaire
scores, which makes supervised regression possible. Two difficulties dominate
the engineering: the sample is small (tens to low hundreds of participants) and
the data are two-person interviews, so both the participant and the virtual
interviewer are in the signal.

This project deliberately chooses a small, explainable model over a large deep
network for three reasons: the sample size cannot support a large model, the
project must be defensible in an undergraduate viva, and an honest error
statement matters more than a headline number.

## 3. Problem statement

Given a single speech recording of an interview, estimate the participant's
PHQ-8 total score (a continuous value clipped to 0-24), report the corresponding
PHQ-8 severity band and the comparison with the common screening cut-off of 10,
and state the uncertainty of that estimate without implying a diagnosis.

## 4. Objectives

1. Build a reproducible pipeline from raw audio to a saved model.
2. Extract a fixed, named set of acoustic features that the model and the
   interface can both reason about.
3. Enforce participant-level splitting so that no speaker appears in two
   partitions.
4. Select a model with training-only cross-validation and evaluate once on held-
   out participants.
5. Report honest uncertainty: CV, held-out, baseline comparison, bootstrap
   intervals and known failure modes.
6. Ship a usable interface with clear limits, and prepare it for deployment.

## 5. Existing system vs proposed system

| Aspect | Typical existing approach | This project |
|---|---|---|
| Model | Deep networks or large ensembles on hundreds of sessions | ElasticNet on 209 hand-computed features |
| Selection | Tuned on all data or on the reported split | Nested participant-grouped CV on training only |
| Reporting | Single headline metric | CV, held-out, baselines, bootstrap intervals, known failures |
| Emotion | Emotion or mood labels often attached to severity | No emotion model at all; the PHQ-8 score is never used to infer mood |
| Reproducibility | Notebook-only | CLI, cached features, saved bundle, tests |

## 6. Dataset

DAIC-WOZ (Distress Analysis Interview Corpus - Wizard-of-Oz), USC ICT. Each
session is a semi-structured interview with a virtual interviewer, recorded at
16 kHz, with a PHQ-8 total score.

* Sessions with local audio and a valid label: **57**
* Official partitions used: train **51**, dev **6**
* Recording length: 164-1782 s, median 841 s
* The audio is licensed and is **not** distributed with this repository.
* Labels outside 0-24 are rejected and reported; the official test partition
  carries no scores, so its sessions are unlabeled here.

## 7. Requirements

* Python 3.12, NumPy, SciPy, pandas, librosa, soundfile, scikit-learn, joblib,
  Streamlit (runtime); pytest for tests.
* No GPU. Prediction on a 20-minute recording takes seconds on a laptop CPU.

## 8. Architecture

See `docs/ARCHITECTURE.md` for the Mermaid diagrams. Components:

| Module | Responsibility |
|---|---|
| `audio.py` | decode, mono, resample to 16 kHz, validate |
| `dataset.py` | label CSVs, audio discovery, manifest, validation report |
| `features.py` | 209 acoustic features, deterministic names and order |
| `build.py` | feature cache keyed by a config + file fingerprint |
| `splitting.py` | official partitions, participant-level leakage check |
| `train.py` | candidates, nested CV, one held-out evaluation, bundle |
| `predict.py` | inference, bands, duration policy |
| `tone.py` | descriptive acoustic table (no emotion) |
| `app/streamlit_app.py` | web interface |

## 9. Methodology

1. **Preprocessing**: decode to mono at 16 kHz; reject empty, corrupt, silent,
   too-short or non-finite signals; no filtering or enhancement.
2. **Feature extraction**: frame-level MFCCs, deltas, RMS, zero-crossing rate,
   spectral centroid/bandwidth/rolloff/flatness, pitch via YIN, and energy-based
   voice-activity measures; aggregate to a fixed vector.
3. **Splitting**: official DAIC-WOZ partitions; a leakage report raises if any
   participant appears in two partitions.
4. **Model selection**: six candidate pipelines, each with imputation, scaling
   and optional feature selection inside the pipeline. Selection score is nested
   group K-fold CV MAE on the training partition.
5. **Evaluation**: one evaluation of the selected model and of the mean and
   median baselines on the dev partition.
6. **Analysis**: bootstrap intervals at participant level, out-of-fold
   predicted-vs-true scatter, honest statement of disagreement.

## 10. Preprocessing details

| Step | Setting |
|---|---|
| Sample rate | 16 000 Hz |
| Channels | mono (stereo is averaged by the loader) |
| Silence threshold | -60 dBFS RMS |
| Minimum duration | 10 s (loader); 180 s enforced for scoring |
| Filtering | none |

## 11. Features (209)

| Family | Count |
|---|---|
| 20 MFCCs x 6 statistics | 120 |
| 20 MFCC deltas x 2 statistics | 40 |
| RMS, ZCR, centroid, bandwidth, rolloff, flatness x 6 statistics | 36 |
| Pitch x 6 statistics + voiced ratio | 7 |
| VAD (speech ratio, pause count, mean/max pause, pause ratio, peak rate) | 6 |
| **Total** | **209** |

Seconds-scaled measures (`vad_rate_per_sec`, pause ratio, speech ratio) are
duration-normalised by construction; `vad_pause_count` is not, which is why the
duration policy exists (see section 15).

## 12. Algorithms

* **ElasticNet** (selected): linear regression with L1 and L2 penalties; small,
  interpretable, stable on 51 samples with 209 correlated features.
* **Ridge**: L2-only comparison.
* **Random Forest**: non-linear reference; not selected.
* **Dummy mean baseline**: the honest floor any model must beat.
* **Pipeline**: median imputation (training statistics only), standardisation,
  optional 25-feature univariate filter (inside the CV folds).

## 13. Training and evaluation

| Stage | Detail |
|---|---|
| CV protocol | 5-fold participant-grouped KFold on 51 training participants; one fit per fold; MAE outside the fold |
| Hyper-parameters | ElasticNet alpha 1.0, l1_ratio 0.5 (from an inner grid) |
| Final fit | all 51 training participants; dev excluded from every step |
| Held-out | 6 dev participants, one evaluation |
| Seed | 42 |

## 14. Results and baseline comparison

| Evaluation | Model | Mean baseline | Median baseline |
|---|---|---|---|
| CV MAE (5 folds) | **3.51** | 4.40 | - |
| Held-out MAE (n = 6) | 6.61 | 6.46 | 6.67 |
| Held-out RMSE | 8.98 | - | - |
| Held-out R² | -0.54 | - | - |
| Held-out Pearson r | -0.53 | - | - |

Bootstrap 95% intervals (participants resampled, 2000 draws): model held-out MAE
2.23-11.61; mean baseline 2.67-10.80; difference model minus mean baseline
+0.15 (-0.72 to +1.06). The interval includes zero.

Screening at PHQ-8 >= 10 on the held-out set: accuracy 0.50, F1 0.00; ROC AUC is
not computable because the predictions contain one class only.

**Interpretation.** Cross-validation says the model is better than the baseline.
The six held-out participants say it is not. The held-out set is far too small
to decide between those readings, and the previous experiment's Wilcoxon test
(p = 0.062 on 5 folds) is not significant. The honest conclusion is that this
pipeline is a reproducible research artefact whose generalisation is unproven.

## 15. Application

The Streamlit app takes one upload, shows the estimate, the PHQ-8 band, the
threshold comparison, the typical held-out error with its sample size, a
descriptive vocal-tone table in plain English, and the disclaimer. It refuses
recordings under 180 s (the shortest training recording is 164 s) and warns for
recordings under 300 s. Uploaded audio is scored from a temporary file that is
deleted immediately; nothing is stored.

## 16. Testing

`python -m pytest -q` runs the suite. Tests use synthetic audio only - never
research audio and never fabricated depression labels. Covered: audio
validation (empty, corrupt, silent, too short, stereo, resampling), dataset and
label validation, feature determinism and dimension, splitting and leakage,
tone module with and without a reference, bundle contract, duration policy,
band boundaries, prediction integration, the app page in a headless Streamlit
run, and the metrics file's split integrity.

## 17. Limitations

1. 51 training and 6 held-out participants.
2. CV and held-out results disagree; held-out n = 6 cannot settle it.
3. Two-speaker interviews: the virtual interviewer's speech is part of the
   signal.
4. Duration mismatch between training interviews and short uploads, handled by
   policy rather than by new features.
5. Regression to the mean: severe cases are underestimated.
6. No emotion model, and no claim of one.
7. No clinical validation; the target is a questionnaire score, not a diagnosis.
8. Single corpus, English, one recording setup.

## 18. Future scope

1. Obtain the full labelled corpus and rebuild with the official 107/35 split;
   re-run selection and evaluation at that sample size.
2. Mask interviewer speech using the time-aligned transcripts (see
   `docs/INTERVIEWER_MASKING.md`) and compare under the same grouped CV.
3. Segment long interviews into fixed windows and aggregate predictions, so that
   short and long recordings are treated consistently.
4. Add calibrated uncertainty (prediction intervals) instead of one typical
   error.
5. External validation on a second, independent corpus before any claim about
   generalisation.

## 19. Conclusion

The project delivers a complete, reproducible acoustic pipeline that estimates a
PHQ-8 score, with participant-safe evaluation, a saved model, a tested web
interface and deployment configuration. Its measured performance is modest and
inconsistent: good in cross-validation, not better than a baseline on six
held-out participants. That result is reported as it stands, together with the
reasons severe cases are missed. No part of the system claims to diagnose
depression.

## 20. References

1. Gratch, J., Artstein, R., Lucas, G., et al. The Distress Analysis Interview
   Corpus (DAIC) and the AVEC 2017 depression challenge. (DAIC-WOZ corpus,
   USC Institute for Creative Technologies.)
2. Kroenke, K., Strine, T. W., Spitzer, R. L., Williams, J. B. W., Berry, J. T.,
   Mokdad, A. H. The PHQ-8 as a measure of current depression in the general
   population. *Journal of Affective Disorders*, 114(1-3), 2009.
3. McFee, B., Raffel, C., Liang, D., et al. librosa: Audio and music signal
   analysis in Python. *SciPy*, 2015.
4. Pedregosa, F., Varoquaux, G., Gramfort, A., et al. Scikit-learn: Machine
   learning in Python. *JMLR*, 12, 2011.
5. Varma, S., Simon, R. Bias in error estimation when using cross-validation for
   model selection. *BMC Bioinformatics*, 7:91, 2006.
6. Zou, H., Hastie, T. Regularization and variable selection via the elastic net.
   *JRSS-B*, 67(2), 2005.

_Citation details to be re-checked against the original publications before
submission; no reference above is invented, but page numbers and volumes should
be confirmed._
