# Depression Severity Prediction from Speech Signals

A research/education prototype that estimates a **PHQ-8 depression-severity
score (0–24)** from one speech recording. It extracts **209 acoustic features**
with Librosa and runs a small, inspectable regression model trained on the
**DAIC-WOZ** interview corpus (USC ICT). It ships as a command-line tool and a
**Streamlit** web app.

> **Not a medical device. Not a diagnosis.**
> The output is a questionnaire-score estimate from voice acoustics. It carries
> a large error, it is not clinically validated, and it must never be used to
> make a decision about a person's health. If someone is struggling, contact a
> qualified health professional or a local support line.

Live demo: _link to be added after the Render deployment (see
`DEPLOY_RENDER.md`)._

---

## 1. What this project does

1. **Reads** one recording (WAV/FLAC/OGG/MP3), converts it to 16 kHz mono.
2. **Extracts** 209 fixed-length acoustic features (spectral, energy, pitch,
   pause/timing statistics).
3. **Predicts** a PHQ-8 total score with a saved scikit-learn pipeline.
4. **Reports** the estimate, the PHQ-8 severity band, the comparison with the
   screening cut-off (≥ 10), the typical held-out error, a descriptive
   vocal-tone table in plain English, and the disclaimer.

There is **no emotion recognition** in this project. Emotion labels are out of
scope: no validated speech-emotion model exists in this build, and no emotion
label is derived from the PHQ-8 score.

## 2. Dataset (DAIC-WOZ) and access

| Item | Value |
|---|---|
| Corpus | DAIC-WOZ, Distress Analysis Interview Corpus - Wizard-of-Oz (USC ICT) |
| Label | PHQ-8 total score, 0–24 |
| Audio used here | **57** sessions with local audio and a valid label |
| Official partitions | train **51**, held-out dev **6** |
| Sampling rate | 16 kHz mono |
| Recording length | 164–1782 s, median 841 s |

**The corpus audio is licensed and is not part of this repository.** You must
obtain it from USC ICT under its data-use agreement. Point the code at your
copy with the environment variable `DEPRESSION_DATASET_ROOT` (do not commit an
absolute path):

```bash
export DEPRESSION_DATASET_ROOT="/path/to/daic_woz"      # Linux / macOS
set DEPRESSION_DATASET_ROOT=D:\depression-speech\data\daic_woz   # Windows cmd
```

## 3. Pipeline

```
audio file
  └─ audio.py        decode, mono, 16 kHz, validate (silent / too short / corrupt)
      └─ features.py 209 acoustic features (fixed names and order)
          └─ predict.py  saved pipeline: median impute → standardise → ElasticNet
              └─ clip to 0–24 → PHQ-8 band → result screen (estimate, band,
                 threshold, typical error, tone table, disclaimer)
```

Training path: `dataset.py` (labels + audio manifest) → `splitting.py`
(participant-level partitions, leakage check) → `build.py` (fingerprinted
feature cache) → `train.py` (candidate models, participant-grouped CV, one
held-out evaluation) → `artifacts/model_bundle.joblib`.

## 4. The 209 features

| Family | Count | Meaning |
|---|---|---|
| MFCC 1–20 × 6 statistics (mean, std, median, IQR, min, max) | 120 | Vocal-tract / spectral-envelope shape |
| MFCC delta 1–20 × 2 statistics (mean, std) | 40 | Frame-to-frame change of the envelope |
| RMS, zero-crossing rate, spectral centroid, bandwidth, rolloff, flatness × 6 statistics | 36 | Loudness, noisiness, brightness, tonality |
| Pitch (F0) × 6 statistics + voiced-frame ratio | 7 | Prosody level and variability |
| VAD: speech ratio, pause count, mean pause, max pause, pause ratio, peak rate | 6 | Speech/pause timing |
| **Total** | **209** | |

## 5. Model selection protocol

* Candidates: mean baseline, Ridge, ElasticNet, Random Forest, and two
  variants with a 25-feature univariate filter **inside** the pipeline.
* Selection score: **nested participant-grouped CV on the training partition
  only** (5 folds). Imputation, scaling and feature selection live inside the
  pipeline, so they are refitted on every training fold.
* The dev partition is used **once**, after selection, for a single held-out
  evaluation. It is never used for imputation, scaling, feature selection,
  tuning or model choice.
* No participant appears in two partitions; `splitting.py` raises on overlap
  and a test checks it.

Selected model: `ElasticNet(alpha=1.0, l1_ratio=0.5)` after median imputation
and standardisation. Seed 42.

## 6. Real results (from `artifacts/reports/metrics.json`)

| Evaluation | Result |
|---|---|
| CV MAE, model (51 training participants, 5 folds) | **3.51** |
| CV MAE, mean baseline | 4.40 |
| CV: model better than baseline | 5 of 5 folds |
| Held-out MAE, model (n = 6) | **6.61** |
| Held-out MAE, mean baseline (n = 6) | 6.46 |
| Held-out MAE, median baseline (n = 6) | 6.67 |
| Held-out RMSE / R² / Pearson r | 8.98 / −0.54 / −0.53 |
| Screening at PHQ-8 ≥ 10, held-out (n = 6) | accuracy 0.50, F1 0.00, ROC AUC not computable |

**Read these honestly.**

* The model beats the mean baseline in cross-validation but **not** on the
  six held-out participants: the difference is +0.15 PHQ-8 points with a 95%
  bootstrap interval of −0.72 to +1.06, which includes zero.
* Held-out n = 6 cannot confirm or refute generalisation.
* Predictions shrink toward the middle of the range (out-of-fold regression
  slope 0.30), so **severe cases are underestimated**. In the held-out set the
  most severe case (true score in the 20–24 band) was estimated at 6.5.
* A Wilcoxon signed-rank test on 5 CV folds gave p = 0.062 in the earlier
  experiments - not significant, and 5 folds is too few for a stable test.

Recompute all of this (no retraining needed, uses the cached features):

```bash
python scripts/analysis.py
```

It rewrites `artifacts/reports/metrics.json`, `metrics.md` and the
out-of-fold scatter `oof_predicted_vs_true.svg`.

## 7. Duration policy

The model was trained on interview-length recordings (164–1782 s). Count-type
features grow with length, and the pace/speech-ratio measures keep changing up
to about five minutes (measured in `artifacts/reports/duration_sensitivity.json`:
pause count 1 at 10 s vs 531 at 1221 s). Therefore:

* recordings **shorter than 180 s are refused** with a clear message
  (180 s is just above the shortest training recording, 164 s);
* recordings between 180 s and 300 s are scored with a visible warning that the
  clip is shorter than the training data.

## 8. Limitations

1. Small sample: 51 training participants, 6 held-out participants.
2. CV and held-out results disagree; the held-out set is too small to settle it.
3. Two-speaker audio: DAIC-WOZ sessions contain the virtual interviewer as well
   as the participant. No speaker separation is applied, so interviewer speech
   is part of the signal (see `docs/INTERVIEWER_MASKING.md`).
4. Duration mismatch between training interviews and short uploads (handled by
   the policy above, not by new features).
5. Severe cases are underestimated (regression to the mean).
6. No emotion model, and no claim of one.
7. No clinical validation of any kind.
8. Population: English-language DAIC-WOZ interviews; other languages,
   microphones and populations are untested.

## 9. Repository layout

```
config/config.json            paths and parameters (relative, deployable)
depression_speech/
    config.py                 config loading + DEPRESSION_DATASET_ROOT override
    audio.py                  decode, mono, resample, validate
    dataset.py                label CSVs, audio discovery, manifest
    features.py               209 acoustic features
    build.py                  feature cache (fingerprinted)
    splitting.py              participant-level splits + leakage check
    train.py                  selection, evaluation, bundle persistence
    predict.py                inference, bands, duration policy
    tone.py                   descriptive acoustic table (no emotion)
app/streamlit_app.py          web app (Render entry point)
scripts/analysis.py           canonical metrics, bootstrap intervals, OOF scatter
tests/                        pytest suite (synthetic audio only)
artifacts/model_bundle.joblib committed model bundle (weights + statistics only)
artifacts/reports/            metrics.json, metrics.md, reports
docs/                         project report, viva Q&A, decisions
deck/                         presentation (HTML + PPTX)
render.yaml                   Render blueprint
DEPLOY_RENDER.md              click-by-click deployment steps
```

## 10. Setup

Requires **Python 3.12** (see `.python-version`).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt          # app + inference only
pip install -r requirements-dev.txt      # adds pytest, tqdm, python-pptx
```

## 11. Commands

```bash
python -m depression_speech inspect      # dataset inventory and label stats
python -m depression_speech build        # extract features (cached)
python -m depression_speech train        # train, evaluate, save the bundle
python -m depression_speech predict -a recording.wav

python scripts/analysis.py               # canonical metrics + bootstrap CIs
streamlit run app/streamlit_app.py       # local web app
python -m pytest -q                      # test suite
```

## 12. Privacy and security

* Uploaded audio is written to a temporary file, scored, and deleted in a
  `finally` block. It is never stored, logged or sent anywhere.
* Uploads are capped at 50 MB and must decode as audio of at least 180 s.
* The model bundle contains imputer statistics and model weights only: no
  audio, no transcripts, no participant-level scores.
* Do not commit DAIC-WOZ audio. `data/`, `*.wav`, `*.zip` and the feature cache
  are git-ignored.

## 13. Responsible use

This code is for coursework, demonstration and method study. It must not be
used for triage, screening, diagnosis, monitoring or any decision about a
person. Reporting a number on this page to a person as a finding would be a
misuse of the tool.

## 14. Deployment

See `DEPLOY_RENDER.md`. The service starts with:

```bash
streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port $PORT \
  --server.headless true --server.maxUploadSize 50 --browser.gatherUsageStats false
```

Health endpoint: `/_stcore/health`.

## 15. Documentation

| File | Content |
|---|---|
| `docs/PROJECT_REPORT.md` | full project report (abstract → references) |
| `docs/VIVA_QA.md` | 20+ viva questions with accurate answers |
| `docs/ARCHITECTURE.md` | Mermaid diagrams: architecture and data flow |
| `docs/INTERVIEWER_MASKING.md` | interviewer-speech limitation and experiment |
| `docs/MODEL_DECISIONS.md` | model, data and policy decisions with reasons |
| `artifacts/reports/metrics.md` | generated metrics report |

Files marked **SUPERSEDED**: `presentation.md`, `presentation.html`,
`presentation.pdf-ready.html`, `docs/PRESENTATION.md`. They contain old numbers
and are kept only for history.
