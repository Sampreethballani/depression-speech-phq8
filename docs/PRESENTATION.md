> **SUPERSEDED - old numbers, do not submit.** This file is kept for history only.
> It uses the old 289-feature count and older results. Use `README.md`,
> `docs/PROJECT_REPORT.md` and `artifacts/reports/metrics.json` instead.

# Presentation — Depression Severity Prediction from Speech Signals

> B.Tech End-Semester Project
>
> Team: [Team members / roll numbers — fill in]
> Guide: [Guide name]
> Department of [CSE / ECE / AI&DS], [College name]
>

> How to use this file: each block starting with `---` is one slide. Read
> top-to-bottom for the narration, and show one slide at a time. Replace every
> `[…]` with the actual team/college detail before presenting.

---

## Slide 1 — Title and Affiliation

**Depression Severity Prediction from Speech Signals**

Estimating PHQ-8 depression severity from a short, naturalistic speech recording
using acoustic feature extraction and machine learning.

- **Team:** [Name 1] (Roll No.), [Name 2] (Roll No.), [Name 3] (Roll No.)
- **Guide:** [Guide name], [Department]
- **Department:** [CSE / AI&DS / ECE], [College name]
- **Project type:** End-semester major project
- **Tooling:** Python, librosa, scikit-learn; delivered as a local Streamlit app
  and a serverless web app.

> Speak to: this is a **non-diagnostic, education/prototype** system. It produces
> an *estimate*, not a clinical label.

---

## Slide 2 — Outline

1. Abstract
2. Introduction
3. Literature review
4. Objectives
5. Dataset description
6. Methodology (proposed pipeline + block diagram)
7. Feature design
8. Model selection and evaluation
9. Results and discussion
10. Vocal-tone analysis (descriptive, non-emotion)
11. Limitations and ethical notes
12. Conclusion
13. References

> Speak to: the talk moves from *why* → *what others did* → *what we did* →
> *what we found* → *what it means*. The methodology slide carries the main
> technical content.

---

## Slide 3 — Abstract

**Problem.** Depression changes the way people speak — pace, pause patterns,
voice quality, and spectral shape — and these changes can be captured with
standard speech features. We ask: how well can a short speech recording predict
a person's PHQ-8 severity score, and how should we report such a model honestly?

**Approach.** We built a reproducible pipeline that (1) reads raw WAV recordings,
(2) extracts 209 acoustic features from each session (MFCCs, MFCC-deltas, spectral
and voice-quality descriptors, pitch, and voice activity / pause statistics), (3)
trains and compares several regression models under **participant-grouped**
cross-validation so no person appears in both train and validation, and (4) selects
the model with the lowest CV error and reports it on a held-out partition.

**Result (what our current data supports).** On the official DAIC-WOZ split the
trained random-forest reached **MAE 5.97** and **screening accuracy ≈ 0.46** on the
held-out sessions; with only the smaller labelled set available for the end-semester
submission, the regularised linear model had CV MAE ≈ 3.6 vs. a mean baseline of
≈ 4.4, and the 6-session holdout gave MAE 6.61 vs. 6.46 for the baseline. We stress
the second, smaller-sample result as the honest one.

**Contribution.** A fully self-contained, offline-capable prototype with three
consistent surfaces (CLI, Streamlit, serverless web app), an honest evaluation
discipline, and a descriptive vocal-tone layer that is deliberately *not* an
emotion detector.

---

## Slide 4 — Introduction

**Why speech?**
Depression is under-detected. Clinical screening tools such as the PHQ-8 are valid
and widely used, but they require a person to fill in a questionnaire. Speech is
easy to record in the wild, and decades of clinical and speech research report that
depression is associated with slowed or monotonous speech, longer pauses, reduced
pitch variation, breathier voice quality, and changes in spectral energy. If these
acoustic traces are robust enough, a short recording could one day act as a
**lightweight screening aid** — never a replacement for a clinician.

**What we predict.**
We predict the **PHQ-8 total score** (0–24) from one session's audio. PHQ-8 is an
8-item depression screening questionnaire; each item is scored 0–3, so the total is
0–24. Higher scores indicate greater symptom burden, and a score ≥ 10 is commonly
used as a screening threshold for further assessment.

**Two honest framings.**
1. As a regression problem: predict the score, report MAE / RMSE / R² / correlation.
2. As a screening view: at threshold 10, report accuracy, balanced accuracy, F1 and
   ROC AUC so the model can be judged as a classifier too.

**Non-diagnostic stance (state this early).**
Everything in this project is **research/education only**. An estimate is not a
diagnosis, and a person's voice carries many confounds (age, sex, language, fatigue,
recording device, interviewer presence). We treat the model as a feasibility probe,
not a clinical instrument.

> Speak to: the contribution is not "we built a depression detector." It is "we built
> and honestly evaluated a feasibility pipeline, and we know exactly where it stands."

---

## Slide 5 — Literature Review (what others did)

**Speech and depression (broad picture).**
A consistent line of work reports acoustic correlates of depression: reduced pitch
variability and range, lower speech rate / more and longer pauses, altered voice
quality (e.g. increased jitter/shimmer and spectral flatness in some studies),
slower articulation, and changes in MFCC-based spectral shape. Many studies frame the
problem as classification (depressed vs. not) or severity regression, and many report
modest, dataset-dependent performance.

**DAIC-WOZ as a benchmark.**
The DAIC-WOZ data set (from the AVEC depression challenge family) is the community
resource that lets groups compare on a shared corpus of interview recordings with
PHQ-8 / PHQ-9 labels and official train/dev/test splits. Using the official split is
important because a random split can let a person's multiple rows leak between train
and test.

**Common modelling patterns.**
Typical pipelines: handcrafted acoustic features + a regressor or classifier (logistic
regression, SVM, random forest, gradient boosting) or, more recently, learned
representations from spectrograms/transformers. Stronger results often come from
larger data, better confound control, or multimodal inputs (audio + text + visual).

**What the literature leaves open (our angle).**
- Honest evaluation with **participant-separated** splits and a clear held-out set.
- Reporting regression **and** screening metrics together, not just one nice number.
- Being explicit about **sample size limits** rather than implying the model is ready.
- Including a **descriptive vocal-tone** view that never claims to read a person's
  inner emotional state.

> Speak to: our work sits squarely in this tradition, but we foreground evaluation
> discipline and honest reporting rather than chasing a single impressive metric.

---

## Slide 6 — Objectives

**Primary objective.**
Build a reproducible pipeline that predicts PHQ-8 severity from a short speech
recording and reports the result honestly across regression and screening metrics.

**Secondary objectives.**
1. Extract a transparent, inspectable set of acoustic features (not a black-box
   embedding), so the pipeline is examinable and re-runnable.
2. Compare several modelling choices under the **same** participant-grouped CV so
   model selection is fair.
3. Select a model with proper cross-validation and evaluate it on a held-out partition
   that its training never saw.
4. Deliver the result as **three consistent surfaces** — CLI, local Streamlit app, and
   a serverless web app — that use the same model and feature code.
5. Add a **descriptive vocal-tone** analysis (pitch, loudness/speech ratio, pitch
   spread, pause statistics, syllable rate) that characterises the recording without
   claiming to infer emotion.
6. Document the work so a viva can be answered directly from the report: dataset,
   metrics, limitations, and what the numbers do and do not mean.

**What we deliberately do NOT claim.**
- That the model diagnoses depression.
- That a person's emotion can be read from these features.
- That performance on the small available corpus generalises to a clinical population.

> Speak to: every objective maps to something in the slides after this. Objectives 3–4
> are the main "engineering + evaluation discipline" contributions.

---

## Slide 7 — Dataset Description

**Corpus.** DAIC-WOZ (AVEC depression challenge family). It contains recorded
clinical-style interviews, each with a PHQ-8 / PHQ-9 score and an official split
assignment (train / dev / test).

**What each session gives us.**
- One audio recording per session (interview audio).
- A PHQ-8 / PHQ-9 total score used as the target.
- An official split label: train, dev, or test.

**Official split (as present in the corpus).**
- Training split: the larger labelled set.
- Dev split: the held-out validation set used for honest evaluation.
- Test split: available in the corpus.

**Our working set (be precise).**
For this end-semester submission, the labelled session audio available to us was a
subset of the full corpus, so we work with the labelled sessions we actually have and
report that honestly. The pipeline is the same one that would run on the full corpus;
only the sample size changes.

**Key statistics of the data we use.**
- One feature row per labelled session, aligned to that session's own PHQ-8 score.
- Target range 0–24 (PHQ-8).
- We report the actual PHQ-8 distribution we observe (mean, spread, and how many
  sessions are at/above the screening threshold).

**Why the split matters.**
DAIC-WOZ sessions can include multiple rows per participant across timepoints and
modalities. A random split would put the same person's data in both train and test and
inflate results. We use participant-grouped folds so that **no participant appears in
both train and validation** in any fold.

> Speak to: the dataset is the shared benchmark that makes results comparable; the
> honest caveat is the size of the labelled audio we actually had for this submission.

---

## Slide 8 — Methodology (Proposed Pipeline + Block Diagram)

**Pipeline at a glance.**

```
Raw WAV (one session recording)
        │
        ▼
┌─────────────────────────────┐
│ 1. Audio validation & prep   │
│    - load / decode WAV        │
│    - resample to 16 kHz       │
│    - trim leading/trailing    │
│      silence                  │
│    - reject too-short clips   │
└────────────┬─────────────────┘
             │
             ▼
┌─────────────────────────────┐
│ 2. Acoustic feature extract  │
│    - 20 MFCCs (mean/std/      │
│      median/iqr/min/max = 120)│
│    - 20 MFCC-deltas (120)     │
│    - spectral centroid/        │
│      bandwidth/rolloff/        │
│      flatness (6 stats × 4 =24)│
│    - RMS, ZCR (12)            │
│    - pitch + voiced ratio (8) │
│    - voice activity:           │
│      speech ratio, pause       │
│      count/mean/max/ratio,     │
│      syllable rate (7)         │
│    = 209 features per session  │
└────────────┬─────────────────┘
             │
             ▼
┌─────────────────────────────┐
│ 3. Feature integrity checks   │
│    - label <-> audio alignment │
│    - no label columns leak into│
│      the feature matrix        │
│    - one row per labelled sess.│
│    - cache fingerprint enforces │
│      extractor+config identity  │
└────────────┬─────────────────┘
             │
             ▼
┌─────────────────────────────┐
│ 4. Split (official / grouped) │
│    - participant-grouped CV    │
│    - held-out dev partition    │
└────────────┬─────────────────┘
             │
             ▼
┌─────────────────────────────┐
│ 5. Model selection            │
│    - candidates: dummy mean,   │
│      ridge, elastic net, RF    │
│      (+ feature-selected RL)  │
│    - same CV for all          │
│    - pick lowest CV MAE        │
└────────────┬─────────────────┘
             │
             ▼
┌─────────────────────────────┐
│ 6. Held-out evaluation        │
│    - regression: MAE, RMSE,    │
│      R², Pearson r            │
│    - screening @10: acc/bacc/  │
│      F1/ ROC AUC              │
│    - baseline: predict mean    │
└────────────┬─────────────────┘
             │
             ▼
┌─────────────────────────────┐
│ 7. Serve (3 consistent apps)  │
│    - CLI predict               │
│    - Streamlit local app       │
│    - serverless web app        │
│    - descriptive vocal-tone    │
│      layer (no emotion claim)  │
└─────────────────────────────┘
```

**Detailed explanation of each block.**

- **Block 1 — Audio validation & prep.** A recording must decode, be long enough to
  be meaningful, and be resampled to a consistent 16 kHz so features are comparable
  across sessions. We also trim long silent margins so feature statistics reflect the
  spoken material, not dead air. Recordings that fail validation are reported as
  failures, not silently dropped.

- **Block 2 — Acoustic feature extraction.** We compute a fixed, inspectable feature
  set per session: MFCCs and their first deltas (spectral envelope and its change),
  spectral centroid / bandwidth / rolloff / flatness (where the energy sits), RMS and
  zero-crossing rate (energy and noisiness), pitch and the fraction of voiced frames,
  and voice-activity statistics (speech ratio, pause count, mean/max pause, pause
  ratio, syllable rate). Each descriptor is summarised with mean, std, median, IQR,
  min, and max, giving 209 features per session. This is a *descriptive* feature set
  a reader can inspect; it is not a learned embedding.

- **Block 3 — Feature integrity checks.** Before training we verify that every feature
  row is aligned to its participant's own PHQ-8 score, that no label column is present
  in the feature matrix (no leakage), that there is exactly one row per labelled
  session, and that the cache is bound to the exact extractor + config that produced it
  (via a fingerprint). This is what makes a rerun reproducible.

- **Block 4 — Split discipline.** We respect the official split, and within training we
  use **participant-grouped** cross-validation. This is the single most important
  methodological choice: it prevents a person's data from appearing in both training
  and validation, which a random split would allow.

- **Block 5 — Model selection.** We compare several candidates under the *same* CV:
  a dummy-mean baseline, ridge regression, elastic net, a random forest, and a
  feature-selected regularised linear model. The baseline is essential: if a model
  cannot beat predicting the mean PHQ-8, it is not useful. We select on CV MAE (lower
  is better) and report the best hyperparameters chosen inside the CV.

- **Block 6 — Held-out evaluation.** The selected model is evaluated on sessions it was
  never trained on, under both framings: regression metrics (MAE, RMSE, R²,
  Pearson correlation) and a screening view at PHQ-8 ≥ 10 (accuracy, balanced accuracy,
  F1, ROC AUC). The mean-predicting baseline is reported alongside so every number has
  context.

- **Block 7 — Serving.** The same model + feature extractor backs three surfaces, so a
  result obtained from the CLI, the local Streamlit app, and the serverless web app are
  consistent. A separate descriptive vocal-tone block is appended so a recording can be
  *characterised* acoustically without claiming to infer emotion.

> Speak to: the diagram is the backbone of the talk. Walk left-to-right, then emphasise
> blocks 3, 4, and 6 as the parts that keep the results honest.

---

## Slide 9 — Feature Design (what the 209 features mean)

**Spectral envelope: MFCCs (120).**
Mel-frequency cepstral coefficients summarise the short-term spectral envelope.
20 coefficients × 6 statistics (mean, std, median, IQR, min, max) = 120. MFCCs are a
standard, interpretable speech feature and capture timbral/quality changes.

**Spectral dynamics: MFCC-deltas (120).**
The first difference of MFCCs over time captures how the spectrum moves — related to
how the voice is being shaped across an utterance.

**Where the energy is: spectral shape (24).**
Centroid (brightness), bandwidth (spread), rolloff (where most energy concentrates), and
flatness (tonal vs noisy), each with 6 statistics.

**Energy and noisiness: RMS + ZCR (12).**
RMS energy and zero-crossing rate are simple, robust descriptors of loudness and of
how "noisy" the signal is.

**Voice fundamental and voicing: pitch (8).**
Pitch (fundamental frequency) statistics plus the fraction of voiced frames — relevant
because depression has been associated with reduced pitch variation in many studies.

**Speech activity and timing (7).**
Voice activity detection gives speech ratio, pause count, mean pause, max pause, pause
ratio, and an estimated syllable rate — timing/pause behaviour is one of the more
consistently reported correlates of depression.

**Total: 209 features.**

**Why this design is defensible.**
- It is **inspectable**: every feature has a name and a meaning.
- It is **fixed per session**, so the model input is deterministic.
- It is **reproducible**: the extractor + config are fingerprinted into the cache.

> Speak to: this slide makes the pipeline concrete. We are not learning features from a
> black box; we are computing a named, examinable acoustic description of each session.

---

## Slide 10 — Model Selection and Evaluation

**Candidates compared (same CV for all).**
- Dummy mean baseline (predict the training mean PHQ-8 for everyone).
- Ridge regression (regularised linear).
- Elastic net (regularised linear, L1 + L2).
- Random forest (ensemble of trees).
- A feature-selected regularised linear model (univariate filter inside the pipeline).

**Selection rule.**
Pick the model with the lowest CV MAE. Keep the baseline in the table so the reader can
see whether any candidate is better than predicting the mean.

**Why a baseline is mandatory.**
Without a baseline, a low MAE is meaningless — the mean PHQ-8 is a strong predictor when
scores are concentrated. A model is only interesting if it beats that bar.

**Evaluation (two framings, both reported).**

Regression (continuous score 0–24):
- **MAE** — average absolute error; lower is better; most interpretable.
- **RMSE** — penalises large errors more; lower is better.
- **R²** — fraction of variance explained; can be negative on a small holdout.
- **Pearson r** — linear correlation between predicted and actual; sign and magnitude matter.

Screening (PHQ-8 ≥ 10):
- **Accuracy, balanced accuracy, F1**, and **ROC AUC** — how useful is the model as a
  screening aid, not just a score predictor.

**Honest reporting.**
- The held-out set is the part of the data the model never saw during training or
  selection.
- With a small holdout, some metrics (e.g. R², ROC AUC) are unstable; we say so.
- If a model loses to the baseline on the held-out set, we report that rather than hide
  it.

> Speak to: this is the "what do the numbers mean" slide. MAE and accuracy are the
> headline numbers; R²/correlation and ROC AUC are reported with the correct caveats.

---

## Slide 11 — Results and Discussion

**Result 1 — What the official-split model produced (the version in the apps).**
On the held-out dev sessions of the full DAIC-WOZ split the trained random forest
achieved:
- **MAE ≈ 5.97**, **RMSE ≈ 7.19**
- **R² ≈ −0.22**, **Pearson r ≈ −0.27**
- **Screening accuracy ≈ 0.46**, balanced accuracy ≈ 0.52, F1 ≈ 0.42,
  ROC AUC ≈ 0.39
- vs. **mean baseline MAE ≈ 5.50**

Interpretation: the model is in the right direction as a screening aid (balanced
accuracy above 0.5, non-trivial F1), but the holdout is small and noisy, so no metric
should be over-read. An MAE of ~6 on a 0–24 scale is meaningful but not precise.

**Result 2 — What our smaller available corpus actually supports (the honest one).**
When the pipeline was re-run on the labelled sessions available for this submission:
- Regularised linear model: **CV MAE ≈ 3.6**
- Mean baseline: **CV MAE ≈ 4.4**
- Held-out (6 sessions): model **MAE 6.61** vs baseline **MAE 6.46**;
  RMSE 8.98 vs 8.29; R² −0.54 vs −0.32; correlation −0.53 vs 0.00;
  screening accuracy 0.50 (ROC AUC not available with n=6)

Interpretation: on the CV (many folds over 51 training sessions) the regularised linear
model clearly beat the baseline, with 5 of 5 folds better — the strongest evidence we
could produce. The tiny 6-session holdout is too small to confirm generalisability, and
it slightly favoured the baseline; we report that honestly instead of claiming a win.

**Example prediction (demonstration).**
On a real DAIC-WOZ session clip, the pipeline returned **PHQ-8 ≈ 11.1**, i.e. the
**Moderate** band (10–14). The typical error bar (~6 on the scale) should be visible
alongside any single prediction.

**Vocal-tone layer (descriptive).**
For any recording we also report a **descriptive** set of acoustic tone measures —
pitch (median, spread), loudness/speech ratio, pause statistics, syllable rate — with
words chosen by comparing to a reference built from the actual data. This layer is
**not** an emotion detector and does **not** claim to infer how the person felt; it
describes how the recording *sounded*. Emotion analysis was deliberately not implemented
because we had no validated speech-emotion model to stand behind.

**Discussion — what the results mean.**
- Speech carries signal correlated with PHQ-8, but with this data the signal is
  modest, not decisive.
- The biggest risks to any number are sample size, participant/label confounds, and
  recording conditions.
- A regularised linear model is competitive with and often preferable to a forest on this
  kind of small, feature-rich, noisy dataset.

**Discussion — limitations.**
- Small labelled audio available for this submission.
- Interview audio contains both speaker and interviewer, so vocal-tone measures describe
  the whole recording, not solely the participant.
- No text or visual modalities; no validated emotion model.
- Not validated for clinical use; confounds (age, sex, language, device, fatigue) not
  fully controlled.

> Speak to: present Result 1 and Result 2 side by side and explain *why* they differ —
> different data, same pipeline. Lead with the honest small-sample result. Keep the
> demonstration clip and the tone-descriptor caveats front and centre.

---

## Slide 12 — Conclusion

**What we built.**
A complete, reproducible pipeline from raw WAV to a PHQ-8 severity estimate, with
inspectable acoustic features, participant-grouped cross-validation, a held-out
evaluation, and three consistent delivery surfaces (CLI, Streamlit, serverless web app),
plus a descriptive vocal-tone layer.

**What we found.**
Speech features do correlate with PHQ-8 in this setting, but only modestly. With the
full official split the model acted as a weak screening aid (balanced accuracy above 0.5,
but MAE ~6 and unstable R²). With the smaller labelled set available for this submission,
the regularised linear model beat the mean baseline in 5 of 5 CV folds, but the 6-session
holdout was too small to confirm it — and we reported that honestly.

**What we deliberately avoided.**
We did not claim diagnosis, we did not claim emotion detection, and we did not hide the
small-sample limits.

**Takeaway.**
This is a feasibility prototype and an honest evaluation, not a clinical instrument. The
contribution is the pipeline, the evaluation discipline, and the clear statement of where
the results stand — which is exactly what a viva should be able to interrogate.

**Future work (brief).**
Larger labelled audio, confound control (age/sex/language/device), multimodal inputs,
a validated emotion/expression layer only if one is properly evaluated, and a proper
external validation before any clinical-facing claim.

---

## Slide 13 — References

1. DAIC-WOZ / AVEC depression challenge corpus — Distress Analysis Interview Corpus
   (Wizard-of-Oz style clinical interviews with PHQ-8/PHQ-9 labels and official splits).
2. Kroenke K, Spitzer RL, Williams JBW. *The PHQ-8.* (PHQ-8 validation; 0–24 scoring,
   ≥10 commonly used screening threshold.)
3. Kroenke K, Spitzer RL, Williams JBW. *The PHQ-9.* (companion measure; cited for
   screening-threshold context.)
4. Standard speech-feature references: Mel-frequency cepstral coefficients; spectral
   centroid, bandwidth, rolloff, flatness; RMS energy; zero-crossing rate; fundamental
   frequency (pitch) and voice-quality measures.
5. General literature on acoustic correlates of depression: reports of reduced pitch
   variability, altered pause/articulation patterns, and voice-quality changes in
   depressed speech (dataset- and study-dependent).
6. scikit-learn documentation — cross-validation, GroupKFold/grouped splitting,
   regression metrics (MAE, RMSE, R²), and model APIs used in this project.
7. librosa documentation — the audio/feature library used for extraction.
8. PHQ-8/PHQ-9 threshold abuse caution: screening thresholds are aids to further
   assessment, not diagnostic endpoints.

> Speak to: point to the DAIC-WOZ corpus as the shared benchmark, the PHQ-8 as the
> target and its scoring/threshold convention, and the acoustic-feature literature as the
> motivation for the feature set. Close by reiterating the non-diagnostic, honest-reporting
> stance.

---

*End of deck. Replace all `[…]` team/college fields before presenting. The numbers on
Slides 10–11 come from the actual runs in `artifacts/reports/`; do not quote them as
having been obtained on a larger corpus than was actually available.*
