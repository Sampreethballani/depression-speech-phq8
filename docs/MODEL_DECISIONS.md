# Model and data decisions (this project)

Each entry: what was chosen, why, and where it lives. Numbers come from
`artifacts/reports/metrics.json`.

## 1. One canonical model

Earlier work produced two conflicting lines: a cloud run reported 142 sessions
with a Random Forest, while the local run has 57 labeled sessions and an
ElasticNet. Only the local run is reproducible: the local corpus has 57
sessions with audio (59 WAV files, two duplicates), and no cached features for
142 sessions exist on this machine.

**Decision:** `artifacts/model_bundle.joblib` (ElasticNet, trained 2026-11-04,
51 training participants, 6 held-out) is the only served model. The Random
Forest export is archived at
`artifacts/archive/model_randomforest_2026-11-03.json` and `vercel/` is marked
deprecated. The 142-session results are recorded as historical and
unreproducible here.

## 2. Dev partition never used for fitting

`train.py` builds imputation, scaling and feature selection inside the
pipeline, so they are fitted per training fold. `splitting.py` raises on any
participant overlap. `scripts/analysis.py` re-checks that the saved bundle
reproduces the recorded held-out MAE before it rewrites any report.

## 3. Six held-out participants cannot decide generalisation

CV says the model beats the mean baseline (3.51 vs 4.40, 5/5 folds); the
held-out set says it does not (6.61 vs 6.46). The bootstrap interval of the
difference (-0.72 to +1.06) includes zero. Both are reported everywhere.

## 4. No mood or emotion label

An earlier build printed a "mood" word under the severity band, mapped
one-to-one from the band. That is inferring mood from a PHQ-8 score, which the
project forbids, and no validated emotion model exists. It was removed and
replaced by a neutral sentence that only restates the PHQ-8 band name. The tone
table describes acoustics, not feelings.

## 5. Duration policy instead of new features

Measured (`artifacts/reports/duration_sensitivity.json`): pause count rises
from 1 at 10 s to 531 at 1221 s, and the peak-rate and speech-ratio measures
settle after about 5 minutes. Training recordings are 164-1782 s (median 841 s).

**Decision:** refuse clips under 180 s (just above the shortest training
recording), warn under 300 s. No feature definition was changed, because the
saved model depends on the current definitions and cannot be retrained without
the full corpus.

## 6. Interviewer speech stays in the signal

DAIC-WOZ sessions contain both speakers on one track. 54 local sessions have
time-aligned transcripts with speaker tags, so masking is possible, but at 57
sessions it cannot be validated against the same six held-out participants
without reusing them. Documented as a limitation and future work in
`docs/INTERVIEWER_MASKING.md`.

## 7. Memory: no feature change for the free tier

Measured peak memory for one prediction: 159 MB after imports, 453 MB for a
5-minute clip, 677 MB for 10 minutes, 1123 MB for 20 minutes. The cost is
linear in analysed length, inside librosa's pitch tracker. Rather than trim
audio (which changes the input the model was trained on), the deployment guide
states that a 20-minute upload needs the 2 GB instance and the 512 MB free tier
should be demoed with 3-5 minute clips.

## 8. Licensing and privacy

`data/` and all `*.wav` are git-ignored; the two licensed sample files were
moved out of the repository to
`%USERPROFILE%\depression-speech-licensed-audio\`. The model bundle holds
imputer statistics and weights only - no audio, no transcripts, no
participant-level scores. Uploads are scored from a temporary file that is
deleted in a `finally` block, and a test checks that no file is left behind.
