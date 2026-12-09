# Viva questions and accurate answers

Short answers a team member can defend. Every number comes from
`artifacts/reports/metrics.json`; no number here is estimated.

**1. Why DAIC-WOZ?**
It is a public research corpus of clinical interviews with PHQ-8 scores, audio
at a single sample rate, and official train/dev partitions. That gives a
supervised regression problem with a defensible protocol. Its licensed audio is
not redistributed.

**2. What is the PHQ-8?**
An eight-item questionnaire about the last two weeks of depressive symptoms.
Each item scores 0-3, so the total is 0-24. Bands: 0-4 minimal, 5-9 mild,
10-14 moderate, 15-19 moderately severe, 20-24 severe. 10 is the common
screening cut-off.

**3. What is an MFCC?**
Mel-frequency cepstral coefficients: a compact description of the shape of the
spectral envelope on a mel scale, computed from short overlapping frames. We use
20 coefficients and summarise each over time with mean, std, median, IQR, min
and max.

**4. Why add deltas?**
The frame-to-frame change of the MFCCs describes how fast the spectral envelope
moves. It captures articulation dynamics, not just average timbre.

**5. What does RMS measure?**
Root-mean-square amplitude per frame: loudness. We summarise its level and its
variation, which relate to delivery dynamics.

**6. What does pitch mean here?**
The fundamental frequency (F0) of voiced frames, estimated with YIN between 60
and 400 Hz. Statistics over voiced frames describe pitch level and variability.
Silent or unvoiced input gives no pitch, and we record that as NaN instead of
inventing a value.

**7. ElasticNet vs Random Forest?**
ElasticNet is linear with L1+L2 penalties: it needs few samples, gives
coefficients we can explain, and handles 209 correlated features by shrinking
them. A Random Forest can model non-linearity but needs far more data, and with
51 participants it tends to fit noise. In our CV, ElasticNet reached MAE 3.51 and
the forest 3.87, so ElasticNet was selected.

**8. What is participant-grouped CV?**
Cross-validation where all rows of one participant always sit in the same fold.
Without it, the same speaker would be in training and test, and the score would
be optimistic.

**9. What is nested CV?**
An outer loop estimates performance and an inner loop tunes hyper-parameters. The
outer folds never see the tuning, so the score is not the score of the winning
setting on the folds that chose it.

**10. What is participant leakage?**
When the same participant's data appears in train and evaluation. The model can
then memorise the speaker instead of the pattern. We check it explicitly:
`splitting.leakage_report` raises if any participant id is shared, and a test
covers that.

**11. MAE, RMSE and R²?**
MAE is the average absolute error in PHQ-8 points - the number we quote most.
RMSE penalises large errors more. R² is the share of variance explained; it is
negative when the model is worse than predicting the mean of the evaluation set.

**12. Why is a negative R² possible?**
R² compares the model's squared error with the squared error of the evaluation
set's own mean. If the model's errors are larger, R² is negative. Ours is -0.54
on the 6 held-out participants, which means the model did worse than a constant
on that small set.

**13. CV beats the baseline but the held-out set does not. How?**
CV averages over five folds of 51 participants, so it is a much more stable
estimate than a single set of 6 participants. With n=6 one large miss moves the
MAE by points. We report both, and the 95% bootstrap interval of the difference
(+0.15, -0.72 to +1.06) includes zero, so we do not claim the model beats the
baseline.

**14. Why is the held-out set unreliable at n=6?**
Each participant contributes about 4 PHQ-8 points of error, so one changed
prediction shifts the MAE by roughly a point. A confidence interval from six
points is very wide (2.23-11.61 for our MAE). It cannot confirm or refute
generalisation.

**15. Why are severe cases missed?**
Error is minimised by predicting near the average score, especially with a
regularised linear model and a target concentrated in the middle of 0-24. Our
out-of-fold regression slope is 0.30, far below 1: predictions shrink toward the
mean. In the held-out set the most severe case (true score in the 20-24 band)
was estimated at 6.5.

**16. Why is there no emotion model?**
Speech-emotion recognition needs its own labelled corpus, a defined label set and
a proper evaluation. We have none of those, so any emotion output would be a
guess. Emotion stays out of scope, and the app says so.

**17. Why was a "mood" label removed?**
Earlier the app printed a mood word under the severity band, mapped one-to-one
from the band. That is inferring mood from a PHQ-8 estimate, which the project
forbids. It was replaced with a neutral description that only restates the band
name.

**18. What is the duration problem?**
Training recordings are 164-1782 s (median 841 s). Count-type features scale
with length: pause count is 1 at 10 s and 531 at 1221 s, and the peak-rate
measure keeps moving up to about five minutes. A 10-second clip is therefore far
outside the model's range. We refuse clips under 180 s and warn under 300 s
instead of changing feature definitions that the saved model depends on.

**19. Why not just normalise the count features?**
That changes the input distribution the saved model was trained on. Without a
full retrain on the same features we cannot claim the model still works. The
safer fix is a duration policy plus a documented limitation.

**20. What does the app actually show?**
The estimate, the PHQ-8 band, the comparison with the cut-off of 10, the typical
held-out error with its sample size, a descriptive vocal-tone table in plain
English, and the disclaimer. No mood, no emotion, no diagnosis.

**21. Why is this not a diagnosis?**
A diagnosis needs a clinician, history, criteria from a diagnostic manual, and
clinical responsibility. Our output is a regression estimate of a questionnaire
total from acoustic features, with a held-out MAE of about 6.6 points on six
participants. It is a research artefact.

**22. What would you do next?**
Get the full labelled corpus (107 train / 35 dev), rebuild and re-evaluate at
that size; mask the interviewer's speech using the time-aligned transcripts and
compare under the same grouped CV; and add calibrated prediction intervals.
