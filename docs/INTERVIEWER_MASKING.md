# Interviewer speech in the signal (limitation and experiment)

## The problem

DAIC-WOZ sessions are interviews between a virtual interviewer ("Ellie") and a
participant, recorded on one audio track. The 209 features are computed on the
whole track, so the interviewer's speech is part of every training and
prediction signal. Pause counts and speech ratios therefore mix two speakers.

## What the local data allows

* 57 sessions have local audio.
* 54 of them have `*_TRANSCRIPT.csv` with time-aligned rows carrying a
  `speaker` column (`Ellie` or `Participant`), `start_time` and `stop_time`.

So masking is technically possible for 54 sessions: zero the interviewer's time
spans, then re-extract features.

## Decision taken in this round

The masking experiment is documented here and **not** adopted, because:

1. It needs a full feature rebuild for 54 sessions and a retrain, and the
   selected model would then be different from the model currently served, with
   no held-out evidence for the change.
2. The clean comparison would consume the only six held-out participants for a
   second time (once per variant), so it could not give a trustworthy answer at
   this sample size.

The limitation stays in the README, the app's *About / limitations* panel and the
project report.

## How to run the experiment properly (future work)

```python
# sketch, one session
import pandas as pd, soundfile as sf, numpy as np
rows = pd.read_csv(f"{pid:03d}_TRANSCRIPT.csv", sep="\t")
y, sr = sf.read(f"{pid:03d}_AUDIO.wav", dtype="float32")
for r in rows.itertuples():
    if r.speaker == "Ellie":
        y[int(r.start_time * sr):int(r.stop_time * sr)] = 0.0
```

Then rebuild the cache with these waveforms, retrain with the same seeds, folds
and partitions, and compare CV MAE and the out-of-fold slope. Adopt masked
features only if CV MAE drops by more than the fold-to-fold spread, and report
the held-out numbers for the chosen variant only.
