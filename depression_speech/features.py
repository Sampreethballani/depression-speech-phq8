"""Acoustic feature extraction.

Frame-level measurements (MFCCs, energy, zero-crossing rate, spectral
statistics, pitch) are computed with librosa and aggregated into one
fixed-length vector per recording using distribution statistics
(mean, std, median, inter-quartile range, min, max).

Design notes
------------
* The same function (``extract_features``) runs in training and in
  inference, and the parameter dict stored in the model bundle guarantees
  identical settings on both sides.
* Feature names are deterministic (``mfcc01_mean`` ... ``vad_pause_max_sec``)
  and their order never depends on the data.
* Frame arrays of different length (pitch uses a larger hop) are trimmed to
  a common length before aggregation.
* Pitch is only aggregated over *voiced* frames (energy above the
  voice-activity threshold and F0 inside the search range). If no voiced
  frame exists, pitch statistics are NaN - they are imputed from the
  training split later, never from the target.
* +/-inf values are converted to NaN explicitly.

Feature families (why they are included)
----------------------------------------
* ``mfcc*``      - Mel-frequency cepstral coefficients: coarse shape of the
                   vocal tract / spectral envelope; standard cue for speaker
                   and speaking-style characteristics.
* ``mfccd*``     - frame-to-frame change of MFCCs: how fast the articulation
                   (and therefore speaking style) evolves.
* ``rms_*``      - loudness dynamics over the interview.
* ``zcr_*``      - zero-crossing rate: noisiness / voicing balance of the
                   signal.
* ``spectral_*`` - centroid (brightness), bandwidth (spread), rolloff
                   (spectral tail), flatness (tonality vs. noise).
* ``pitch_*``    - fundamental frequency statistics and voiced ratio: prosody
                   level and variability.
* ``vad_*``      - speaking ratio, pause counts/durations and an
                   energy-peak rate proxy: pause/flow behaviour of the
                   interview.

None of these individually indicates depression; only patterns across many
recordings are modelled, and the model output is an estimate for research
and education, not a diagnosis.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Sequence

import numpy as np
import scipy.signal as sps

try:
    import librosa
except Exception as exc:  # pragma: no cover
    raise ImportError(f"librosa is required for feature extraction: {exc}") from exc

STATS: Sequence[str] = ("mean", "std", "median", "iqr", "min", "max")

FEATURE_FAMILY_NOTES: Dict[str, str] = {
    "mfcc": "Spectral envelope shape (vocal tract / timbre) per Mel band.",
    "mfccd": "Frame-to-frame change of the spectral envelope (articulation dynamics).",
    "rms": "Loudness dynamics of the recording.",
    "zcr": "Zero-crossing rate: voicing/noise balance.",
    "spectral_centroid": "Spectral brightness (centre of mass of the spectrum).",
    "spectral_bandwidth": "Spread of the spectrum around its centre.",
    "spectral_rolloff": "Frequency below which 85% of spectral energy lies.",
    "spectral_flatness": "Tonality: how noise-like vs. tone-like the spectrum is.",
    "pitch": "F0 statistics over voiced frames (prosody level/variability).",
    "pitch_voiced_ratio": "Fraction of frames classified as voiced speech.",
    "vad_speech_ratio": "Fraction of the recording with speech-like energy.",
    "vad_pause": "Pause counts and durations (silence runs >= min_pause_sec).",
    "vad_rate": "Energy-peak rate proxy for syllabic/temporal rate.",
}


def _aggregate(out: "OrderedDict[str, float]", prefix: str, values: np.ndarray,
               stats: Sequence[str] = STATS) -> None:
    """Append ``prefix_<stat>`` entries for the finite subset of ``values``."""
    v = np.asarray(values, dtype=float).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        computed = {s: np.nan for s in STATS}
    else:
        computed = {
            "mean": float(np.mean(v)),
            "std": float(np.std(v)),  # population std, ddof=0
            "median": float(np.median(v)),
            "iqr": float(np.percentile(v, 75) - np.percentile(v, 25)),
            "min": float(np.min(v)),
            "max": float(np.max(v)),
        }
    for s in stats:
        out[f"{prefix}_{s}"] = float(computed[s])


def _trim(*arrays: np.ndarray) -> List[np.ndarray]:
    """Trim 1-D/2-D frame arrays to a common number of frames."""
    n = min(np.atleast_1d(a).shape[-1] for a in arrays)
    return [np.atleast_1d(a)[..., :n] for a in arrays]


def extract_features(y: np.ndarray, sr: int, fparams: dict) -> "OrderedDict[str, float]":
    """Extract one fixed-length feature vector from a mono waveform."""
    y = np.asarray(y, dtype=np.float32)
    n_fft = int(fparams.get("n_fft", 512))
    hop = int(fparams.get("hop_length", 256))
    n_mfcc = int(fparams.get("n_mfcc", 20))
    n_mels = int(fparams.get("n_mels", 40))
    fmin = float(fparams.get("fmin", 60.0))
    fmax = float(fparams.get("fmax", 400.0))
    p_hop = int(fparams.get("pitch_hop_length", 512))
    min_pause_sec = float(fparams.get("min_pause_sec", 0.25))
    duration = float(y.size) / float(sr)

    # --- spectral / cepstral frame features --------------------------------
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft,
                                hop_length=hop, n_mels=n_mels)
    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=n_fft, hop_length=hop)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft,
                                                 hop_length=hop)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=n_fft,
                                                   hop_length=hop)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=n_fft,
                                               hop_length=hop, roll_percent=0.85)[0]
    flatness = librosa.feature.spectral_flatness(y=y, n_fft=n_fft, hop_length=hop)[0]

    # --- fundamental frequency (slower hop, computed separately) -----------
    try:
        f0 = librosa.yin(y, fmin=fmin, fmax=fmax, sr=sr,
                         frame_length=max(1024, n_fft), hop_length=p_hop)
        f0 = np.asarray(f0, dtype=float)
        f0 = np.where(np.isfinite(f0) & (f0 >= fmin) & (f0 <= fmax), f0, np.nan)
    except Exception:
        f0 = np.full(1, np.nan)

    mfcc, rms, zcr, centroid, bandwidth, rolloff, flatness = _trim(
        mfcc, rms, zcr, centroid, bandwidth, rolloff, flatness)
    n_frames = rms.size
    delta = np.diff(mfcc, axis=1, prepend=mfcc[:, :1]) if mfcc.shape[1] > 1 \
        else np.zeros_like(mfcc)

    # --- voice-activity detection (energy threshold) ------------------------
    rms_max = float(np.max(rms)) if n_frames else 0.0
    thr = max(0.05 * rms_max, 1e-5)
    speech = rms > thr

    # align pitch with the analysis grid before masking
    f0 = f0[:n_frames] if f0.size >= n_frames else np.pad(
        f0, (0, n_frames - f0.size), constant_values=np.nan)
    voiced = speech & np.isfinite(f0)

    # pause / temporal measures
    out: "OrderedDict[str, float]" = OrderedDict()
    if n_frames:
        frame_sec = hop / float(sr)
        sil = ~speech
        pauses: List[float] = []
        run = 0
        for flag in sil:
            if flag:
                run += 1
            elif run:
                pauses.append(run * frame_sec)
                run = 0
        if run:
            pauses.append(run * frame_sec)
        long_pauses = [p for p in pauses if p >= min_pause_sec]
        total_sil = float(np.sum(pauses))
        # energy peaks as a proxy for syllabic nuclei
        smooth = np.convolve(rms, np.ones(5) / 5.0, mode="same")
        try:
            peaks, _ = sps.find_peaks(smooth, height=thr,
                                      distance=max(1, int(0.1 * sr / hop)))
            peak_rate = float(peaks.size) / duration if duration > 0 else np.nan
        except Exception:
            peak_rate = np.nan
        vad_speech_ratio = float(np.mean(speech))
        vad_pause_count = float(len(long_pauses))
        vad_pause_mean = float(np.mean([p for p in long_pauses])) if long_pauses else 0.0
        vad_pause_max = float(np.max(long_pauses)) if long_pauses else 0.0
        vad_pause_ratio = float(total_sil / duration) if duration > 0 else np.nan
    else:
        peak_rate = vad_speech_ratio = vad_pause_count = np.nan
        vad_pause_mean = vad_pause_max = vad_pause_ratio = np.nan

    # --- aggregation --------------------------------------------------------
    for i in range(mfcc.shape[0]):
        _aggregate(out, f"mfcc{i + 1:02d}", mfcc[i])
    for i in range(delta.shape[0]):
        _aggregate(out, f"mfccd{i + 1:02d}", delta[i], stats=("mean", "std"))

    _aggregate(out, "rms", rms)
    _aggregate(out, "zcr", zcr)
    _aggregate(out, "spectral_centroid", centroid)
    _aggregate(out, "spectral_bandwidth", bandwidth)
    _aggregate(out, "spectral_rolloff", rolloff)
    _aggregate(out, "spectral_flatness", flatness)
    _aggregate(out, "pitch", f0[voiced])
    out["pitch_voiced_ratio"] = float(np.mean(voiced)) if n_frames else np.nan
    out["vad_speech_ratio"] = vad_speech_ratio
    out["vad_pause_count"] = vad_pause_count
    out["vad_pause_mean_sec"] = vad_pause_mean
    out["vad_pause_max_sec"] = vad_pause_max
    out["vad_pause_ratio"] = vad_pause_ratio
    out["vad_rate_per_sec"] = peak_rate

    # explicit infinite-value handling (never target dependent)
    for key, val in list(out.items()):
        if not np.isfinite(val):
            out[key] = np.nan
    return out


def expected_feature_names(sample_rate: int, fparams: dict) -> List[str]:
    """Deterministic feature names/order for a given configuration.

    Produced by running the extractor on a short silent probe signal, so the
    name list can never drift from the actual extraction code.
    """
    probe = np.zeros(int(0.5 * sample_rate), dtype=np.float32)
    return list(extract_features(probe, sample_rate, fparams).keys())
