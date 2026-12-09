"""Measure wall time and peak memory of one prediction (synthetic audio).

    python scripts/measure_prediction.py 1200 300 60

Writes nothing to the repository. Synthetic audio only - no research data.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from depression_speech.audio import AudioValidationError  # noqa: E402
from depression_speech.predict import load_bundle, predict_audio  # noqa: E402


class _PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


_PSAPI = ctypes.WinDLL("psapi.dll")
_PSAPI.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE,
                                        ctypes.POINTER(_PMC), wintypes.DWORD]
_PSAPI.GetProcessMemoryInfo.restype = wintypes.BOOL
_KERNEL32 = ctypes.WinDLL("kernel32.dll")
_KERNEL32.GetCurrentProcess.restype = wintypes.HANDLE


def peak_mb() -> float:
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(_PMC)
    ok = _PSAPI.GetProcessMemoryInfo(_KERNEL32.GetCurrentProcess(),
                                     ctypes.byref(pmc), pmc.cb)
    if not ok:
        raise OSError(ctypes.get_last_error())
    return pmc.PeakWorkingSetSize / 1048576.0


def synth_wav(path: Path, seconds: int, sr: int = 16000) -> Path:
    n = sr * seconds
    t = np.arange(n, dtype=np.float32) / sr
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 0.7 * t)
    env = env * (np.sin(2 * np.pi * 0.13 * t) > -0.6)
    tone = (np.sin(2 * np.pi * 150 * t) + 0.5 * np.sin(2 * np.pi * 300 * t))
    y = (0.25 * tone * env).astype(np.float32)
    ints = (np.clip(y, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(ints.tobytes())
    return path


def main(argv: list[str]) -> int:
    lengths = [int(a) for a in argv[1:]] or [1200, 300, 60]
    bundle = load_bundle()
    print(f"after imports + bundle load: peak RSS {peak_mb():.0f} MB")
    with tempfile.TemporaryDirectory() as d:
        for seconds in lengths:
            if seconds <= 0:
                continue
            path = synth_wav(Path(d) / f"s{seconds}.wav", seconds)
            size_mb = path.stat().st_size / 1048576.0
            t0 = time.perf_counter()
            try:
                result = predict_audio(path, bundle=bundle)
                outcome = (f"estimate {result['phq8_estimate']:.2f} "
                           f"band {result['band']['label']}")
            except AudioValidationError as exc:
                outcome = f"refused: {str(exc)[:60]}"
            elapsed = time.perf_counter() - t0
            print(f"{seconds:5d} s  file {size_mb:6.1f} MB  "
                  f"time {elapsed:6.1f} s  peak RSS {peak_mb():6.0f} MB  {outcome}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
