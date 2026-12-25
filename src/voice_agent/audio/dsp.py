"""Shared lightweight PCM16/array DSP helpers."""
from __future__ import annotations

import numpy as np


def array_rms(samples: np.ndarray) -> float:
    """Normalized RMS (0..1) of an int16-scaled array."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(arr * arr)) / 32768.0)


def pcm16_rms(chunk: bytes) -> float:
    """Normalized RMS (0..1) of raw 16-bit mono PCM bytes."""
    if not chunk:
        return 0.0
    try:
        samples = np.frombuffer(chunk, dtype=np.int16)
    except ValueError:
        return 0.0
    return array_rms(samples)
