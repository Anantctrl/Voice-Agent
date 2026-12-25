"""Per-pair AEC frame processor: filter + classify + detect, one call.

Owns a single frame's journey (mic bytes, ref bytes) -> (clean bytes,
decision, info) so the audio device stays a thin transport and this unit is
testable without threads or streams.
"""
from __future__ import annotations

import numpy as np

from voice_agent.audio.dsp import array_rms


class FrameProcessor:
    def __init__(self, canceller, classifier, double_talk=None, monitor=None,
                 frame_bytes: int = 1024):
        self.canceller = canceller
        self.classifier = classifier
        self.double_talk = double_talk
        self.monitor = monitor
        self.frame_bytes = frame_bytes
        self._last_label: str | None = None
        self._prev_res_rms: float | None = None

    def _fit(self, raw: bytes) -> bytes:
        n = self.frame_bytes
        if len(raw) < n:
            return raw + b"\x00" * (n - len(raw))
        return raw[:n]

    @staticmethod
    def _rms(a: np.ndarray) -> float:
        return array_rms(a)

    def process(self, mic_bytes: bytes, ref_bytes: bytes):
        mic = np.frombuffer(self._fit(mic_bytes), dtype=np.int16)
        ref = np.frombuffer(self._fit(ref_bytes), dtype=np.int16)
        # Freeze on classifier DOUBLE, or on Geigel residual-vs-reference
        # evidence from the previous frame. First frame has no residual yet.
        adapt = self._last_label != "DOUBLE"
        dt_detail: str | None = None
        if adapt and self.double_talk is not None and self._prev_res_rms is not None:
            try:
                if self.double_talk.is_double_talk(
                        self._rms(mic), self._rms(ref), self._prev_res_rms,
                        self._last_label):
                    adapt = False
                    dt_detail = "geigel"
            except Exception:
                pass
        clean, info = self.canceller.process_frame(mic, ref, adapt=adapt)
        decision = None
        if self.classifier is not None:
            try:
                decision = self.classifier.classify(mic, ref, clean)
                self._last_label = decision.label
            except Exception:
                decision = None
        self._prev_res_rms = self._rms(clean)
        info = {**info, "adapted": adapt, "dt_freeze": dt_detail is not None}
        if self.monitor is not None and not info.get("bypassed", False):
            try:
                if self.monitor.update(float(info.get("erle_db", 0.0))):
                    info = {**info, "diverged": True}
            except Exception:
                pass
        return clean.tobytes(), decision, info
