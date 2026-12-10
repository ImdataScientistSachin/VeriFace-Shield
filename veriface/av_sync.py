"""Server-side raw 16 kHz PCM formant-viseme cross-correlation against 468-pt lip motion."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from veriface.landmark_mesh import (
    LOWER_LIP_INNER,
    MOUTH_LEFT,
    MOUTH_RIGHT,
    UPPER_LIP_INNER,
    DenseMeshResult,
)


@dataclass(frozen=True)
class AVSyncResult:
    passed: bool
    vad_active: bool
    lag_ms: float | None
    peak_correlation: float | None
    reason_codes: list[str] = field(default_factory=list)


class AVSyncVerifier:
    """Detects deepfake voice/video lag (>120 ms) and static-mouth dubbing using raw PCM."""

    def __init__(
        self,
        sample_rate: int = 16000,
        max_lag_ms: float = 120.0,
        min_correlation: float = 0.40,
        min_frames: int = 20,
    ) -> None:
        self.sample_rate = sample_rate
        self.max_lag_ms = max_lag_ms
        self.min_correlation = min_correlation
        self.min_frames = min_frames

    def evaluate(
        self,
        mesh_history: Sequence[DenseMeshResult],
        pcm_16khz_bytes: bytes,
        fps: float = 30.0,
    ) -> AVSyncResult:
        if fps < 10.0 or len(mesh_history) < self.min_frames or len(pcm_16khz_bytes) < 64:
            return AVSyncResult(
                passed=True,
                vad_active=False,
                lag_ms=None,
                peak_correlation=None,
                reason_codes=["AV_INSUFFICIENT_WINDOW"],
            )

        if len(pcm_16khz_bytes) % 2 != 0:
            return AVSyncResult(
                passed=False,
                vad_active=False,
                lag_ms=None,
                peak_correlation=None,
                reason_codes=["AV_MALFORMED_PCM"],
            )

        pcm = np.frombuffer(pcm_16khz_bytes, dtype=np.int16).astype(np.float64) / 32768.0
        if not np.all(np.isfinite(pcm)):
            return AVSyncResult(
                passed=False,
                vad_active=False,
                lag_ms=None,
                peak_correlation=None,
                reason_codes=["AV_NON_FINITE_PCM"],
            )

        lip_series = self._extract_lip_aperture(mesh_history)
        n_frames = len(lip_series)
        samples_per_frame = max(int(round(self.sample_rate / fps)), 16)
        needed_samples = n_frames * samples_per_frame
        if len(pcm) < needed_samples:
            usable_frames = len(pcm) // samples_per_frame
            if usable_frames < self.min_frames:
                return AVSyncResult(
                    passed=True,
                    vad_active=False,
                    lag_ms=None,
                    peak_correlation=None,
                    reason_codes=["AV_INSUFFICIENT_AUDIO"],
                )
            lip_series = lip_series[-usable_frames:]
            n_frames = usable_frames
            pcm = pcm[-usable_frames * samples_per_frame :]
        else:
            pcm = pcm[-needed_samples:]

        formant_env = self._extract_formant_envelope(pcm, n_frames, samples_per_frame)
        # Distinguish syllable-modulated speech from steady ambient fan/room hum.
        active_ratio = float(np.mean(formant_env > 0.02))
        mean_env = float(np.mean(formant_env))
        std_env = float(np.std(formant_env))
        coeff_var = std_env / max(mean_env, 1e-8)
        if active_ratio < 0.15 or std_env < 1e-4 or coeff_var < 0.20:
            return AVSyncResult(
                passed=True,
                vad_active=False,
                lag_ms=0.0,
                peak_correlation=None,
                reason_codes=["AV_SILENT_NO_SPEECH"],
            )

        # Reject voice dubbing over a frozen or closed mouth.
        if float(np.std(lip_series)) < 0.015:
            return AVSyncResult(
                passed=False,
                vad_active=True,
                lag_ms=None,
                peak_correlation=0.0,
                reason_codes=["AV_STATIC_MOUTH_SPOOF"],
            )

        max_lag_frames = max(int(round(0.35 * fps)), 4)
        best_lag_frames, best_corr = self._cross_correlate(lip_series, formant_env, max_lag_frames)
        lag_ms = (float(best_lag_frames) / fps) * 1000.0

        if not math.isfinite(best_corr) or best_corr < self.min_correlation:
            return AVSyncResult(
                passed=False,
                vad_active=True,
                lag_ms=round(lag_ms, 2),
                peak_correlation=round(best_corr, 4),
                reason_codes=["AV_LOW_CORRELATION"],
            )

        if abs(lag_ms) > self.max_lag_ms:
            return AVSyncResult(
                passed=False,
                vad_active=True,
                lag_ms=round(lag_ms, 2),
                peak_correlation=round(best_corr, 4),
                reason_codes=["AV_DESYNC_EXCEEDED"],
            )

        return AVSyncResult(
            passed=True,
            vad_active=True,
            lag_ms=round(lag_ms, 2),
            peak_correlation=round(best_corr, 4),
            reason_codes=["AV_SYNC_PASS"],
        )

    @staticmethod
    def _extract_lip_aperture(mesh_history: Sequence[DenseMeshResult]) -> np.ndarray:
        ratios: list[float] = []
        for mesh in mesh_history:
            if not mesh.detected or mesh.landmarks_px.shape[0] <= MOUTH_RIGHT:
                ratios.append(0.0)
                continue
            pts = mesh.landmarks_px[:, :2]
            vert = float(np.linalg.norm(pts[UPPER_LIP_INNER] - pts[LOWER_LIP_INNER]))
            horiz = max(float(np.linalg.norm(pts[MOUTH_LEFT] - pts[MOUTH_RIGHT])), 1e-6)
            ratios.append(vert / horiz)
        return np.array(ratios, dtype=np.float64)

    def _extract_formant_envelope(
        self,
        pcm: np.ndarray,
        n_frames: int,
        samples_per_frame: int,
    ) -> np.ndarray:
        """Compute 300-1000 Hz open-vowel formant energy per video frame."""
        freqs = np.fft.rfftfreq(samples_per_frame, d=1.0 / self.sample_rate)
        vowel_mask = (freqs >= 300.0) & (freqs <= 1000.0)
        energies = np.zeros(n_frames, dtype=np.float64)
        win = np.hanning(samples_per_frame)
        for idx in range(n_frames):
            chunk = pcm[idx * samples_per_frame : (idx + 1) * samples_per_frame]
            spec = np.abs(np.fft.rfft(chunk * win))
            if np.any(vowel_mask):
                energies[idx] = float(np.sqrt(np.mean(spec[vowel_mask] ** 2))) / max(
                    float(samples_per_frame), 1.0
                )
        return energies

    @staticmethod
    def _cross_correlate(
        lip: np.ndarray,
        audio: np.ndarray,
        max_lag_frames: int,
    ) -> tuple[int, float]:
        a = lip - np.mean(lip)
        b = audio - np.mean(audio)
        best_lag = 0
        best_corr = -1.0
        for lag in range(-max_lag_frames, max_lag_frames + 1):
            if lag >= 0:
                sub_a = a[: len(a) - lag]
                sub_b = b[lag:]
            else:
                k = -lag
                sub_a = a[k:]
                sub_b = b[: len(b) - k]
            if len(sub_a) < 8:
                continue
            denom = float(np.linalg.norm(sub_a) * np.linalg.norm(sub_b))
            if denom > 1e-8:
                corr = float(np.dot(sub_a, sub_b) / denom)
                if corr > best_corr:
                    best_corr = corr
                    best_lag = lag
        return best_lag, best_corr
