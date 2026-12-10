"""Physical PAD (ISO/IEC 30107-3): Spatial Flashmark, MiniFASNetV2, 3D Parallax, and rPPG."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import onnxruntime as ort

from veriface.landmark_mesh import (
    CHIN,
    FOREHEAD_TOP,
    LEFT_TRAGION,
    NOSE_TIP,
    RIGHT_TRAGION,
    DenseMeshResult,
)
from veriface.schemas import AssuranceLevel, BoundingBox, ContextMetrics, ContextTier

WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "models" / "weights"


class PassivePADProtocol(Protocol):
    def predict_live_prob(self, frame_bgr: np.ndarray, bbox: BoundingBox) -> float: ...


@dataclass(frozen=True)
class LivenessResult:
    passed: bool
    fused_score: float
    assurance_level: AssuranceLevel
    flashmark_score: float | None
    passive_pad_score: float | None
    parallax_score: float | None
    rppg_score: float | None
    rppg_bpm: float | None
    reason_codes: list[str] = field(default_factory=list)


def _crop_expanded_bgr(
    frame_bgr: np.ndarray,
    bbox: BoundingBox,
    scale: float = 2.7,
    out_size: tuple[int, int] = (80, 80),
) -> np.ndarray:
    """Expand face box by 2.7x around center to capture bezel/moiré context for MiniFASNetV2."""
    src_h, src_w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    box_scale = min(scale, float(src_w - 1) / max(bbox.w, 1.0), float(src_h - 1) / max(bbox.h, 1.0))
    new_w = max(bbox.w * box_scale, 4.0)
    new_h = max(bbox.h * box_scale, 4.0)
    cx = bbox.x + 0.5 * bbox.w
    cy = bbox.y + 0.5 * bbox.h

    x0 = min(max(int(round(cx - 0.5 * new_w)), 0), src_w - 2)
    y0 = min(max(int(round(cy - 0.5 * new_h)), 0), src_h - 2)
    x1 = min(max(int(round(cx + 0.5 * new_w)), x0 + 2), src_w)
    y1 = min(max(int(round(cy + 0.5 * new_h)), y0 + 2), src_h)
    crop = frame_bgr[y0:y1, x0:x1]
    return cv2.resize(crop, out_size, interpolation=cv2.INTER_LINEAR)


class MiniFASNetPAD:
    """Apache-2.0 MiniFASNetV2 INT8/ONNX passive anti-spoofing classifier (class 1 = bona fide)."""

    def __init__(
        self,
        model_path: Path = WEIGHTS_DIR / "MiniFASNetV2.onnx",
        intra_op_threads: int = 2,
        inter_op_threads: int = 1,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Missing MiniFASNetV2 weight file: {model_path}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_threads
        opts.inter_op_num_threads = inter_op_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name

    def predict_live_prob(self, frame_bgr: np.ndarray, bbox: BoundingBox) -> float:
        crop = _crop_expanded_bgr(frame_bgr, bbox, scale=2.7, out_size=(80, 80))
        # Silent-Face-Anti-Spoofing expects raw [0, 255] float32 in BGR NCHW order.
        tensor = np.transpose(crop.astype(np.float32), (2, 0, 1))[np.newaxis, ...]
        logits = self._session.run(None, {self._input_name: tensor})[0]
        logits_1d = np.asarray(logits, dtype=np.float64).reshape(-1)
        if logits_1d.shape[0] < 2 or not np.all(np.isfinite(logits_1d)):
            return 0.0
        shifted = logits_1d - np.max(logits_1d)
        probs = np.exp(shifted) / np.sum(np.exp(shifted))
        return float(probs[1])


class BichromaticFlashmarkEvaluator:
    """Verifies constant-luminance left/right cyan-amber reflection against server sector nonces."""

    def __init__(self, min_samples: int = 8, pass_threshold: float = 0.55) -> None:
        self.min_samples = min_samples
        self.pass_threshold = pass_threshold

    def evaluate(
        self,
        samples: Sequence[tuple[int, np.ndarray, np.ndarray, float | None]],
    ) -> tuple[float, bool, list[str]]:
        if len(samples) < self.min_samples:
            return 0.0, False, ["FLASHMARK_INSUFFICIENT_SAMPLES"]

        nonces = np.array([float(s[0]) for s in samples], dtype=np.float64)
        # Cyan-vs-amber opponent axis (B - R) cancels global luminance shifts.
        left_opp = np.array([float(s[1][0] - s[1][2]) for s in samples], dtype=np.float64)
        right_opp = np.array([float(s[2][0] - s[2][2]) for s in samples], dtype=np.float64)
        spatial_diff = left_opp - right_opp

        # Reject uniform global tint shaders or unlit frames where both cheeks behave identically.
        if float(np.std(spatial_diff)) < 1.5 or float(np.std(nonces)) < 1e-6:
            return 0.0, False, ["FLASHMARK_SPATIAL_FLAT"]

        best_corr = self._best_causal_correlation(nonces, spatial_diff, max_lag=2)
        specular_vals = [s[3] for s in samples]
        spec_bonus = 0.0
        if all(v is not None for v in specular_vals):
            spec_arr = np.array(
                [float(v) for v in specular_vals if v is not None],
                dtype=np.float64,
            )
            if float(np.std(spec_arr)) > 1e-4:
                spec_corr = max(0.0, self._best_causal_correlation(nonces, spec_arr, max_lag=2))
                spec_bonus = 0.15 * spec_corr

        score = min(max(0.85 * max(best_corr, 0.0) + spec_bonus, 0.0), 1.0)
        if score >= self.pass_threshold:
            return round(score, 4), True, ["SPATIAL_FLASHMARK_PASS"]
        return round(score, 4), False, ["FLASHMARK_CORRELATION_LOW"]

    @staticmethod
    def _best_causal_correlation(sig_a: np.ndarray, sig_b: np.ndarray, max_lag: int) -> float:
        a = sig_a - np.mean(sig_a)
        b = sig_b - np.mean(sig_b)
        best = -1.0
        for lag in range(0, min(max_lag + 1, len(a) - 3)):
            sub_a = a[: len(a) - lag]
            sub_b = b[lag:]
            denom = float(np.linalg.norm(sub_a) * np.linalg.norm(sub_b))
            if denom > 1e-8:
                corr = float(np.dot(sub_a, sub_b) / denom)
                best = max(best, corr)
        return best


class Projective3DParallaxEvaluator:
    """Detects flat 2D screen/photo warps via out-of-plane nose-tip homography residual."""

    def __init__(
        self,
        min_frames: int = 6,
        min_yaw_span: float = 0.04,
        residual_threshold: float = 0.015,
    ) -> None:
        self.min_frames = min_frames
        self.min_yaw_span = min_yaw_span
        self.residual_threshold = residual_threshold

    def evaluate(self, mesh_history: Sequence[DenseMeshResult]) -> tuple[float, bool, list[str]]:
        valid = [m for m in mesh_history if m.detected and m.iod_px() >= 20.0]
        if len(valid) < self.min_frames:
            return 0.0, False, ["PARALLAX_INSUFFICIENT_MESH_FRAMES"]

        yaw_proxies = [self._yaw_ratio(m.landmarks_px) for m in valid]
        yaw_span = max(yaw_proxies) - min(yaw_proxies)
        if yaw_span < self.min_yaw_span:
            return 0.50, False, ["PARALLAX_STATIC_POSE"]

        ref_idx = int(np.argmin(yaw_proxies))
        target_idx = int(np.argmax(yaw_proxies))
        ref_pts = valid[ref_idx].landmarks_px
        tgt_pts = valid[target_idx].landmarks_px

        anchor_ids = [FOREHEAD_TOP, CHIN, LEFT_TRAGION, RIGHT_TRAGION]
        src_anchors = ref_pts[anchor_ids, :2].astype(np.float32)
        dst_anchors = tgt_pts[anchor_ids, :2].astype(np.float32)

        # Guard against collapsed or degenerate anchor quads in a translation-invariant way.
        src_area = float(cv2.contourArea(src_anchors[[0, 3, 1, 2]]))
        dst_area = float(cv2.contourArea(dst_anchors[[0, 3, 1, 2]]))
        area_ratio = dst_area / max(src_area, 1e-6)
        if src_area < 50.0 or dst_area < 50.0 or area_ratio < 0.2 or area_ratio > 5.0:
            return 0.0, False, ["PARALLAX_HOMOGRAPHY_FAILED"]

        homography, _ = cv2.findHomography(src_anchors, dst_anchors, method=0)
        if homography is None or not np.all(np.isfinite(homography)):
            return 0.0, False, ["PARALLAX_HOMOGRAPHY_FAILED"]

        ref_nose = np.array([[[ref_pts[NOSE_TIP, 0], ref_pts[NOSE_TIP, 1]]]], dtype=np.float32)
        projected_nose = cv2.perspectiveTransform(ref_nose, homography)[0, 0]
        actual_nose = tgt_pts[NOSE_TIP, :2]

        iod = max(valid[target_idx].iod_px(), 1.0)
        norm_residual = float(np.linalg.norm(actual_nose - projected_nose) / iod)
        if not math.isfinite(norm_residual):
            return 0.0, False, ["PLANAR_PARALLAX_REJECT"]

        score = min(norm_residual / (self.residual_threshold * 2.5), 1.0)
        if norm_residual >= self.residual_threshold:
            return round(score, 4), True, ["PARALLAX_3D_PASS"]
        return round(score, 4), False, ["PLANAR_PARALLAX_REJECT"]

    @staticmethod
    def _yaw_ratio(landmarks_px: np.ndarray) -> float:
        nose_x = float(landmarks_px[NOSE_TIP, 0])
        left_x = float(landmarks_px[LEFT_TRAGION, 0])
        right_x = float(landmarks_px[RIGHT_TRAGION, 0])
        span = max(abs(right_x - left_x), 1e-6)
        return ((nose_x - left_x) - (right_x - nose_x)) / span


class RPPGSignalEvaluator:
    """SNR-gated background-subtracted cardiac pulse detector (0.7-3.5 Hz / 42-210 BPM)."""

    def evaluate(
        self,
        skin_rgb_series: np.ndarray,
        bg_rgb_series: np.ndarray,
        fps: float,
        glare_clip_ratio: float,
    ) -> tuple[float, bool, float | None]:
        if glare_clip_ratio >= 0.08 or fps < 12.0 or len(skin_rgb_series) < 45:
            return 0.0, False, None

        # Subtract background green variation to suppress ambient room flicker.
        signal = skin_rgb_series[:, 1].astype(np.float64) - bg_rgb_series[:, 1].astype(np.float64)
        signal = signal - np.mean(signal)
        if float(np.std(signal)) < 1e-5:
            return 0.0, True, None

        windowed = signal * np.hanning(len(signal))
        freqs = np.fft.rfftfreq(len(windowed), d=1.0 / fps)
        power = np.abs(np.fft.rfft(windowed)) ** 2

        band_mask = (freqs >= 0.7) & (freqs <= 3.5)
        if not np.any(band_mask):
            return 0.0, True, None

        band_freqs = freqs[band_mask]
        band_power = power[band_mask]
        peak_idx = int(np.argmax(band_power))
        peak_power = float(band_power[peak_idx])
        noise_floor = max(float(np.median(band_power)), 1e-8)
        snr = peak_power / noise_floor

        bpm = float(band_freqs[peak_idx] * 60.0)
        score = min(max((snr - 1.5) / 6.0, 0.0), 1.0)
        return round(score, 4), True, round(bpm, 1)


class AdaptiveLivenessEngine:
    """Fuses physical PAD signals according to ContextTier and emits explicit AssuranceLevel."""

    def __init__(
        self,
        passive_pad: PassivePADProtocol | None = None,
        flashmark: BichromaticFlashmarkEvaluator | None = None,
        parallax: Projective3DParallaxEvaluator | None = None,
        rppg: RPPGSignalEvaluator | None = None,
        pass_threshold: float = 0.58,
    ) -> None:
        self.passive_pad: PassivePADProtocol = passive_pad or MiniFASNetPAD()
        self.flashmark = flashmark or BichromaticFlashmarkEvaluator()
        self.parallax = parallax or Projective3DParallaxEvaluator()
        self.rppg = rppg or RPPGSignalEvaluator()
        self.pass_threshold = pass_threshold

    def evaluate(
        self,
        frame_bgr: np.ndarray,
        bbox: BoundingBox | None,
        context: ContextMetrics,
        mesh_history: Sequence[DenseMeshResult] | None = None,
        flash_samples: Sequence[tuple[int, np.ndarray, np.ndarray, float | None]] | None = None,
        skin_rgb_series: np.ndarray | None = None,
        bg_rgb_series: np.ndarray | None = None,
        measured_fps: float = 30.0,
    ) -> LivenessResult:
        if bbox is None or context.tier == ContextTier.TIER_4_FAR_LOW_RES:
            return LivenessResult(
                passed=False,
                fused_score=0.0,
                assurance_level=AssuranceLevel.LOW_RECOGNITION_ONLY,
                flashmark_score=None,
                passive_pad_score=None,
                parallax_score=None,
                rppg_score=None,
                rppg_bpm=None,
                reason_codes=["LIVENESS_WARN_TOO_FAR"],
            )

        reasons: list[str] = []
        passive_score = self.passive_pad.predict_live_prob(frame_bgr, bbox)
        if not math.isfinite(passive_score):
            return self._fail_closed(context.max_achievable_assurance, "PAD_NON_FINITE")

        parallax_score = 0.5
        if mesh_history is not None:
            parallax_score, _, p_codes = self.parallax.evaluate(mesh_history)
            reasons.extend(p_codes)

        rppg_score = 0.0
        rppg_active = False
        rppg_bpm: float | None = None
        if skin_rgb_series is not None and bg_rgb_series is not None:
            rppg_score, rppg_active, rppg_bpm = self.rppg.evaluate(
                skin_rgb_series,
                bg_rgb_series,
                fps=measured_fps,
                glare_clip_ratio=context.glare_clip_ratio,
            )
            if not rppg_active:
                reasons.append("RPPG_DISABLED_BY_GLARE_OR_FPS")

        def _fuse_passive(p_score: float, par_score: float) -> float:
            if rppg_active:
                return 0.50 * p_score + 0.40 * par_score + 0.10 * rppg_score
            return (0.50 * p_score + 0.40 * par_score) / 0.90

        flash_score: float | None = None
        flash_gate_ok = True
        if context.tier == ContextTier.TIER_1_INDOOR_CLOSE:
            if flash_samples:
                flash_score, flash_gate_ok, f_codes = self.flashmark.evaluate(flash_samples)
                reasons.extend(f_codes)
                if "FLASHMARK_INSUFFICIENT_SAMPLES" in f_codes:
                    fused = _fuse_passive(passive_score, parallax_score)
                    assurance = AssuranceLevel.MEDIUM_PASSIVE_PAD
                else:
                    if rppg_active:
                        fused = (
                            0.40 * flash_score
                            + 0.30 * passive_score
                            + 0.25 * parallax_score
                            + 0.05 * rppg_score
                        )
                    else:
                        fused = (
                            0.40 * flash_score + 0.30 * passive_score + 0.25 * parallax_score
                        ) / 0.95
                    assurance = AssuranceLevel.HIGH_ACTIVE_OPTICAL
            else:
                # Without active Flashmark burst samples, Tier 1 cannot claim HIGH_ACTIVE_OPTICAL.
                reasons.append("ACTIVE_FLASHMARK_PENDING")
                fused = _fuse_passive(passive_score, parallax_score)
                assurance = AssuranceLevel.MEDIUM_PASSIVE_PAD
        else:
            # Tier 2 (Outdoor Glare) and Tier 3 (Mid-Range): Flashmark physically disabled.
            reasons.append("FLASHMARK_DISABLED_CONTEXT")
            fused = _fuse_passive(passive_score, parallax_score)
            assurance = AssuranceLevel.MEDIUM_PASSIVE_PAD

        # Active Flashmark is a hard gate in Tier 1 so passive+parallax alone cannot pass avatars.
        passed = fused >= self.pass_threshold and passive_score >= 0.45 and flash_gate_ok
        if not passed:
            reasons.append("LIVENESS_SCORE_BELOW_THRESHOLD")

        return LivenessResult(
            passed=passed,
            fused_score=round(fused, 4),
            assurance_level=assurance,
            flashmark_score=flash_score,
            passive_pad_score=round(passive_score, 4),
            parallax_score=round(parallax_score, 4),
            rppg_score=round(rppg_score, 4),
            rppg_bpm=rppg_bpm,
            reason_codes=reasons,
        )

    @staticmethod
    def _fail_closed(assurance: AssuranceLevel, reason: str) -> LivenessResult:
        return LivenessResult(
            passed=False,
            fused_score=0.0,
            assurance_level=assurance,
            flashmark_score=None,
            passive_pad_score=0.0,
            parallax_score=None,
            rppg_score=None,
            rppg_bpm=None,
            reason_codes=[reason],
        )
