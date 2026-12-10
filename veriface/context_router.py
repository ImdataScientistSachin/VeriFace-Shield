"""FOV-calibrated pinhole range, glare clipping, focus, and AssuranceLevel context router."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from veriface.schemas import AssuranceLevel, BoundingBox, ContextMetrics, ContextTier

DEFAULT_POLICY_PATH = Path(__file__).resolve().parent.parent / "config" / "default_policy.yaml"

# Anthropometric mean dimensions in meters used for pinhole distance estimation.
MEAN_BIZYGOMATIC_WIDTH_M = 0.140
MEAN_INTER_OCULAR_M = 0.063


@dataclass(frozen=True)
class RouterThresholds:
    default_hfov_deg: float = 65.0
    tier1_max_distance_m: float = 0.9
    tier3_max_distance_m: float = 2.2
    glare_clip_threshold: float = 0.08
    high_luma_threshold: float = 210.0
    min_iod_px: float = 28.0
    min_fps_for_temporal: float = 12.0

    @classmethod
    def from_yaml(cls, policy_path: Path = DEFAULT_POLICY_PATH) -> RouterThresholds:
        if not policy_path.exists():
            return cls()
        raw = yaml.safe_load(policy_path.read_text(encoding="utf-8")) or {}
        section = raw.get("context_router", {})
        return cls(
            default_hfov_deg=float(section.get("default_hfov_deg", 65.0)),
            tier1_max_distance_m=float(section.get("tier1_max_distance_m", 0.9)),
            tier3_max_distance_m=float(section.get("tier3_max_distance_m", 2.2)),
            glare_clip_threshold=float(section.get("glare_clip_threshold", 0.08)),
            high_luma_threshold=float(section.get("high_luma_threshold", 210.0)),
            min_iod_px=float(section.get("min_iod_px", 28.0)),
            min_fps_for_temporal=float(section.get("min_fps_for_temporal", 12.0)),
        )


def compute_focal_length_px(frame_width_px: int, hfov_deg: float) -> float:
    """Convert horizontal field-of-view (degrees) and frame width into pinhole focal length (px)."""
    clamped_fov = min(max(hfov_deg, 30.0), 130.0)
    half_rad = math.radians(clamped_fov * 0.5)
    denom = 2.0 * math.tan(half_rad)
    return float(frame_width_px) / max(denom, 1e-6)


class ContextRouter:
    """Classifies illumination, physical distance, and honest AssuranceLevel in ~1 ms."""

    def __init__(self, thresholds: RouterThresholds | None = None) -> None:
        self.thresholds = thresholds or RouterThresholds.from_yaml()

    def evaluate(
        self,
        frame_bgr: np.ndarray,
        bbox: BoundingBox | None = None,
        landmarks_5pt: np.ndarray | None = None,
        hfov_deg: float | None = None,
        measured_fps: float | None = None,
    ) -> ContextMetrics:
        if frame_bgr.ndim != 3 or frame_bgr.shape[0] < 8 or frame_bgr.shape[1] < 8:
            raise ValueError("Expected non-empty 3-channel BGR image in ContextRouter.evaluate.")

        frame_w = int(frame_bgr.shape[1])
        roi = self._extract_roi(frame_bgr, bbox)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        mean_luma = float(np.mean(gray))
        # Subsample 8x8 grid for ambient background glare so intermediate KLT stays <10 ms.
        max_channel = np.max(roi, axis=2)
        glare_clip_ratio = float(np.mean(max_channel >= 250))
        ambient_clip_ratio = float(np.mean(np.max(frame_bgr[::8, ::8], axis=2) >= 250))
        raw_blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        blur_variance = raw_blur if math.isfinite(raw_blur) and raw_blur >= 0.0 else 0.0

        reasons: list[str] = []
        if bbox is None:
            reasons.append("NO_FACE_ROI")
            return ContextMetrics(
                mean_luma=mean_luma,
                glare_clip_ratio=min(max(glare_clip_ratio, 0.0), 1.0),
                blur_variance=blur_variance,
                estimated_distance_m=None,
                inter_ocular_px=None,
                tier=ContextTier.TIER_4_FAR_LOW_RES,
                max_achievable_assurance=AssuranceLevel.NONE,
                reason_codes=reasons,
            )

        active_hfov = hfov_deg if hfov_deg is not None else self.thresholds.default_hfov_deg
        focal_px = compute_focal_length_px(frame_w, active_hfov)
        z_from_box = (MEAN_BIZYGOMATIC_WIDTH_M * focal_px) / max(bbox.w, 1.0)

        iod_px: float | None = None
        estimated_z = z_from_box
        if landmarks_5pt is not None and landmarks_5pt.shape == (5, 2):
            eye_delta = landmarks_5pt[1] - landmarks_5pt[0]
            iod_val = float(np.linalg.norm(eye_delta))
            if iod_val > 1.0 and math.isfinite(iod_val):
                iod_px = iod_val
                z_from_iod = (MEAN_INTER_OCULAR_M * focal_px) / iod_val
                # Blend box width with inter-ocular distance to reduce jitter under slight yaw.
                estimated_z = 0.6 * z_from_box + 0.4 * z_from_iod

        low_fps = measured_fps is not None and measured_fps < self.thresholds.min_fps_for_temporal
        if low_fps:
            reasons.append("WARN_LOW_FPS")

        too_far = estimated_z > self.thresholds.tier3_max_distance_m or (
            iod_px is not None and iod_px < self.thresholds.min_iod_px
        )
        if too_far:
            reasons.append("WARN_TOO_FAR")
            return ContextMetrics(
                mean_luma=mean_luma,
                glare_clip_ratio=glare_clip_ratio,
                blur_variance=blur_variance,
                estimated_distance_m=round(estimated_z, 3),
                inter_ocular_px=round(iod_px, 2) if iod_px is not None else None,
                tier=ContextTier.TIER_4_FAR_LOW_RES,
                max_achievable_assurance=AssuranceLevel.LOW_RECOGNITION_ONLY,
                reason_codes=reasons,
            )

        is_glare = (
            glare_clip_ratio >= self.thresholds.glare_clip_threshold
            or ambient_clip_ratio >= 0.12
            or mean_luma >= self.thresholds.high_luma_threshold
        )
        if is_glare:
            reasons.append("SOLAR_GLARE_PASSIVE_ROUTING")
            assurance = (
                AssuranceLevel.LOW_RECOGNITION_ONLY
                if low_fps
                else AssuranceLevel.MEDIUM_PASSIVE_PAD
            )
            return ContextMetrics(
                mean_luma=mean_luma,
                glare_clip_ratio=glare_clip_ratio,
                blur_variance=blur_variance,
                estimated_distance_m=round(estimated_z, 3),
                inter_ocular_px=round(iod_px, 2) if iod_px is not None else None,
                tier=ContextTier.TIER_2_OUTDOOR_GLARE,
                max_achievable_assurance=assurance,
                reason_codes=reasons,
            )

        if estimated_z <= self.thresholds.tier1_max_distance_m:
            assurance = (
                AssuranceLevel.LOW_RECOGNITION_ONLY
                if low_fps
                else AssuranceLevel.HIGH_ACTIVE_OPTICAL
            )
            return ContextMetrics(
                mean_luma=mean_luma,
                glare_clip_ratio=glare_clip_ratio,
                blur_variance=blur_variance,
                estimated_distance_m=round(estimated_z, 3),
                inter_ocular_px=round(iod_px, 2) if iod_px is not None else None,
                tier=ContextTier.TIER_1_INDOOR_CLOSE,
                max_achievable_assurance=assurance,
                reason_codes=reasons,
            )

        reasons.append("MID_RANGE_PASSIVE_ROUTING")
        assurance = (
            AssuranceLevel.LOW_RECOGNITION_ONLY if low_fps else AssuranceLevel.MEDIUM_PASSIVE_PAD
        )
        return ContextMetrics(
            mean_luma=mean_luma,
            glare_clip_ratio=glare_clip_ratio,
            blur_variance=blur_variance,
            estimated_distance_m=round(estimated_z, 3),
            inter_ocular_px=round(iod_px, 2) if iod_px is not None else None,
            tier=ContextTier.TIER_3_MID_RANGE,
            max_achievable_assurance=assurance,
            reason_codes=reasons,
        )

    @staticmethod
    def _extract_roi(frame_bgr: np.ndarray, bbox: BoundingBox | None) -> np.ndarray:
        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        if bbox is not None:
            x0 = max(int(bbox.x), 0)
            y0 = max(int(bbox.y), 0)
            x1 = min(int(bbox.x + bbox.w), w)
            y1 = min(int(bbox.y + bbox.h), h)
            if x1 - x0 >= 4 and y1 - y0 >= 4:
                return frame_bgr[y0:y1, x0:x1]

        # Sample central quadrant when no valid on-screen face box exists yet.
        y0, y1 = h // 4, max((3 * h) // 4, h // 4 + 4)
        x0, x1 = w // 4, max((3 * w) // 4, w // 4 + 4)
        return frame_bgr[y0:y1, x0:x1]
