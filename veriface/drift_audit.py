"""Unlinkable window-aggregated (N >= 50) covariate drift and ITA-deg calibration sidecar."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from veriface.schemas import AssuranceLevel, ContextTier

ITA_BANDS: tuple[str, ...] = (
    "very_light",
    "light",
    "intermediate",
    "tan",
    "brown",
    "dark",
)


def compute_ita_degrees(cheek_bgr_patch: np.ndarray) -> float:
    """Compute CIE L*a*b* Individual Typology Angle (ITA deg) on diffuse skin pixels."""
    if cheek_bgr_patch.ndim != 3 or cheek_bgr_patch.size == 0:
        return 0.0
    lab = cv2.cvtColor(cheek_bgr_patch, cv2.COLOR_BGR2Lab).astype(np.float64)
    l_star = float(np.mean(lab[:, :, 0])) * (100.0 / 255.0)
    b_star = float(np.mean(lab[:, :, 2])) - 128.0
    return math.degrees(math.atan2(l_star - 50.0, b_star if abs(b_star) > 1e-4 else 1e-4))


def classify_ita_band(ita_deg: float) -> str:
    """Map Individual Typology Angle into standard Chardon/Del Bino reflectance bins."""
    if ita_deg > 55.0:
        return "very_light"
    if ita_deg > 41.0:
        return "light"
    if ita_deg > 28.0:
        return "intermediate"
    if ita_deg > 10.0:
        return "tan"
    if ita_deg > -30.0:
        return "brown"
    return "dark"


@dataclass(frozen=True)
class _VolatileObservation:
    tier: str
    assurance: str
    glare_clip_ratio: float
    latency_ms: float
    passed: bool
    ita_band: str | None


class DriftAuditSidecar:
    """Buffers operational telemetry in RAM and flushes unlinkable aggregate batches (N >= 50)."""

    def __init__(
        self,
        output_path: Path | None = None,
        min_batch_size: int = 50,
    ) -> None:
        self.output_path = output_path
        self.min_batch_size = max(min_batch_size, 1)
        self._buffer: list[_VolatileObservation] = []
        self.flushed_batches: list[dict[str, object]] = []

    def record(
        self,
        tier: ContextTier,
        assurance: AssuranceLevel,
        glare_clip_ratio: float,
        latency_ms: float,
        passed: bool,
        cheek_bgr_patch: np.ndarray | None = None,
    ) -> bool:
        """Record an anonymized observation; returns True only when a batch >= N flushes."""
        ita_band: str | None = None
        if cheek_bgr_patch is not None and glare_clip_ratio < 0.05:
            ita_band = classify_ita_band(compute_ita_degrees(cheek_bgr_patch))

        self._buffer.append(
            _VolatileObservation(
                tier=tier.value,
                assurance=assurance.value,
                glare_clip_ratio=glare_clip_ratio,
                latency_ms=latency_ms,
                passed=passed,
                ita_band=ita_band,
            )
        )
        if len(self._buffer) >= self.min_batch_size:
            self._flush_batch()
            return True
        return False

    def latest_summary(self) -> dict[str, object] | None:
        if not self.flushed_batches:
            return None
        return self.flushed_batches[-1]

    def _flush_batch(self) -> None:
        batch = self._buffer
        self._buffer = []

        latencies = np.array([obs.latency_ms for obs in batch], dtype=np.float64)
        tier_counts: dict[str, int] = {}
        assurance_counts: dict[str, int] = {}
        ita_totals: dict[str, int] = {band: 0 for band in ITA_BANDS}
        ita_false_rejects: dict[str, int] = {band: 0 for band in ITA_BANDS}

        glare_events = 0
        pass_count = 0
        for obs in batch:
            tier_counts[obs.tier] = tier_counts.get(obs.tier, 0) + 1
            assurance_counts[obs.assurance] = assurance_counts.get(obs.assurance, 0) + 1
            if obs.glare_clip_ratio >= 0.08:
                glare_events += 1
            if obs.passed:
                pass_count += 1
            if obs.ita_band is not None:
                ita_totals[obs.ita_band] += 1
                if not obs.passed:
                    ita_false_rejects[obs.ita_band] += 1

        summary: dict[str, object] = {
            "flushed_at_utc": datetime.now(UTC).isoformat(),
            "batch_size": len(batch),
            "pass_rate": round(pass_count / len(batch), 4),
            "glare_event_count": glare_events,
            "latency_p50_ms": round(float(np.percentile(latencies, 50)), 3),
            "latency_p95_ms": round(float(np.percentile(latencies, 95)), 3),
            "tier_counts": tier_counts,
            "assurance_counts": assurance_counts,
            "ita_totals": ita_totals,
            "ita_false_rejects": ita_false_rejects,
        }
        self.flushed_batches.append(summary)

        if self.output_path is not None:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            with self.output_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(summary, sort_keys=True) + "\n")
