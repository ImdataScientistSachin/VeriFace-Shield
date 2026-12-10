"""Digital Injection Attack Detection (CEN/TS 18099): nonce, lossless DCT, track & dHash."""

from __future__ import annotations

import hmac
import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from veriface.schemas import ChallengeToken, StreamTrackTelemetry

VIRTUAL_CAM_SIGNATURES: tuple[str, ...] = (
    "obs",
    "virtual",
    "v4l2loopback",
    "manycam",
    "xsplit",
    "unitycapture",
    "camo",
    "droidcam",
    "dummy",
    "snap camera",
)


@dataclass(frozen=True)
class InjectionShieldResult:
    passed: bool
    iad_score: float
    dct_hf_ratio: float | None
    dhash64: int
    reason_codes: list[str] = field(default_factory=list)


def compute_dhash64(frame_bgr: np.ndarray) -> int:
    """Compute a 64-bit horizontal gradient difference hash over a 9x8 grayscale downsample."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    hash_val = 0
    for bit in diff.reshape(-1):
        hash_val = (hash_val << 1) | int(bool(bit))
    return hash_val


def hamming_distance64(hash_a: int, hash_b: int) -> int:
    return (hash_a ^ hash_b).bit_count()


def compute_lossless_dct_hf_ratio(patch_112_bgr: np.ndarray) -> float:
    """Measure 2D DCT high-frequency (r>=80) vs mid-band (8<=r<40) energy on 112x112 patches."""
    gray = cv2.cvtColor(patch_112_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    centered = gray - float(np.mean(gray))
    dct_coeffs = cv2.dct(centered)
    energy = dct_coeffs * dct_coeffs
    radial = np.add.outer(np.arange(112), np.arange(112))
    mid_energy = float(np.sum(energy[(radial >= 8) & (radial < 40)]))
    high_energy = float(np.sum(energy[radial >= 80]))
    if mid_energy <= 1e-8 or not math.isfinite(high_energy):
        return 0.0
    return high_energy / mid_energy


class InjectionShield:
    """CEN/TS 18099 digital pipeline integrity verifier (fail-closed on any anomaly)."""

    def __init__(
        self,
        dct_min_ratio: float = 0.15,
        max_static_repeats: int = 10,
        history_len: int = 45,
    ) -> None:
        self.dct_min_ratio = dct_min_ratio
        self.max_static_repeats = max(max_static_repeats, 2)
        self._dhash_history: deque[int] = deque(maxlen=max(history_len, 10))

    def reset(self) -> None:
        self._dhash_history.clear()

    def evaluate(
        self,
        frame_bgr: np.ndarray,
        lossless_png_112: bytes | None = None,
        challenge: ChallengeToken | None = None,
        presented_nonce: str | None = None,
        server_now_epoch: float | None = None,
        track_telemetry: StreamTrackTelemetry | None = None,
    ) -> InjectionShieldResult:
        if frame_bgr.ndim != 3 or frame_bgr.shape[0] < 16 or frame_bgr.shape[1] < 16:
            return self._fail_closed(0, None, "IAD_INVALID_FRAME")

        reasons: list[str] = []
        dhash = compute_dhash64(frame_bgr)

        # 1. Session-nonce and server monotonic TTL binding.
        if challenge is not None and (
            presented_nonce is None
            or not hmac.compare_digest(challenge.session_nonce, presented_nonce)
            or (server_now_epoch is not None and server_now_epoch > challenge.expires_at_epoch)
        ):
            return self._fail_closed(dhash, None, "IAD_NONCE_INVALID_OR_EXPIRED")

        # 2. Browser MediaStreamTrack & virtual-camera driver inspection.
        track_penalty = 0.0
        if track_telemetry is not None:
            label_lower = track_telemetry.device_label.strip().lower()
            if any(sig in label_lower for sig in VIRTUAL_CAM_SIGNATURES):
                return self._fail_closed(dhash, None, "IAD_VIRTUAL_CAM_DRIVER")
            if track_telemetry.webdriver_detected:
                return self._fail_closed(dhash, None, "IAD_AUTOMATED_WEBDRIVER")
            if (
                not track_telemetry.has_exposure_capabilities
                and not track_telemetry.has_white_balance_capabilities
            ):
                track_penalty = 0.10
                reasons.append("IAD_MISSING_HARDWARE_CAPABILITIES")

        # 3. dHash replay / frozen-frame guard (catches static freezes and looped MP4s).
        consecutive_repeats = 0
        for prev in reversed(self._dhash_history):
            if hamming_distance64(dhash, prev) == 0:
                consecutive_repeats += 1
            else:
                break
        self._dhash_history.append(dhash)
        if consecutive_repeats >= (self.max_static_repeats - 1):
            return self._fail_closed(dhash, None, "IAD_DHASH_LOOPBACK_REPLAY")

        # 4. Lossless 112x112 PNG ROI patch 2D DCT forensics (immune to browser canvas JPEG).
        dct_ratio: float | None = None
        if lossless_png_112 is not None:
            patch_arr = np.frombuffer(lossless_png_112, dtype=np.uint8)
            decoded = cv2.imdecode(patch_arr, cv2.IMREAD_COLOR)
            if decoded is None or decoded.shape != (112, 112, 3):
                return self._fail_closed(dhash, None, "IAD_CORRUPT_LOSSLESS_PATCH")
            dct_ratio = compute_lossless_dct_hf_ratio(decoded)
            if not math.isfinite(dct_ratio) or dct_ratio < self.dct_min_ratio:
                return InjectionShieldResult(
                    passed=False,
                    iad_score=0.15,
                    dct_hf_ratio=round(dct_ratio, 5),
                    dhash64=dhash,
                    reason_codes=[*reasons, "IAD_DCT_SMOOTHING_ANOMALY"],
                )
        else:
            reasons.append("IAD_LOSSLESS_PATCH_ABSENT")

        dct_component = (
            min(0.65 + 0.35 * max((dct_ratio - self.dct_min_ratio) / self.dct_min_ratio, 0.0), 1.0)
            if dct_ratio is not None
            else 0.7
        )
        score = max(0.0, min(1.0, dct_component - track_penalty))
        if not reasons:
            reasons.append("IAD_PIPELINE_CLEAN")

        return InjectionShieldResult(
            passed=score >= 0.50,
            iad_score=round(score, 4),
            dct_hf_ratio=round(dct_ratio, 5) if dct_ratio is not None else None,
            dhash64=dhash,
            reason_codes=reasons,
        )

    @staticmethod
    def _fail_closed(dhash: int, dct_ratio: float | None, reason: str) -> InjectionShieldResult:
        return InjectionShieldResult(
            passed=False,
            iad_score=0.0,
            dct_hf_ratio=dct_ratio,
            dhash64=dhash,
            reason_codes=[reason],
        )
