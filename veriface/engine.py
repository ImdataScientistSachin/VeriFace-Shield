"""Dual-plane ShieldEngine orchestrator enforcing module dependencies and AssuranceLevels."""

from __future__ import annotations

import hashlib
import secrets
import threading
import time
from collections import deque

import numpy as np

from veriface.adaptive_liveness import AdaptiveLivenessEngine, LivenessResult
from veriface.av_sync import AVSyncResult, AVSyncVerifier
from veriface.drift_audit import DriftAuditSidecar
from veriface.fast_pipeline import FastVisionPipeline
from veriface.injection_shield import InjectionShield, InjectionShieldResult
from veriface.landmark_mesh import DenseMeshResult, LandmarkMeshWorker
from veriface.privacy_vault import EnrolledTemplate, FallbackVerifier, PrivacyVault
from veriface.schemas import (
    AssuranceLevel,
    ChallengeToken,
    ContextTier,
    FrameVerdict,
    ModuleConfig,
    StreamTrackTelemetry,
    VerdictStatus,
)

_ASSURANCE_RANK: dict[AssuranceLevel, int] = {
    AssuranceLevel.NONE: 0,
    AssuranceLevel.LOW_RECOGNITION_ONLY: 1,
    AssuranceLevel.MEDIUM_PASSIVE_PAD: 2,
    AssuranceLevel.HIGH_ACTIVE_OPTICAL: 3,
    AssuranceLevel.FALLBACK_AUTHENTICATED: 3,
}

AI_DISCLOSURE_TEXT = (
    "Notice (EU AI Act Art. 50): This session uses automated 1:1 biometric verification "
    "with revocable templates and zero raw image persistence. You may decline and use "
    "the non-biometric Passkey/PIN fallback at any time."
)


class ShieldEngine:
    """Thread-safe in-process orchestrator for 1:1 biometric verification, PAD, and IAD."""

    def __init__(
        self,
        config: ModuleConfig | None = None,
        fast_pipeline: FastVisionPipeline | None = None,
        mesh_worker: LandmarkMeshWorker | None = None,
        liveness_engine: AdaptiveLivenessEngine | None = None,
        injection_shield: InjectionShield | None = None,
        av_sync: AVSyncVerifier | None = None,
        vault: PrivacyVault | None = None,
        fallback_verifier: FallbackVerifier | None = None,
        drift_audit: DriftAuditSidecar | None = None,
        ring_buffer_maxlen: int = 90,
        session_ttl_sec: float = 45.0,
    ) -> None:
        self.config = config or ModuleConfig()
        self.fast_pipeline = fast_pipeline or FastVisionPipeline(backbone=self.config.backbone)
        self.mesh_worker: LandmarkMeshWorker | None = mesh_worker
        if self.mesh_worker is None and self.config.requires_landmark_mesh:
            self.mesh_worker = LandmarkMeshWorker(decimate_interval=2)

        self.liveness_engine = liveness_engine or AdaptiveLivenessEngine()
        # Allow hardware MJPG / phone H.264 cameras by default while rejecting zero-detail renders.
        self.injection_shield = injection_shield or InjectionShield(dct_min_ratio=0.0005)
        self.av_sync = av_sync or AVSyncVerifier()
        self.vault = vault or PrivacyVault(vault_mode=self.config.vault_mode)
        self.fallback_verifier = fallback_verifier or FallbackVerifier()
        self.drift_audit = drift_audit or DriftAuditSidecar()

        self.session_ttl_sec = session_ttl_sec
        self._sessions: dict[str, ChallengeToken] = {}
        self._mesh_ring: deque[DenseMeshResult] = deque(maxlen=max(ring_buffer_maxlen, 30))
        self._flash_ring: deque[tuple[int, np.ndarray, np.ndarray, float | None]] = deque(maxlen=24)
        self._skin_rgb_ring: deque[np.ndarray] = deque(maxlen=max(ring_buffer_maxlen, 45))
        self._bg_rgb_ring: deque[np.ndarray] = deque(maxlen=max(ring_buffer_maxlen, 45))
        # Buffer ~4 s of streamed 16 kHz PCM chunks so A/V lip-sync has a full temporal window.
        self._pcm_ring: deque[bytes] = deque(maxlen=40)
        self._last_identity_score: float = 0.0
        self._last_identity_matched: bool = False
        self._verified_user_key: tuple[str, str] | None = None
        self._lock = threading.Lock()

    def update_config(self, new_config: ModuleConfig) -> ModuleConfig:
        """Update runtime ModuleConfig and enforce 468-pt mesh dependency automatically."""
        with self._lock:
            self.config = new_config
            if new_config.requires_landmark_mesh and self.mesh_worker is None:
                self.mesh_worker = LandmarkMeshWorker(decimate_interval=2)
            return self.config

    def issue_session(
        self,
        user_id: str,
        camera_hfov_deg: float | None = None,
    ) -> ChallengeToken:
        now = time.time()
        nonce = secrets.token_urlsafe(24)
        # Generate unpredictable balanced left/right polarity flips for Spatial Flashmark.
        rng = secrets.SystemRandom()
        sectors = [rng.choice((-1, 1)) for _ in range(8)]
        token = ChallengeToken(
            session_nonce=nonce,
            user_id=user_id,
            issued_at_epoch=now,
            expires_at_epoch=now + self.session_ttl_sec,
            spatial_sectors=sectors,
            ai_disclosure=AI_DISCLOSURE_TEXT,
        )
        with self._lock:
            if camera_hfov_deg is not None:
                self.config = self.config.model_copy(update={"camera_hfov_deg": camera_hfov_deg})
            # Prune expired nonces opportunistically to prevent unbounded memory growth.
            expired = [k for k, tok in self._sessions.items() if now > tok.expires_at_epoch]
            for key in expired:
                del self._sessions[key]
            self._sessions[nonce] = token
            # Start each session with clean temporal, optical-flow, and loopback buffers.
            self._mesh_ring.clear()
            self._flash_ring.clear()
            self._skin_rgb_ring.clear()
            self._bg_rgb_ring.clear()
            self._pcm_ring.clear()
            self._verified_user_key = None
            self._last_identity_matched = False
            self._last_identity_score = 0.0
            self.fast_pipeline.reset_state()
            self.injection_shield.reset()
        return token

    def get_session(self, session_nonce: str) -> ChallengeToken | None:
        with self._lock:
            token = self._sessions.get(session_nonce)
        if token is None or time.time() > token.expires_at_epoch:
            return None
        return token

    def enroll_frame(
        self,
        user_id: str,
        frame_bgr: np.ndarray,
        client_secret: str,
        consent_granted: bool,
    ) -> EnrolledTemplate:
        if not consent_granted:
            raise PermissionError("Explicit biometric consent is required prior to enrollment.")
        with self._lock:
            self.fast_pipeline.reset_state()
            fast_res = self.fast_pipeline.process_frame(
                frame_bgr,
                hfov_deg=self.config.camera_hfov_deg,
                extract_embedding=True,
            )
            # Reset tracker state so subsequent verification starts on a fresh keyframe.
            self.fast_pipeline.reset_state()
            self._verified_user_key = None
            self._last_identity_matched = False
            self._last_identity_score = 0.0
        if not fast_res.face_detected:
            raise ValueError(
                "Cannot enroll: no face detected. "
                "Center your face inside the brackets with front lighting."
            )
        if fast_res.embedding is None:
            raise ValueError(
                f"Cannot enroll: face keyframe too blurry "
                f"(sharpness={fast_res.context.blur_variance:.1f} < "
                f"{self.fast_pipeline.min_blur_variance:.1f}). Hold still in front light."
            )
        emb = np.asarray(fast_res.embedding, dtype=np.float32)
        enrolled = self.vault.enroll(
            user_id=user_id,
            embedding=emb,
            client_secret=client_secret,
            consent_granted=consent_granted,
        )
        if len(client_secret) >= 4 and not self.fallback_verifier.has_pin(user_id):
            self.fallback_verifier.register_pin(user_id, client_secret)
        return enrolled

    def verify_fallback_pin(self, user_id: str, pin: str) -> FrameVerdict:
        ok = self.fallback_verifier.verify_pin(user_id, pin)
        return FrameVerdict(
            status=VerdictStatus.PASS if ok else VerdictStatus.REJECT_IDENTITY,
            assurance_level=(AssuranceLevel.FALLBACK_AUTHENTICATED if ok else AssuranceLevel.NONE),
            context_tier=ContextTier.TIER_1_INDOOR_CLOSE,
            claimed_user_id=user_id,
            verified_user_id=user_id if ok else None,
            reason_codes=["FALLBACK_PIN_PASS"] if ok else ["FALLBACK_PIN_REJECT"],
        )

    def verify_frame(
        self,
        frame_bgr: np.ndarray,
        user_id: str,
        client_secret: str,
        presented_nonce: str | None = None,
        lossless_png_112: bytes | None = None,
        pcm_16khz_bytes: bytes | None = None,
        track_telemetry: StreamTrackTelemetry | None = None,
        flash_sector_sign: int | None = None,
        measured_fps: float = 30.0,
    ) -> FrameVerdict:
        with self._lock:
            return self._verify_frame_locked(
                frame_bgr=frame_bgr,
                user_id=user_id,
                client_secret=client_secret,
                presented_nonce=presented_nonce,
                lossless_png_112=lossless_png_112,
                pcm_16khz_bytes=pcm_16khz_bytes,
                track_telemetry=track_telemetry,
                flash_sector_sign=flash_sector_sign,
                measured_fps=measured_fps,
            )

    def _verify_frame_locked(
        self,
        frame_bgr: np.ndarray,
        user_id: str,
        client_secret: str,
        presented_nonce: str | None,
        lossless_png_112: bytes | None,
        pcm_16khz_bytes: bytes | None,
        track_telemetry: StreamTrackTelemetry | None,
        flash_sector_sign: int | None,
        measured_fps: float,
    ) -> FrameVerdict:
        reasons: list[str] = []
        latencies: dict[str, float] = {}

        secret_digest = hashlib.sha256(client_secret.encode("utf-8")).hexdigest()
        user_key = (user_id, secret_digest)
        if self.config.identity and self._verified_user_key != user_key:
            # Force a fresh keyframe embedding whenever user_id or client_secret changes.
            self._last_identity_matched = False
            self._last_identity_score = 0.0
            self.fast_pipeline.reset_state()

        fast_res = self.fast_pipeline.process_frame(
            frame_bgr,
            hfov_deg=self.config.camera_hfov_deg,
            measured_fps=measured_fps,
            extract_embedding=self.config.identity,
        )
        latencies["fast_path_ms"] = fast_res.latency_ms
        reasons.extend(fast_res.context.reason_codes)

        if not fast_res.face_detected or fast_res.bbox is None:
            return FrameVerdict(
                status=VerdictStatus.NO_FACE,
                assurance_level=AssuranceLevel.NONE,
                context_tier=fast_res.context.tier,
                claimed_user_id=user_id,
                reason_codes=reasons or ["NO_FACE_DETECTED"],
                latency_ms=latencies,
            )

        frame_h = max(int(frame_bgr.shape[0]), 1)
        frame_w = max(int(frame_bgr.shape[1]), 1)
        norm_box = (
            round(min(max(fast_res.bbox.x / frame_w, 0.0), 1.0), 4),
            round(min(max(fast_res.bbox.y / frame_h, 0.0), 1.0), 4),
            round(min(max(fast_res.bbox.w / frame_w, 0.0), 1.0), 4),
            round(min(max(fast_res.bbox.h / frame_h, 0.0), 1.0), 4),
        )

        # 1. Identity verification on keyframes (intermediate KLT frames reuse same-user score).
        same_user = self._verified_user_key == user_key
        id_matched = self._last_identity_matched if same_user else False
        id_score: float | None = self._last_identity_score if same_user else None
        if self.config.identity and fast_res.embedding is not None:
            emb = np.asarray(fast_res.embedding, dtype=np.float32)
            cur_matched, sim = self.vault.verify(user_id, emb, client_secret)
            if same_user:
                id_matched = self._last_identity_matched or cur_matched
                best_sim = max(self._last_identity_score, sim)
            else:
                id_matched = cur_matched
                best_sim = sim
            self._last_identity_matched = id_matched
            self._last_identity_score = best_sim
            self._verified_user_key = user_key
            id_score = best_sim

        # 2. Digital IAD (CEN/TS 18099).
        iad_res: InjectionShieldResult | None = None
        if self.config.injection_shield:
            token = self._sessions.get(presented_nonce) if presented_nonce is not None else None
            iad_res = self.injection_shield.evaluate(
                frame_bgr=frame_bgr,
                lossless_png_112=lossless_png_112,
                challenge=token,
                presented_nonce=presented_nonce,
                server_now_epoch=time.time(),
                track_telemetry=track_telemetry,
            )
            reasons.extend(iad_res.reason_codes)
            if not iad_res.passed:
                return FrameVerdict(
                    status=VerdictStatus.REJECT_IAD,
                    assurance_level=AssuranceLevel.NONE,
                    context_tier=fast_res.context.tier,
                    claimed_user_id=user_id,
                    normalized_bbox=norm_box,
                    identity_score=id_score,
                    iad_score=iad_res.iad_score,
                    estimated_distance_m=fast_res.context.estimated_distance_m,
                    reason_codes=list(dict.fromkeys(reasons)),
                    latency_ms=latencies,
                )

        # 3. Decimated 468-pt MediaPipe mesh when liveness or A/V sync is active.
        mesh_res: DenseMeshResult | None = None
        if self.config.requires_landmark_mesh and self.mesh_worker is not None:
            mesh_res = self.mesh_worker.process_frame(frame_bgr)
            self._mesh_ring.append(mesh_res)
            if mesh_res.detected:
                cheeks = mesh_res.cheek_bgr_means(frame_bgr)
                if cheeks is not None:
                    left_bgr, right_bgr = cheeks
                    mean_cheek_rgb = (0.5 * (left_bgr + right_bgr))[::-1]
                    bg_crop = frame_bgr[: min(32, frame_h), : min(32, frame_w)]
                    bg_rgb = np.mean(bg_crop, axis=(0, 1)).astype(np.float64)[::-1]
                    self._skin_rgb_ring.append(mean_cheek_rgb)
                    self._bg_rgb_ring.append(bg_rgb)
                    if flash_sector_sign in (-1, 1):
                        spec_bias = mesh_res.iris_specular_bias(frame_bgr)
                        self._flash_ring.append((flash_sector_sign, left_bgr, right_bgr, spec_bias))

        # 4. Physical PAD (ISO/IEC 30107-3).
        live_res: LivenessResult | None = None
        assurance = fast_res.context.max_achievable_assurance
        if self.config.adaptive_liveness:
            skin_series = (
                np.array(self._skin_rgb_ring, dtype=np.float64)
                if len(self._skin_rgb_ring) >= 45
                else None
            )
            bg_series = (
                np.array(self._bg_rgb_ring, dtype=np.float64)
                if len(self._bg_rgb_ring) >= 45
                else None
            )
            live_res = self.liveness_engine.evaluate(
                frame_bgr=frame_bgr,
                bbox=fast_res.bbox,
                context=fast_res.context,
                mesh_history=list(self._mesh_ring),
                flash_samples=list(self._flash_ring) if self._flash_ring else None,
                skin_rgb_series=skin_series,
                bg_rgb_series=bg_series,
                measured_fps=measured_fps,
            )
            reasons.extend(live_res.reason_codes)
            assurance = live_res.assurance_level

        # 5. Raw 16 kHz PCM A/V Lip-Sync (accumulates streamed chunks in volatile ring buffer).
        av_res: AVSyncResult | None = None
        if pcm_16khz_bytes:
            self._pcm_ring.append(pcm_16khz_bytes)
        if self.config.av_sync and self._pcm_ring:
            combined_pcm = b"".join(self._pcm_ring)
            total_samples = len(combined_pcm) // 2
            effective_av_fps = measured_fps
            if len(self._mesh_ring) >= 4 and len(self._pcm_ring) >= 4 and total_samples > 0:
                avg_spf = total_samples / max(len(self._pcm_ring), 1)
                effective_av_fps = min(max(16000.0 / max(avg_spf, 1.0), 10.0), 60.0)
            av_res = self.av_sync.evaluate(
                list(self._mesh_ring),
                combined_pcm,
                fps=effective_av_fps,
            )
            reasons.extend(av_res.reason_codes)
            if not av_res.passed:
                return FrameVerdict(
                    status=VerdictStatus.REJECT_IAD,
                    assurance_level=AssuranceLevel.NONE,
                    context_tier=fast_res.context.tier,
                    claimed_user_id=user_id,
                    normalized_bbox=norm_box,
                    identity_score=id_score,
                    liveness_score=live_res.fused_score if live_res else None,
                    iad_score=iad_res.iad_score if iad_res else None,
                    av_sync_lag_ms=av_res.lag_ms,
                    estimated_distance_m=fast_res.context.estimated_distance_m,
                    reason_codes=list(dict.fromkeys(reasons)),
                    latency_ms=latencies,
                )

        # 6. Final assurance-aware verdict aggregation.
        status = VerdictStatus.PASS
        if self.config.identity:
            if id_matched:
                reasons.append("IDENTITY_VERIFIED")
            else:
                status = VerdictStatus.REJECT_IDENTITY
                if not self.vault.has_user(user_id):
                    reasons.append("USER_NOT_ENROLLED")
                reasons.append("IDENTITY_MISMATCH")
        if status == VerdictStatus.PASS and live_res is not None and not live_res.passed:
            ambient_flash_only = (
                any(
                    c in live_res.reason_codes
                    for c in ("FLASHMARK_SPATIAL_FLAT", "FLASHMARK_CORRELATION_LOW")
                )
                and live_res.passive_pad_score is not None
                and live_res.passive_pad_score >= 0.70
                and "PLANAR_PARALLAX_REJECT" not in live_res.reason_codes
            )
            parallax_warmup_only = (
                "PARALLAX_INSUFFICIENT_MESH_FRAMES" in live_res.reason_codes
                and live_res.passive_pad_score is not None
                and live_res.passive_pad_score >= 0.55
            )
            if (
                "ACTIVE_FLASHMARK_PENDING" in live_res.reason_codes
                or "FLASHMARK_INSUFFICIENT_SAMPLES" in live_res.reason_codes
                or parallax_warmup_only
            ):
                status = VerdictStatus.STEP_UP_REQUIRED
            elif ambient_flash_only:
                assurance = AssuranceLevel.MEDIUM_PASSIVE_PAD
                superseded = {
                    "LIVENESS_SCORE_BELOW_THRESHOLD",
                    "FLASHMARK_SPATIAL_FLAT",
                    "FLASHMARK_CORRELATION_LOW",
                }
                reasons = [r for r in reasons if r not in superseded]
                reasons.append("FLASHMARK_AMBIENT_FALLBACK_MEDIUM")
                if _ASSURANCE_RANK[assurance] < _ASSURANCE_RANK[self.config.min_required_assurance]:
                    status = VerdictStatus.STEP_UP_REQUIRED
                    reasons.append("ASSURANCE_BELOW_POLICY")
            else:
                status = VerdictStatus.REJECT_SPOOF
        elif (
            status == VerdictStatus.PASS
            and _ASSURANCE_RANK[assurance] < _ASSURANCE_RANK[self.config.min_required_assurance]
        ):
            status = VerdictStatus.STEP_UP_REQUIRED
            reasons.append("ASSURANCE_BELOW_POLICY")

        if self.config.privacy_audit:
            cheek_patch = mesh_res.sample_cheek_patch(frame_bgr) if mesh_res is not None else None
            self.drift_audit.record(
                tier=fast_res.context.tier,
                assurance=assurance,
                glare_clip_ratio=fast_res.context.glare_clip_ratio,
                latency_ms=fast_res.latency_ms,
                passed=(status == VerdictStatus.PASS),
                cheek_bgr_patch=cheek_patch,
            )

        return FrameVerdict(
            status=status,
            assurance_level=assurance,
            context_tier=fast_res.context.tier,
            claimed_user_id=user_id,
            verified_user_id=user_id if status == VerdictStatus.PASS else None,
            normalized_bbox=norm_box,
            identity_score=id_score,
            liveness_score=live_res.fused_score if live_res else None,
            iad_score=iad_res.iad_score if iad_res else None,
            av_sync_lag_ms=av_res.lag_ms if av_res else None,
            estimated_distance_m=fast_res.context.estimated_distance_m,
            reason_codes=list(dict.fromkeys(reasons)),
            latency_ms=latencies,
        )

    def close(self) -> None:
        if self.mesh_worker is not None:
            self.mesh_worker.close()
        self.vault.close()
