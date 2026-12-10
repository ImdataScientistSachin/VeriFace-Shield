"""Strict Pydantic v2 contracts for configuration, context routing, and verification verdicts."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BackboneType(StrEnum):
    AURAFACE_INT8 = "auraface_int8"
    SFACE_DEV = "sface_dev"


class VaultMode(StrEnum):
    TWO_FACTOR_URP_IOM = "two_factor_urp_iom"
    KMS_SEALED_URP_IOM = "kms_sealed_urp_iom"


class ContextTier(StrEnum):
    TIER_1_INDOOR_CLOSE = "TIER_1_INDOOR_CLOSE"
    TIER_2_OUTDOOR_GLARE = "TIER_2_OUTDOOR_GLARE"
    TIER_3_MID_RANGE = "TIER_3_MID_RANGE"
    TIER_4_FAR_LOW_RES = "TIER_4_FAR_LOW_RES"


class AssuranceLevel(StrEnum):
    HIGH_ACTIVE_OPTICAL = "HIGH_ACTIVE_OPTICAL"
    MEDIUM_PASSIVE_PAD = "MEDIUM_PASSIVE_PAD"
    LOW_RECOGNITION_ONLY = "LOW_RECOGNITION_ONLY"
    FALLBACK_AUTHENTICATED = "FALLBACK_AUTHENTICATED"
    NONE = "NONE"


class VerdictStatus(StrEnum):
    PASS = "PASS"
    STEP_UP_REQUIRED = "STEP_UP_REQUIRED"
    FALLBACK_REQUIRED = "FALLBACK_REQUIRED"
    REJECT_SPOOF = "REJECT_SPOOF"
    REJECT_IAD = "REJECT_IAD"
    REJECT_IDENTITY = "REJECT_IDENTITY"
    TRACKING_ONLY = "TRACKING_ONLY"
    NO_FACE = "NO_FACE"


class ModuleConfig(BaseModel):
    """Runtime toggles and policy guardrails for ShieldEngine."""

    model_config = ConfigDict(extra="forbid")

    identity: bool = True
    backbone: BackboneType = BackboneType.AURAFACE_INT8
    injection_shield: bool = True
    adaptive_liveness: bool = True
    av_sync: bool = True
    privacy_audit: bool = True
    vault_mode: VaultMode = VaultMode.TWO_FACTOR_URP_IOM
    camera_hfov_deg: float = Field(default=65.0, ge=30.0, le=130.0)
    min_required_assurance: AssuranceLevel = AssuranceLevel.MEDIUM_PASSIVE_PAD
    allow_1_to_n_identification: bool = False

    @model_validator(mode="after")
    def _enforce_1_to_1_verification_lock(self) -> ModuleConfig:
        # 1:N search triggers EU AI Act Annex III High-Risk obligations and is blocked by default.
        if self.allow_1_to_n_identification:
            raise ValueError(
                "1:N identification is disabled by VeriFace-Shield policy; "
                "only 1:1 verification is permitted."
            )
        return self

    @property
    def requires_landmark_mesh(self) -> bool:
        """YuNet's 5 landmarks lack inner lips and ear anchors needed by parallax and lip-sync."""
        return self.adaptive_liveness or self.av_sync


class BoundingBox(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: float
    y: float
    w: float = Field(gt=0.0)
    h: float = Field(gt=0.0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class ContextMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mean_luma: float
    glare_clip_ratio: float = Field(ge=0.0, le=1.0)
    blur_variance: float = Field(ge=0.0)
    estimated_distance_m: float | None = None
    distance_uncertainty_pct: float = 20.0
    inter_ocular_px: float | None = None
    tier: ContextTier
    max_achievable_assurance: AssuranceLevel
    reason_codes: list[str] = Field(default_factory=list)


class FastFrameResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frame_index: int
    is_keyframe: bool
    face_detected: bool
    bbox: BoundingBox | None = None
    landmarks_5pt: list[tuple[float, float]] | None = None
    embedding: list[float] | None = None
    embedding_dim: int | None = None
    context: ContextMetrics
    klt_fb_error_px: float | None = None
    latency_ms: float = Field(ge=0.0)


class ChallengeToken(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_nonce: str = Field(min_length=16)
    user_id: str = Field(min_length=1, max_length=128)
    issued_at_epoch: float
    expires_at_epoch: float
    spatial_sectors: list[int] = Field(default_factory=list)
    ai_disclosure: str


class StreamTrackTelemetry(BaseModel):
    """Browser MediaStreamTrack metadata audited for virtual-camera driver signatures."""

    model_config = ConfigDict(extra="forbid")

    device_label: str = Field(default="", max_length=256)
    has_exposure_capabilities: bool = True
    has_white_balance_capabilities: bool = True
    webdriver_detected: bool = False


class FrameVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: VerdictStatus
    assurance_level: AssuranceLevel
    context_tier: ContextTier
    claimed_user_id: str | None = None
    verified_user_id: str | None = None
    normalized_bbox: tuple[float, float, float, float] | None = None
    identity_score: float | None = None
    liveness_score: float | None = None
    iad_score: float | None = None
    av_sync_lag_ms: float | None = None
    estimated_distance_m: float | None = None
    reason_codes: list[str] = Field(default_factory=list)
    latency_ms: dict[str, float] = Field(default_factory=dict)
