"""VeriFace-Shield: Zero-Trust 1:1 Biometric Verification, PAD & Anti-Injection SDK."""

from veriface.adaptive_liveness import AdaptiveLivenessEngine, LivenessResult
from veriface.av_sync import AVSyncResult, AVSyncVerifier
from veriface.context_router import ContextRouter
from veriface.drift_audit import DriftAuditSidecar
from veriface.engine import ShieldEngine
from veriface.fast_pipeline import FastVisionPipeline
from veriface.injection_shield import InjectionShield, InjectionShieldResult
from veriface.landmark_mesh import DenseMeshResult, LandmarkMeshWorker
from veriface.privacy_vault import EnrolledTemplate, FallbackVerifier, PrivacyVault
from veriface.schemas import (
    AssuranceLevel,
    BackboneType,
    BoundingBox,
    ChallengeToken,
    ContextMetrics,
    ContextTier,
    FastFrameResult,
    FrameVerdict,
    ModuleConfig,
    StreamTrackTelemetry,
    VaultMode,
    VerdictStatus,
)

__version__ = "2.0.0"

__all__ = [
    "AVSyncResult",
    "AVSyncVerifier",
    "AdaptiveLivenessEngine",
    "AssuranceLevel",
    "BackboneType",
    "BoundingBox",
    "ChallengeToken",
    "ContextMetrics",
    "ContextRouter",
    "ContextTier",
    "DenseMeshResult",
    "DriftAuditSidecar",
    "EnrolledTemplate",
    "FallbackVerifier",
    "FastFrameResult",
    "FastVisionPipeline",
    "FrameVerdict",
    "InjectionShield",
    "InjectionShieldResult",
    "LandmarkMeshWorker",
    "LivenessResult",
    "ModuleConfig",
    "PrivacyVault",
    "ShieldEngine",
    "StreamTrackTelemetry",
    "VaultMode",
    "VerdictStatus",
    "__version__",
]
