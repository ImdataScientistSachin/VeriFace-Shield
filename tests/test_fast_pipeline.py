"""Task 2 TDD tests: Pydantic v2 contracts, FOV ContextRouter, and keyframe FastPipeline."""

from __future__ import annotations

import time

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from veriface.context_router import ContextRouter
from veriface.fast_pipeline import (
    AuraFaceEmbedder,
    FastVisionPipeline,
    RawDetection,
    YuNetDetector,
    align_face_112x112,
)
from veriface.schemas import (
    AssuranceLevel,
    BackboneType,
    BoundingBox,
    ContextTier,
    ModuleConfig,
)


class SpyDetector:
    """Deterministic detector spy that counts calls to prove intermediate frames skip YuNet."""

    def __init__(
        self,
        bbox: tuple[float, float, float, float] = (540.0, 240.0, 200.0, 240.0),
    ) -> None:
        self.call_count = 0
        self.bbox = bbox

    def detect(self, frame_bgr: np.ndarray) -> RawDetection | None:
        self.call_count += 1
        x, y, w, h = self.bbox
        landmarks = np.array(
            [
                [x + 0.28 * w, y + 0.33 * h],
                [x + 0.72 * w, y + 0.33 * h],
                [x + 0.50 * w, y + 0.54 * h],
                [x + 0.32 * w, y + 0.77 * h],
                [x + 0.68 * w, y + 0.77 * h],
            ],
            dtype=np.float32,
        )
        return RawDetection(
            bbox=BoundingBox(x=x, y=y, w=w, h=h, confidence=0.98),
            landmarks_5pt=landmarks,
        )


class SpyEmbedder:
    """Deterministic 512-d L2-normalized embedder spy that counts calls."""

    def __init__(self, dim: int = 512) -> None:
        self.call_count = 0
        self.dim = dim

    def extract(self, aligned_bgr_112: np.ndarray) -> np.ndarray:
        assert aligned_bgr_112.shape == (112, 112, 3)
        self.call_count += 1
        # Project spatial quadrants into a deterministic zero-mean 512-d unit vector.
        flat = cv2.resize(aligned_bgr_112, (16, 32), interpolation=cv2.INTER_AREA).astype(
            np.float32
        )
        vec = (flat.mean(axis=2).reshape(-1) - 127.5)[: self.dim]
        norm = float(np.linalg.norm(vec))
        return vec / max(norm, 1e-8)


def test_module_config_blocks_1_to_n_and_forbids_extra_fields() -> None:
    # Arrange & Act & Assert: 1:1 hard lock
    with pytest.raises(ValidationError):
        ModuleConfig(allow_1_to_n_identification=True)

    # Extra unknown fields must be rejected (extra="forbid").
    with pytest.raises(ValidationError):
        ModuleConfig(**{"unknown_field": True})  # type: ignore[arg-type]

    cfg = ModuleConfig(adaptive_liveness=False, av_sync=True)
    assert cfg.requires_landmark_mesh is True
    assert cfg.backbone == BackboneType.AURAFACE_INT8


def test_context_router_fov_pinhole_distance_and_assurance_tiers() -> None:
    # Arrange
    router = ContextRouter()
    indoor_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)

    # Close face (~0.56 m at 65-deg HFOV on 1280px wide frame: f_px ~ 1004, w=250 -> Z ~ 0.56m)
    close_box = BoundingBox(x=515.0, y=220.0, w=250.0, h=300.0, confidence=0.99)
    close_ctx = router.evaluate(indoor_frame, bbox=close_box, hfov_deg=65.0)
    assert close_ctx.tier == ContextTier.TIER_1_INDOOR_CLOSE
    assert close_ctx.max_achievable_assurance == AssuranceLevel.HIGH_ACTIVE_OPTICAL
    assert close_ctx.estimated_distance_m is not None
    assert 0.40 <= close_ctx.estimated_distance_m <= 0.85

    # Same 250px face on a 105-deg wide lens estimates closer range than a 45-deg narrow lens.
    wide_ctx = router.evaluate(indoor_frame, bbox=close_box, hfov_deg=105.0)
    narrow_ctx = router.evaluate(indoor_frame, bbox=close_box, hfov_deg=45.0)
    assert wide_ctx.estimated_distance_m is not None and narrow_ctx.estimated_distance_m is not None
    assert wide_ctx.estimated_distance_m < narrow_ctx.estimated_distance_m

    # Mid-range face (~1.4 m: w=100px at 65-deg HFOV)
    mid_box = BoundingBox(x=590.0, y=280.0, w=100.0, h=125.0, confidence=0.95)
    mid_ctx = router.evaluate(indoor_frame, bbox=mid_box, hfov_deg=65.0)
    assert mid_ctx.tier == ContextTier.TIER_3_MID_RANGE
    assert mid_ctx.max_achievable_assurance == AssuranceLevel.MEDIUM_PASSIVE_PAD

    # Far face (>2.2 m: w=45px at 65-deg HFOV -> Z ~ 3.1m)
    far_box = BoundingBox(x=615.0, y=320.0, w=45.0, h=55.0, confidence=0.90)
    far_ctx = router.evaluate(indoor_frame, bbox=far_box, hfov_deg=65.0)
    assert far_ctx.tier == ContextTier.TIER_4_FAR_LOW_RES
    assert far_ctx.max_achievable_assurance == AssuranceLevel.LOW_RECOGNITION_ONLY
    assert "WARN_TOO_FAR" in far_ctx.reason_codes

    # Outdoor solar glare frame (>= 8% clipped pixels >= 250)
    glare_frame = indoor_frame.copy()
    glare_frame[220:520, 515:765] = 254
    glare_ctx = router.evaluate(glare_frame, bbox=close_box, hfov_deg=65.0)
    assert glare_ctx.tier == ContextTier.TIER_2_OUTDOOR_GLARE
    assert glare_ctx.max_achievable_assurance == AssuranceLevel.MEDIUM_PASSIVE_PAD


def test_align_face_112x112_produces_valid_crop(synthetic_textured_frame: np.ndarray) -> None:
    pts = np.array(
        [[595.0, 320.0], [685.0, 320.0], [640.0, 370.0], [605.0, 425.0], [675.0, 425.0]],
        dtype=np.float32,
    )
    crop = align_face_112x112(synthetic_textured_frame, pts)
    assert crop.shape == (112, 112, 3)
    assert crop.dtype == np.uint8


def test_fast_pipeline_skips_detector_and_embedder_on_intermediate_klt_frames(
    synthetic_textured_frame: np.ndarray,
) -> None:
    # Arrange
    detector = SpyDetector()
    embedder = SpyEmbedder(dim=512)
    pipeline = FastVisionPipeline(
        detector=detector,
        embedder=embedder,
        keyframe_interval=5,
        min_blur_variance=10.0,
    )

    # Shift the synthetic frame by 2 pixels per frame to simulate smooth head motion.
    intermediate_latencies: list[float] = []
    results = []
    for step in range(6):
        matrix = np.array(
            [[1.0, 0.0, float(step * 2)], [0.0, 1.0, float(step)]],
            dtype=np.float32,
        )
        shifted = cv2.warpAffine(synthetic_textured_frame, matrix, (1280, 720))
        t0 = time.perf_counter()
        res = pipeline.process_frame(shifted, hfov_deg=65.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not res.is_keyframe:
            intermediate_latencies.append(elapsed_ms)
        results.append(res)

    # Assert: Frame 0 and Frame 5 are keyframes; Frames 1, 2, 3, 4 are KLT intermediate frames!
    assert [r.is_keyframe for r in results] == [True, False, False, False, False, True]
    assert detector.call_count == 2
    assert embedder.call_count == 2

    # Keyframes emit normalized 512-d embeddings; intermediate frames emit None.
    assert results[0].embedding is not None and len(results[0].embedding) == 512
    assert np.isclose(np.linalg.norm(results[0].embedding), 1.0, atol=1e-4)
    for inter_idx in (1, 2, 3, 4):
        assert results[inter_idx].embedding is None
        assert results[inter_idx].face_detected is True
        assert results[inter_idx].bbox is not None

    # Intermediate KLT tracking step must beat the <40 ms fast-path budget (typically <10 ms).
    assert float(np.mean(intermediate_latencies)) < 25.0


def test_fast_pipeline_skips_embedding_on_blurry_keyframe(
    synthetic_textured_frame: np.ndarray,
) -> None:
    # Arrange: Blur the frame heavily so Laplacian variance drops near zero.
    blurred = cv2.GaussianBlur(synthetic_textured_frame, (51, 51), 25.0)
    detector = SpyDetector()
    embedder = SpyEmbedder(dim=512)
    pipeline = FastVisionPipeline(
        detector=detector,
        embedder=embedder,
        keyframe_interval=5,
        min_blur_variance=50.0,
    )

    # Act
    res = pipeline.process_frame(blurred)

    # Assert: Face is detected, but blurry keyframe does not call embedder!
    assert res.is_keyframe is True
    assert res.face_detected is True
    assert res.embedding is None
    assert embedder.call_count == 0
    assert "SKIPPED_BLURRY_KEYFRAME" in res.context.reason_codes


def test_fast_pipeline_promotes_to_recovery_keyframe_on_sudden_occlusion(
    synthetic_textured_frame: np.ndarray,
) -> None:
    # Arrange
    detector = SpyDetector()
    embedder = SpyEmbedder(dim=512)
    pipeline = FastVisionPipeline(
        detector=detector,
        embedder=embedder,
        keyframe_interval=5,
        min_blur_variance=5.0,
    )

    first = pipeline.process_frame(synthetic_textured_frame)
    assert first.is_keyframe is True
    assert detector.call_count == 1

    # Act: Wipe out texture completely on frame 1 to force KLT tracking failure / recovery keyframe.
    occluded = np.full_like(synthetic_textured_frame, 200)
    second = pipeline.process_frame(occluded)

    # Assert: Frame 1 immediately promoted to recovery keyframe instead of waiting for frame 5.
    assert second.is_keyframe is True
    assert detector.call_count == 2


def test_real_yunet_and_auraface_int8_weights_execute_cleanly(
    synthetic_textured_frame: np.ndarray,
) -> None:
    # Arrange: Exercise actual downloaded ONNX models on disk (zero mock).
    yunet = YuNetDetector()
    auraface = AuraFaceEmbedder()

    # Act
    det = yunet.detect(synthetic_textured_frame)
    crop_112 = synthetic_textured_frame[260:372, 560:672]
    vec = auraface.extract(crop_112)

    # Assert
    assert det is None or det.landmarks_5pt.shape == (5, 2)
    assert vec.shape == (512,)
    assert vec.dtype == np.float32
    assert np.all(np.isfinite(vec))
    assert np.isclose(float(np.linalg.norm(vec)), 1.0, atol=1e-4)


def test_context_router_handles_offscreen_bbox_without_crash(
    synthetic_textured_frame: np.ndarray,
) -> None:
    # Arrange
    router = ContextRouter()
    offscreen = BoundingBox(x=1400.0, y=900.0, w=120.0, h=140.0, confidence=0.8)

    # Act
    ctx = router.evaluate(synthetic_textured_frame, bbox=offscreen, hfov_deg=65.0)

    # Assert: Clean fallback ROI instead of empty-slice crash.
    assert ctx.blur_variance >= 0.0
    assert 0.0 <= ctx.glare_clip_ratio <= 1.0


def test_context_router_detects_backlit_window_ambient_glare() -> None:
    router = ContextRouter()
    backlit = np.full((720, 1280, 3), 110, dtype=np.uint8)
    # 20% of room background is saturated daylight (>=250), while face ROI stays dark.
    backlit[:, :280] = 255
    face_box = BoundingBox(x=515.0, y=220.0, w=250.0, h=300.0, confidence=0.99)
    ctx = router.evaluate(backlit, bbox=face_box, hfov_deg=65.0)
    assert ctx.tier == ContextTier.TIER_2_OUTDOOR_GLARE
    assert ctx.max_achievable_assurance == AssuranceLevel.MEDIUM_PASSIVE_PAD
