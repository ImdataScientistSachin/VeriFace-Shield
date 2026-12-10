"""Task 3 TDD tests: 468-pt MediaPipe mesh, Flashmark, MiniFASNetV2, Parallax, and rPPG."""

from __future__ import annotations

import cv2
import numpy as np

from veriface.adaptive_liveness import (
    AdaptiveLivenessEngine,
    BichromaticFlashmarkEvaluator,
    MiniFASNetPAD,
    Projective3DParallaxEvaluator,
    RPPGSignalEvaluator,
)
from veriface.landmark_mesh import (
    CHIN,
    FOREHEAD_TOP,
    LEFT_TRAGION,
    NOSE_TIP,
    RIGHT_TRAGION,
    DenseMeshResult,
    LandmarkMeshWorker,
)
from veriface.schemas import AssuranceLevel, BoundingBox, ContextMetrics, ContextTier


class StubPassivePAD:
    def __init__(self, score: float = 0.92) -> None:
        self.score = score

    def predict_live_prob(self, frame_bgr: np.ndarray, bbox: BoundingBox) -> float:
        return self.score


def _make_mesh_frame(
    yaw_rad: float,
    nose_z_protrusion: float,
    iod_px: float = 90.0,
) -> DenseMeshResult:
    """Build a synthetic 478-pt 3D landmark frame projected under perspective yaw."""
    pts = np.zeros((478, 3), dtype=np.float32)

    # Canonical 3D anchors centered at (0, 0, 0) in normalized face units.
    anchors_3d: dict[int, tuple[float, float, float]] = {
        FOREHEAD_TOP: (0.0, -1.0, 0.0),
        CHIN: (0.0, 1.0, 0.0),
        LEFT_TRAGION: (-1.0, 0.0, 0.0),
        RIGHT_TRAGION: (1.0, 0.0, 0.0),
        NOSE_TIP: (0.0, 0.05, nose_z_protrusion),
        33: (-0.45, -0.35, 0.15),
        263: (0.45, -0.35, 0.15),
        13: (0.0, 0.45, 0.25),
        14: (0.0, 0.50, 0.25),
        61: (-0.30, 0.48, 0.15),
        291: (0.30, 0.48, 0.15),
    }

    cy, sy = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    cx, cy_center = 640.0, 360.0
    scale = iod_px / 0.90

    for idx, (x3, y3, z3) in anchors_3d.items():
        xr = x3 * cy + z3 * sy
        zr = -x3 * sy + z3 * cy
        pts[idx, 0] = cx + xr * scale
        pts[idx, 1] = cy_center + y3 * scale
        pts[idx, 2] = zr * scale

    return DenseMeshResult(landmarks_px=pts, detected=True, is_cached=False)


def test_landmark_mesh_worker_decimates_and_runs_real_mediapipe(
    synthetic_textured_frame: np.ndarray,
) -> None:
    # Arrange: Exercise actual downloaded face_landmarker.task via decimation interval=3.
    worker = LandmarkMeshWorker(decimate_interval=3)
    try:
        # Act
        r0 = worker.process_frame(synthetic_textured_frame)
        r1 = worker.process_frame(synthetic_textured_frame)
        r2 = worker.process_frame(synthetic_textured_frame)
        r3 = worker.process_frame(synthetic_textured_frame)

        # Assert: Frames 1 & 2 reuse cached state without invoking MediaPipe; frame 3 refreshes.
        assert r0.is_cached is False
        assert r1.is_cached is True
        assert r2.is_cached is True
        assert r3.is_cached is False
        assert worker.inference_count == 2
    finally:
        worker.close()


def test_bichromatic_spatial_flashmark_passes_real_bounce_and_rejects_global_tint() -> None:
    # Arrange
    evaluator = BichromaticFlashmarkEvaluator(min_samples=8)
    nonce_seq = [1, 1, -1, -1, 1, 1, -1, -1, 1, -1]

    # Case A: True physical bounce (+1 => left cheek shifts cyan, right cheek shifts amber).
    real_samples = []
    for s in nonce_seq:
        left_bgr = np.array([120.0 + 14.0 * s, 120.0 + 4.0 * s, 120.0 - 14.0 * s])
        right_bgr = np.array([120.0 - 14.0 * s, 120.0 - 4.0 * s, 120.0 + 14.0 * s])
        real_samples.append((s, left_bgr, right_bgr, 0.25 * s))

    real_score, real_ok, real_codes = evaluator.evaluate(real_samples)
    assert real_ok is True
    assert real_score >= 0.70
    assert "SPATIAL_FLASHMARK_PASS" in real_codes

    # Case B: Attacker applies a flat global tint shader (both cheeks shift identically).
    tint_samples = []
    for s in nonce_seq:
        same_bgr = np.array([120.0 + 14.0 * s, 120.0 + 4.0 * s, 120.0 - 14.0 * s])
        tint_samples.append((s, same_bgr, same_bgr.copy(), 0.0))

    tint_score, tint_ok, tint_codes = evaluator.evaluate(tint_samples)
    assert tint_ok is False
    assert tint_score < 0.35
    assert "FLASHMARK_SPATIAL_FLAT" in tint_codes


def test_projective_3d_parallax_distinguishes_true_3d_nose_from_planar_2d_warp() -> None:
    # Arrange
    evaluator = Projective3DParallaxEvaluator(min_frames=6, min_yaw_span=0.04)
    yaws = np.linspace(-0.22, 0.22, 10)

    # Case A: Real protruding 3D nose (nose_z_protrusion = 0.55)
    real_meshes = [_make_mesh_frame(float(y), nose_z_protrusion=0.55) for y in yaws]
    real_score, real_ok, _ = evaluator.evaluate(real_meshes)
    assert real_ok is True
    assert real_score >= 0.60

    # Case B: Flat 2D tablet/photo tilted left-to-right under 2D perspective homography
    # (changes apparent yaw ratio, yet has zero out-of-plane 3D nose protrusion).
    flat_ref = _make_mesh_frame(0.0, nose_z_protrusion=0.0)
    src_quad = np.array(
        [[540.0, 260.0], [740.0, 260.0], [740.0, 460.0], [540.0, 460.0]],
        dtype=np.float32,
    )
    warped_meshes = []
    for tilt in np.linspace(-28.0, 28.0, 8):
        dst_quad = np.array(
            [
                [540.0 + tilt, 260.0 - 0.3 * tilt],
                [740.0 + 0.2 * tilt, 260.0 + 0.3 * tilt],
                [740.0 + 0.2 * tilt, 460.0 - 0.3 * tilt],
                [540.0 + tilt, 460.0 + 0.3 * tilt],
            ],
            dtype=np.float32,
        )
        homography = cv2.getPerspectiveTransform(src_quad, dst_quad)
        pts_2d = flat_ref.landmarks_px[:, :2].reshape(-1, 1, 2).astype(np.float32)
        warped_xy = cv2.perspectiveTransform(pts_2d, homography).reshape(-1, 2)
        warped_xyz = np.hstack([warped_xy, np.zeros((warped_xy.shape[0], 1), dtype=np.float32)])
        warped_meshes.append(
            DenseMeshResult(landmarks_px=warped_xyz, detected=True, is_cached=False)
        )

    flat_score, flat_ok, flat_codes = evaluator.evaluate(warped_meshes)
    assert flat_ok is False
    assert flat_score < 0.05
    assert "PLANAR_PARALLAX_REJECT" in flat_codes


def test_rppg_evaluator_detects_cardiac_band_and_disables_under_glare() -> None:
    # Arrange: Synthesize 4 seconds @ 30 FPS with a 1.2 Hz (72 BPM) green-channel pulse.
    evaluator = RPPGSignalEvaluator()
    fps = 30.0
    t = np.arange(120, dtype=np.float64) / fps
    ambient = 4.0 * np.sin(2.0 * np.pi * 0.25 * t)
    pulse = 1.5 * np.sin(2.0 * np.pi * 1.2 * t)
    skin_rgb = np.column_stack([120 + ambient, 140 + ambient + pulse, 150 + ambient])
    bg_rgb = np.column_stack([100 + ambient, 100 + ambient, 100 + ambient])

    # Act
    score, active, bpm = evaluator.evaluate(skin_rgb, bg_rgb, fps=fps, glare_clip_ratio=0.01)
    assert active is True
    assert score >= 0.50
    assert bpm is not None and 60.0 <= bpm <= 85.0

    # Glare >= 0.08 disables rPPG automatically.
    glare_score, glare_active, glare_bpm = evaluator.evaluate(
        skin_rgb, bg_rgb, fps=fps, glare_clip_ratio=0.12
    )
    assert glare_active is False
    assert glare_score == 0.0
    assert glare_bpm is None


def test_minifasnet_v2_real_onnx_inference(synthetic_textured_frame: np.ndarray) -> None:
    # Arrange
    pad = MiniFASNetPAD()
    bbox = BoundingBox(x=540.0, y=240.0, w=200.0, h=240.0, confidence=0.98)

    # Act
    prob = pad.predict_live_prob(synthetic_textured_frame, bbox)

    # Assert
    assert 0.0 <= prob <= 1.0


def test_adaptive_liveness_engine_routes_tiers_and_assurance_honestly() -> None:
    # Arrange
    engine = AdaptiveLivenessEngine(passive_pad=StubPassivePAD(score=0.90))
    frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
    bbox = BoundingBox(x=540.0, y=240.0, w=200.0, h=240.0, confidence=0.98)
    yaws = np.linspace(-0.20, 0.20, 8)
    meshes = [_make_mesh_frame(float(y), nose_z_protrusion=0.55) for y in yaws]

    nonce_seq = [1, 1, -1, -1, 1, 1, -1, -1]
    flash_samples = [
        (
            s,
            np.array([120.0 + 14.0 * s, 120.0, 120.0 - 14.0 * s]),
            np.array([120.0 - 14.0 * s, 120.0, 120.0 + 14.0 * s]),
            0.2 * s,
        )
        for s in nonce_seq
    ]

    # Tier 1 Indoor -> HIGH_ACTIVE_OPTICAL
    ctx_t1 = ContextMetrics(
        mean_luma=120.0,
        glare_clip_ratio=0.01,
        blur_variance=120.0,
        estimated_distance_m=0.65,
        tier=ContextTier.TIER_1_INDOOR_CLOSE,
        max_achievable_assurance=AssuranceLevel.HIGH_ACTIVE_OPTICAL,
    )
    res_t1 = engine.evaluate(frame, bbox, ctx_t1, mesh_history=meshes, flash_samples=flash_samples)
    assert res_t1.passed is True
    assert res_t1.assurance_level == AssuranceLevel.HIGH_ACTIVE_OPTICAL

    # Tier 2 Outdoor -> Flashmark ignored, returns MEDIUM_PASSIVE_PAD (never overclaims HIGH).
    ctx_t2 = ContextMetrics(
        mean_luma=225.0,
        glare_clip_ratio=0.14,
        blur_variance=120.0,
        estimated_distance_m=0.75,
        tier=ContextTier.TIER_2_OUTDOOR_GLARE,
        max_achievable_assurance=AssuranceLevel.MEDIUM_PASSIVE_PAD,
    )
    res_t2 = engine.evaluate(frame, bbox, ctx_t2, mesh_history=meshes, flash_samples=[])
    assert res_t2.passed is True
    assert res_t2.assurance_level == AssuranceLevel.MEDIUM_PASSIVE_PAD

    # Tier 2 Outdoor with static neutral pose (passive=0.75, rPPG inactive) must not be dragged
    # below threshold by a disabled 0.0 rPPG weight, while 2D planar tilt still fails closed.
    static_meshes = [_make_mesh_frame(0.0, nose_z_protrusion=0.55) for _ in range(8)]
    engine_75 = AdaptiveLivenessEngine(passive_pad=StubPassivePAD(score=0.75))
    res_t2_static = engine_75.evaluate(
        frame, bbox, ctx_t2, mesh_history=static_meshes, flash_samples=[]
    )
    assert res_t2_static.passed is True
    assert "PARALLAX_STATIC_POSE" in res_t2_static.reason_codes

    # Tier 4 Far -> refuses blind liveness guess.
    ctx_t4 = ContextMetrics(
        mean_luma=120.0,
        glare_clip_ratio=0.01,
        blur_variance=120.0,
        estimated_distance_m=3.1,
        tier=ContextTier.TIER_4_FAR_LOW_RES,
        max_achievable_assurance=AssuranceLevel.LOW_RECOGNITION_ONLY,
    )
    res_t4 = engine.evaluate(frame, bbox, ctx_t4, mesh_history=meshes, flash_samples=[])
    assert res_t4.passed is False
    assert res_t4.assurance_level == AssuranceLevel.LOW_RECOGNITION_ONLY
    assert "LIVENESS_WARN_TOO_FAR" in res_t4.reason_codes


def test_tier1_flashmark_failure_blocks_even_with_perfect_passive_and_parallax() -> None:
    # Arrange: Perfect passive PAD (1.0) and 3D parallax, but flat global tint fails Flashmark.
    engine = AdaptiveLivenessEngine(passive_pad=StubPassivePAD(score=1.0))
    frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
    bbox = BoundingBox(x=540.0, y=240.0, w=200.0, h=240.0, confidence=0.98)
    yaws = np.linspace(-0.22, 0.22, 8)
    meshes = [_make_mesh_frame(float(y), nose_z_protrusion=0.55) for y in yaws]
    nonce_seq = [1, 1, -1, -1, 1, 1, -1, -1]
    flat_tint_samples = [
        (
            s,
            np.array([120.0 + 14.0 * s, 120.0, 120.0 - 14.0 * s]),
            np.array([120.0 + 14.0 * s, 120.0, 120.0 - 14.0 * s]),
            0.0,
        )
        for s in nonce_seq
    ]
    ctx_t1 = ContextMetrics(
        mean_luma=120.0,
        glare_clip_ratio=0.01,
        blur_variance=120.0,
        estimated_distance_m=0.60,
        tier=ContextTier.TIER_1_INDOOR_CLOSE,
        max_achievable_assurance=AssuranceLevel.HIGH_ACTIVE_OPTICAL,
    )

    # Act
    res = engine.evaluate(frame, bbox, ctx_t1, mesh_history=meshes, flash_samples=flat_tint_samples)

    # Assert: Tier 1 MUST fail closed when active Spatial Flashmark fails.
    assert res.passed is False
    assert "FLASHMARK_SPATIAL_FLAT" in res.reason_codes
