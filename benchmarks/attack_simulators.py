"""Deterministic synthetic CI attack and environment generators for regression smoke testing."""

from __future__ import annotations

import cv2
import numpy as np

from veriface.landmark_mesh import (
    CHIN,
    FOREHEAD_TOP,
    LEFT_TRAGION,
    LOWER_LIP_INNER,
    MOUTH_LEFT,
    MOUTH_RIGHT,
    NOSE_TIP,
    RIGHT_TRAGION,
    UPPER_LIP_INNER,
    DenseMeshResult,
)


def make_clean_textured_frame(seed: int = 42, luma_offset: float = 0.0) -> np.ndarray:
    """Create a 720p BGR frame with sensor noise and facial anchor features."""
    rng = np.random.default_rng(seed)
    frame = rng.integers(55, 165, size=(720, 1280, 3), dtype=np.uint8)
    cv2.rectangle(frame, (540, 240), (740, 480), (145, 160, 190), thickness=-1)
    for gx in range(555, 730, 18):
        for gy in range(260, 465, 18):
            cv2.circle(frame, (gx, gy), 4, (50, 60, 80), thickness=-1)
    cv2.circle(frame, (595, 320), 10, (25, 25, 25), thickness=-1)
    cv2.circle(frame, (685, 320), 10, (25, 25, 25), thickness=-1)
    cv2.circle(frame, (640, 370), 8, (40, 45, 70), thickness=-1)
    cv2.line(frame, (605, 425), (675, 425), (30, 30, 120), thickness=5)

    noise = rng.normal(0.0, 4.0, size=frame.shape)
    shifted = frame.astype(np.float32) + noise + luma_offset
    return np.clip(shifted, 0, 255).astype(np.uint8)


def make_lossless_sensor_patch(seed: int = 7, sigma: float = 4.0) -> bytes:
    """Synthesize an uncompressed 112x112 PNG patch with realistic camera sensor grain."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:112, 0:112]
    base = (120 + 40 * np.sin(xx / 18.0) + 30 * np.cos(yy / 23.0)).astype(np.float32)
    patch = np.clip(base[..., None] + rng.normal(0.0, sigma, (112, 112, 3)), 0, 255).astype(
        np.uint8
    )
    ok, buf = cv2.imencode(".png", patch)
    if not ok:
        raise RuntimeError("Failed to encode synthetic PNG patch.")
    return buf.tobytes()


def simulate_webrtc_recompressed_patch(seed: int = 7, jpeg_quality: int = 25) -> bytes:
    """Simulate neural/virtual-cam smoothing + heavy WebRTC DCT re-encoding."""
    raw_png = make_lossless_sensor_patch(seed=seed, sigma=4.0)
    patch = cv2.imdecode(np.frombuffer(raw_png, dtype=np.uint8), cv2.IMREAD_COLOR)
    if patch is None:
        raise RuntimeError("Failed to decode synthetic patch.")
    blurred = cv2.GaussianBlur(patch, (0, 0), 1.3)
    ok_jpg, jpg = cv2.imencode(".jpg", blurred, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    if not ok_jpg:
        raise RuntimeError("Failed to JPEG encode synthetic attack patch.")
    recompressed = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
    if recompressed is None:
        raise RuntimeError("Failed to decode JPEG attack patch.")
    ok_png, out_png = cv2.imencode(".png", recompressed)
    if not ok_png:
        raise RuntimeError("Failed to encode attack PNG patch.")
    return out_png.tobytes()


def simulate_outdoor_glare_frame(seed: int = 42) -> np.ndarray:
    """Inject >10% saturated solar-glare clipping across the face region."""
    frame = make_clean_textured_frame(seed=seed)
    frame[240:480, 540:740] = 254
    return frame


def simulate_planar_2d_tilt_meshes(steps: int = 8) -> list[DenseMeshResult]:
    """Generate flat 2D perspective-tilted landmarks (zero 3D nose protrusion)."""
    ref = np.zeros((478, 3), dtype=np.float32)
    ref[FOREHEAD_TOP, :2] = [640.0, 270.0]
    ref[CHIN, :2] = [640.0, 450.0]
    ref[LEFT_TRAGION, :2] = [550.0, 360.0]
    ref[RIGHT_TRAGION, :2] = [730.0, 360.0]
    ref[NOSE_TIP, :2] = [640.0, 365.0]
    ref[33, :2] = [595.0, 320.0]
    ref[263, :2] = [685.0, 320.0]

    src_quad = np.array(
        [[540.0, 260.0], [740.0, 260.0], [740.0, 460.0], [540.0, 460.0]],
        dtype=np.float32,
    )
    meshes: list[DenseMeshResult] = []
    for tilt in np.linspace(-28.0, 28.0, steps):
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
        xy = cv2.perspectiveTransform(ref[:, :2].reshape(-1, 1, 2), homography).reshape(-1, 2)
        xyz = np.hstack([xy, np.zeros((xy.shape[0], 1), dtype=np.float32)])
        meshes.append(DenseMeshResult(landmarks_px=xyz, detected=True, is_cached=False))
    return meshes


def simulate_speech_av_pair(
    lag_frames: int = 0,
    static_mouth: bool = False,
    fps: float = 30.0,
    n_frames: int = 45,
) -> tuple[list[DenseMeshResult], bytes]:
    """Synthesize aligned or lagged 468-pt lip apertures paired with 16 kHz formant PCM."""
    t = np.arange(n_frames, dtype=np.float64) / fps
    envelope = 0.15 + 0.85 * np.maximum(0.0, np.sin(2.0 * np.pi * 2.5 * t))
    meshes: list[DenseMeshResult] = []
    for amp in envelope:
        pts = np.zeros((478, 3), dtype=np.float32)
        aperture = 2.0 if static_mouth else 2.0 + 18.0 * float(amp)
        pts[MOUTH_LEFT, :2] = [600.0, 420.0]
        pts[MOUTH_RIGHT, :2] = [680.0, 420.0]
        pts[UPPER_LIP_INNER, :2] = [640.0, 420.0 - 0.5 * aperture]
        pts[LOWER_LIP_INNER, :2] = [640.0, 420.0 + 0.5 * aperture]
        pts[33, :2] = [595.0, 320.0]
        pts[263, :2] = [685.0, 320.0]
        meshes.append(DenseMeshResult(landmarks_px=pts, detected=True, is_cached=False))

    shifted_env = np.roll(envelope, lag_frames) if lag_frames != 0 else envelope
    samples_per_frame = int(round(16000.0 / fps))
    chunks: list[np.ndarray] = []
    phase = 0.0
    for amp in shifted_env:
        ts = np.arange(samples_per_frame, dtype=np.float64) / 16000.0
        wave = float(amp) * (
            0.7 * np.sin(2.0 * np.pi * 550.0 * ts + phase)
            + 0.3 * np.sin(2.0 * np.pi * 850.0 * ts + phase)
        )
        phase += 2.0 * np.pi * 550.0 * (samples_per_frame / 16000.0)
        chunks.append(np.clip(wave * 18000.0, -32767, 32767).astype(np.int16))
    return meshes, np.concatenate(chunks).tobytes()
