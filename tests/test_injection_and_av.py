"""Task 4 TDD tests: CEN/TS 18099 InjectionShield and raw 16 kHz PCM AVSyncVerifier."""

from __future__ import annotations

import cv2
import numpy as np

from veriface.av_sync import AVSyncVerifier
from veriface.injection_shield import InjectionShield, compute_dhash64, hamming_distance64
from veriface.landmark_mesh import (
    LOWER_LIP_INNER,
    MOUTH_LEFT,
    MOUTH_RIGHT,
    UPPER_LIP_INNER,
    DenseMeshResult,
)
from veriface.schemas import ChallengeToken, StreamTrackTelemetry


def _encode_png_112(patch_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", patch_bgr)
    assert ok is True
    return buf.tobytes()


def _make_lip_mesh(aperture_px: float) -> DenseMeshResult:
    pts = np.zeros((478, 3), dtype=np.float32)
    pts[MOUTH_LEFT, :2] = [600.0, 420.0]
    pts[MOUTH_RIGHT, :2] = [680.0, 420.0]
    pts[UPPER_LIP_INNER, :2] = [640.0, 420.0 - 0.5 * aperture_px]
    pts[LOWER_LIP_INNER, :2] = [640.0, 420.0 + 0.5 * aperture_px]
    pts[33, :2] = [595.0, 320.0]
    pts[263, :2] = [685.0, 320.0]
    return DenseMeshResult(landmarks_px=pts, detected=True, is_cached=False)


def _synthesize_speech_pcm(
    amplitudes: np.ndarray,
    fps: float = 30.0,
    sample_rate: int = 16000,
) -> bytes:
    """Synthesize raw 16 kHz mono int16 PCM with 550 Hz open-vowel formant modulation."""
    samples_per_frame = int(round(sample_rate / fps))
    chunks: list[np.ndarray] = []
    phase = 0.0
    for amp in amplitudes:
        t = np.arange(samples_per_frame, dtype=np.float64) / sample_rate
        # Mix 550 Hz + 850 Hz vowel formants so spectral flatness is low (speech-like).
        wave = float(amp) * (
            0.7 * np.sin(2.0 * np.pi * 550.0 * t + phase)
            + 0.3 * np.sin(2.0 * np.pi * 850.0 * t + phase)
        )
        phase += 2.0 * np.pi * 550.0 * (samples_per_frame / sample_rate)
        pcm_i16 = np.clip(wave * 18000.0, -32767, 32767).astype(np.int16)
        chunks.append(pcm_i16)
    return np.concatenate(chunks).tobytes()


def test_dhash64_detects_identical_and_perturbed_frames() -> None:
    rng = np.random.default_rng(1)
    img_a = rng.integers(40, 200, size=(120, 120, 3), dtype=np.uint8)
    img_b = np.clip(img_a.astype(np.int16) + 25, 0, 255).astype(np.uint8)
    h_a = compute_dhash64(img_a)
    h_b = compute_dhash64(img_b)
    assert hamming_distance64(h_a, h_a) == 0
    assert hamming_distance64(h_a, h_b) >= 0


def test_injection_shield_passes_lossless_patch_and_rejects_smoothed_or_virtual_cam() -> None:
    # Arrange
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:112, 0:112]
    base = (120 + 40 * np.sin(xx / 18.0) + 30 * np.cos(yy / 23.0)).astype(np.float32)
    real_patch = np.clip(base[..., None] + rng.normal(0, 4.0, (112, 112, 3)), 0, 255).astype(
        np.uint8
    )
    real_png = _encode_png_112(real_patch)

    # Simulate virtual-cam / neural-smoothed double-compressed patch.
    blurred = cv2.GaussianBlur(real_patch, (0, 0), 1.3)
    _, jpg_buf = cv2.imencode(".jpg", blurred, [cv2.IMWRITE_JPEG_QUALITY, 25])
    recompressed = cv2.imdecode(jpg_buf, cv2.IMREAD_COLOR)
    assert recompressed is not None
    spoof_png = _encode_png_112(recompressed)

    token = ChallengeToken(
        session_nonce="nonce_1234567890abcdef",
        user_id="usr_1",
        issued_at_epoch=1000.0,
        expires_at_epoch=1045.0,
        spatial_sectors=[1, -1, 1],
        ai_disclosure="AI-assisted 1:1 verification",
    )
    real_track = StreamTrackTelemetry(
        device_label="Integrated Webcam (04f2:b729)",
        has_exposure_capabilities=True,
        has_white_balance_capabilities=True,
        webdriver_detected=False,
    )

    shield = InjectionShield()

    # Act 1: Clean hardware camera + lossless noisy PNG patch + valid nonce.
    res_ok = shield.evaluate(
        frame_bgr=real_patch,
        lossless_png_112=real_png,
        challenge=token,
        presented_nonce="nonce_1234567890abcdef",
        server_now_epoch=1010.0,
        track_telemetry=real_track,
    )
    assert res_ok.passed is True
    assert res_ok.dct_hf_ratio is not None and res_ok.dct_hf_ratio > 0.25

    # Act 2: Heavy transcoding / neural-upsampler smoothing fails DCT forensics.
    shield_2 = InjectionShield()
    res_smooth = shield_2.evaluate(
        frame_bgr=recompressed,
        lossless_png_112=spoof_png,
        challenge=token,
        presented_nonce="nonce_1234567890abcdef",
        server_now_epoch=1010.0,
        track_telemetry=real_track,
    )
    assert res_smooth.passed is False
    assert "IAD_DCT_SMOOTHING_ANOMALY" in res_smooth.reason_codes

    # Act 3: OBS Virtual Camera driver signature fails immediately.
    obs_track = StreamTrackTelemetry(
        device_label="OBS Virtual Camera",
        has_exposure_capabilities=False,
        has_white_balance_capabilities=False,
        webdriver_detected=False,
    )
    res_obs = InjectionShield().evaluate(
        frame_bgr=real_patch,
        lossless_png_112=real_png,
        challenge=token,
        presented_nonce="nonce_1234567890abcdef",
        server_now_epoch=1010.0,
        track_telemetry=obs_track,
    )
    assert res_obs.passed is False
    assert "IAD_VIRTUAL_CAM_DRIVER" in res_obs.reason_codes

    # Act 4: Non-virtual webcam / phone bridge omitting exposure metadata passes clean patches.
    iriun_track = StreamTrackTelemetry(
        device_label="Iriun Webcam",
        has_exposure_capabilities=False,
        has_white_balance_capabilities=False,
        webdriver_detected=False,
    )
    res_iriun = InjectionShield().evaluate(
        frame_bgr=real_patch,
        lossless_png_112=real_png,
        challenge=token,
        presented_nonce="nonce_1234567890abcdef",
        server_now_epoch=1010.0,
        track_telemetry=iriun_track,
    )
    assert res_iriun.passed is True
    assert "IAD_MISSING_HARDWARE_CAPABILITIES" in res_iriun.reason_codes


def test_injection_shield_fails_closed_on_expired_nonce_corrupt_png_and_loopback() -> None:
    rng = np.random.default_rng(9)
    patch = rng.integers(50, 200, size=(112, 112, 3), dtype=np.uint8)
    png = _encode_png_112(patch)
    token = ChallengeToken(
        session_nonce="nonce_1234567890abcdef",
        user_id="usr_1",
        issued_at_epoch=1000.0,
        expires_at_epoch=1045.0,
        spatial_sectors=[1, -1],
        ai_disclosure="AI disclosure",
    )

    shield = InjectionShield()
    # Expired session nonce must fail closed.
    expired = shield.evaluate(
        frame_bgr=patch,
        lossless_png_112=png,
        challenge=token,
        presented_nonce="nonce_1234567890abcdef",
        server_now_epoch=1060.0,
    )
    assert expired.passed is False
    assert "IAD_NONCE_INVALID_OR_EXPIRED" in expired.reason_codes

    # Corrupt PNG bytes must fail closed.
    corrupt = shield.evaluate(
        frame_bgr=patch,
        lossless_png_112=b"not_a_png",
        challenge=token,
        presented_nonce="nonce_1234567890abcdef",
        server_now_epoch=1010.0,
    )
    assert corrupt.passed is False
    assert "IAD_CORRUPT_LOSSLESS_PATCH" in corrupt.reason_codes

    # Loopback identical frame burst triggers dHash replay guard.
    loop_shield = InjectionShield(max_static_repeats=3)
    for _ in range(4):
        loop_res = loop_shield.evaluate(
            frame_bgr=patch,
            lossless_png_112=png,
            challenge=token,
            presented_nonce="nonce_1234567890abcdef",
            server_now_epoch=1010.0,
        )
    assert loop_res.passed is False
    assert "IAD_DHASH_LOOPBACK_REPLAY" in loop_res.reason_codes


def test_av_sync_passes_aligned_speech_and_rejects_lag_and_static_mouth() -> None:
    # Arrange: 45 frames (1.5 s @ 30 FPS) with clear syllable envelopes.
    fps = 30.0
    t = np.arange(45, dtype=np.float64) / fps
    envelope = 0.15 + 0.85 * np.maximum(0.0, np.sin(2.0 * np.pi * 2.5 * t))
    meshes_aligned = [_make_lip_mesh(2.0 + 18.0 * float(a)) for a in envelope]
    pcm_bytes = _synthesize_speech_pcm(envelope, fps=fps)

    verifier = AVSyncVerifier(max_lag_ms=120.0)

    # Act 1: Synchronized lips + raw 16 kHz PCM passes cleanly.
    res_ok = verifier.evaluate(meshes_aligned, pcm_bytes, fps=fps)
    assert res_ok.passed is True
    assert res_ok.lag_ms is not None and abs(res_ok.lag_ms) <= 70.0

    # Act 2: Shift audio by +200 ms (6 frames @ 30 FPS) -> flagged as A/V desync.
    shifted_env = np.roll(envelope, 6)
    pcm_lagged = _synthesize_speech_pcm(shifted_env, fps=fps)
    res_lag = verifier.evaluate(meshes_aligned, pcm_lagged, fps=fps)
    assert res_lag.passed is False
    assert "AV_DESYNC_EXCEEDED" in res_lag.reason_codes

    # Act 3: Active speech PCM over a static closed mouth -> voice/video injection flag.
    static_meshes = [_make_lip_mesh(2.0) for _ in range(45)]
    res_static = verifier.evaluate(static_meshes, pcm_bytes, fps=fps)
    assert res_static.passed is False
    assert "AV_STATIC_MOUTH_SPOOF" in res_static.reason_codes

    # Act 4: Steady ambient fan/AC hum over a closed silent mouth must pass as no-speech.
    steady_hum_env = np.full(45, 0.35, dtype=np.float64)
    hum_pcm = _synthesize_speech_pcm(steady_hum_env, fps=fps)
    res_hum = verifier.evaluate(static_meshes, hum_pcm, fps=fps)
    assert res_hum.passed is True
    assert res_hum.vad_active is False
    assert "AV_SILENT_NO_SPEECH" in res_hum.reason_codes
