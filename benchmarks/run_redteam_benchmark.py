"""Internal CI Synthetic Regression & Host CPU Latency Smoke Benchmark."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from benchmarks.attack_simulators import (
    make_clean_textured_frame,
    make_lossless_sensor_patch,
    simulate_outdoor_glare_frame,
    simulate_planar_2d_tilt_meshes,
    simulate_speech_av_pair,
    simulate_webrtc_recompressed_patch,
)
from veriface.adaptive_liveness import (
    BichromaticFlashmarkEvaluator,
    MiniFASNetPAD,
    Projective3DParallaxEvaluator,
)
from veriface.av_sync import AVSyncVerifier
from veriface.context_router import ContextRouter
from veriface.fast_pipeline import (
    AuraFaceEmbedder,
    FastVisionPipeline,
    RawDetection,
    YuNetDetector,
)
from veriface.injection_shield import InjectionShield
from veriface.landmark_mesh import LandmarkMeshWorker
from veriface.privacy_vault import compute_urp_iom, derive_user_seed
from veriface.schemas import BoundingBox, ContextTier


class _BenchmarkDetector:
    """Uses real YuNet when a face exists, or consistent ROI on synthetic texture frames."""

    def __init__(self) -> None:
        self._yunet = YuNetDetector()

    def detect(self, frame_bgr: np.ndarray) -> RawDetection | None:
        det = self._yunet.detect(frame_bgr)
        if det is not None:
            return det
        x, y, w, h = 540.0, 240.0, 200.0, 240.0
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


def _percentiles(values_ms: list[float]) -> dict[str, float]:
    arr = np.array(values_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
    }


def run_benchmark(iterations: int = 25) -> dict[str, object]:
    """Run real ONNX/OpenCV/MediaPipe CPU profiling and synthetic CI attack smoke checks."""
    frame = make_clean_textured_frame(seed=42)
    bbox = BoundingBox(x=540.0, y=240.0, w=200.0, h=240.0, confidence=0.98)

    yunet = YuNetDetector()
    auraface = AuraFaceEmbedder()
    minifasnet = MiniFASNetPAD()
    mesh_worker = LandmarkMeshWorker(decimate_interval=1)
    fast_pipe = FastVisionPipeline(
        detector=_BenchmarkDetector(),
        embedder=auraface,
        keyframe_interval=5,
        min_blur_variance=5.0,
    )

    yunet_ms: list[float] = []
    auraface_ms: list[float] = []
    minifasnet_ms: list[float] = []
    mediapipe_ms: list[float] = []
    klt_intermediate_ms: list[float] = []
    keyframe_total_ms: list[float] = []
    urp_iom_ms: list[float] = []

    crop_112 = frame[260:372, 560:672]
    seed = derive_user_seed("bench_user", "bench_pin", b"bench_pepper_32_bytes_1234567890", 1)

    # Warm up ONNX / XNNPACK / OpenCV caches before timing.
    yunet.detect(frame)
    emb = auraface.extract(crop_112)
    minifasnet.predict_live_prob(frame, bbox)
    mesh_worker.process_frame(frame)
    compute_urp_iom(emb, seed)

    for idx in range(iterations):
        t0 = time.perf_counter()
        yunet.detect(frame)
        yunet_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        vec = auraface.extract(crop_112)
        auraface_ms.append((time.perf_counter() - t1) * 1000.0)

        t2 = time.perf_counter()
        minifasnet.predict_live_prob(frame, bbox)
        minifasnet_ms.append((time.perf_counter() - t2) * 1000.0)

        t3 = time.perf_counter()
        mesh_worker.process_frame(frame)
        mediapipe_ms.append((time.perf_counter() - t3) * 1000.0)

        t4 = time.perf_counter()
        compute_urp_iom(vec, seed)
        urp_iom_ms.append((time.perf_counter() - t4) * 1000.0)

        shift = np.array([[1.0, 0.0, float((idx % 5) * 1.2)], [0.0, 1.0, 0.0]], dtype=np.float32)
        moved = cv2.warpAffine(frame, shift, (1280, 720))
        res = fast_pipe.process_frame(moved)
        if res.is_keyframe:
            keyframe_total_ms.append(res.latency_ms)
        else:
            klt_intermediate_ms.append(res.latency_ms)

    # Run deterministic CI attack regression scenarios (explicitly labeled as internal smoke tests).
    router = ContextRouter()
    shield = InjectionShield(max_static_repeats=3)
    flash = BichromaticFlashmarkEvaluator(min_samples=8)
    parallax = Projective3DParallaxEvaluator(min_frames=6)
    av_sync = AVSyncVerifier(max_lag_ms=120.0)

    clean_png = make_lossless_sensor_patch(seed=7)
    webrtc_png = simulate_webrtc_recompressed_patch(seed=7, jpeg_quality=25)
    glare_frame = simulate_outdoor_glare_frame(seed=42)

    bona_fide_checks: list[bool] = []
    attack_detections: list[bool] = []

    # Bona fide checks
    ctx_glare = router.evaluate(glare_frame, bbox=bbox, hfov_deg=65.0)
    bona_fide_checks.append(ctx_glare.tier == ContextTier.TIER_2_OUTDOOR_GLARE)
    bona_fide_checks.append(shield.evaluate(frame, lossless_png_112=clean_png).passed)
    meshes_ok, pcm_ok = simulate_speech_av_pair(lag_frames=0)
    bona_fide_checks.append(av_sync.evaluate(meshes_ok, pcm_ok).passed)

    # Synthetic attack checks
    attack_detections.append(not shield.evaluate(frame, lossless_png_112=webrtc_png).passed)

    loop_shield = InjectionShield(max_static_repeats=3)
    loop_caught = False
    for _ in range(4):
        if not loop_shield.evaluate(frame, lossless_png_112=clean_png).passed:
            loop_caught = True
    attack_detections.append(loop_caught)

    _, tint_ok, _ = flash.evaluate(
        [
            (
                s,
                np.array([120.0 + 14.0 * s, 120.0, 120.0 - 14.0 * s]),
                np.array([120.0 + 14.0 * s, 120.0, 120.0 - 14.0 * s]),
                0.0,
            )
            for s in [1, 1, -1, -1, 1, 1, -1, -1]
        ]
    )
    attack_detections.append(not tint_ok)

    _, planar_ok, _ = parallax.evaluate(simulate_planar_2d_tilt_meshes())
    attack_detections.append(not planar_ok)

    meshes_lag, pcm_lag = simulate_speech_av_pair(lag_frames=6)
    attack_detections.append(not av_sync.evaluate(meshes_lag, pcm_lag).passed)

    frr = 1.0 - (sum(bona_fide_checks) / len(bona_fide_checks))
    far = 1.0 - (sum(attack_detections) / len(attack_detections))
    acer = 0.5 * (far + frr)

    return {
        "report_type": "Internal CI Synthetic Regression & Latency Smoke Report",
        "disclaimer": (
            "Synthetic attack smoke metrics are for regression testing only, "
            "not ISO/IEC 30107-3 or iBeta lab certification."
        ),
        "iterations": iterations,
        "latency_cpu": {
            "fast_path_klt_intermediate_720p": _percentiles(klt_intermediate_ms),
            "fast_path_keyframe_total": _percentiles(keyframe_total_ms),
            "yunet_detect_320w": _percentiles(yunet_ms),
            "auraface_int8_extract": _percentiles(auraface_ms),
            "minifasnet_v2_pad": _percentiles(minifasnet_ms),
            "mediapipe_468pt_mesh": _percentiles(mediapipe_ms),
            "urp_iom_match": _percentiles(urp_iom_ms),
        },
        "synthetic_smoke_rates": {
            "bona_fide_cases": len(bona_fide_checks),
            "attack_cases": len(attack_detections),
            "FAR": round(far, 4),
            "FRR": round(frr, 4),
            "ACER": round(acer, 4),
            "attack_detection_rate": round(sum(attack_detections) / len(attack_detections), 4),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run VeriFace-Shield CI smoke & latency benchmark."
    )
    parser.add_argument("--iterations", type=int, default=25, help="Timing iterations.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    report = run_benchmark(iterations=max(args.iterations, 5))
    serialized = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0


if __name__ == "__main__":
    sys.exit(main())
