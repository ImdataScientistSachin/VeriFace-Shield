"""Task 7 TDD tests: CI red-team benchmark smoke suite & ISO/IEC 30107-3 PAD evaluator."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from benchmarks.attack_simulators import make_clean_textured_frame
from benchmarks.eval_public_pad import compute_iso_30107_metrics, evaluate_pad_directory
from benchmarks.run_redteam_benchmark import run_benchmark


def test_ci_redteam_benchmark_produces_real_latencies_and_smoke_rates() -> None:
    # Act
    report = run_benchmark(iterations=6)

    # Assert
    assert report["report_type"] == "Internal CI Synthetic Regression & Latency Smoke Report"
    rates = report["synthetic_smoke_rates"]
    assert isinstance(rates, dict)
    assert rates["FAR"] == 0.0
    assert rates["FRR"] == 0.0
    assert rates["ACER"] == 0.0

    lat = report["latency_cpu"]
    assert isinstance(lat, dict)
    assert lat["fast_path_klt_intermediate_720p"]["p50_ms"] > 0.0
    assert lat["auraface_int8_extract"]["p50_ms"] > 0.0


def test_iso_30107_metrics_and_directory_evaluator(tmp_path: Path) -> None:
    # Arrange: Unit calculation check
    metrics = compute_iso_30107_metrics(
        bona_fide_scores=[0.9, 0.8, 0.3],
        attack_scores=[0.1, 0.2, 0.6],
        threshold=0.5,
    )
    assert metrics["BPCER"] == 0.3333
    assert metrics["APCER"] == 0.3333
    assert metrics["ACER"] == 0.3333

    # Arrange: Minimal directory structure (bona_fide/ + attack/)
    bona_dir = tmp_path / "bona_fide"
    attack_dir = tmp_path / "attack"
    bona_dir.mkdir()
    attack_dir.mkdir()
    sample = make_clean_textured_frame(seed=1)[200:520, 480:800]
    cv2.imwrite(str(bona_dir / "live_01.png"), sample)
    cv2.imwrite(str(attack_dir / "spoof_01.png"), np.full_like(sample, 128))

    # Act
    eval_res = evaluate_pad_directory(tmp_path, threshold=0.5)

    # Assert
    assert eval_res["standard"] == "ISO/IEC 30107-3"
    out_metrics = eval_res["metrics"]
    assert isinstance(out_metrics, dict)
    assert out_metrics["bona_fide_count"] == 1
    assert out_metrics["attack_count"] == 1
