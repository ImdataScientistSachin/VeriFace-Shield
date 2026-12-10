"""ISO/IEC 30107-3 PAD dataset evaluator & CEN/TS 18099 live virtual-cam IAD protocol."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from veriface.adaptive_liveness import MiniFASNetPAD
from veriface.fast_pipeline import YuNetDetector
from veriface.schemas import BoundingBox

IMAGE_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})

CEN_TS_18099_PROTOCOL: dict[str, object] = {
    "standard": "CEN/TS 18099 (Biometric Data Injection Attack Detection)",
    "iams_tested": [
        "OBS Virtual Camera -> Browser WebRTC getUserMedia",
        "Direct /ws/stream Python client pushing forged frames + client RMS",
        "Headless Chromium (navigator.webdriver=true)",
    ],
    "iais_tested": [
        "Looped prerecorded bona fide MP4 replay",
        "Neural-upsampled / heavily transcoded avatar stream",
        "Global-tint shader against Tier-1 Bichromatic Spatial Flashmark",
    ],
    "pass_criteria": (
        "IAD engine rejects missing/expired nonce, virtual-cam driver, and DCT smoothing."
    ),
}


def compute_iso_30107_metrics(
    bona_fide_scores: list[float],
    attack_scores: list[float],
    threshold: float = 0.50,
) -> dict[str, float | int]:
    """Compute standardized ISO/IEC 30107-3 APCER, BPCER, and ACER."""
    if not bona_fide_scores or not attack_scores:
        raise ValueError("Both bona_fide_scores and attack_scores must be non-empty.")

    bpcer = sum(1 for s in bona_fide_scores if s < threshold) / len(bona_fide_scores)
    apcer = sum(1 for s in attack_scores if s >= threshold) / len(attack_scores)
    acer = 0.5 * (apcer + bpcer)
    return {
        "bona_fide_count": len(bona_fide_scores),
        "attack_count": len(attack_scores),
        "threshold": threshold,
        "APCER": round(apcer, 4),
        "BPCER": round(bpcer, 4),
        "ACER": round(acer, 4),
    }


def _score_folder(
    folder: Path,
    detector: YuNetDetector,
    pad: MiniFASNetPAD,
) -> list[float]:
    scores: list[float] = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        img = cv2.imread(str(path))
        if img is None:
            continue
        det = detector.detect(img)
        bbox = (
            det.bbox
            if det is not None
            else BoundingBox(
                x=float(img.shape[1]) * 0.25,
                y=float(img.shape[0]) * 0.20,
                w=float(img.shape[1]) * 0.50,
                h=float(img.shape[0]) * 0.60,
                confidence=1.0,
            )
        )
        scores.append(pad.predict_live_prob(img, bbox))
    return scores


def evaluate_pad_directory(dataset_dir: Path, threshold: float = 0.50) -> dict[str, object]:
    """Evaluate MiniFASNetV2 ONNX on a directory with bona_fide/ and attack/ image folders."""
    bona_dir = dataset_dir / "bona_fide"
    attack_dir = dataset_dir / "attack"
    if not bona_dir.is_dir() or not attack_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset directory {dataset_dir} must contain 'bona_fide/' and 'attack/' subfolders."
        )
    detector = YuNetDetector()
    pad = MiniFASNetPAD()
    bona_scores = _score_folder(bona_dir, detector, pad)
    attack_scores = _score_folder(attack_dir, detector, pad)
    metrics = compute_iso_30107_metrics(bona_scores, attack_scores, threshold=threshold)
    return {
        "standard": "ISO/IEC 30107-3",
        "dataset_dir": str(dataset_dir),
        "metrics": metrics,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ISO/IEC 30107-3 PAD & CEN/TS 18099 IAD runner.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Path with bona_fide/attack.",
    )
    parser.add_argument("--threshold", type=float, default=0.50, help="Live classification cutoff.")
    parser.add_argument(
        "--list-iad-protocol",
        action="store_true",
        help="Print CEN/TS 18099 live virtual-camera IAD test matrix.",
    )
    args = parser.parse_args(argv)

    if args.list_iad_protocol:
        print(json.dumps(CEN_TS_18099_PROTOCOL, indent=2))
        return 0
    if args.dataset_dir is None:
        parser.error("Provide --dataset-dir <path> or --list-iad-protocol.")

    report = evaluate_pad_directory(args.dataset_dir, threshold=args.threshold)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
