"""Model weight downloader with strict license denylist and SHA-256 verification."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
MANIFEST_PATH = Path(__file__).resolve().parent / "checksums.json"

# Pretrained packs from these projects carry non-commercial restrictions and must never be fetched.
BLOCKED_MODELS: frozenset[str] = frozenset(
    {
        "buffalo_l",
        "buffalo_m",
        "buffalo_s",
        "antelopev2",
        "insightface",
        "adaface",
    }
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    filename: str
    url: str
    license_id: str
    provenance_note: str
    sha256: str | None = None


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "yunet": ModelSpec(
        name="yunet",
        filename="face_detection_yunet_2023mar.onnx",
        url=(
            "https://github.com/opencv/opencv_zoo/raw/main/models/"
            "face_detection_yunet/face_detection_yunet_2023mar.onnx"
        ),
        license_id="MIT",
        provenance_note="OpenCV Zoo YuNet (WIDER FACE bounding-box annotations)",
        sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "auraface_int8": ModelSpec(
        name="auraface_int8",
        filename="glintr100_int8.onnx",
        url="https://huggingface.co/Dao-Dung/auraface-v1-int8/resolve/main/glintr100_int8.onnx",
        license_id="Apache-2.0",
        provenance_note="fal/AuraFace-v1 INT8 quantization (commercial/public sources)",
        sha256="be03976204dd44700d7fdd81080457ee4ab6a28f717c1fde00f3b8b7120dde21",
    ),
    "sface_dev": ModelSpec(
        name="sface_dev",
        filename="face_recognition_sface_2021dec.onnx",
        url=(
            "https://github.com/opencv/opencv_zoo/raw/main/models/"
            "face_recognition_sface/face_recognition_sface_2021dec.onnx"
        ),
        license_id="Apache-2.0",
        provenance_note="DEV/CI ONLY: academic SFace paper trained on MS-Celeb-1M",
    ),
    "minifasnet_v2": ModelSpec(
        name="minifasnet_v2",
        filename="MiniFASNetV2.onnx",
        url=(
            "https://github.com/yakhyo/face-anti-spoofing/releases/"
            "download/weights/MiniFASNetV2.onnx"
        ),
        license_id="Apache-2.0",
        provenance_note="Minivision Silent-Face-Anti-Spoofing Fourier PAD",
        sha256="b32929adc2d9c34b9486f8c4c7bc97c1b69bc0ea9befefc380e4faae4e463907",
    ),
    "mediapipe_landmarker": ModelSpec(
        name="mediapipe_landmarker",
        filename="face_landmarker.task",
        url=(
            "https://storage.googleapis.com/mediapipe-models/"
            "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        ),
        license_id="Apache-2.0",
        provenance_note="Google MediaPipe 468-pt 3D mesh + iris landmarker",
        sha256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
}


def assert_model_allowed(model_name: str) -> None:
    """Fail closed if a non-commercial or blocked model pack is requested."""
    normalized = model_name.strip().lower()
    if normalized in BLOCKED_MODELS:
        raise PermissionError(
            f"Blocked non-commercial model '{model_name}': "
            "prohibited by VeriFace-Shield license policy."
        )
    if normalized not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model '{model_name}'. Allowed: {sorted(MODEL_REGISTRY)}")


def compute_sha256(file_path: Path) -> str:
    """Return lowercase hex SHA-256 digest using chunked reads to bound memory."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_pinned_checksums() -> dict[str, str]:
    if not MANIFEST_PATH.exists():
        return {}
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return {}
    return {str(k): str(v) for k, v in data.items()}


def save_pinned_checksums(checksums: dict[str, str]) -> None:
    payload = json.dumps(checksums, indent=2, sort_keys=True) + "\n"
    MANIFEST_PATH.write_text(payload, encoding="utf-8")


def download_model(model_name: str, target_dir: Path = WEIGHTS_DIR, verify: bool = True) -> Path:
    """Download a single vetted model weight and verify its SHA-256 digest."""
    assert_model_allowed(model_name)
    spec = MODEL_REGISTRY[model_name]
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / spec.filename

    if not dest.exists():
        # Enforce HTTPS-only weight downloads (OWASP A03 supply-chain protection).
        parsed = urllib.parse.urlparse(spec.url)
        if parsed.scheme != "https":
            raise ValueError(f"Unsafe URL scheme '{parsed.scheme}' for {spec.name}")
        urllib.request.urlretrieve(spec.url, dest)

    actual_hash = compute_sha256(dest)
    pinned = load_pinned_checksums()
    expected_hash = spec.sha256 or pinned.get(spec.filename)

    if verify and expected_hash is not None and actual_hash != expected_hash:
        dest.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 mismatch for {spec.filename}: expected {expected_hash}, got {actual_hash}"
        )

    if spec.filename not in pinned:
        pinned[spec.filename] = actual_hash
        save_pinned_checksums(pinned)

    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download vetted VeriFace-Shield model weights.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["yunet", "auraface_int8", "minifasnet_v2", "mediapipe_landmarker"],
        help="Model keys to fetch (default: commercial-safe production stack).",
    )
    parser.add_argument(
        "--verify-sha256",
        action="store_true",
        help="Verify pinned SHA-256 digests.",
    )
    args = parser.parse_args(argv)

    for name in args.models:
        path = download_model(name, verify=args.verify_sha256)
        spec = MODEL_REGISTRY[name]
        print(f"[OK] {spec.name} ({spec.license_id}) -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
