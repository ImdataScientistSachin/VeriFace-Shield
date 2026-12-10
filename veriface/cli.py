"""Command-line utilities for environment verification and headless diagnostics."""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_POLICY_PATH = PROJECT_ROOT / "config" / "default_policy.yaml"

REQUIRED_PACKAGES: tuple[str, ...] = (
    "cv2",
    "mediapipe",
    "onnxruntime",
    "numpy",
    "scipy",
    "fastapi",
    "pydantic",
    "cryptography",
    "yaml",
)


def check_environment(
    policy_path: Path = DEFAULT_POLICY_PATH,
    verify_weights: bool = False,
) -> tuple[bool, list[str]]:
    """Verify runtime packages, policy guardrails, and optional SHA-256 weight integrity."""
    messages: list[str] = []
    ok = True
    messages.append(f"[OK] Python {sys.version.split()[0]}")

    for pkg in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "installed")
            messages.append(f"[OK] {pkg}=={ver}")
        except ImportError as exc:
            ok = False
            messages.append(f"[FAIL] {pkg} missing ({exc})")

    if not policy_path.exists():
        ok = False
        messages.append(f"[FAIL] Missing policy file: {policy_path}")
    else:
        policy = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
        allow_1n = bool(policy.get("identity", {}).get("allow_1_to_n_identification", True))
        if allow_1n:
            ok = False
            messages.append("[FAIL] Policy violation: allow_1_to_n_identification must be false")
        else:
            messages.append("[OK] Policy guardrail: 1:1 verification lock active")

    if verify_weights:
        from models.download_weights import MODEL_REGISTRY, WEIGHTS_DIR, compute_sha256

        for key in ("yunet", "auraface_int8", "minifasnet_v2", "mediapipe_landmarker"):
            spec = MODEL_REGISTRY[key]
            weight_path = WEIGHTS_DIR / spec.filename
            if not weight_path.exists():
                ok = False
                messages.append(f"[FAIL] Missing weight: {weight_path}")
            elif spec.sha256 is not None and compute_sha256(weight_path) != spec.sha256:
                ok = False
                messages.append(f"[FAIL] SHA-256 mismatch: {spec.filename}")
            else:
                messages.append(f"[OK] Weight verified: {spec.filename}")

    return ok, messages


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="veriface.cli", description="VeriFace-Shield CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)
    check_parser = subparsers.add_parser(
        "check-env",
        help="Validate Python packages, versions, policy lock, and optional weights.",
    )
    check_parser.add_argument(
        "--verify-weights",
        action="store_true",
        help="Verify downloaded commercial model weights and SHA-256 digests.",
    )

    args = parser.parse_args(argv)
    if args.command == "check-env":
        ok, messages = check_environment(verify_weights=bool(args.verify_weights))
        for line in messages:
            print(line)
        return 0 if ok else 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
