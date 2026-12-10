"""Task 1 verification tests: environment check, policy lock, and model license denylist."""

from __future__ import annotations

import pytest

from models.download_weights import BLOCKED_MODELS, assert_model_allowed
from veriface.cli import check_environment


def test_check_environment_passes_with_1_to_1_lock() -> None:
    # Arrange & Act
    ok, messages = check_environment(verify_weights=True)

    # Assert
    assert ok is True, f"Environment check failed: {messages}"
    assert any("1:1 verification lock active" in msg for msg in messages)
    assert any("Weight verified: glintr100_int8.onnx" in msg for msg in messages)


@pytest.mark.parametrize("blocked_name", sorted(BLOCKED_MODELS))
def test_blocked_non_commercial_models_are_rejected(blocked_name: str) -> None:
    # Arrange & Act & Assert
    with pytest.raises(PermissionError):
        assert_model_allowed(blocked_name)


def test_allowed_commercial_models_pass_license_gate() -> None:
    # Arrange & Act & Assert
    for allowed in ("yunet", "auraface_int8", "minifasnet_v2", "mediapipe_landmarker"):
        assert_model_allowed(allowed)
