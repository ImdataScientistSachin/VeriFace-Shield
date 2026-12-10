"""Frame-embedding policy: strict by default, opt-in allow-list via environment."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.server import create_app
from tests.test_api_websocket import _make_test_engine


def _headers(monkeypatch: pytest.MonkeyPatch, value: str | None) -> dict[str, str]:
    if value is None:
        monkeypatch.delenv("VERIFACE_FRAME_ANCESTORS", raising=False)
    else:
        monkeypatch.setenv("VERIFACE_FRAME_ANCESTORS", value)
    with TestClient(create_app(engine=_make_test_engine())) as client:
        return dict(client.get("/healthz").headers)


def test_default_denies_framing(monkeypatch: pytest.MonkeyPatch) -> None:
    headers = _headers(monkeypatch, None)
    assert headers["x-frame-options"] == "DENY"
    assert "frame-ancestors 'none'" in headers["content-security-policy"]


def test_allow_list_enables_embedding(monkeypatch: pytest.MonkeyPatch) -> None:
    headers = _headers(monkeypatch, "https://huggingface.co https://*.huggingface.co")
    assert "x-frame-options" not in headers
    assert (
        "frame-ancestors https://huggingface.co https://*.huggingface.co"
        in headers["content-security-policy"]
    )


def test_malformed_allow_list_falls_back_to_strict(monkeypatch: pytest.MonkeyPatch) -> None:
    headers = _headers(monkeypatch, "https://a.com; script-src *")
    assert headers["x-frame-options"] == "DENY"
    assert "frame-ancestors 'none'" in headers["content-security-policy"]
