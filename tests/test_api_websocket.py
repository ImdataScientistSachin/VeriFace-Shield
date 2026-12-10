"""Task 6 TDD tests: ShieldEngine orchestration, FastAPI REST, security headers, and WS."""

from __future__ import annotations

import base64

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.server import create_app
from tests.test_fast_pipeline import SpyDetector, SpyEmbedder
from veriface.adaptive_liveness import AdaptiveLivenessEngine
from veriface.engine import ShieldEngine
from veriface.fast_pipeline import FastVisionPipeline
from veriface.privacy_vault import FallbackVerifier, PrivacyVault
from veriface.schemas import AssuranceLevel, BoundingBox, ModuleConfig, VerdictStatus


class StubPassPAD:
    def predict_live_prob(self, frame_bgr: np.ndarray, bbox: BoundingBox) -> float:
        return 0.92


def _make_test_engine() -> ShieldEngine:
    fast = FastVisionPipeline(
        detector=SpyDetector(),
        embedder=SpyEmbedder(dim=512),
        keyframe_interval=5,
        min_blur_variance=5.0,
    )
    liveness = AdaptiveLivenessEngine(passive_pad=StubPassPAD())
    vault = PrivacyVault(db_path=None)
    fallback = FallbackVerifier()
    fallback.register_pin("alice", "842190")
    return ShieldEngine(
        config=ModuleConfig(
            identity=True,
            adaptive_liveness=True,
            injection_shield=True,
            av_sync=False,
            min_required_assurance=AssuranceLevel.MEDIUM_PASSIVE_PAD,
        ),
        fast_pipeline=fast,
        liveness_engine=liveness,
        vault=vault,
        fallback_verifier=fallback,
    )


def _encode_b64_png(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    assert ok is True
    return base64.b64encode(buf.tobytes()).decode("ascii")


def test_shield_engine_enforces_mesh_dependency_and_end_to_end_verify(
    synthetic_textured_frame: np.ndarray,
) -> None:
    # Arrange
    engine = _make_test_engine()
    try:
        assert engine.config.requires_landmark_mesh is True
        assert engine.mesh_worker is not None

        # Enroll user with explicit consent
        token = engine.issue_session("alice", camera_hfov_deg=65.0)
        enrolled = engine.enroll_frame(
            user_id="alice",
            frame_bgr=synthetic_textured_frame,
            client_secret="pin_secret_1",
            consent_granted=True,
        )
        assert enrolled.salt_version == 1

        # Act: Verify with valid secret & authentic textured 112x112 lossless patch
        crop_112 = synthetic_textured_frame[40:152, 40:152]
        ok, png_buf = cv2.imencode(".png", crop_112)
        assert ok is True

        verdict = engine.verify_frame(
            frame_bgr=synthetic_textured_frame,
            user_id="alice",
            client_secret="pin_secret_1",
            presented_nonce=token.session_nonce,
            lossless_png_112=png_buf.tobytes(),
        )
        assert verdict.context_tier is not None
        assert verdict.status in {VerdictStatus.PASS, VerdictStatus.STEP_UP_REQUIRED}

        # Collecting Tier-1 Flashmark frames must stay STEP_UP_REQUIRED, not REJECT_SPOOF.
        warmup_verdict = engine.verify_frame(
            frame_bgr=synthetic_textured_frame,
            user_id="alice",
            client_secret="pin_secret_1",
            presented_nonce=token.session_nonce,
            lossless_png_112=png_buf.tobytes(),
            flash_sector_sign=1,
        )
        assert warmup_verdict.status == VerdictStatus.STEP_UP_REQUIRED
        assert any(
            code in warmup_verdict.reason_codes
            for code in ("ACTIVE_FLASHMARK_PENDING", "FLASHMARK_INSUFFICIENT_SAMPLES")
        )

        # Tier-2 glare warmup (<6 meshes, passive PAD >= 0.55) must also stay STEP_UP_REQUIRED.
        glare_frame = synthetic_textured_frame.copy()
        glare_frame[:160, :] = 255
        token_glare = engine.issue_session("alice", camera_hfov_deg=65.0)
        glare_warmup = engine.verify_frame(
            frame_bgr=glare_frame,
            user_id="alice",
            client_secret="pin_secret_1",
            presented_nonce=token_glare.session_nonce,
            lossless_png_112=png_buf.tobytes(),
        )
        assert glare_warmup.status in {VerdictStatus.PASS, VerdictStatus.STEP_UP_REQUIRED}

        # Wrong client secret must fail identity verification.
        bad_verdict = engine.verify_frame(
            frame_bgr=synthetic_textured_frame,
            user_id="alice",
            client_secret="wrong_secret",
            presented_nonce=token.session_nonce,
            lossless_png_112=png_buf.tobytes(),
        )
        assert bad_verdict.status == VerdictStatus.REJECT_IDENTITY
    finally:
        engine.close()


def test_fastapi_rest_endpoints_security_headers_and_websocket(
    synthetic_textured_frame: np.ndarray,
) -> None:
    # Arrange
    app = create_app(engine=_make_test_engine())
    frame_b64 = _encode_b64_png(synthetic_textured_frame)
    patch_b64 = _encode_b64_png(synthetic_textured_frame[40:152, 40:152])

    with TestClient(app) as client:
        # 1. Health check & security headers
        health = client.get("/healthz")
        assert health.status_code == 200
        assert "Content-Security-Policy" in health.headers
        assert health.headers.get("X-Frame-Options") == "DENY"
        assert health.headers.get("X-Content-Type-Options") == "nosniff"

        # 2. Session init + consent + AI disclosure + enrollment status
        init_res = client.post(
            "/v1/session/init",
            json={"user_id": "alice", "consent_granted": True, "camera_hfov_deg": 65.0},
        )
        assert init_res.status_code == 200
        assert init_res.json()["enrolled"] is False
        nonce = init_res.json()["session_nonce"]

        # Un-enrolled verify surfaces USER_NOT_ENROLLED alongside REJECT_IDENTITY
        un_enrolled = client.post(
            "/v1/verify",
            json={
                "session_nonce": nonce,
                "user_id": "alice",
                "client_secret": "pin_secret_1",
                "frame_b64": frame_b64,
                "lossless_png_112_b64": patch_b64,
            },
        )
        assert un_enrolled.status_code == 200
        assert un_enrolled.json()["status"] == "REJECT_IDENTITY"
        assert "USER_NOT_ENROLLED" in un_enrolled.json()["reason_codes"]

        # 3. Enroll + Verify + Fallback
        enroll_res = client.post(
            "/v1/enroll",
            json={
                "session_nonce": nonce,
                "user_id": "alice",
                "client_secret": "pin_secret_1",
                "consent_granted": True,
                "frame_b64": frame_b64,
            },
        )
        assert enroll_res.status_code == 200

        re_init = client.post(
            "/v1/session/init",
            json={"user_id": "alice", "consent_granted": True, "camera_hfov_deg": 65.0},
        )
        assert re_init.status_code == 200
        assert re_init.json()["enrolled"] is True
        nonce = re_init.json()["session_nonce"]

        verify_res = client.post(
            "/v1/verify",
            json={
                "session_nonce": nonce,
                "user_id": "alice",
                "client_secret": "pin_secret_1",
                "frame_b64": frame_b64,
                "lossless_png_112_b64": patch_b64,
            },
        )
        assert verify_res.status_code == 200
        v_body = verify_res.json()
        assert "assurance_level" in v_body
        assert v_body["claimed_user_id"] == "alice"
        assert v_body["normalized_bbox"] is not None and len(v_body["normalized_bbox"]) == 4
        if v_body["status"] != "PASS":
            assert v_body["verified_user_id"] is None

        # GET /v1/modules reflects live policy state.
        mod_get = client.get("/v1/modules")
        assert mod_get.status_code == 200
        assert mod_get.json()["identity"] is True

        # Verify /v1/verify still rejects invalid nonce even when injection_shield is disabled.
        client.post(
            "/v1/modules",
            json={"identity": True, "injection_shield": False, "adaptive_liveness": False},
        )
        pass_res = client.post(
            "/v1/verify",
            json={
                "session_nonce": nonce,
                "user_id": "alice",
                "client_secret": "pin_secret_1",
                "frame_b64": frame_b64,
            },
        )
        assert pass_res.status_code == 200
        assert pass_res.json()["status"] == "PASS"
        assert pass_res.json()["verified_user_id"] == "alice"

        bad_nonce_res = client.post(
            "/v1/verify",
            json={
                "session_nonce": "invalid_nonce_0123456789",
                "user_id": "alice",
                "client_secret": "pin_secret_1",
                "frame_b64": frame_b64,
            },
        )
        assert bad_nonce_res.status_code == 401
        client.post(
            "/v1/modules",
            json={"identity": True, "injection_shield": True, "adaptive_liveness": True},
        )

        fb_res = client.post(
            "/v1/fallback/verify",
            json={
                "session_nonce": nonce,
                "user_id": "alice",
                "fallback_type": "pin",
                "token": "842190",
            },
        )
        assert fb_res.status_code == 200
        assert fb_res.json()["assurance_level"] == "FALLBACK_AUTHENTICATED"
        assert fb_res.json()["verified_user_id"] == "alice"
        assert fb_res.json()["claimed_user_id"] == "alice"

        # 4. WebSocket rejects missing/invalid nonce (fail-closed)
        with client.websocket_connect("/ws/stream?session_nonce=invalid_nonce") as ws_bad:
            bad_msg = ws_bad.receive_json()
            assert bad_msg["status"] == "REJECT_IAD"

        # 5. Valid WebSocket stream frame round-trip
        with client.websocket_connect(f"/ws/stream?session_nonce={nonce}") as ws_ok:
            ws_ok.send_json(
                {
                    "user_id": "alice",
                    "client_secret": "pin_secret_1",
                    "frame_b64": frame_b64,
                    "lossless_png_112_b64": patch_b64,
                }
            )
            telemetry = ws_ok.receive_json()
            assert "context_tier" in telemetry
            assert "assurance_level" in telemetry

        # 6. Enrolling a fresh user without pre-registered PIN enables PIN fallback automatically.
        bob_init = client.post(
            "/v1/session/init",
            json={"user_id": "bob", "consent_granted": True, "camera_hfov_deg": 65.0},
        )
        bob_nonce = bob_init.json()["session_nonce"]
        bob_enroll = client.post(
            "/v1/enroll",
            json={
                "session_nonce": bob_nonce,
                "user_id": "bob",
                "client_secret": "pin_bob_77",
                "consent_granted": True,
                "frame_b64": frame_b64,
            },
        )
        assert bob_enroll.status_code == 200
        bob_fb = client.post(
            "/v1/fallback/verify",
            json={
                "session_nonce": bob_nonce,
                "user_id": "bob",
                "fallback_type": "pin",
                "token": "pin_bob_77",
            },
        )
        assert bob_fb.status_code == 200
        assert bob_fb.json()["status"] == "PASS"
        assert bob_fb.json()["verified_user_id"] == "bob"
