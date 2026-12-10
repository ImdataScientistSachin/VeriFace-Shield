"""FastAPI REST & Nonce-Signed WebSocket server with strict OWASP security headers."""

from __future__ import annotations

import base64
import os
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from veriface.engine import ShieldEngine
from veriface.schemas import (
    AssuranceLevel,
    ContextTier,
    FrameVerdict,
    ModuleConfig,
    StreamTrackTelemetry,
    VerdictStatus,
)

STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"

CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "connect-src 'self' ws: wss:; "
    "frame-ancestors 'none'; "
    "base-uri 'self'"
)


_FRAME_ANCESTORS_PATTERN = re.compile(r"^[A-Za-z0-9.:*/\- ]+$")


def _embed_frame_ancestors() -> str | None:
    """Optional parent-origin allow-list (e.g. a Hugging Face Space iframe); strict by default."""
    value = os.environ.get("VERIFACE_FRAME_ANCESTORS", "").strip()
    if value and _FRAME_ANCESTORS_PATTERN.fullmatch(value):
        return value
    return None


class SessionInitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(min_length=1, max_length=128)
    consent_granted: bool
    camera_hfov_deg: float = Field(default=65.0, ge=30.0, le=130.0)


class EnrollRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_nonce: str = Field(min_length=16)
    user_id: str = Field(min_length=1, max_length=128)
    client_secret: str = Field(min_length=1, max_length=256)
    consent_granted: bool
    frame_b64: str = Field(min_length=16, max_length=8_000_000)


class VerifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_nonce: str = Field(min_length=16)
    user_id: str = Field(min_length=1, max_length=128)
    client_secret: str = Field(min_length=1, max_length=256)
    frame_b64: str = Field(min_length=16, max_length=8_000_000)
    lossless_png_112_b64: str | None = Field(default=None, max_length=500_000)
    pcm_16khz_b64: str | None = Field(default=None, max_length=1_500_000)
    track_telemetry: StreamTrackTelemetry | None = None
    flash_sector_sign: int | None = Field(default=None, ge=-1, le=1)


class FallbackVerifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_nonce: str = Field(min_length=16)
    user_id: str = Field(min_length=1, max_length=128)
    fallback_type: str = Field(pattern="^(pin|totp|passkey)$")
    token: str = Field(min_length=4, max_length=256)


def _decode_b64_frame(frame_b64: str) -> np.ndarray:
    try:
        raw = base64.b64decode(frame_b64, validate=True)
    except Exception as exc:
        raise ValueError("Invalid base64 image payload.") from exc
    arr = np.frombuffer(raw, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if decoded is None or decoded.ndim != 3:
        raise ValueError("Unable to decode BGR image payload.")
    return decoded


def _decode_optional_b64_bytes(payload_b64: str | None) -> bytes | None:
    if payload_b64 is None:
        return None
    try:
        return base64.b64decode(payload_b64, validate=True)
    except Exception as exc:
        raise ValueError("Invalid base64 binary payload.") from exc


def create_app(engine: ShieldEngine | None = None) -> FastAPI:
    """Create a hardened FastAPI application around a ShieldEngine instance."""

    @asynccontextmanager
    async def lifespan(app_inst: FastAPI) -> AsyncIterator[None]:
        if not hasattr(app_inst.state, "engine") or app_inst.state.engine is None:
            app_inst.state.engine = engine or ShieldEngine()
        try:
            yield
        finally:
            app_inst.state.engine.close()

    app = FastAPI(
        title="VeriFace-Shield API",
        version="2.0.0",
        description=(
            "Zero-Trust 1:1 Biometric Verification, PAD (ISO 30107-3) & IAD (CEN/TS 18099)."
        ),
        lifespan=lifespan,
    )
    if engine is not None:
        app.state.engine = engine

    embed_ancestors = _embed_frame_ancestors()
    csp_policy = (
        CSP_POLICY.replace("frame-ancestors 'none'", f"frame-ancestors {embed_ancestors}")
        if embed_ancestors
        else CSP_POLICY
    )

    @app.middleware("http")
    async def add_security_headers(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = csp_policy
        if embed_ancestors is None:
            response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(self), microphone=(self)"
        return response

    @app.get("/")
    async def index() -> FileResponse:
        if not STATIC_INDEX_PATH.exists():
            raise HTTPException(status_code=404, detail="UI bundle not found.")
        return FileResponse(STATIC_INDEX_PATH)

    @app.get("/healthz")
    async def healthz(request: Request) -> dict[str, object]:
        eng: ShieldEngine = request.app.state.engine
        return {
            "status": "ok",
            "version": "2.0.0",
            "backbone": eng.config.backbone.value,
            "allow_1_to_n_identification": eng.config.allow_1_to_n_identification,
        }

    @app.post("/v1/session/init")
    async def session_init(req: SessionInitRequest, request: Request) -> dict[str, object]:
        if not req.consent_granted:
            raise HTTPException(
                status_code=403,
                detail="Biometric consent declined; use /v1/fallback/verify.",
            )
        eng: ShieldEngine = request.app.state.engine
        token = eng.issue_session(req.user_id, camera_hfov_deg=req.camera_hfov_deg)
        return {
            "session_nonce": token.session_nonce,
            "expires_at_epoch": token.expires_at_epoch,
            "spatial_sectors": token.spatial_sectors,
            "ai_disclosure": token.ai_disclosure,
            "enrolled": eng.vault.has_user(req.user_id),
            "fallback_available": True,
        }

    @app.post("/v1/enroll")
    async def enroll(req: EnrollRequest, request: Request) -> dict[str, object]:
        eng: ShieldEngine = request.app.state.engine
        if eng.get_session(req.session_nonce) is None:
            raise HTTPException(status_code=401, detail="Invalid or expired session_nonce.")
        try:
            frame = _decode_b64_frame(req.frame_b64)
            record = eng.enroll_frame(
                user_id=req.user_id,
                frame_bgr=frame,
                client_secret=req.client_secret,
                consent_granted=req.consent_granted,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "user_id": record.user_id,
            "salt_version": record.salt_version,
            "enrolled_at_utc": record.enrolled_at_utc,
            "policy_hash": record.policy_hash,
        }

    @app.post("/v1/verify", response_model=FrameVerdict)
    async def verify(req: VerifyRequest, request: Request) -> FrameVerdict:
        eng: ShieldEngine = request.app.state.engine
        # Enforce nonce validation at the API gate even if injection_shield module is toggled off.
        if eng.get_session(req.session_nonce) is None:
            raise HTTPException(status_code=401, detail="Invalid or expired session_nonce.")
        try:
            frame = _decode_b64_frame(req.frame_b64)
            png_patch = _decode_optional_b64_bytes(req.lossless_png_112_b64)
            pcm_bytes = _decode_optional_b64_bytes(req.pcm_16khz_b64)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return eng.verify_frame(
            frame_bgr=frame,
            user_id=req.user_id,
            client_secret=req.client_secret,
            presented_nonce=req.session_nonce,
            lossless_png_112=png_patch,
            pcm_16khz_bytes=pcm_bytes,
            track_telemetry=req.track_telemetry,
            flash_sector_sign=req.flash_sector_sign,
        )

    @app.post("/v1/fallback/verify", response_model=FrameVerdict)
    async def fallback_verify(req: FallbackVerifyRequest, request: Request) -> FrameVerdict:
        eng: ShieldEngine = request.app.state.engine
        if eng.get_session(req.session_nonce) is None:
            raise HTTPException(status_code=401, detail="Invalid or expired session_nonce.")
        return eng.verify_fallback_pin(req.user_id, req.token)

    @app.get("/v1/modules", response_model=ModuleConfig)
    async def get_modules(request: Request) -> ModuleConfig:
        eng: ShieldEngine = request.app.state.engine
        return eng.config

    @app.post("/v1/modules", response_model=ModuleConfig)
    async def update_modules(cfg: ModuleConfig, request: Request) -> ModuleConfig:
        eng: ShieldEngine = request.app.state.engine
        return eng.update_config(cfg)

    @app.get("/v1/audit/summary")
    async def audit_summary(request: Request) -> dict[str, object]:
        eng: ShieldEngine = request.app.state.engine
        return {
            "latest_batch": eng.drift_audit.latest_summary(),
            "total_flushed_batches": len(eng.drift_audit.flushed_batches),
        }

    @app.websocket("/ws/stream")
    async def ws_stream(websocket: WebSocket) -> None:
        await websocket.accept()
        eng: ShieldEngine = websocket.app.state.engine
        nonce = websocket.query_params.get("session_nonce", "")
        if eng.get_session(nonce) is None:
            await websocket.send_json(
                FrameVerdict(
                    status=VerdictStatus.REJECT_IAD,
                    assurance_level=AssuranceLevel.NONE,
                    context_tier=ContextTier.TIER_4_FAR_LOW_RES,
                    reason_codes=["WS_NONCE_INVALID_OR_EXPIRED"],
                ).model_dump()
            )
            await websocket.close(code=1008)
            return

        try:
            while True:
                payload = await websocket.receive_json()
                frame = _decode_b64_frame(str(payload["frame_b64"]))
                png_patch = _decode_optional_b64_bytes(payload.get("lossless_png_112_b64"))
                pcm_bytes = _decode_optional_b64_bytes(payload.get("pcm_16khz_b64"))
                raw_track = payload.get("track_telemetry")
                track_telemetry = (
                    StreamTrackTelemetry.model_validate(raw_track)
                    if isinstance(raw_track, dict)
                    else None
                )
                verdict = eng.verify_frame(
                    frame_bgr=frame,
                    user_id=str(payload["user_id"]),
                    client_secret=str(payload["client_secret"]),
                    presented_nonce=nonce,
                    lossless_png_112=png_patch,
                    pcm_16khz_bytes=pcm_bytes,
                    track_telemetry=track_telemetry,
                    flash_sector_sign=payload.get("flash_sector_sign"),
                )
                await websocket.send_json(verdict.model_dump())
        except WebSocketDisconnect:
            return
        except Exception:
            await websocket.send_json(
                FrameVerdict(
                    status=VerdictStatus.REJECT_IAD,
                    assurance_level=AssuranceLevel.NONE,
                    context_tier=ContextTier.TIER_4_FAR_LOW_RES,
                    reason_codes=["WS_MALFORMED_STREAM_PAYLOAD"],
                ).model_dump()
            )
            await websocket.close(code=1003)

    return app


app = create_app()
