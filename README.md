# VeriFace-Shield

**Zero-Trust 1:1 Biometric Verification, Physical Presentation Attack Detection (`ISO/IEC 30107-3`), and Digital Anti-Injection (`CEN/TS 18099`) Engine**

[![License: MIT / Apache-2.0](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-0ea5e9.svg)](#engineering-comparison)
[![Scope: 1:1 Verification](https://img.shields.io/badge/Scope-1%3A1%20Verification%20Only-10b981.svg)](#context-aware-assurance-routing)
[![Security: PAD + IAD](https://img.shields.io/badge/Standards-ISO%2030107--3%20PAD%20%2B%20CEN%2FTS%2018099%20IAD-f59e0b.svg)](#dual-plane-system-architecture)
[![Tests: 40 Passed](https://img.shields.io/badge/Pytest-40%2F40%20Passing-10b981.svg)](./.github/workflows/ci.yml)

## Live Demo

|                 |                                                                                                                                 |
| :-------------- | :------------------------------------------------------------------------------------------------------------------------------ |
| **Hosted demo** | `https://huggingface.co/spaces/ImdataScientistSachin/VeriFace-Shield` _(free CPU Space; may take ~1 minute to wake from sleep)_ |
| **Run locally** | [Quickstart](#quickstart) or `docker run -p 7860:7860 veriface-shield`                                                          |

> **Demo notice:** this is a single-node demonstration, not a certified product. Camera use requires explicit consent in the page. No images are stored; templates live in memory and disappear when the container restarts. Please do not enter a real PIN or password.

---

## Overview

**VeriFace-Shield** (`v2.0`) is a local-first, commercial-safe **1:1 biometric verification engine** and interactive verification server built for high-trust authentication, workforce sign-in, and eKYC flows on standard RGB webcams and mobile cameras.

Most open-source face recognition stacks break down in production across four boundaries:

1. **Non-Commercial Model Weights:** Pretrained packs such as InsightFace (`buffalo_l`, `antelopev2`) and `AdaFace` restrict commercial use, while undocumented weights trace back to withdrawn datasets (`MS-Celeb-1M`).
2. **Per-Frame CPU Bottlenecks:** Running deep recognition backbones on every video frame collapses CPU frame rates.
3. **Virtual-Camera & Deepfake Bypass:** Simple "blink or turn head" prompts fail against real-time neural avatars (`LivePortrait`, `Audio2Face`, `3DGS`) piped through `OBS Virtual Camera` or raw WebSocket scripts.
4. **Invertible Biometric Storage:** Persisting raw float vectors or single-factor server-salted `sign(R·e)` BioHashes exposes templates to linear pre-image reconstruction if the database leaks.

VeriFace-Shield addresses all four with a **Keyframe-Decoupled Dual-Plane Architecture**, **explicit physics-calibrated Assurance Levels**, and a **2-Factor Non-Invertible `URP-IoM` Privacy Vault** that stores zero raw face images on disk.

---

## Engineering Comparison

| Dimension                         | Typical Open-Source Stack                                | VeriFace-Shield (`v2.0`)                                                                                                                                                                                 |
| :-------------------------------- | :------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Model & Weight Licensing**      | InsightFace / AdaFace non-commercial weights             | Audited **MIT / Apache-2.0** weights (`YuNet`, `AuraFace-v1 INT8`, `MiniFASNetV2`, `MediaPipe`) with SHA-256 pinning and denylist enforcement                                                            |
| **CPU Frame Throughput**          | Deep detector + embedder on every frame (`5–8 FPS`)      | Keyframe recognition (`1/5` frames) + `8.2 ms` p50 pyramidal KLT optical flow & Kalman tracking (`36.5 ms` 5-frame amortized mean)                                                                       |
| **Physical Liveness (`PAD`)**     | Blink / smile heuristics                                 | Constant-luminance **Bichromatic Spatial Flashmark**, `MiniFASNetV2` Fourier spectrum CNN, 468-pt 3D nose-to-tragion parallax, and SNR-gated `rPPG`                                                      |
| **Stream Anti-Injection (`IAD`)** | None (trusts browser JPEG frames & client timestamps)    | Server-issued `45 s` cryptographic nonces, virtual-camera driver & `webdriver` blocking, 64-bit `dHash` replay guard, `112×112` lossless PNG 2D DCT checks, and raw `16 kHz` PCM formant-viseme lip-sync |
| **Biometric Storage & Privacy**   | Raw `512-d` float embeddings or invertible 1-bit BioHash | **2-Factor `URP-IoM`** discrete rank indices (`HKDF-SHA256` + orthogonal DCT + `AES-256-GCM`), opportunistic salt rotation, PBKDF2 PIN fallback, and `N >= 50` unlinkable `ITA°` drift telemetry         |

---

## Dual-Plane System Architecture

```mermaid
flowchart LR
    IN["WebRTC Camera + Lossless 112x112 PNG + Raw 16kHz PCM"] --> CTX["FOV & Ambient Glare Router (~1 ms)"]
    IN --> RING["Volatile RAM Ring Buffers (Mesh, Flashmark, rPPG, PCM)"]

    subgraph FAST["Plane 1: Synchronous Fast Path"]
        CTX --> KF{"Keyframe (1/5) or KLT Drift?"}
        KF -->|Yes| REC["YuNet (320w) + 112x112 Warp + AuraFace-v1 INT8 + 2-Factor URP-IoM"]
        KF -->|No (4/5)| KLT["Pyramidal KLT Optical Flow + 6-State Kalman (~8.2 ms p50)"]
    end

    subgraph SEC["Plane 2: PAD & IAD Security Gateways"]
        RING --> IAD["CEN/TS 18099 IAD: Nonce TTL + Track Audit + dHash + Lossless 2D DCT"]
        RING --> PAD["ISO 30107-3 PAD: Spatial Flashmark + MiniFASNetV2 + 468-pt 3D Parallax + rPPG"]
        RING --> AV["16 kHz Syllable-Modulated Formant Envelope vs Inner-Lip Aperture"]
    end

    REC & KLT & IAD & PAD & AV --> OUT["FrameVerdict: Status + Verified User ID + AssuranceLevel + Normalized BBox"]
```

---

## Context-Aware Assurance Routing

Rather than claiming uniform optical security when bright daylight washes out monitor reflections or a subject stands far from the lens, `ContextRouter` estimates physical distance from camera horizontal field-of-view (`HFOV`) and measures both facial and `8×8`-subsampled full-scene ambient glare clipping:

| Context Tier                      | Physical Condition                                                  | Active Security Gates                                                                                | Emitted `AssuranceLevel`                                                                                          |
| :-------------------------------- | :------------------------------------------------------------------ | :--------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------- |
| **Tier 1 — Indoor Close**         | Range `<= 0.9 m`, face glare `< 8%`, ambient glare `< 12%`          | Bichromatic Spatial Flashmark + Iris Specular + `MiniFASNetV2` + 468-pt 3D Parallax + IAD + A/V Sync | **`HIGH_ACTIVE_OPTICAL`** _(degrades transparently to `MEDIUM_PASSIVE_PAD` if room lux overpowers screen bounce)_ |
| **Tier 2 — High Glare / Backlit** | Face glare `>= 8%`, ambient window glare `>= 12%`, or luma `>= 210` | `MiniFASNetV2` Fourier PAD + 468-pt 3D Parallax + IAD + A/V Sync (Flashmark disabled)                | **`MEDIUM_PASSIVE_PAD`**                                                                                          |
| **Tier 3 — Mid-Range**            | Range `0.9 m – 2.2 m`, low glare                                    | `MiniFASNetV2` Fourier PAD + 468-pt 3D Parallax + IAD + `rPPG` + A/V Sync                            | **`MEDIUM_PASSIVE_PAD`**                                                                                          |
| **Tier 4 — Far / Low-Res**        | Range `> 2.2 m` or inter-ocular distance `< 28 px`                  | Keyframe 1:1 recognition + IAD only (refuses blind liveness guess)                                   | **`LOW_RECOGNITION_ONLY`**                                                                                        |
| **Non-Biometric Fallback**        | User declines camera consent or steps up via `/v1/fallback/verify`  | Constant-time `PBKDF2-HMAC-SHA256` (`120,000` iterations) token verification                         | **`FALLBACK_AUTHENTICATED`**                                                                                      |

---

## Flagship Web Interface (`app/static/index.html`)

Served directly at `http://127.0.0.1:8000` with zero frontend build step and strict OWASP `Content-Security-Policy` headers:

- **Precision Swiss Obsidian & Studio Light Fill:** High-contrast dark instrument layout (`#090C10`) with a 1-click **Studio Light Fill** toggle that doubles as front-fill facial illumination in dark rooms.
- **Live `<canvas>` Face-Tracking HUD:** Smoothly interpolated, mirror-aligned corner-bracket reticle tracking `FrameVerdict.normalized_bbox` with live range telemetry.
- **Flush Dual-Zone Optical Diffuser Chassis:** Integrated left/right chromatic emitters surrounding the unobstructed HD `<video>` feed (`1280×720` ideal), corrected for un-mirrored camera coordinates.
- **Zero-Latency Pre-Flight Readiness Strip:** Real-time client-side **Ambient Exposure** (`Too Dim` / `Optimal` / `Backlit Glare`), **Stream Transport** (`W×H @ req/s`), and **16 kHz Audio Input** level meter.
- **Symmetrical Identity Verification Receipt:** Displays server-confirmed **`VERIFIED USER ID: <id>`** on `PASS` or **`CLAIMED USER ID: <id> — NOT VERIFIED`** with the exact blocked gate on reject, backed by a **4-Layer Security Gate Matrix**, `Verify Again`, `Switch User`, and `Copy Verdict JSON`.
- **Live Engineer Forensic Console:** Interactive `/v1/modules` defense toggles, human-readable **Structured Security Signals** chips, and an expandable raw `FrameVerdict` JSON inspector.

---

## Quickstart

### 1. Environment & Verified Model Weights

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m models.download_weights
.\.venv\Scripts\python.exe -m veriface.cli check-env --verify-weights
```

**Linux / macOS:**

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m models.download_weights
.venv/bin/python -m veriface.cli check-env --verify-weights
```

### 2. Run the Interactive Server

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`, enter a Claimed User ID and secret, check GDPR/BIPA consent, click **Enroll Face** once, and click **Start Live Verification**.

### 3. In-Process Python SDK Usage

```python
import cv2
from veriface import AssuranceLevel, ModuleConfig, ShieldEngine

engine = ShieldEngine(
    config=ModuleConfig(
        backbone="auraface_int8",
        identity=True,
        injection_shield=True,
        adaptive_liveness=True,
        av_sync=True,
        min_required_assurance=AssuranceLevel.MEDIUM_PASSIVE_PAD,
    )
)

session = engine.issue_session(user_id="alice", camera_hfov_deg=65.0)
frame_bgr = cv2.imread("enroll_keyframe.jpg")

engine.enroll_frame(
    user_id="alice",
    frame_bgr=frame_bgr,
    client_secret="user-second-factor-pin",
    consent_granted=True,
)

verdict = engine.verify_frame(
    frame_bgr=frame_bgr,
    user_id="alice",
    client_secret="user-second-factor-pin",
    presented_nonce=session.session_nonce,
    lossless_png_112=None,
    pcm_16khz_bytes=None,
)
print(verdict.status, verdict.verified_user_id, verdict.assurance_level, verdict.reason_codes)
engine.close()
```

---

## REST & Nonce-Signed WebSocket API

| Method & Route             | Purpose                                      | Key Request / Response Fields                                                                                                                |
| :------------------------- | :------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET /`                    | Zero-bundler interactive verification UI     | Serves `app/static/index.html` with strict CSP, `X-Frame-Options: DENY`, `nosniff`                                                           |
| `GET /healthz`             | Runtime & policy guardrail health check      | `status`, `version`, `backbone`, `allow_1_to_n_identification` (`false`)                                                                     |
| `POST /v1/session/init`    | Consent gate & challenge token issuance      | Returns `session_nonce` (`45 s` TTL), `spatial_sectors`, `enrolled`, `ai_disclosure`                                                         |
| `POST /v1/enroll`          | 1:1 `URP-IoM` cancelable template enrollment | Requires valid `session_nonce` & `consent_granted`; returns `salt_version`, `policy_hash`                                                    |
| `POST /v1/verify`          | Single-frame / burst 1:1 verification        | Returns `FrameVerdict` (`status`, `claimed_user_id`, `verified_user_id`, `normalized_bbox`, `assurance_level`, `reason_codes`, `latency_ms`) |
| `POST /v1/fallback/verify` | Non-biometric PBKDF2 PIN fallback            | Returns `FrameVerdict` with `FALLBACK_AUTHENTICATED` on valid constant-time match                                                            |
| `GET / POST /v1/modules`   | Inspect or hot-update active defense modules | Validates `ModuleConfig` and auto-enables 468-pt `MediaPipe` mesh when required                                                              |
| `GET /v1/audit/summary`    | Unlinkable `N >= 50` drift & `ITA°` summary  | Returns aggregate pass rate, glare events, `p50/p95` ms, and `ITA°` false-reject counts                                                      |
| `WS /ws/stream`            | Real-time bidirectional verification stream  | Requires `?session_nonce=...`; processes frames, `112×112` PNG patches, `16 kHz` PCM, and track telemetry                                    |

---

## Measured CPU Performance (`benchmarks/run_redteam_benchmark.py`)

Measured on local Windows CPU (`Python 3.12.3`, `ONNX Runtime CPUExecutionProvider`, `intra_op_num_threads=2`, `1280×720` BGR frames, `25` iterations):

| Execution Plane              | Pipeline Component                                |                `p50` (ms)                 |  `p95` (ms)  |  `p99` (ms)  | Cadence                                     |
| :--------------------------- | :------------------------------------------------ | :---------------------------------------: | :----------: | :----------: | :------------------------------------------ |
| **Fast Path (`4/5` Frames)** | `ContextRouter` + Pyramidal KLT + Kalman (`720p`) |                **`8.20`**                 |  **`9.68`**  | **`11.55`**  | Intermediate frames (no embedding re-run)   |
| **Fast Path (Keyframe)**     | `YuNet` Face Detection (`320w`)                   |                **`5.37`**                 |  **`7.70`**  | **`10.08`**  | Every 5th frame (or on KLT drift)           |
| **Fast Path (Keyframe)**     | `AuraFace-v1 INT8` (`glintr100_int8.onnx`, 512-d) |               **`122.00`**                | **`176.13`** | **`292.23`** | Sharp keyframes only                        |
| **Fast Path (Keyframe)**     | 2-Factor `URP-IoM` Rank Hash + Match              |                **`0.41`**                 |  **`0.59`**  |  **`0.66`**  | Keyframes only                              |
| **Fast Path (Amortized)**    | Full Keyframe (`136.76 ms` p50) + 4 KLT Frames    | **`36.51 ms`** _(5-frame amortized mean)_ |      —       |      —       | Smooth tracking with periodic identity lock |
| **Security Plane**           | `MediaPipe FaceLandmarker` (468-pt + iris)        |                **`4.83`**                 |  **`5.90`**  |  **`5.99`**  | Decimated (`decimate_interval=2`)           |
| **Security Plane**           | `MiniFASNetV2` ONNX Fourier PAD (`80×80`)         |                **`2.64`**                 |  **`3.53`**  |  **`3.60`**  | Per verified face ROI                       |

> **Hardware Note:** Keyframe latency on CPU-only machines is dominated by the ResNet-100 `AuraFace-v1 INT8` backbone (`~122 ms` p50), while `YuNet`, `KLT`, `MiniFASNetV2`, `MediaPipe`, and `URP-IoM` all complete in `< 10 ms` p50. Deployments requiring `< 40 ms` un-amortized keyframes can enable ONNX `CUDAExecutionProvider` / `DirectMLExecutionProvider` or raise `keyframe_interval` to `10`.

---

## Testing, Linting & Evaluation Commands

```powershell
# Full unit, cryptographic, API, WebSocket & benchmark test suite (40 tests)
.\.venv\Scripts\pytest.exe tests/ -v

# Strict static typing & formatting checks
.\.venv\Scripts\ruff.exe check veriface app models benchmarks tests
.\.venv\Scripts\ruff.exe format --check veriface app models benchmarks tests
.\.venv\Scripts\mypy.exe veriface app models benchmarks tests

# Internal CI synthetic regression & CPU latency profiler
.\.venv\Scripts\python.exe -m benchmarks.run_redteam_benchmark --iterations 25 --output reports/ci_smoke.json

# Standardized ISO/IEC 30107-3 PAD folder evaluator & CEN/TS 18099 IAD protocol matrix
.\.venv\Scripts\python.exe -m benchmarks.eval_public_pad --list-iad-protocol
.\.venv\Scripts\python.exe -m benchmarks.eval_public_pad --dataset-dir C:\datasets\OULU-NPU --threshold 0.50
```

---

## Docker & Hosted Deployment

```bash
docker build -t veriface-shield .
docker run --rm -p 7860:7860 veriface-shield   # open http://localhost:7860
```

The image downloads the license-vetted weights during the build and fails if any SHA-256 digest does not match. It runs a single `uvicorn` worker as a non-root user because sessions and ring buffers are held in process memory.

| Setting                                        | Purpose                                                                                                                               |
| :--------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------ |
| `PORT`                                         | Listening port (default `7860`)                                                                                                       |
| `VERIFACE_VAULT_KEY`, `VERIFACE_SERVER_PEPPER` | 32-byte secrets for the template vault; random per-run keys are used when unset                                                       |
| `VERIFACE_FRAME_ANCESTORS`                     | Optional allow-list of parent origins for iframe embedding (the Docker image sets it for Hugging Face); unset means framing is denied |

**Hugging Face Spaces (free CPU):** create a Space with the **Gradio** SDK, add the repository secret `HF_TOKEN` and the repository variable `HF_SPACE_REPO` (`<username>/<space-name>`), then push to `main`. The **Deploy to Hugging Face Space** workflow launches `space_app.py` (which verifies weights and serves our FastAPI + WebSocket UI on port `7860`) automatically after CI passes. Browsers only allow camera access over HTTPS, which Spaces provides.
