"""Keyframe-decoupled fast vision pipeline: YuNet + KLT/Kalman tracking + AuraFace/SFace."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import onnxruntime as ort

from veriface.context_router import ContextRouter
from veriface.schemas import BackboneType, BoundingBox, FastFrameResult

logger = logging.getLogger(__name__)

WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "models" / "weights"

# Canonical 112x112 5-point reference coordinates expected by ArcFace / AuraFace / SFace backbones.
ARCFACE_REF_5PT = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class RawDetection:
    bbox: BoundingBox
    landmarks_5pt: np.ndarray  # Shape (5, 2) float32


class FaceDetectorProtocol(Protocol):
    def detect(self, frame_bgr: np.ndarray) -> RawDetection | None: ...


class FaceEmbedderProtocol(Protocol):
    def extract(self, aligned_bgr_112: np.ndarray) -> np.ndarray: ...


def align_face_112x112(
    frame_bgr: np.ndarray,
    landmarks_5pt: np.ndarray,
    fallback_bbox: BoundingBox | None = None,
) -> np.ndarray:
    """Similarity-warp a detected face onto the canonical 112x112 5-point recognition grid."""
    pts = np.asarray(landmarks_5pt, dtype=np.float32)
    if pts.shape == (5, 2) and np.all(np.isfinite(pts)):
        matrix, _ = cv2.estimateAffinePartial2D(pts, ARCFACE_REF_5PT, method=cv2.LMEDS)
        if matrix is not None and np.all(np.isfinite(matrix)):
            return cv2.warpAffine(
                frame_bgr,
                matrix,
                (112, 112),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

    # Fallback bounded resize only when landmark geometry is degenerate.
    h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    if fallback_bbox is not None:
        x0 = max(int(fallback_bbox.x), 0)
        y0 = max(int(fallback_bbox.y), 0)
        x1 = min(int(fallback_bbox.x + fallback_bbox.w), w)
        y1 = min(int(fallback_bbox.y + fallback_bbox.h), h)
        if x1 - x0 >= 4 and y1 - y0 >= 4:
            return cv2.resize(frame_bgr[y0:y1, x0:x1], (112, 112), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(frame_bgr, (112, 112), interpolation=cv2.INTER_LINEAR)


class YuNetDetector:
    """OpenCV Zoo YuNet (MIT) detector downscaling high-res keyframes for <5 ms CPU inference."""

    def __init__(
        self,
        model_path: Path = WEIGHTS_DIR / "face_detection_yunet_2023mar.onnx",
        score_threshold: float = 0.50,
        detect_max_width: int = 320,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Missing YuNet weight file: {model_path}")
        self._detect_max_width = detect_max_width
        self._current_size = (320, 240)
        self._detector = cv2.FaceDetectorYN.create(
            str(model_path),
            "",
            self._current_size,
            score_threshold,
            0.3,
            5000,
        )

    def detect(self, frame_bgr: np.ndarray) -> RawDetection | None:
        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        scale = 1.0
        work_frame = frame_bgr
        if w > self._detect_max_width:
            scale = float(self._detect_max_width) / float(w)
            new_w = self._detect_max_width
            new_h = max(int(round(h * scale)), 32)
            work_frame = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            new_w, new_h = w, h

        if (new_w, new_h) != self._current_size:
            self._current_size = (new_w, new_h)
            self._detector.setInputSize(self._current_size)

        _, faces = self._detector.detect(work_frame)
        if faces is None or len(faces) == 0:
            return None

        # Pick largest high-confidence face for 1:1 foreground verification.
        best_row = max(faces, key=lambda r: float(r[2] * r[3]))
        inv = 1.0 / scale
        bx = float(best_row[0] * inv)
        by = float(best_row[1] * inv)
        bw = max(float(best_row[2] * inv), 2.0)
        bh = max(float(best_row[3] * inv), 2.0)
        conf = min(max(float(best_row[14]), 0.0), 1.0)
        landmarks = (best_row[4:14].reshape(5, 2) * inv).astype(np.float32)

        return RawDetection(
            bbox=BoundingBox(x=bx, y=by, w=bw, h=bh, confidence=conf),
            landmarks_5pt=landmarks,
        )


class AuraFaceEmbedder:
    """Commercial-default AuraFace-v1 INT8 (Apache-2.0) ONNX embedder with capped CPU threads."""

    def __init__(
        self,
        model_path: Path = WEIGHTS_DIR / "glintr100_int8.onnx",
        intra_op_threads: int = 2,
        inter_op_threads: int = 1,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Missing AuraFace INT8 weight file: {model_path}")
        opts = ort.SessionOptions()
        # Cap intra-op threads so async workers and main tracking don't contend across all cores.
        opts.intra_op_num_threads = intra_op_threads
        opts.inter_op_num_threads = inter_op_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name

    def extract(self, aligned_bgr_112: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(aligned_bgr_112, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = np.transpose((rgb - 127.5) / 127.5, (2, 0, 1))[np.newaxis, ...]
        raw_out = self._session.run(None, {self._input_name: blob})[0]
        vec = np.asarray(raw_out, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-8 or not np.all(np.isfinite(vec)):
            raise ValueError("Invalid non-finite or zero-norm embedding from AuraFace INT8.")
        return vec / norm


class SFaceDevEmbedder:
    """Dev/CI-only OpenCV SFace (Apache-2.0) 128-d embedder with explicit provenance warning."""

    def __init__(
        self,
        model_path: Path = WEIGHTS_DIR / "face_recognition_sface_2021dec.onnx",
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Missing SFace dev weight file: {model_path}")
        logger.warning(
            "SFaceDevEmbedder active: academic SFace weights trace to MS-Celeb-1M; "
            "use AuraFace-v1 INT8 for commercial deployments."
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(model_path), "")

    def extract(self, aligned_bgr_112: np.ndarray) -> np.ndarray:
        feat = self._recognizer.feature(aligned_bgr_112)
        vec = np.asarray(feat, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-8 or not np.all(np.isfinite(vec)):
            raise ValueError("Invalid non-finite or zero-norm embedding from SFace.")
        return vec / norm


class _BoxKalmanSmoother:
    """Constant-velocity 2D box smoother [cx, cy, w, h, vx, vy] to stabilize KLT propagation."""

    def __init__(self) -> None:
        self._kf = cv2.KalmanFilter(6, 4)
        self._kf.measurementMatrix = np.eye(4, 6, dtype=np.float32)
        self._kf.transitionMatrix = np.array(
            [
                [1, 0, 0, 0, 1, 0],
                [0, 1, 0, 0, 0, 1],
                [0, 0, 1, 0, 0, 0],
                [0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 1],
            ],
            dtype=np.float32,
        )
        self._kf.processNoiseCov = np.eye(6, dtype=np.float32) * 1e-2
        self._kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 1e-1
        self._initialized = False

    def reset(self, bbox: BoundingBox) -> None:
        cx = bbox.x + 0.5 * bbox.w
        cy = bbox.y + 0.5 * bbox.h
        self._kf.statePost = np.array([[cx], [cy], [bbox.w], [bbox.h], [0.0], [0.0]], np.float32)
        self._kf.errorCovPost = np.eye(6, dtype=np.float32)
        self._initialized = True

    def update(self, bbox: BoundingBox) -> BoundingBox:
        if not self._initialized:
            self.reset(bbox)
            return bbox
        self._kf.predict()
        meas = np.array(
            [[bbox.x + 0.5 * bbox.w], [bbox.y + 0.5 * bbox.h], [bbox.w], [bbox.h]],
            dtype=np.float32,
        )
        post = self._kf.correct(meas).reshape(-1)
        sw = max(float(post[2]), 4.0)
        sh = max(float(post[3]), 4.0)
        sx = float(post[0]) - 0.5 * sw
        sy = float(post[1]) - 0.5 * sh
        return BoundingBox(x=sx, y=sy, w=sw, h=sh, confidence=bbox.confidence)


class FastVisionPipeline:
    """Runs YuNet + face embeddings only on keyframes (1/N) and ~2 ms KLT tracking in between."""

    def __init__(
        self,
        detector: FaceDetectorProtocol | None = None,
        embedder: FaceEmbedderProtocol | None = None,
        context_router: ContextRouter | None = None,
        backbone: BackboneType = BackboneType.AURAFACE_INT8,
        keyframe_interval: int = 5,
        klt_fb_error_max_px: float = 2.5,
        min_blur_variance: float = 2.0,
    ) -> None:
        self.detector: FaceDetectorProtocol = detector or YuNetDetector()
        if embedder is not None:
            self.embedder: FaceEmbedderProtocol = embedder
        elif backbone == BackboneType.SFACE_DEV:
            self.embedder = SFaceDevEmbedder()
        else:
            self.embedder = AuraFaceEmbedder()

        self.router = context_router or ContextRouter()
        self.keyframe_interval = max(keyframe_interval, 1)
        self.klt_fb_error_max_px = klt_fb_error_max_px
        self.min_blur_variance = min_blur_variance

        self._frame_index = -1
        self._frames_since_keyframe = 0
        self._prev_gray: np.ndarray | None = None
        self._tracked_pts: np.ndarray | None = None
        self._tracked_bbox: BoundingBox | None = None
        self._kalman = _BoxKalmanSmoother()

    def reset_state(self) -> None:
        self._frame_index = -1
        self._frames_since_keyframe = 0
        self._prev_gray = None
        self._tracked_pts = None
        self._tracked_bbox = None
        self._kalman = _BoxKalmanSmoother()

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        hfov_deg: float | None = None,
        measured_fps: float | None = None,
        extract_embedding: bool = True,
    ) -> FastFrameResult:
        if frame_bgr.ndim != 3:
            raise ValueError("Expected 3-channel BGR numpy frame in FastVisionPipeline.")

        t0 = time.perf_counter()
        self._frame_index += 1
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        need_keyframe = (
            self._prev_gray is None
            or self._tracked_pts is None
            or self._tracked_bbox is None
            or self._frames_since_keyframe >= (self.keyframe_interval - 1)
        )

        if not need_keyframe:
            klt_res = self._propagate_klt(gray, frame_bgr, hfov_deg, measured_fps, t0)
            if klt_res is not None:
                return klt_res
            # Optical-flow drift exceeded threshold; promote immediately to a recovery keyframe.

        return self._run_keyframe(
            frame_bgr=frame_bgr,
            gray=gray,
            hfov_deg=hfov_deg,
            measured_fps=measured_fps,
            extract_embedding=extract_embedding,
            t0=t0,
        )

    def _propagate_klt(
        self,
        gray: np.ndarray,
        frame_bgr: np.ndarray,
        hfov_deg: float | None,
        measured_fps: float | None,
        t0: float,
    ) -> FastFrameResult | None:
        if self._prev_gray is None or self._tracked_pts is None or self._tracked_bbox is None:
            return None

        win_size = (21, 21)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03)
        p0 = self._tracked_pts.reshape(-1, 1, 2).astype(np.float32)
        p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray,
            gray,
            p0,
            p0.copy(),
            winSize=win_size,
            maxLevel=3,
            criteria=criteria,
        )
        if p1 is None or st_fwd is None or int(np.sum(st_fwd)) < 4:
            return None

        # Backward flow catches landmark slip on sudden head turns or hand occlusions.
        p0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
            gray,
            self._prev_gray,
            p1,
            p0.copy(),
            winSize=win_size,
            maxLevel=3,
            criteria=criteria,
        )
        if p0_back is None or st_bwd is None:
            return None

        valid_mask = (st_fwd.reshape(-1) == 1) & (st_bwd.reshape(-1) == 1)
        if int(np.sum(valid_mask)) < 4:
            return None

        fb_errors = np.linalg.norm((p0 - p0_back).reshape(-1, 2)[valid_mask], axis=1)
        median_fb = float(np.median(fb_errors))
        if not np.isfinite(median_fb) or median_fb > self.klt_fb_error_max_px:
            return None

        next_pts = p1.reshape(5, 2).copy()
        delta_xy = np.median(next_pts[valid_mask] - self._tracked_pts[valid_mask], axis=0)
        # Reconstruct any single dropped landmark rigidly so garbage coords don't poison next frame.
        if not np.all(valid_mask):
            next_pts[~valid_mask] = self._tracked_pts[~valid_mask] + delta_xy
        raw_box = BoundingBox(
            x=self._tracked_bbox.x + float(delta_xy[0]),
            y=self._tracked_bbox.y + float(delta_xy[1]),
            w=self._tracked_bbox.w,
            h=self._tracked_bbox.h,
            confidence=self._tracked_bbox.confidence,
        )
        smoothed_box = self._kalman.update(raw_box)

        self._prev_gray = gray
        self._tracked_pts = next_pts
        self._tracked_bbox = smoothed_box
        self._frames_since_keyframe += 1

        ctx = self.router.evaluate(
            frame_bgr,
            bbox=smoothed_box,
            landmarks_5pt=next_pts,
            hfov_deg=hfov_deg,
            measured_fps=measured_fps,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return FastFrameResult(
            frame_index=self._frame_index,
            is_keyframe=False,
            face_detected=True,
            bbox=smoothed_box,
            landmarks_5pt=[(float(px), float(py)) for px, py in next_pts],
            embedding=None,
            embedding_dim=None,
            context=ctx,
            klt_fb_error_px=round(median_fb, 4),
            latency_ms=round(elapsed_ms, 3),
        )

    def _run_keyframe(
        self,
        frame_bgr: np.ndarray,
        gray: np.ndarray,
        hfov_deg: float | None,
        measured_fps: float | None,
        extract_embedding: bool,
        t0: float,
    ) -> FastFrameResult:
        self._frames_since_keyframe = 0
        det = self.detector.detect(frame_bgr)
        if det is None:
            self._prev_gray = None
            self._tracked_pts = None
            self._tracked_bbox = None
            ctx = self.router.evaluate(
                frame_bgr,
                bbox=None,
                hfov_deg=hfov_deg,
                measured_fps=measured_fps,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return FastFrameResult(
                frame_index=self._frame_index,
                is_keyframe=True,
                face_detected=False,
                bbox=None,
                landmarks_5pt=None,
                embedding=None,
                embedding_dim=None,
                context=ctx,
                klt_fb_error_px=None,
                latency_ms=round(elapsed_ms, 3),
            )

        self._kalman.reset(det.bbox)
        self._prev_gray = gray
        self._tracked_pts = det.landmarks_5pt.copy()
        self._tracked_bbox = det.bbox

        ctx = self.router.evaluate(
            frame_bgr,
            bbox=det.bbox,
            landmarks_5pt=det.landmarks_5pt,
            hfov_deg=hfov_deg,
            measured_fps=measured_fps,
        )

        embedding_list: list[float] | None = None
        embedding_dim: int | None = None
        if extract_embedding:
            # Skip blurry keyframes so motion-smeared crops don't poison rolling identity scores.
            if ctx.blur_variance < self.min_blur_variance:
                ctx.reason_codes.append("SKIPPED_BLURRY_KEYFRAME")
            else:
                aligned = align_face_112x112(frame_bgr, det.landmarks_5pt, fallback_bbox=det.bbox)
                vec = self.embedder.extract(aligned)
                embedding_list = vec.tolist()
                embedding_dim = int(vec.shape[0])

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return FastFrameResult(
            frame_index=self._frame_index,
            is_keyframe=True,
            face_detected=True,
            bbox=det.bbox,
            landmarks_5pt=[(float(px), float(py)) for px, py in det.landmarks_5pt],
            embedding=embedding_list,
            embedding_dim=embedding_dim,
            context=ctx,
            klt_fb_error_px=0.0,
            latency_ms=round(elapsed_ms, 3),
        )
