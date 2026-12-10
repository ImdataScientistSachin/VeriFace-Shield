"""Decimated MediaPipe 468-point 3D facial mesh and iris landmark worker."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "models" / "weights"
_LANDMARKER_LOCK = threading.Lock()
_SHARED_LANDMARKERS: dict[Path, FaceLandmarker] = {}

# Anatomical landmark indices in MediaPipe's 478-point face+iris topology.
NOSE_TIP = 1
FOREHEAD_TOP = 10
CHIN = 152
LEFT_TRAGION = 234
RIGHT_TRAGION = 454
UPPER_LIP_INNER = 13
LOWER_LIP_INNER = 14
MOUTH_LEFT = 61
MOUTH_RIGHT = 291
LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263

LEFT_CHEEK_ANCHORS: tuple[int, ...] = (50, 101, 118, 205)
RIGHT_CHEEK_ANCHORS: tuple[int, ...] = (280, 330, 347, 425)
LEFT_IRIS_INDICES: tuple[int, ...] = (468, 469, 470, 471, 472)
RIGHT_IRIS_INDICES: tuple[int, ...] = (473, 474, 475, 476, 477)


@dataclass(frozen=True)
class DenseMeshResult:
    landmarks_px: np.ndarray  # Shape (478, 3) float32 in pixel space
    detected: bool
    is_cached: bool
    latency_ms: float = 0.0

    def iod_px(self) -> float:
        """Outer eye-corner pixel distance used to normalize geometric residuals."""
        if not self.detected or self.landmarks_px.shape[0] <= RIGHT_EYE_OUTER:
            return 0.0
        delta = self.landmarks_px[RIGHT_EYE_OUTER, :2] - self.landmarks_px[LEFT_EYE_OUTER, :2]
        return float(np.linalg.norm(delta))

    def cheek_bgr_means(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Sample small bilateral cheek patches for spatial Flashmark and chrominance checks."""
        if not self.detected or self.landmarks_px.shape[0] < 468:
            return None
        left_bgr = self._sample_region_mean(frame_bgr, LEFT_CHEEK_ANCHORS)
        right_bgr = self._sample_region_mean(frame_bgr, RIGHT_CHEEK_ANCHORS)
        if left_bgr is None or right_bgr is None:
            return None
        return left_bgr, right_bgr

    def iris_specular_bias(self, frame_bgr: np.ndarray) -> float | None:
        """Measure left-vs-right corneal highlight asymmetry across iris ROIs."""
        if not self.detected or self.landmarks_px.shape[0] < 478:
            return None
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        left_peak = self._sample_iris_peak(gray, LEFT_IRIS_INDICES)
        right_peak = self._sample_iris_peak(gray, RIGHT_IRIS_INDICES)
        if left_peak is None or right_peak is None:
            return None
        denom = max(left_peak + right_peak, 1e-6)
        return float((left_peak - right_peak) / denom)

    def sample_cheek_patch(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """Return a small volatile BGR left-cheek patch for ITA-deg subgroup calibration."""
        if not self.detected or self.landmarks_px.shape[0] < 468:
            return None
        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        pts = self.landmarks_px[list(LEFT_CHEEK_ANCHORS), :2]
        cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
        radius = max(int(round(0.08 * max(self.iod_px(), 40.0))), 4)
        x0, x1 = max(int(cx) - radius, 0), min(int(cx) + radius, w)
        y0, y1 = max(int(cy) - radius, 0), min(int(cy) + radius, h)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        return frame_bgr[y0:y1, x0:x1]

    def _sample_region_mean(
        self,
        frame_bgr: np.ndarray,
        indices: tuple[int, ...],
    ) -> np.ndarray | None:
        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        pts = self.landmarks_px[list(indices), :2]
        cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
        radius = max(int(round(0.08 * max(self.iod_px(), 40.0))), 4)
        x0, x1 = max(int(cx) - radius, 0), min(int(cx) + radius, w)
        y0, y1 = max(int(cy) - radius, 0), min(int(cy) + radius, h)
        if x1 <= x0 or y1 <= y0:
            return None
        patch = frame_bgr[y0:y1, x0:x1]
        return np.mean(patch, axis=(0, 1)).astype(np.float64)

    def _sample_iris_peak(self, gray: np.ndarray, indices: tuple[int, ...]) -> float | None:
        h, w = int(gray.shape[0]), int(gray.shape[1])
        pts = self.landmarks_px[list(indices), :2]
        cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
        radius = max(int(round(0.05 * max(self.iod_px(), 40.0))), 3)
        x0, x1 = max(int(cx) - radius, 0), min(int(cx) + radius, w)
        y0, y1 = max(int(cy) - radius, 0), min(int(cy) + radius, h)
        if x1 <= x0 or y1 <= y0:
            return None
        patch = gray[y0:y1, x0:x1]
        return float(np.percentile(patch, 95))


class LandmarkMeshWorker:
    """Runs MediaPipe FaceLandmarker every K frames (~10-15 Hz) and caches intermediate frames."""

    def __init__(
        self,
        model_path: Path = WEIGHTS_DIR / "face_landmarker.task",
        decimate_interval: int = 2,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Missing MediaPipe landmarker task: {model_path}")
        resolved = model_path.resolve()
        with _LANDMARKER_LOCK:
            landmarker = _SHARED_LANDMARKERS.get(resolved)
            if landmarker is None:
                options = FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(resolved)),
                    running_mode=RunningMode.IMAGE,
                    num_faces=1,
                    output_face_blendshapes=False,
                    output_facial_transformation_matrixes=False,
                )
                landmarker = FaceLandmarker.create_from_options(options)
                _SHARED_LANDMARKERS[resolved] = landmarker
        self._landmarker = landmarker
        self.decimate_interval = max(decimate_interval, 1)
        self._frame_counter = 0
        self.inference_count = 0
        self._last_result = DenseMeshResult(
            landmarks_px=np.zeros((478, 3), dtype=np.float32),
            detected=False,
            is_cached=True,
        )

    def process_frame(self, frame_bgr: np.ndarray) -> DenseMeshResult:
        should_run = (self._frame_counter % self.decimate_interval) == 0
        self._frame_counter += 1

        if not should_run:
            return DenseMeshResult(
                landmarks_px=self._last_result.landmarks_px,
                detected=self._last_result.detected,
                is_cached=True,
                latency_ms=0.0,
            )

        self.inference_count += 1
        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        with _LANDMARKER_LOCK:
            result = self._landmarker.detect(mp_image)

        if not result.face_landmarks:
            self._last_result = DenseMeshResult(
                landmarks_px=np.zeros((478, 3), dtype=np.float32),
                detected=False,
                is_cached=False,
            )
            return self._last_result

        raw_lms = result.face_landmarks[0]
        arr = np.zeros((478, 3), dtype=np.float32)
        limit = min(len(raw_lms), 478)
        for idx in range(limit):
            lm = raw_lms[idx]
            arr[idx, 0] = float(lm.x * w)
            arr[idx, 1] = float(lm.y * h)
            arr[idx, 2] = float(lm.z * w)

        self._last_result = DenseMeshResult(landmarks_px=arr, detected=True, is_cached=False)
        return self._last_result

    def close(self) -> None:
        # Shared C++ MediaPipe handle stays alive for process lifetime to avoid Windows 0xc0000008.
        return None
