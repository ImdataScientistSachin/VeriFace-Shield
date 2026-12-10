"""Deterministic offline synthetic fixtures for fast, webcam-free unit testing."""

from __future__ import annotations

import cv2
import numpy as np
import pytest


@pytest.fixture()
def synthetic_textured_frame() -> np.ndarray:
    """Create a 720p BGR frame with rich texture so KLT optical flow tracks cleanly."""
    rng = np.random.default_rng(seed=42)
    frame = rng.integers(55, 165, size=(720, 1280, 3), dtype=np.uint8)

    # Draw high-contrast facial-like anchor features near center (x=540..740, y=240..480).
    cv2.rectangle(frame, (540, 240), (740, 480), (145, 160, 190), thickness=-1)
    # Textured grid inside face region gives strong Laplacian focus and KLT corner response.
    for gx in range(555, 730, 18):
        for gy in range(260, 465, 18):
            cv2.circle(frame, (gx, gy), 4, (50, 60, 80), thickness=-1)

    # Distinct eye, nose, and mouth corner features.
    cv2.circle(frame, (595, 320), 10, (25, 25, 25), thickness=-1)
    cv2.circle(frame, (685, 320), 10, (25, 25, 25), thickness=-1)
    cv2.circle(frame, (640, 370), 8, (40, 45, 70), thickness=-1)
    cv2.line(frame, (605, 425), (675, 425), (30, 30, 120), thickness=5)

    # Add realistic camera sensor micro-noise across the whole frame for DCT forensics.
    sensor_noise = rng.normal(0.0, 4.0, size=frame.shape)
    return np.clip(frame.astype(np.float32) + sensor_noise, 0, 255).astype(np.uint8)
