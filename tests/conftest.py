"""Shared fixtures: synthetic slide images generated with OpenCV, no video or YOLO needed."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pytest


def render_slide(seed: int, width: int = 640, height: int = 360, blur_sigma: float = 0.0) -> np.ndarray:
    """Draw a white slide with randomly placed lines of black text.

    The same seed always produces the same slide, so two calls with one seed are
    perceptually identical and calls with different seeds are different slides.
    """
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), 255, np.uint8)
    for _ in range(12):
        x = int(rng.integers(10, width - 200))
        y = int(rng.integers(30, height - 10))
        cv2.putText(img, "f(x) = ax + b", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    if blur_sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur_sigma)
    return img


@pytest.fixture
def make_slide(tmp_path: Path) -> Callable[..., Path]:
    """Write a synthetic slide to disk and return its path."""

    def _make(name: str, seed: int, blur_sigma: float = 0.0, **kwargs) -> Path:
        path = tmp_path / f"{name}.jpg"
        cv2.imwrite(str(path), render_slide(seed, blur_sigma=blur_sigma, **kwargs))
        return path

    return _make
