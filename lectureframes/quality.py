"""Frame quality and sharpness assessment module.

Computes the variance of the Laplacian using OpenCV and discards blurry frames
below the configured blur threshold.

Duplicate slides are merged after selection, in selector.merge_duplicate_selections().
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple
import cv2
import numpy as np
from tqdm import tqdm

from lectureframes.config import DEFAULT_CONFIG


class BlurFilterResult(NamedTuple):
    """Result from the blur filtering step.

    Attributes:
        passed: Sequence of (timestamp, file_path) for frames meeting sharpness threshold.
        scores: Dict mapping file_path to its calculated blur score.
        rejected: List of (timestamp, file_path, blur_score) for rejected blurry frames.
    """

    passed: List[Tuple[float, Path]]
    scores: Dict[Path, float]
    rejected: List[Tuple[float, Path, float]]


def compute_blur_score(image_or_path: np.ndarray | Path | str) -> float:
    """Compute the sharpness score of an image using the variance of the Laplacian.

    Higher scores indicate sharp, high-contrast edges. Lower values indicate
    blur (motion blur, camera defocus, or fading transitions).

    Args:
        image_or_path: Image array (BGR/gray) or path to the image file.

    Returns:
        Variance of the Laplacian as a float score.
    """
    if isinstance(image_or_path, (str, Path)):
        img = cv2.imread(str(image_or_path))
        if img is None:
            return 0.0
    else:
        img = image_or_path

    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(laplacian.var())


def filter_blurry_frames(
    frames: Sequence[Tuple[float, Path]],
    blur_threshold: Optional[float] = None,
    debug: bool = False,
    show_progress: bool = True,
) -> BlurFilterResult:
    """Filter out blurry frames below a minimum Laplacian variance threshold.

    Args:
        frames: Sequence of (timestamp, file_path) tuples.
        blur_threshold: Minimum allowable Laplacian variance (defaults to DEFAULT_CONFIG.blur_threshold).
        debug: If True, prints each frame's blur score for tuning.
        show_progress: Whether to display a progress bar.

    Returns:
        BlurFilterResult with passed frames, blur score lookup, and rejected frames.
    """
    if blur_threshold is None:
        blur_threshold = DEFAULT_CONFIG.blur_threshold

    passed: List[Tuple[float, Path]] = []
    scores: Dict[Path, float] = {}
    rejected: List[Tuple[float, Path, float]] = []

    if debug:
        print(f"\n🔍 [BLUR DEBUG] Evaluating sharpness (threshold: {blur_threshold:.2f}):")

    pbar = tqdm(
        frames,
        desc="Checking frame sharpness",
        unit="frame",
        disable=not show_progress,
    )

    for timestamp, file_path in pbar:
        score = compute_blur_score(file_path)
        scores[file_path] = score

        if score >= blur_threshold:
            passed.append((timestamp, file_path))
            if debug:
                print(f"   • {file_path.name} (ts: {timestamp:.1f}s): score={score:.2f} >= {blur_threshold:.2f} -> PASS")
        else:
            rejected.append((timestamp, file_path, score))
            if debug:
                print(f"   • {file_path.name} (ts: {timestamp:.1f}s): score={score:.2f} < {blur_threshold:.2f} -> REJECT (BLURRY)")

    return BlurFilterResult(passed=passed, scores=scores, rejected=rejected)
