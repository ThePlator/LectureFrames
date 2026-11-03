"""Frame quality and sharpness assessment module.

Includes:
1. Blur check: Computes the variance of the Laplacian using OpenCV to discard
   blurry frames below BLUR_THRESHOLD.
2. Duplicate removal: Uses perceptual hashing (imagehash) to group near-identical
   consecutive frames and retains the sharpest frame within each group.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional, Sequence, Tuple
import cv2
import imagehash
import numpy as np
from PIL import Image
from tqdm import tqdm

from lectureframes.config import DEFAULT_CONFIG


@dataclass
class FrameQualityInfo:
    """Quality and similarity metrics for an individual frame.

    Attributes:
        timestamp: Time in seconds from video start.
        file_path: Filesystem path to the frame image.
        blur_score: Variance of the Laplacian (higher means sharper).
        phash: Perceptual hash calculated by imagehash.phash.
    """

    timestamp: float
    file_path: Path
    blur_score: float
    phash: Optional[imagehash.ImageHash] = None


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


def deduplicate_frames(
    frames: Sequence[Tuple[float, Path]],
    max_hash_distance: Optional[int] = None,
    blur_scores: Optional[Dict[Path, float]] = None,
    debug: bool = False,
    show_progress: bool = True,
) -> List[Tuple[float, Path]]:
    """Group near-identical consecutive frames and retain the sharpest frame per group.

    Args:
        frames: Sequence of (timestamp, file_path) tuples that passed blur and person filters.
        max_hash_distance: Max Hamming distance to consider consecutive frames duplicates.
            Defaults to DEFAULT_CONFIG.duplicate_hash_distance (5).
        blur_scores: Optional precomputed dict of {file_path: blur_score}.
        debug: If True, prints grouping information and selected sharpest frame.
        show_progress: Whether to display a progress bar.

    Returns:
        Deduplicated list of (timestamp, file_path) tuples.
    """
    if not frames:
        return []

    if max_hash_distance is None:
        max_hash_distance = DEFAULT_CONFIG.duplicate_hash_distance

    if blur_scores is None:
        blur_scores = {}

    # 1. Compute perceptual hashes and ensure blur scores exist
    frame_infos: List[FrameQualityInfo] = []
    pbar = tqdm(
        frames,
        desc="Computing perceptual hashes",
        unit="frame",
        disable=not show_progress,
    )

    for ts, path in pbar:
        score = blur_scores.get(path)
        if score is None:
            score = compute_blur_score(path)
            blur_scores[path] = score

        with Image.open(path) as img:
            ph = imagehash.phash(img)

        frame_infos.append(
            FrameQualityInfo(
                timestamp=ts,
                file_path=path,
                blur_score=score,
                phash=ph,
            )
        )

    # 2. Group consecutive near-identical frames
    groups: List[List[FrameQualityInfo]] = []
    current_group: List[FrameQualityInfo] = [frame_infos[0]]

    for next_info in frame_infos[1:]:
        # Compare against the previous frame in the group
        prev_info = current_group[-1]
        distance = next_info.phash - prev_info.phash

        if distance <= max_hash_distance:
            current_group.append(next_info)
        else:
            groups.append(current_group)
            current_group = [next_info]

    if current_group:
        groups.append(current_group)

    # 3. From each group, select the sharpest frame (highest blur score)
    selected: List[Tuple[float, Path]] = []
    if debug:
        print(f"\n🔍 [DEDUPE DEBUG] Grouping near-identical frames (hash distance threshold: {max_hash_distance}):")

    for g_idx, group in enumerate(groups, start=1):
        # Pick frame with highest blur score. Break ties with latest timestamp (more annotations)
        best = max(group, key=lambda f: (f.blur_score, f.timestamp))
        selected.append((best.timestamp, best.file_path))

        if debug:
            if len(group) == 1:
                print(
                    f"   • Group {g_idx}: Single unique frame {best.file_path.name} "
                    f"(ts: {best.timestamp:.1f}s, sharpness: {best.blur_score:.2f})"
                )
            else:
                timestamps_str = f"{group[0].timestamp:.1f}s - {group[-1].timestamp:.1f}s"
                print(
                    f"   • Group {g_idx} ({len(group)} similar frames across {timestamps_str}): "
                    f"Selected sharpest {best.file_path.name} "
                    f"(score: {best.blur_score:.2f}) - dropped {len(group) - 1} duplicates"
                )

    return selected
