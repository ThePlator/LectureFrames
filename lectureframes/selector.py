"""Slide and whiteboard selector module.

Identifies stable content segments across the lecture video and selects the
optimal representative frame for each segment:
- Detects content change points (slide transitions, board wipes) using pixel difference or SSIM.
- Within each stable segment, selects the LAST clean frame (no person, sharp) before the change,
  capturing the board or slide at its most complete state.
- If a segment has no clean frame, falls back to the least-blocked sharp frame and marks it "partial".
- Merges consecutive selections that show the same slide (perceptual hash match).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Literal, Mapping, Optional, Sequence, Tuple
import cv2
import imagehash
import numpy as np
from PIL import Image
from tqdm import tqdm

from lectureframes.config import DEFAULT_CONFIG
from lectureframes.quality import compute_blur_score


@dataclass
class FrameMetadata:
    """Diagnostic and quality metadata for an extracted video frame.

    Attributes:
        timestamp: Time in seconds from video start.
        file_path: Local filesystem path to the frame image.
        person_area_percent: Total percentage of frame covered by people (0.0 to 100.0).
        blur_score: Variance of the Laplacian sharpness score.
        is_person_clean: True if person occlusion is within allowable threshold.
        is_sharp: True if blur score meets or exceeds sharpness threshold.
    """

    timestamp: float
    file_path: Path
    person_area_percent: float = 0.0
    blur_score: float = 0.0
    is_person_clean: bool = True
    is_sharp: bool = True

    @property
    def is_clean(self) -> bool:
        """Frame is clean if it is sharp and has no significant person occlusion."""
        return self.is_person_clean and self.is_sharp


@dataclass
class SelectedFrame:
    """A finalized lecture slide frame chosen by the selector.

    Attributes:
        timestamp: Timestamp of the selected frame in seconds.
        file_path: Local path to the frame image file.
        status: 'clean' (unobstructed and sharp) or 'partial' (least-blocked fallback).
        person_area_percent: Measured person occlusion percentage.
        blur_score: Measured sharpness score.
        segment_id: 1-based sequential index of the stable content segment.
        segment_start_ts: Starting timestamp of the stable segment.
        segment_end_ts: Ending timestamp of the stable segment.
    """

    timestamp: float
    file_path: Path
    status: Literal["clean", "partial"]
    person_area_percent: float
    blur_score: float
    segment_id: int
    segment_start_ts: float
    segment_end_ts: float


def build_frame_metadata(
    frames: Sequence[Tuple[float, Path]],
    person_coverage: Dict[Path, float],
    person_threshold: float,
    blur_threshold: float,
    blur_fn: Optional[Callable[[Path], float]] = None,
) -> List[FrameMetadata]:
    """Combine person coverage and sharpness into metadata for every extracted frame.

    Args:
        frames: Chronological (timestamp, file_path) tuples from the extractor.
        person_coverage: Person area percentage per frame, from PersonFilterResult.coverage.
        person_threshold: Maximum allowable person area percentage.
        blur_threshold: Minimum Laplacian variance for a frame to count as sharp.
        blur_fn: Sharpness function. Defaults to compute_blur_score; pass a lookup of
            precomputed scores to avoid re-reading images.

    Returns:
        List of FrameMetadata in the same order as frames.
    """
    if blur_fn is None:
        blur_fn = compute_blur_score
    metas: List[FrameMetadata] = []
    for ts, path in frames:
        area_pct = person_coverage.get(path, 0.0)
        blur_score = blur_fn(path)
        metas.append(
            FrameMetadata(
                timestamp=ts,
                file_path=path,
                person_area_percent=area_pct,
                blur_score=blur_score,
                is_person_clean=area_pct <= person_threshold,
                is_sharp=blur_score >= blur_threshold,
            )
        )
    return metas


# =====================================================================
# Frame Difference & Structural Similarity Metrics
# =====================================================================


def compute_pixel_difference(
    img1_path: Path | str,
    img2_path: Path | str,
    target_size: Tuple[int, int] = (320, 180),
) -> float:
    """Compute the normalized Mean Absolute Difference (MAD) between two frames.

    Downsamples both frames to a standard grayscale thumbnail (default: 320x180)
    to ignore minor video compression noise and focus on macro layout changes.

    Args:
        img1_path: Path to the first image.
        img2_path: Path to the second image.
        target_size: (width, height) resolution for downsampling.

    Returns:
        Difference metric from 0.0 (identical) to 1.0 (completely inverted/changed).
    """
    g1 = cv2.imread(str(img1_path), cv2.IMREAD_GRAYSCALE)
    g2 = cv2.imread(str(img2_path), cv2.IMREAD_GRAYSCALE)
    if g1 is None or g2 is None:
        return 1.0

    if (g1.shape[1], g1.shape[0]) != target_size:
        g1 = cv2.resize(g1, target_size, interpolation=cv2.INTER_AREA)
    if (g2.shape[1], g2.shape[0]) != target_size:
        g2 = cv2.resize(g2, target_size, interpolation=cv2.INTER_AREA)

    diff = np.mean(np.abs(g1.astype(np.float32) - g2.astype(np.float32))) / 255.0
    return float(diff)


def compute_ssim_difference(
    img1_path: Path | str,
    img2_path: Path | str,
    target_size: Tuple[int, int] = (320, 180),
) -> float:
    """Compute structural dissimilarity (1.0 - SSIM) between two frames.

    Args:
        img1_path: Path to first image.
        img2_path: Path to second image.
        target_size: Thumbnail size for fast computation.

    Returns:
        Dissimilarity score from 0.0 (identical structure) to 1.0 (totally different).
    """
    g1 = cv2.imread(str(img1_path), cv2.IMREAD_GRAYSCALE)
    g2 = cv2.imread(str(img2_path), cv2.IMREAD_GRAYSCALE)
    if g1 is None or g2 is None:
        return 1.0

    g1 = cv2.resize(g1, target_size, interpolation=cv2.INTER_AREA).astype(np.float32)
    g2 = cv2.resize(g2, target_size, interpolation=cv2.INTER_AREA).astype(np.float32)

    # Simplified SSIM constants
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    mu1 = cv2.GaussianBlur(g1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(g2, (11, 11), 1.5)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(g1 * g1, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(g2 * g2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(g1 * g2, (11, 11), 1.5) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    ssim_val = float(np.mean(ssim_map))
    return max(0.0, min(1.0, 1.0 - ssim_val))


# =====================================================================
# Content Change Point Detection & Stable Segmentation
# =====================================================================


def detect_content_segments(
    frames: Sequence[FrameMetadata],
    change_threshold: Optional[float] = None,
    method: Literal["pixel", "ssim"] = "pixel",
    debug: bool = False,
    show_progress: bool = True,
    diffs: Optional[Sequence[float]] = None,
) -> List[List[FrameMetadata]]:
    """Partition extracted frames into stable segments based on content change points.

    Consecutive frames are compared (regardless of whether a person was present)
    to detect when the slide layout changes or the board is cleared.

    Args:
        frames: Chronological sequence of all candidate frames with metadata.
        change_threshold: Difference threshold above which a transition is triggered.
            Defaults to DEFAULT_CONFIG.content_change_threshold (0.15).
        method: Comparison metric ('pixel' for Mean Absolute Diff or 'ssim' for structural).
        debug: If True, prints difference metrics and segment boundaries.
        show_progress: Whether to display a progress bar.
        diffs: Optional precomputed change scores, diffs[i - 1] being the change between
            frames[i - 1] and frames[i]. When given, no images are read.

    Returns:
        A list of stable segments, where each segment is a sequence of FrameMetadata.
    """
    if not frames:
        return []

    if change_threshold is None:
        change_threshold = getattr(DEFAULT_CONFIG, "content_change_threshold", 0.15)

    segments: List[List[FrameMetadata]] = []
    current_segment: List[FrameMetadata] = [frames[0]]

    diff_fn = compute_pixel_difference if method == "pixel" else compute_ssim_difference

    if debug:
        print(f"\n🔍 [SELECTOR DEBUG] Detecting content change points (threshold: {change_threshold:.2f}, method: {method}):")

    pbar = tqdm(
        range(1, len(frames)),
        desc="Detecting content changes",
        unit="frame",
        disable=not show_progress,
    )

    for i in pbar:
        prev_frame = frames[i - 1]
        curr_frame = frames[i]

        diff = diffs[i - 1] if diffs is not None else diff_fn(prev_frame.file_path, curr_frame.file_path)

        # Trigger a new segment when difference exceeds threshold
        if diff > change_threshold:
            segments.append(current_segment)
            if debug:
                print(
                    f"   ✂️  Change detected at {curr_frame.file_path.name} "
                    f"(ts: {curr_frame.timestamp:.1f}s, diff: {diff:.3f} > {change_threshold:.2f})"
                )
            current_segment = [curr_frame]
        else:
            current_segment.append(curr_frame)

    if current_segment:
        segments.append(current_segment)

    return segments


# =====================================================================
# Frame Selection Logic per Stable Segment
# =====================================================================


def select_segment_frame(
    segment: Sequence[FrameMetadata],
    segment_id: int,
    debug: bool = False,
) -> SelectedFrame:
    """Select the best representative frame for a stable segment.

    Strategy:
    1. Filter the segment for clean frames (no person occlusion, sharp focus).
    2. If clean frames exist, choose the LAST one before the transition (capturing
       the board or slide at its fullest, most complete state).
    3. If no clean frame exists, fall back to the frame with the least person
       occlusion, preferring sharp frames over blurry ones, and mark it as 'partial'.

    Args:
        segment: Sequence of FrameMetadata in the stable segment.
        segment_id: 1-based sequential index of this segment.
        debug: If True, prints selection rationale.

    Returns:
        SelectedFrame instance.
    """
    seg_start = segment[0].timestamp
    seg_end = segment[-1].timestamp

    # 1. Identify all clean frames in this segment
    clean_frames = [f for f in segment if f.is_clean]

    if clean_frames:
        # Choose the LAST clean frame before the change/erase
        chosen = clean_frames[-1]
        status: Literal["clean", "partial"] = "clean"
        if debug:
            print(
                f"   • Segment {segment_id} ({seg_start:.1f}s - {seg_end:.1f}s, {len(segment)} frames): "
                f"Selected last clean frame {chosen.file_path.name} "
                f"(ts: {chosen.timestamp:.1f}s, person: {chosen.person_area_percent:.1f}%, blur: {chosen.blur_score:.1f}) [CLEAN]"
            )
    else:
        # No clean frame exists: choose the least-blocked one. Sharp frames rank
        # first so a blurry transition frame never beats a sharp, partly blocked one.
        chosen = min(segment, key=lambda f: (not f.is_sharp, f.person_area_percent, -f.blur_score))
        status = "partial"
        if debug:
            print(
                f"   ⚠️ Segment {segment_id} ({seg_start:.1f}s - {seg_end:.1f}s, {len(segment)} frames): "
                f"No clean frame found. Fallback to least-blocked {chosen.file_path.name} "
                f"(ts: {chosen.timestamp:.1f}s, person: {chosen.person_area_percent:.1f}%, blur: {chosen.blur_score:.1f}) [PARTIAL]"
            )

    return SelectedFrame(
        timestamp=chosen.timestamp,
        file_path=chosen.file_path,
        status=status,
        person_area_percent=chosen.person_area_percent,
        blur_score=chosen.blur_score,
        segment_id=segment_id,
        segment_start_ts=seg_start,
        segment_end_ts=seg_end,
    )


def select_lecture_frames(
    frames: Sequence[FrameMetadata],
    change_threshold: Optional[float] = None,
    method: Literal["pixel", "ssim"] = "pixel",
    debug: bool = False,
    show_progress: bool = True,
    diffs: Optional[Sequence[float]] = None,
    hash_lookup: Optional[Mapping[Path, imagehash.ImageHash]] = None,
    max_hash_distance: Optional[int] = None,
) -> List[SelectedFrame]:
    """Execute change-point segmentation and select optimal lecture frames.

    Args:
        frames: Full sequence of candidate frames with quality & person metrics.
        change_threshold: Threshold for content change detection.
        method: 'pixel' (MAD) or 'ssim'.
        debug: If True, prints verbose step-by-step diagnostic information.
        show_progress: Whether to display a progress bar.
        diffs: Optional precomputed change scores (see detect_content_segments).
        hash_lookup: Optional precomputed pHash per frame path (see merge_duplicate_selections).
        max_hash_distance: Hamming distance for duplicate merging (default from config).

    Returns:
        List of SelectedFrame objects with timestamps, paths, and status.
    """
    if not frames:
        return []

    # 1. Segment frames into stable content periods
    segments = detect_content_segments(
        frames=frames,
        change_threshold=change_threshold,
        method=method,
        debug=debug,
        show_progress=show_progress,
        diffs=diffs,
    )

    if debug:
        print(f"\n🔍 [SELECTOR DEBUG] Selecting best frame from {len(segments)} content segment(s):")

    # 2. Pick the optimal frame from each segment
    results: List[SelectedFrame] = []
    for idx, seg in enumerate(segments, start=1):
        picked = select_segment_frame(seg, segment_id=idx, debug=debug)
        results.append(picked)

    # 3. Merge consecutive picks that show the same slide
    return merge_duplicate_selections(results, max_hash_distance=max_hash_distance, debug=debug, hash_lookup=hash_lookup)


def merge_duplicate_selections(
    selected: Sequence[SelectedFrame],
    max_hash_distance: Optional[int] = None,
    debug: bool = False,
    hash_lookup: Optional[Mapping[Path, imagehash.ImageHash]] = None,
) -> List[SelectedFrame]:
    """Merge consecutive selected frames that show the same slide.

    A lecturer walking across a slide can push the change metric over its threshold
    and split one slide into several segments. Consecutive picks whose perceptual
    hashes (pHash) are within max_hash_distance are merged into one, keeping the last
    clean frame of the group, or the best partial frame if none is clean.

    Args:
        selected: Chronological selected frames, one per segment.
        max_hash_distance: Max Hamming distance to treat two picks as the same slide.
            Defaults to DEFAULT_CONFIG.duplicate_hash_distance (5).
        debug: If True, prints each merge.
        hash_lookup: Optional precomputed pHash per frame path. Frames found in it are
            not re-read from disk.

    Returns:
        Selected frames with duplicates merged and segment ids renumbered from 1.
    """
    if not selected:
        return []

    if max_hash_distance is None:
        max_hash_distance = DEFAULT_CONFIG.duplicate_hash_distance

    hashes = []
    for sf in selected:
        if hash_lookup is not None and sf.file_path in hash_lookup:
            hashes.append(hash_lookup[sf.file_path])
            continue
        with Image.open(sf.file_path) as img:
            hashes.append(imagehash.phash(img))

    groups: List[List[int]] = [[0]]
    for i in range(1, len(selected)):
        if hashes[i] - hashes[groups[-1][-1]] <= max_hash_distance:
            groups[-1].append(i)
        else:
            groups.append([i])

    merged: List[SelectedFrame] = []
    for new_id, group in enumerate(groups, start=1):
        members = [selected[i] for i in group]
        clean = [f for f in members if f.status == "clean"]
        if clean:
            best = clean[-1]
        else:
            best = min(members, key=lambda f: (f.person_area_percent, -f.blur_score))

        if debug and len(members) > 1:
            print(
                f"   🔗 Merged {len(members)} duplicate picks "
                f"({members[0].timestamp:.1f}s - {members[-1].timestamp:.1f}s) into {best.file_path.name}"
            )

        merged.append(
            SelectedFrame(
                timestamp=best.timestamp,
                file_path=best.file_path,
                status=best.status,
                person_area_percent=best.person_area_percent,
                blur_score=best.blur_score,
                segment_id=new_id,
                segment_start_ts=members[0].segment_start_ts,
                segment_end_ts=members[-1].segment_end_ts,
            )
        )

    return merged
