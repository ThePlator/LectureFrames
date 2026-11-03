"""Video frame extraction module using OpenCV.

Extracts frames from video files at configurable time intervals (defaulting to 3 seconds),
saving them as high-quality JPGs formatted by timestamp (e.g. frame_00-12-30.jpg).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

import cv2
from tqdm import tqdm

from lectureframes.config import DEFAULT_CONFIG

if TYPE_CHECKING:
    import numpy as np
else:
    try:
        import numpy as np
    except ImportError:
        np = Any


@dataclass
class FrameData:
    """Represents an extracted video frame with associated metadata.

    Attributes:
        index: Sequential index of the extracted frame.
        timestamp: Time offset in seconds from the start of the video.
        image: Frame image represented as a NumPy array (BGR), if loaded in memory.
        file_path: Local path where the frame image file is stored, if saved to disk.
    """

    index: int
    timestamp: float
    image: Optional[np.ndarray] = None
    file_path: Optional[Path] = None


def format_timestamp(seconds: float) -> str:
    """Format seconds into HH-MM-SS string for frame filenames.

    Args:
        seconds: Time offset in seconds.

    Returns:
        Formatted string (e.g. '00-12-30').
    """
    total_seconds = max(0, int(round(seconds)))
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    return f"{hours:02d}-{minutes:02d}-{secs:02d}"


def extract_frames(
    video_path: Path | str,
    interval_seconds: Optional[float] = None,
    output_dir: Optional[Path | str] = None,
    show_progress: bool = True,
) -> List[Tuple[float, Path]]:
    """Extract frames from a video at fixed time intervals using OpenCV.

    Args:
        video_path: Path to the target video file.
        interval_seconds: Interval in seconds between consecutive sampled frames.
            Defaults to DEFAULT_CONFIG.frame_interval (3.0 seconds).
        output_dir: Directory where extracted JPG frames will be stored.
            Defaults to DEFAULT_CONFIG.output_dir / 'frames'.
        show_progress: Whether to display a tqdm progress bar during extraction.

    Returns:
        A list of tuples: (timestamp_seconds, file_path).

    Raises:
        FileNotFoundError: If the video file does not exist.
        RuntimeError: If OpenCV fails to open or read the video.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found at: {video_path}")

    if interval_seconds is None or interval_seconds <= 0:
        interval_seconds = DEFAULT_CONFIG.frame_interval

    if output_dir is None:
        target_dir = DEFAULT_CONFIG.output_dir / "frames"
    else:
        target_dir = Path(output_dir)

    target_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video stream: {video_path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or fps != fps:  # Check for <=0 or NaN
            fps = 30.0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if total_frames > 0 else 0.0

        extracted_results: List[Tuple[float, Path]] = []

        if duration > 0:
            # Precompute target timestamps
            timestamps: List[float] = []
            curr_time = 0.0
            while curr_time < duration:
                timestamps.append(curr_time)
                curr_time += interval_seconds

            iterator = tqdm(
                timestamps,
                desc="Extracting frames",
                unit="frame",
                disable=not show_progress,
            )

            used_filenames: set[str] = set()

            for ts in iterator:
                frame_number = int(round(ts * fps))
                if total_frames > 0 and frame_number >= total_frames:
                    break

                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                ret, frame = cap.read()

                if not ret or frame is None:
                    continue

                ts_str = format_timestamp(ts)
                filename = f"frame_{ts_str}.jpg"

                # Guard against collision for subsecond intervals
                if filename in used_filenames:
                    millis = int(round((ts % 1.0) * 1000))
                    filename = f"frame_{ts_str}_{millis:03d}.jpg"

                used_filenames.add(filename)
                frame_path = target_dir / filename

                # Write as high-quality JPEG
                cv2.imwrite(str(frame_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                extracted_results.append((ts, frame_path))

        else:
            # Fallback for streams where total frame count is unavailable
            frame_idx = 0
            curr_sec = 0.0
            next_extract_time = 0.0

            pbar = tqdm(
                desc="Extracting frames (stream)",
                unit="frame",
                disable=not show_progress,
            )

            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                curr_sec = frame_idx / fps
                if curr_sec >= next_extract_time:
                    ts_str = format_timestamp(curr_sec)
                    frame_path = target_dir / f"frame_{ts_str}.jpg"
                    cv2.imwrite(str(frame_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    extracted_results.append((curr_sec, frame_path))
                    pbar.update(1)
                    next_extract_time += interval_seconds

                frame_idx += 1

            pbar.close()

        return extracted_results

    finally:
        cap.release()
