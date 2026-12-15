"""Person detection and occlusion filtering module using YOLOv8n.

Detects people in candidate frames and filters out frames where an instructor,
presenter, or audience member is obstructing lecture slides or whiteboard content
beyond a configurable area threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional, Sequence, Tuple
import cv2
import numpy as np
from tqdm import tqdm

from lectureframes.config import DEFAULT_CONFIG

if TYPE_CHECKING:
    from ultralytics import YOLO


@dataclass
class RejectedFrameInfo:
    """Diagnostic information for a rejected occluded frame.

    Attributes:
        timestamp: Timestamp in seconds from video start.
        file_path: Original path to the frame image.
        person_area_percent: Total percentage of frame area covered by persons (0-100%).
        person_count: Total number of persons detected in the frame.
        debug_path: Path where the annotated debug frame was saved, if debug mode is active.
    """

    timestamp: float
    file_path: Path
    person_area_percent: float
    person_count: int
    debug_path: Optional[Path] = None


class PersonFilterResult(NamedTuple):
    """Container for the output of the person filter.

    Attributes:
        passed: Sequence of (timestamp, file_path) for frames that passed the filter.
        rejected: Sequence of RejectedFrameInfo for frames that were rejected.
        coverage: Person area percentage for every evaluated frame, passed or rejected.
    """

    passed: List[Tuple[float, Path]]
    rejected: List[RejectedFrameInfo]
    coverage: Dict[Path, float]


def compute_boxes_coverage_percent(
    boxes_xyxy: np.ndarray,
    height: int,
    width: int,
) -> float:
    """Calculate the exact percentage of frame area covered by the union of bounding boxes.

    Using a binary mask avoids double-counting overlapping bounding boxes.

    Args:
        boxes_xyxy: Array of bounding boxes in [x1, y1, x2, y2] format.
        height: Frame height in pixels.
        width: Frame width in pixels.

    Returns:
        Percentage of the frame area occluded (0.0 to 100.0).
    """
    if len(boxes_xyxy) == 0 or height <= 0 or width <= 0:
        return 0.0

    mask = np.zeros((height, width), dtype=np.uint8)
    for box in boxes_xyxy:
        x1, y1, x2, y2 = map(int, box[:4])
        x1 = max(0, min(width, x1))
        x2 = max(0, min(width, x2))
        y1 = max(0, min(height, y1))
        y2 = max(0, min(height, y2))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 1

    total_pixels = height * width
    occluded_pixels = int(np.count_nonzero(mask))
    return (occluded_pixels / total_pixels) * 100.0


def annotate_rejected_frame(
    image_path: Path,
    boxes_xyxy: np.ndarray,
    person_area_pct: float,
    threshold_pct: float,
    save_path: Path,
) -> None:
    """Save an annotated debug copy of a rejected frame showing detections and metrics.

    Args:
        image_path: Source frame image path.
        boxes_xyxy: Detected person bounding boxes [x1, y1, x2, y2].
        person_area_pct: Calculated person area coverage percentage.
        threshold_pct: Allowable area percentage threshold.
        save_path: Destination path for the annotated debug image.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        return

    # Draw bounding boxes for detected persons
    for box in boxes_xyxy:
        x1, y1, x2, y2 = map(int, box[:4])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)  # Red box for person

    # Add descriptive banner
    label = f"REJECTED: {person_area_pct:.1f}% person area (threshold: {threshold_pct:.1f}%)"
    # Background rectangle for banner text
    cv2.rectangle(img, (10, 10), (min(img.shape[1] - 10, 620), 45), (0, 0, 0), -1)
    cv2.putText(
        img,
        label,
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


class PersonFilter:
    """Filters frames containing people occluding slide or whiteboard content using YOLOv8."""

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        area_threshold: Optional[float] = None,
        batch_size: Optional[int] = None,
        conf_threshold: float = 0.25,
    ) -> None:
        """Initialize the YOLO-based person filter.

        Args:
            model_name: Ultralytics YOLO model weight file or identifier (default: yolov8n.pt).
            area_threshold: Maximum allowable person bounding box area (%) before rejection.
                Defaults to DEFAULT_CONFIG.person_area_threshold (8.0%).
            batch_size: Batch size for YOLO inference (default: 16).
            conf_threshold: Detection confidence threshold for person class.
        """
        self.model_name = model_name
        self.area_threshold = (
            area_threshold if area_threshold is not None else DEFAULT_CONFIG.person_area_threshold
        )
        self.batch_size = (
            batch_size if batch_size is not None else getattr(DEFAULT_CONFIG, "batch_size", 16)
        )
        self.conf_threshold = conf_threshold
        self._model: Optional[YOLO] = None

    def _get_model(self) -> YOLO:
        """Lazily load the YOLO model weights on first inference."""
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.model_name)
        return self._model

    def filter(
        self,
        frames: Sequence[Tuple[float, Path]],
        debug: bool = False,
        debug_dir: Optional[Path | str] = None,
        show_progress: bool = True,
    ) -> PersonFilterResult:
        """Filter a list of frames, rejecting those where people occlude the view.

        Args:
            frames: Sequence of (timestamp, file_path) tuples.
            debug: If True, saves rejected frames with annotations to debug_dir.
            debug_dir: Directory where debug images will be stored.
            show_progress: Whether to display a progress bar.

        Returns:
            PersonFilterResult containing (passed, rejected) sequences and per-frame coverage.
        """
        if not frames:
            return PersonFilterResult(passed=[], rejected=[], coverage={})

        model = self._get_model()

        if debug_dir is None:
            debug_dir = DEFAULT_CONFIG.output_dir / "rejected"
        else:
            debug_dir = Path(debug_dir)

        if debug:
            debug_dir.mkdir(parents=True, exist_ok=True)

        passed: List[Tuple[float, Path]] = []
        rejected: List[RejectedFrameInfo] = []
        coverage: Dict[Path, float] = {}

        pbar = tqdm(
            total=len(frames),
            desc="Filtering person occlusion",
            unit="frame",
            disable=not show_progress,
        )

        for batch_idx in range(0, len(frames), self.batch_size):
            batch_items = frames[batch_idx : batch_idx + self.batch_size]
            image_paths = [str(item[1]) for item in batch_items]

            # Run YOLO batch inference on class 0 (person)
            results = model.predict(
                source=image_paths,
                classes=[0],
                conf=self.conf_threshold,
                verbose=False,
                batch=len(image_paths),
            )

            for (timestamp, path), result in zip(batch_items, results):
                boxes = result.boxes.xyxy.cpu().numpy() if len(result.boxes) > 0 else np.empty((0, 4))
                orig_h, orig_w = result.orig_shape

                coverage_pct = compute_boxes_coverage_percent(boxes, orig_h, orig_w)
                coverage[path] = coverage_pct

                if coverage_pct > self.area_threshold:
                    debug_path = None
                    if debug:
                        debug_path = debug_dir / path.name
                        annotate_rejected_frame(
                            image_path=path,
                            boxes_xyxy=boxes,
                            person_area_pct=coverage_pct,
                            threshold_pct=self.area_threshold,
                            save_path=debug_path,
                        )

                    rejected.append(
                        RejectedFrameInfo(
                            timestamp=timestamp,
                            file_path=path,
                            person_area_percent=coverage_pct,
                            person_count=len(boxes),
                            debug_path=debug_path,
                        )
                    )
                else:
                    passed.append((timestamp, path))

                pbar.update(1)

        pbar.close()
        return PersonFilterResult(passed=passed, rejected=rejected, coverage=coverage)
