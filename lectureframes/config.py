"""Configuration module for LectureFrames.

Defines adjustable settings such as sampling intervals, person occlusion
thresholds, blur filters, image hashing thresholds, and output directories.
"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    """Configuration settings for the LectureFrames processing pipeline.

    Attributes:
        frame_interval: Sampling interval in seconds to extract frames from the video.
        person_area_threshold: Maximum allowable person bounding box area as a percentage
            of total frame area (0.0 to 100.0). Frames exceeding this are rejected.
        blur_threshold: Minimum Laplacian variance score for sharpness. Frames with
            a score below this threshold are rejected as blurry.
        duplicate_hash_distance: Maximum Hamming distance for perceptual image hashes
            (pHash) to consider two consecutive frames as identical/duplicate slides.
        output_dir: Directory path where downloaded videos, extracted frames,
            and final output PDFs are saved.
        yolo_model: Name or path of the YOLO model checkpoint for person detection.
        temp_dir: Subdirectory within output_dir for storing transient artifacts.
    """

    frame_interval: float = 3.0  # seconds between sampled frames (default: 3)
    person_area_threshold: float = 8.0  # percentage of total frame area (default: 8.0%)
    blur_threshold: float = 50.0  # Laplacian variance threshold for sharpness (default: 50.0)
    duplicate_hash_distance: int = 5  # Perceptual hash Hamming distance (default: 5)
    content_change_threshold: float = 0.15  # Pixel difference threshold to detect slide/board changes (default: 0.15)
    layout: str = "notes-right"  # 'notes-right' or 'notes-below' (default: 'notes-right')
    images_only: bool = False  # Export images and ZIP only, skipping PDF generation
    batch_size: int = 16  # Batch size for YOLO person detection inference
    debug: bool = False  # Save rejected frames and diagnostics
    output_dir: Path = field(default_factory=lambda: Path("output"))
    yolo_model: str = "yolov8n.pt"  # Lightweight YOLOv8 nano model
    temp_dir: Path = field(default_factory=lambda: Path("output/temp"))

    def __post_init__(self) -> None:
        """Ensure path attributes are Path instances and directories exist if needed."""
        if isinstance(self.output_dir, str):
            self.output_dir = Path(self.output_dir)
        if isinstance(self.temp_dir, str):
            self.temp_dir = Path(self.temp_dir)


# Default shared configuration instance
DEFAULT_CONFIG = Config()
