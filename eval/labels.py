"""Ground-truth slide labels for evaluating LectureFrames.

One JSON file per lecture in eval/labels/. Each file lists the time intervals
during which each distinct slide (or whiteboard state) is on screen. See
eval/README.md for how to label and eval/labels/TEMPLATE.json for the format.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

LECTURE_TYPES = ("slides", "whiteboard", "screen", "mixed")
STATUSES = ("draft", "reviewed")


class LabelError(ValueError):
    """Raised when a label file is malformed."""


@dataclass(frozen=True)
class Interval:
    """A half-open time interval [start, end) in seconds."""

    start: float
    end: float
    note: str = ""

    def contains(self, t: float) -> bool:
        return self.start <= t < self.end

    @property
    def length(self) -> float:
        return self.end - self.start


@dataclass
class LectureLabels:
    """Validated labels for one lecture video."""

    video_id: str
    url: str
    title: str
    duration: float
    lecture_type: str
    status: str
    slides: List[Interval]
    ignore: List[Interval] = field(default_factory=list)
    labeller: str = ""
    notes: str = ""
    path: Optional[Path] = None

    def slide_at(self, t: float) -> Optional[int]:
        """Index of the slide on screen at time t, or None."""
        for i, s in enumerate(self.slides):
            if s.contains(t):
                return i
        return None

    def is_ignored(self, t: float) -> bool:
        return any(iv.contains(t) for iv in self.ignore)


def parse_time(value) -> float:
    """Accept seconds as a number, or a "MM:SS" / "HH:MM:SS" string (decimals allowed)."""
    if isinstance(value, bool):
        raise LabelError(f"Invalid time {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and re.fullmatch(r"\d+(:\d{1,2}){1,2}(\.\d+)?", value.strip()):
        total = 0.0
        for part in value.strip().split(":"):
            total = total * 60 + float(part)
        return total
    raise LabelError(f"Invalid time {value!r}: use seconds (e.g. 75.5) or \"MM:SS\" / \"HH:MM:SS\"")


def _intervals(raw, name: str, duration: float) -> List[Interval]:
    if not isinstance(raw, list):
        raise LabelError(f"'{name}' must be a list")
    out: List[Interval] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict) or "start" not in item or "end" not in item:
            raise LabelError(f"{name}[{i}] must be an object with 'start' and 'end'")
        start, end = parse_time(item["start"]), parse_time(item["end"])
        if not 0 <= start < end:
            raise LabelError(f"{name}[{i}]: need 0 <= start < end, got {start} .. {end}")
        if end > duration + 1e-6:
            raise LabelError(f"{name}[{i}]: end {end} is after the video duration {duration}")
        out.append(Interval(start, end, str(item.get("note", ""))))
    out.sort(key=lambda iv: iv.start)
    for a, b in zip(out, out[1:]):
        if b.start < a.end:
            raise LabelError(f"{name}: intervals overlap ({a.start}-{a.end} and {b.start}-{b.end})")
    return out


def load_labels(path: Path | str) -> LectureLabels:
    """Load and validate one label file."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise LabelError(f"{path.name}: invalid JSON ({e})") from e

    for key in ("video_id", "url", "duration", "lecture_type", "slides"):
        if key not in data:
            raise LabelError(f"{path.name}: missing required field '{key}'")

    duration = parse_time(data["duration"])
    lecture_type = data["lecture_type"]
    if lecture_type not in LECTURE_TYPES:
        raise LabelError(f"{path.name}: lecture_type must be one of {LECTURE_TYPES}")
    status = data.get("status", "draft")
    if status not in STATUSES:
        raise LabelError(f"{path.name}: status must be one of {STATUSES}")

    try:
        slides = _intervals(data["slides"], "slides", duration)
        ignore = _intervals(data.get("ignore", []), "ignore", duration)
    except LabelError as e:
        raise LabelError(f"{path.name}: {e}") from e
    if not slides:
        raise LabelError(f"{path.name}: 'slides' is empty")
    for iv in ignore:
        for s in slides:
            if iv.start < s.end and s.start < iv.end:
                raise LabelError(f"{path.name}: ignore {iv.start}-{iv.end} overlaps slide {s.start}-{s.end}")

    return LectureLabels(
        video_id=str(data["video_id"]),
        url=str(data["url"]),
        title=str(data.get("title", "")),
        duration=duration,
        lecture_type=lecture_type,
        status=status,
        slides=slides,
        ignore=ignore,
        labeller=str(data.get("labeller", "")),
        notes=str(data.get("notes", "")),
        path=path,
    )


def load_all(directory: Path | str, reviewed_only: bool = True) -> List[LectureLabels]:
    """Load every label file in a directory, skipping TEMPLATE.json and, by default, drafts."""
    labels = []
    for p in sorted(Path(directory).glob("*.json")):
        if p.name == "TEMPLATE.json":
            continue
        lab = load_labels(p)
        if reviewed_only and lab.status != "reviewed":
            continue
        labels.append(lab)
    return labels


def youtube_id(url: str) -> Optional[str]:
    """Extract the 11-character YouTube video id from common URL forms."""
    m = re.search(r"(?:v=|youtu\.be/|/shorts/|/embed/|/live/)([A-Za-z0-9_-]{11})", url)
    return m.group(1) if m else None
