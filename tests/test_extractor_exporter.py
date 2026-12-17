"""Tests for frame sampling and the timestamp helpers used in file names and PDF links."""

import math
import zipfile

import cv2
import numpy as np
import pytest

from lectureframes import exporter, extractor
from lectureframes.selector import SelectedFrame


def write_video(path, seconds, fps=10, size=(160, 90)):
    """Write a short MJPG test video and return the number of frames written."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    if not writer.isOpened():
        pytest.skip("OpenCV build cannot write MJPG video")
    count = int(seconds * fps)
    for i in range(count):
        writer.write(np.full((size[1], size[0], 3), (i * 7) % 256, np.uint8))
    writer.release()
    return count


@pytest.mark.parametrize("seconds,interval", [(10.0, 3.0), (9.0, 3.0), (7.5, 2.0)])
def test_extract_frames_count_is_ceil_of_duration_over_interval(tmp_path, seconds, interval):
    write_video(tmp_path / "v.avi", seconds)
    frames = extractor.extract_frames(tmp_path / "v.avi", interval, tmp_path / "frames", show_progress=False)
    assert len(frames) == math.ceil(seconds / interval)
    assert [ts for ts, _ in frames] == pytest.approx([i * interval for i in range(len(frames))])
    assert all(p.exists() for _, p in frames)


def test_extract_frames_missing_video_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        extractor.extract_frames(tmp_path / "nope.mp4", 3.0, tmp_path, show_progress=False)


@pytest.mark.parametrize(
    "seconds,expected",
    [(0, "00-00-00"), (59.6, "00-01-00"), (3725.4, "01-02-05"), (-4, "00-00-00")],
)
def test_extractor_timestamp(seconds, expected):
    assert extractor.format_timestamp(seconds) == expected


@pytest.mark.parametrize("seconds,expected", [(155, "02:35"), (3725.4, "01:02:05"), (0, "00:00")])
def test_exporter_timestamp_drops_zero_hours(seconds, expected):
    assert exporter.format_timestamp(seconds) == expected


@pytest.mark.parametrize(
    "url,seconds,expected",
    [
        ("https://www.youtube.com/watch?v=abc", 41.6, "https://www.youtube.com/watch?v=abc&t=42s"),
        ("https://youtu.be/abc", 10, "https://youtu.be/abc?t=10s"),
        ("https://www.youtube.com/watch?v=abc&t=99s", 5, "https://www.youtube.com/watch?v=abc&t=5s"),
        ("https://youtu.be/abc?t=99", 5, "https://youtu.be/abc?t=5s"),
        ("https://youtu.be/abc", -3, "https://youtu.be/abc?t=0s"),
    ],
)
def test_youtube_timestamp_url(url, seconds, expected):
    assert exporter.make_youtube_timestamp_url(url, seconds) == expected


def test_zip_names_are_ordered_and_flag_partial(tmp_path, make_slide):
    frames = [
        SelectedFrame(65, make_slide("a", 1), "clean", 0.0, 500, 1, 60, 70),
        SelectedFrame(130, make_slide("b", 2), "partial", 30.0, 500, 2, 120, 140),
    ]
    out = exporter.create_frames_zip(frames, tmp_path / "slides.zip")
    with zipfile.ZipFile(out) as zf:
        assert zf.namelist() == ["01_slide_01-05.jpg", "02_partial_slide_02-10.jpg"]
