
from pathlib import Path

import numpy as np
from PIL import Image

import lectureframes.quality as quality
from lectureframes.quality import (
    compute_blur_score,
    filter_blurry_frames,
    deduplicate_frames,
)


def test_compute_blur_score_returns_higher_score_for_sharp_image():
    sharp = np.zeros((100, 100), dtype=np.uint8)
    sharp[::2, ::2] = 255
    sharp[1::2, 1::2] = 255

    blurred = np.zeros((100, 100), dtype=np.uint8)
    blurred[::2, ::2] = 255
    blurred[1::2, 1::2] = 255
    blurred = quality.cv2.GaussianBlur(blurred, (15, 15), 0)

    assert compute_blur_score(sharp) > compute_blur_score(blurred)


def test_compute_blur_score_returns_zero_for_invalid_path(tmp_path):
    missing_file = tmp_path / "missing.png"

    assert compute_blur_score(missing_file) == 0.0


def test_filter_blurry_frames_separates_passed_and_rejected(
    tmp_path, monkeypatch
):
    sharp_frame = tmp_path / "sharp.png"
    blurry_frame = tmp_path / "blurry.png"

    scores = {
        sharp_frame: 150.0,
        blurry_frame: 40.0,
    }

    monkeypatch.setattr(
        quality,
        "compute_blur_score",
        lambda path: scores[path],
    )

    frames = [
        (1.0, sharp_frame),
        (2.0, blurry_frame),
    ]

    result = filter_blurry_frames(
        frames,
        blur_threshold=100.0,
        show_progress=False,
    )

    assert result.passed == [(1.0, sharp_frame)]
    assert result.rejected == [(2.0, blurry_frame, 40.0)]
    assert result.scores == scores


def test_filter_blurry_frames_accepts_score_equal_to_threshold(
    tmp_path, monkeypatch
):
    frame = tmp_path / "frame.png"

    monkeypatch.setattr(
        quality,
        "compute_blur_score",
        lambda path: 100.0,
    )

    result = filter_blurry_frames(
        [(1.0, frame)],
        blur_threshold=100.0,
        show_progress=False,
    )

    assert result.passed == [(1.0, frame)]
    assert result.rejected == []


def test_deduplicate_frames_returns_empty_list_for_empty_input():
    assert deduplicate_frames([]) == []


def test_deduplicate_frames_keeps_sharpest_duplicate(tmp_path):
    image = Image.new("RGB", (100, 100), "white")

    frame1 = tmp_path / "frame1.png"
    frame2 = tmp_path / "frame2.png"

    image.save(frame1)
    image.save(frame2)

    blur_scores = {
        frame1: 50.0,
        frame2: 150.0,
    }

    result = deduplicate_frames(
        [(1.0, frame1), (2.0, frame2)],
        max_hash_distance=0,
        blur_scores=blur_scores,
        show_progress=False,
    )

    assert result == [(2.0, frame2)]


def test_deduplicate_frames_uses_latest_timestamp_when_scores_tie(
    tmp_path,
):
    image = Image.new("RGB", (100, 100), "white")

    frame1 = tmp_path / "frame1.png"
    frame2 = tmp_path / "frame2.png"

    image.save(frame1)
    image.save(frame2)

    blur_scores = {
        frame1: 100.0,
        frame2: 100.0,
    }

    result = deduplicate_frames(
        [(1.0, frame1), (3.0, frame2)],
        max_hash_distance=0,
        blur_scores=blur_scores,
        show_progress=False,
    )

    assert result == [(3.0, frame2)]
