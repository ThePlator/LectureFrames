"""Tests for sharpness: variance of the Laplacian."""

import cv2
import numpy as np
import pytest

from lectureframes.quality import compute_blur_score, filter_blurry_frames
from tests.conftest import render_slide


def test_blank_image_has_zero_sharpness():
    assert compute_blur_score(np.full((100, 100), 200, np.uint8)) == 0.0


def test_laplacian_uses_five_point_kernel():
    # A single bright pixel returns the kernel scaled by its value
    img = np.zeros((5, 5), np.uint8)
    img[2, 2] = 10
    lap = cv2.Laplacian(img, cv2.CV_64F)[1:4, 1:4]
    assert lap.tolist() == [[0, 10, 0], [10, -40, 10], [0, 10, 0]]


@pytest.mark.parametrize("sigma", [1.0, 2.0, 4.0])
def test_blur_lowers_sharpness(sigma):
    sharp = compute_blur_score(render_slide(1))
    blurred = compute_blur_score(render_slide(1, blur_sigma=sigma))
    assert blurred < sharp


def test_sharpness_decreases_monotonically_with_blur():
    scores = [compute_blur_score(render_slide(1, blur_sigma=s)) for s in (0, 1, 2, 4)]
    assert scores == sorted(scores, reverse=True)


def test_default_threshold_separates_sharp_and_heavily_blurred():
    assert compute_blur_score(render_slide(1)) >= 50.0
    assert compute_blur_score(render_slide(1, blur_sigma=4.0)) < 50.0


def test_accepts_path_and_color_image(make_slide):
    path = make_slide("s", seed=3)
    assert compute_blur_score(path) == pytest.approx(compute_blur_score(cv2.imread(str(path))))


def test_unreadable_path_scores_zero(tmp_path):
    assert compute_blur_score(tmp_path / "missing.jpg") == 0.0


def test_filter_blurry_frames_splits_on_threshold(make_slide):
    sharp = make_slide("sharp", seed=1)
    blurry = make_slide("blurry", seed=1, blur_sigma=4.0)
    result = filter_blurry_frames([(0.0, sharp), (3.0, blurry)], blur_threshold=50.0, show_progress=False)
    assert result.passed == [(0.0, sharp)]
    assert [r[1] for r in result.rejected] == [blurry]
    assert set(result.scores) == {sharp, blurry}


# Adapted from PR #18 by @MeetSahu11


def test_score_equal_to_threshold_passes(tmp_path, monkeypatch):
    frame = tmp_path / "frame.png"
    monkeypatch.setattr("lectureframes.quality.compute_blur_score", lambda path: 100.0)
    result = filter_blurry_frames([(1.0, frame)], blur_threshold=100.0, show_progress=False)
    assert result.passed == [(1.0, frame)]
    assert result.rejected == []
