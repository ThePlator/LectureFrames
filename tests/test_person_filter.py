"""Tests for person coverage: area of the union of boxes as a share of the frame."""

import numpy as np
import pytest

from lectureframes.person_filter import compute_boxes_coverage_percent


def boxes(*rows):
    return np.array(rows, dtype=float).reshape(-1, 4)


def test_no_boxes_is_zero():
    assert compute_boxes_coverage_percent(np.empty((0, 4)), 720, 1280) == 0.0


def test_single_box_percentage():
    # 100 x 100 box in a 1000 x 1000 frame = 1%
    assert compute_boxes_coverage_percent(boxes([0, 0, 100, 100]), 1000, 1000) == pytest.approx(1.0)


def test_identical_boxes_counted_once():
    one = compute_boxes_coverage_percent(boxes([0, 0, 100, 100]), 1000, 1000)
    two = compute_boxes_coverage_percent(boxes([0, 0, 100, 100], [0, 0, 100, 100]), 1000, 1000)
    assert two == pytest.approx(one)


def test_partial_overlap_matches_inclusion_exclusion():
    # Worked example from the wiki: |A| = 180,000, |B| = 100,000, |A ∩ B| = 50,000
    pct = compute_boxes_coverage_percent(boxes([100, 100, 400, 700], [300, 200, 500, 700]), 720, 1280)
    assert pct == pytest.approx(100 * 230_000 / (1280 * 720))


def test_boxes_outside_frame_are_clamped():
    # Box extends 50 px past the left and top edges; only the 50 x 50 inside part counts
    pct = compute_boxes_coverage_percent(boxes([-50, -50, 50, 50]), 100, 100)
    assert pct == pytest.approx(25.0)


def test_degenerate_frame_is_zero():
    assert compute_boxes_coverage_percent(boxes([0, 0, 10, 10]), 0, 0) == 0.0


# Adapted from PR #18 by @MeetSahu11


def test_small_overlap_counted_once():
    # 3x3 and 2x2 boxes overlapping in one pixel on a 4x4 frame: 9 + 4 - 1 = 12 of 16 pixels
    assert compute_boxes_coverage_percent(boxes([0, 0, 3, 3], [2, 2, 4, 4]), 4, 4) == pytest.approx(75.0)
