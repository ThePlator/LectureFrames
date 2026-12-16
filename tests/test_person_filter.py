
import numpy as np

from lectureframes.person_filter import compute_boxes_coverage_percent


def test_empty_boxes_return_zero_coverage():
    boxes = np.empty((0, 4))

    result = compute_boxes_coverage_percent(boxes, height=100, width=100)

    assert result == 0.0


def test_single_box_returns_correct_coverage():
    boxes = np.array([[0, 0, 5, 5]])

    result = compute_boxes_coverage_percent(boxes, height=10, width=10)

    assert result == 25.0


def test_overlapping_boxes_are_not_double_counted():
    boxes = np.array([
        [0, 0, 3, 3],
        [2, 2, 4, 4],
    ])

    result = compute_boxes_coverage_percent(boxes, height=4, width=4)

    assert result == 75.0


def test_boxes_outside_frame_are_clipped():
    boxes = np.array([[-2, -1, 3, 3]])

    result = compute_boxes_coverage_percent(boxes, height=10, width=10)

    assert result == 9.0


def test_invalid_frame_dimensions_return_zero():
    boxes = np.array([[0, 0, 5, 5]])

    assert compute_boxes_coverage_percent(boxes, height=0, width=10) == 0.0
    assert compute_boxes_coverage_percent(boxes, height=10, width=0) == 0.0
