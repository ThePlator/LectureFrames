"""Tests for change detection, segmentation, frame selection and duplicate merging."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from lectureframes.selector import (
    FrameMetadata,
    SelectedFrame,
    build_frame_metadata,
    compute_pixel_difference,
    compute_ssim_difference,
    detect_content_segments,
    merge_duplicate_selections,
    select_lecture_frames,
    select_segment_frame,
)


def meta(ts, name, person=0.0, blur=900.0, person_clean=None, sharp=None):
    return FrameMetadata(
        timestamp=ts,
        file_path=Path(name),
        person_area_percent=person,
        blur_score=blur,
        is_person_clean=person <= 8.0 if person_clean is None else person_clean,
        is_sharp=blur >= 50.0 if sharp is None else sharp,
    )


def solid(tmp_path, name, value):
    path = tmp_path / f"{name}.png"
    cv2.imwrite(str(path), np.full((180, 320), value, np.uint8))
    return path


# ---------------------------------------------------------------- change metrics


def test_pixel_difference_identical_is_zero(make_slide):
    a = make_slide("a", seed=1)
    assert compute_pixel_difference(a, a) == pytest.approx(0.0)


def test_pixel_difference_black_vs_white_is_one(tmp_path):
    assert compute_pixel_difference(solid(tmp_path, "k", 0), solid(tmp_path, "w", 255)) == pytest.approx(1.0)


def test_pixel_difference_is_mean_absolute_difference(tmp_path):
    # Uniform 100 vs 151 grey: every pixel differs by 51 = 0.2 * 255
    assert compute_pixel_difference(solid(tmp_path, "a", 100), solid(tmp_path, "b", 151)) == pytest.approx(0.2)


def test_pixel_difference_unreadable_counts_as_full_change(tmp_path, make_slide):
    assert compute_pixel_difference(make_slide("a", seed=1), tmp_path / "missing.png") == 1.0


def test_ssim_identical_is_zero_and_different_is_high(make_slide):
    a, b = make_slide("a", seed=1), make_slide("b", seed=2)
    assert compute_ssim_difference(a, a) == pytest.approx(0.0, abs=1e-6)
    assert compute_ssim_difference(a, b) > 0.15


def test_ssim_ignores_uniform_brightness_shift_better_than_pixel(tmp_path, make_slide):
    a = make_slide("a", seed=1)
    darker = tmp_path / "dark.jpg"
    cv2.imwrite(str(darker), (cv2.imread(str(a)).astype(np.int16) - 60).clip(0, 255).astype(np.uint8))
    assert compute_ssim_difference(a, darker) < compute_pixel_difference(a, darker)


# ---------------------------------------------------------------- segmentation


def test_segments_split_on_large_change(make_slide):
    a1, a2, b1, b2 = (make_slide("a1", 1), make_slide("a2", 1), make_slide("b1", 2), make_slide("b2", 2))
    frames = [FrameMetadata(i * 3.0, p) for i, p in enumerate([a1, a2, b1, b2])]
    segments = detect_content_segments(frames, change_threshold=0.01, show_progress=False)
    assert [[f.file_path for f in s] for s in segments] == [[a1, a2], [b1, b2]]


def test_threshold_above_every_change_gives_one_segment(make_slide):
    frames = [FrameMetadata(i * 3.0, make_slide(f"f{i}", seed=i)) for i in range(3)]
    assert len(detect_content_segments(frames, change_threshold=1.0, show_progress=False)) == 1


def test_empty_input_gives_no_segments():
    assert detect_content_segments([], show_progress=False) == []


# ---------------------------------------------------------------- selection within a segment


def test_latest_clean_frame_is_chosen():
    seg = [meta(0, "a"), meta(3, "b"), meta(6, "c", person=30.0)]
    pick = select_segment_frame(seg, segment_id=1)
    assert (pick.file_path, pick.status) == (Path("b"), "clean")


def test_fallback_prefers_sharp_blocked_frame_over_blurry_unblocked_frame():
    # Regression test for #1
    seg = [
        meta(0, "fade", person=0.0, blur=25.0),
        meta(3, "left", person=20.0, blur=900.0),
        meta(6, "centre", person=35.0, blur=950.0),
    ]
    pick = select_segment_frame(seg, segment_id=1)
    assert (pick.file_path, pick.status) == (Path("left"), "partial")


def test_fallback_all_blurry_picks_least_blocked():
    seg = [meta(0, "a", person=10.0, blur=30.0), meta(3, "b", person=0.0, blur=20.0)]
    assert select_segment_frame(seg, segment_id=1).file_path == Path("b")


def test_fallback_ties_on_coverage_go_to_sharpest():
    seg = [meta(0, "a", person=20.0, blur=600.0), meta(3, "b", person=20.0, blur=900.0)]
    assert select_segment_frame(seg, segment_id=1).file_path == Path("b")


def test_selected_frame_records_segment_span():
    pick = select_segment_frame([meta(3, "a"), meta(6, "b"), meta(9, "c")], segment_id=4)
    assert (pick.segment_id, pick.segment_start_ts, pick.segment_end_ts) == (4, 3, 9)


# ---------------------------------------------------------------- metadata


def test_build_frame_metadata_uses_real_coverage_for_passed_frames(make_slide):
    # Regression test for #1: a passed frame keeps its 6.5% instead of 0
    sharp, blurry = make_slide("sharp", seed=1), make_slide("blurry", seed=1, blur_sigma=4.0)
    metas = build_frame_metadata([(0.0, sharp), (3.0, blurry)], {sharp: 6.5}, person_threshold=8.0, blur_threshold=50.0)
    assert metas[0].person_area_percent == 6.5
    assert metas[0].is_clean
    assert metas[1].person_area_percent == 0.0
    assert not metas[1].is_sharp


def test_build_frame_metadata_threshold_is_inclusive(make_slide):
    p = make_slide("p", seed=1)
    assert build_frame_metadata([(0.0, p)], {p: 8.0}, 8.0, 50.0)[0].is_person_clean
    assert not build_frame_metadata([(0.0, p)], {p: 8.01}, 8.0, 50.0)[0].is_person_clean


# ---------------------------------------------------------------- duplicate merging


def selected(path, ts, status="clean", person=0.0, blur=500.0, seg=1):
    return SelectedFrame(ts, path, status, person, blur, seg, ts, ts + 3)


def test_consecutive_duplicates_merge_but_later_repeat_stays(make_slide):
    # Regression test for #2. A -> A -> B -> A gives A, B, A (non-consecutive repeats are #12)
    a1, a2, b, a3 = make_slide("a1", 1), make_slide("a2", 1), make_slide("b", 2), make_slide("a3", 1)
    picks = [
        selected(a1, 0, "partial", person=30.0, seg=1),
        selected(a2, 6, "clean", seg=2),
        selected(b, 12, seg=3),
        selected(a3, 18, seg=4),
    ]
    out = merge_duplicate_selections(picks)
    assert [f.file_path for f in out] == [a2, b, a3]
    assert [f.segment_id for f in out] == [1, 2, 3]
    assert (out[0].segment_start_ts, out[0].segment_end_ts) == (0, 9)


def test_merge_keeps_last_clean_member(make_slide):
    a1, a2, a3 = make_slide("a1", 1), make_slide("a2", 1), make_slide("a3", 1)
    out = merge_duplicate_selections([selected(a1, 0), selected(a2, 3), selected(a3, 6, "partial", person=20.0)])
    assert len(out) == 1 and out[0].file_path == a2


def test_merge_all_partial_keeps_least_blocked(make_slide):
    a1, a2 = make_slide("a1", 1), make_slide("a2", 1)
    out = merge_duplicate_selections([selected(a1, 0, "partial", person=30.0), selected(a2, 3, "partial", person=12.0)])
    assert out[0].file_path == a2 and out[0].status == "partial"


def test_hash_distance_controls_merging(make_slide):
    a = make_slide("a", 1)
    a_blur = make_slide("a_blur", 1, blur_sigma=1.5)
    loose = merge_duplicate_selections([selected(a, 0), selected(a_blur, 3)], max_hash_distance=64)
    strict = merge_duplicate_selections([selected(a, 0), selected(a_blur, 3)], max_hash_distance=-1)
    assert len(loose) == 1 and len(strict) == 2


def test_merge_empty():
    assert merge_duplicate_selections([]) == []


# ---------------------------------------------------------------- end to end (without YOLO)


def test_select_lecture_frames_end_to_end(make_slide):
    paths = [make_slide("a1", 1), make_slide("a2", 1), make_slide("b1", 2), make_slide("b2", 2)]
    frames = build_frame_metadata([(i * 3.0, p) for i, p in enumerate(paths)], {}, 8.0, 50.0)
    out = select_lecture_frames(frames, change_threshold=0.01, show_progress=False)
    assert [f.file_path for f in out] == [paths[1], paths[3]]
    assert all(f.status == "clean" for f in out)


def test_select_lecture_frames_merges_one_slide_split_into_two_segments(tmp_path, make_slide):
    # A brightness dip (like a lecturer walking past) splits one slide into two segments;
    # the perceptual hash ignores brightness, so the two picks merge back into one page.
    a1, a3 = make_slide("a1", 1), make_slide("a3", 1)
    a2 = tmp_path / "a2_dark.jpg"
    cv2.imwrite(str(a2), (cv2.imread(str(a1)).astype(np.int16) - 120).clip(0, 255).astype(np.uint8))
    frames = build_frame_metadata([(0.0, a1), (3.0, a2), (6.0, a3)], {}, 8.0, 50.0)
    assert len(detect_content_segments(frames, change_threshold=0.15, show_progress=False)) >= 2
    out = select_lecture_frames(frames, change_threshold=0.15, show_progress=False)
    assert len(out) == 1
    assert (out[0].segment_start_ts, out[0].segment_end_ts) == (0.0, 6.0)


# Adapted from PR #18 by @MeetSahu11


def test_ssim_unreadable_counts_as_full_change(tmp_path):
    missing = tmp_path / "missing.png"
    assert compute_ssim_difference(missing, missing) == 1.0


def test_segmentation_logic_with_mocked_change_scores(tmp_path, monkeypatch):
    frames = [FrameMetadata(t, tmp_path / f"f{t}.png") for t in (1.0, 2.0, 3.0)]
    scores = iter([0.05, 0.50])
    monkeypatch.setattr("lectureframes.selector.compute_pixel_difference", lambda a, b: next(scores))
    segments = detect_content_segments(frames, change_threshold=0.15, method="pixel", show_progress=False)
    assert [[f.timestamp for f in s] for s in segments] == [[1.0, 2.0], [3.0]]
