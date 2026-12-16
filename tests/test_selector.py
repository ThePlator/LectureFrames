
from PIL import Image, ImageDraw

from lectureframes.selector import (
    FrameMetadata,
    SelectedFrame,
    build_frame_metadata,
    select_segment_frame,
    compute_pixel_difference,
    compute_ssim_difference,
    detect_content_segments,
    merge_duplicate_selections,
)


def test_build_frame_metadata_uses_person_coverage(tmp_path, monkeypatch):
    frame = tmp_path / "frame.png"
    frame.touch()

    monkeypatch.setattr(
        "lectureframes.selector.compute_blur_score",
        lambda path: 150.0,
    )

    result = build_frame_metadata(
        frames=[(1.0, frame)],
        person_coverage={frame: 10.0},
        person_threshold=20.0,
        blur_threshold=100.0,
    )

    assert len(result) == 1
    assert result[0].person_area_percent == 10.0
    assert result[0].is_person_clean is True
    assert result[0].is_sharp is True
    assert result[0].is_clean is True


def test_select_segment_frame_chooses_last_clean_frame(tmp_path):
    frames = [
        FrameMetadata(1.0, tmp_path / "frame1.png", 5.0, 100.0, True, True),
        FrameMetadata(2.0, tmp_path / "frame2.png", 5.0, 120.0, True, True),
        FrameMetadata(3.0, tmp_path / "frame3.png", 5.0, 140.0, True, True),
    ]

    selected = select_segment_frame(frames, segment_id=1)

    assert selected.file_path == frames[2].file_path
    assert selected.timestamp == 3.0
    assert selected.status == "clean"


def test_select_segment_frame_uses_partial_fallback(tmp_path):
    frames = [
        FrameMetadata(1.0, tmp_path / "frame1.png", 40.0, 100.0, False, True),
        FrameMetadata(2.0, tmp_path / "frame2.png", 20.0, 120.0, False, True),
        FrameMetadata(3.0, tmp_path / "frame3.png", 30.0, 200.0, False, False),
    ]

    selected = select_segment_frame(frames, segment_id=1)

    assert selected.file_path == frames[1].file_path
    assert selected.status == "partial"


def test_compute_pixel_difference_identical_images(tmp_path):
    image = Image.new("RGB", (100, 100), "white")
    frame1 = tmp_path / "frame1.png"
    frame2 = tmp_path / "frame2.png"
    image.save(frame1)
    image.save(frame2)

    assert compute_pixel_difference(frame1, frame2) == 0.0


def test_compute_pixel_difference_different_images(tmp_path):
    image1 = Image.new("RGB", (100, 100), "black")
    image2 = Image.new("RGB", (100, 100), "white")
    frame1 = tmp_path / "frame1.png"
    frame2 = tmp_path / "frame2.png"
    image1.save(frame1)
    image2.save(frame2)

    assert compute_pixel_difference(frame1, frame2) > 0.9


def test_compute_ssim_difference_identical_images(tmp_path):
    image = Image.new("RGB", (100, 100), "white")
    frame1 = tmp_path / "frame1.png"
    frame2 = tmp_path / "frame2.png"
    image.save(frame1)
    image.save(frame2)

    assert compute_ssim_difference(frame1, frame2) == 0.0


def test_compute_ssim_difference_invalid_path(tmp_path):
    missing = tmp_path / "missing.png"

    assert compute_ssim_difference(missing, missing) == 1.0


def test_detect_content_segments_splits_on_change(tmp_path, monkeypatch):
    frames = [
        FrameMetadata(1.0, tmp_path / "frame1.png"),
        FrameMetadata(2.0, tmp_path / "frame2.png"),
        FrameMetadata(3.0, tmp_path / "frame3.png"),
    ]

    differences = iter([0.05, 0.50])

    monkeypatch.setattr(
        "lectureframes.selector.compute_pixel_difference",
        lambda path1, path2: next(differences),
    )

    segments = detect_content_segments(
        frames,
        change_threshold=0.15,
        method="pixel",
        show_progress=False,
    )

    assert len(segments) == 2
    assert [len(segment) for segment in segments] == [2, 1]
    assert segments[0][0].timestamp == 1.0
    assert segments[1][0].timestamp == 3.0


def test_merge_duplicate_selections_keeps_last_clean_frame(tmp_path):
    paths = [tmp_path / f"frame{i}.png" for i in range(3)]

    for path in paths:
        Image.new("RGB", (100, 100), "white").save(path)

    selected = [
        SelectedFrame(1.0, paths[0], "clean", 5.0, 100.0, 5, 0.0, 2.0),
        SelectedFrame(2.0, paths[1], "clean", 5.0, 120.0, 6, 2.0, 4.0),
        SelectedFrame(3.0, paths[2], "partial", 10.0, 150.0, 7, 4.0, 6.0),
    ]

    merged = merge_duplicate_selections(selected, max_hash_distance=0)

    assert len(merged) == 1
    assert merged[0].file_path == paths[1]
    assert merged[0].segment_id == 1
    assert merged[0].segment_start_ts == 0.0
    assert merged[0].segment_end_ts == 6.0


def test_merge_duplicate_selections_uses_best_partial_frame(tmp_path):
    paths = [tmp_path / f"partial{i}.png" for i in range(3)]

    for path in paths:
        Image.new("RGB", (100, 100), "white").save(path)

    selected = [
        SelectedFrame(1.0, paths[0], "partial", 20.0, 100.0, 1, 0.0, 2.0),
        SelectedFrame(2.0, paths[1], "partial", 10.0, 120.0, 2, 2.0, 4.0),
        SelectedFrame(3.0, paths[2], "partial", 10.0, 150.0, 3, 4.0, 6.0),
    ]

    merged = merge_duplicate_selections(selected, max_hash_distance=0)

    assert len(merged) == 1
    assert merged[0].file_path == paths[2]


def test_merge_duplicate_selections_keeps_different_images_separate(tmp_path):
    black_path = tmp_path / "black.png"
    white_path = tmp_path / "white.png"

    black = Image.new("RGB", (100, 100), "black")
    white = Image.new("RGB", (100, 100), "white")

    ImageDraw.Draw(black).rectangle((0, 0, 49, 99), fill="white")
    ImageDraw.Draw(white).rectangle((0, 0, 99, 49), fill="black")

    black.save(black_path)
    white.save(white_path)

    selected = [
        SelectedFrame(1.0, black_path, "clean", 5.0, 100.0, 5, 0.0, 2.0),
        SelectedFrame(3.0, white_path, "clean", 5.0, 120.0, 9, 2.0, 4.0),
    ]

    merged = merge_duplicate_selections(selected, max_hash_distance=0)

    assert len(merged) == 2
    assert [frame.segment_id for frame in merged] == [1, 2]


def test_merge_duplicate_selections_returns_empty_for_empty_input():
    assert merge_duplicate_selections([]) == []
