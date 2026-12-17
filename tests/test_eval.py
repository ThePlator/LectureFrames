"""Tests for the evaluation tools: label loading, scoring and label suggestion."""

import json
from pathlib import Path

import cv2
import pytest

from eval import metrics
from eval.labels import Interval, LabelError, LectureLabels, load_all, load_labels, parse_time, youtube_id
from eval.suggest_labels import main as suggest_main
from eval.suggest_labels import suggest_intervals
from tests.conftest import render_slide

TEMPLATE = Path(__file__).resolve().parent.parent / "eval" / "labels" / "TEMPLATE.json"


def write_labels(tmp_path, name="AAAAAAAAAAA", **overrides):
    data = {
        "video_id": "AAAAAAAAAAA",
        "url": "https://youtu.be/AAAAAAAAAAA",
        "duration": 100,
        "lecture_type": "slides",
        "status": "reviewed",
        "slides": [{"start": 0, "end": 30}, {"start": 30, "end": 60}, {"start": 70, "end": 100}],
        "ignore": [{"start": 60, "end": 70}],
    }
    data.update(overrides)
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(data))
    return path


def labels_of(*slides, ignore=(), duration=100.0):
    return LectureLabels(
        "AAAAAAAAAAA", "", "", duration, "slides", "reviewed",
        [Interval(a, b) for a, b in slides], [Interval(a, b) for a, b in ignore],
    )


# ---------------------------------------------------------------- labels


@pytest.mark.parametrize(
    "value,expected",
    [(75, 75.0), (75.5, 75.5), ("01:15", 75.0), ("01:15.5", 75.5), ("1:02:05", 3725.0), ("00:00", 0.0)],
)
def test_parse_time(value, expected):
    assert parse_time(value) == pytest.approx(expected)


@pytest.mark.parametrize("value", ["1.2.3", "abc", "", None, True, "75"])
def test_parse_time_rejects_bad_values(value):
    with pytest.raises(LabelError):
        parse_time(value)


def test_template_is_valid():
    lab = load_labels(TEMPLATE)
    assert lab.duration == 750.0 and len(lab.slides) == 4 and lab.status == "draft"


def test_load_valid_file(tmp_path):
    lab = load_labels(write_labels(tmp_path))
    assert [(s.start, s.end) for s in lab.slides] == [(0, 30), (30, 60), (70, 100)]
    assert lab.slide_at(29.9) == 0 and lab.slide_at(30) == 1 and lab.slide_at(65) is None
    assert lab.is_ignored(65) and not lab.is_ignored(70)


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"slides": [{"start": 0, "end": 40}, {"start": 30, "end": 60}]}, "overlap"),
        ({"slides": [{"start": 10, "end": 10}]}, "start < end"),
        ({"slides": [{"start": 0, "end": 120}]}, "after the video duration"),
        ({"slides": []}, "empty"),
        ({"lecture_type": "podcast"}, "lecture_type"),
        ({"status": "done"}, "status"),
        ({"ignore": [{"start": 25, "end": 35}]}, "overlaps slide"),
        ({"slides": [{"start": 0}]}, "'start' and 'end'"),
    ],
)
def test_invalid_files_name_the_problem(tmp_path, overrides, message):
    with pytest.raises(LabelError, match=message):
        load_labels(write_labels(tmp_path, **overrides))


def test_missing_field(tmp_path):
    path = tmp_path / "x.json"
    path.write_text(json.dumps({"video_id": "x"}))
    with pytest.raises(LabelError, match="missing required field"):
        load_labels(path)


def test_load_all_skips_template_and_drafts(tmp_path):
    write_labels(tmp_path, name="reviewed")
    write_labels(tmp_path, name="draft", status="draft")
    (tmp_path / "TEMPLATE.json").write_text(TEMPLATE.read_text())
    assert [lab.path.stem for lab in load_all(tmp_path)] == ["reviewed"]
    assert len(load_all(tmp_path, reviewed_only=False)) == 2


@pytest.mark.parametrize(
    "url,vid",
    [
        ("https://www.youtube.com/watch?v=KyGMB6jsNng", "KyGMB6jsNng"),
        ("https://youtu.be/KyGMB6jsNng?t=5", "KyGMB6jsNng"),
        ("https://www.youtube.com/watch?list=x&v=KyGMB6jsNng", "KyGMB6jsNng"),
        ("https://example.com/video", None),
    ],
)
def test_youtube_id(url, vid):
    assert youtube_id(url) == vid


# ---------------------------------------------------------------- metrics


def test_worked_example_from_issue_3():
    # 12 slides; 14 picks = 11 correct + 2 duplicates + 1 outside any slide
    lab = labels_of(*[(i * 10, i * 10 + 8) for i in range(12)], duration=200)
    picks = [i * 10 + 1 for i in range(11)] + [2, 12] + [9]   # 9 falls in the gap 8-10
    s = metrics.score_picks(picks, lab)
    assert (s.n_picks, s.n_correct, s.n_found, s.n_true) == (14, 11, 11, 12)
    assert (s.n_duplicates, s.n_no_slide) == (2, 1)
    assert s.precision == pytest.approx(11 / 14)
    assert s.recall == pytest.approx(11 / 12)
    assert s.f1 == pytest.approx(2 * (11 / 14) * (11 / 12) / (11 / 14 + 11 / 12))
    assert s.missed_slides == [11]


def test_ignored_picks_are_not_counted():
    s = metrics.score_picks([5, 65, 75], labels_of((0, 30), (70, 100), ignore=[(60, 70)]))
    assert (s.n_picks, s.n_correct, s.n_ignored) == (2, 2, 1)
    assert s.precision == 1.0 and s.recall == 1.0


def test_interval_end_is_exclusive():
    s = metrics.score_picks([30.0], labels_of((0, 30), (30, 60)))
    assert s.pick_kinds == ["correct"] and s.missed_slides == [0]


def test_pick_order_does_not_matter():
    lab = labels_of((0, 30), (30, 60))
    assert metrics.score_picks([40, 5, 10], lab).pick_kinds == metrics.score_picks([5, 10, 40], lab).pick_kinds


def test_no_picks():
    s = metrics.score_picks([], labels_of((0, 30)))
    assert (s.precision, s.recall, s.f1) == (0.0, 0.0, 0.0)


def test_micro_and_macro():
    a = metrics.score_picks([5], labels_of((0, 30), (30, 60)))        # P=1, R=0.5
    b = metrics.score_picks([5, 6], labels_of((0, 30)))               # P=0.5, R=1
    micro = metrics.micro_total([a, b])
    assert (micro.n_picks, micro.n_correct, micro.n_true, micro.n_found) == (3, 2, 3, 2)
    assert metrics.macro_f1([a, b]) == pytest.approx((a.f1 + b.f1) / 2)
    assert metrics.macro_f1([]) == 0.0


# ---------------------------------------------------------------- suggestions


def test_suggest_intervals_boundaries_and_short_merge():
    frames = [(float(t), Path(f"f{t}.jpg")) for t in range(8)]
    #  change after t: 0   1    2    3    4    5    6
    diffs =           [0.0, 0.0, 0.5, 0.0, 0.3, 0.3, 0.0]
    out = suggest_intervals(frames, diffs, duration=8.0, threshold=0.05, min_length=1.5)
    # boundaries at t=3, t=5, t=6; the 1-second slide 5-6 merges into 3-5
    assert [(s.start, s.end) for s in out] == [(0.0, 3.0), (3.0, 6.0), (6.0, 8.0)]
    assert out[0].frame == Path("f2.jpg") and out[1].change_in == 0.5


def test_suggest_labels_end_to_end_on_local_video(tmp_path):
    video = tmp_path / "lecture.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 360))
    if not writer.isOpened():
        pytest.skip("OpenCV build cannot write MJPG video")
    for seed, seconds in [(1, 6), (2, 5), (3, 7)]:           # three slides: 0-6, 6-11, 11-18
        frame = render_slide(seed)
        for _ in range(seconds * 10):
            writer.write(frame)
    writer.release()

    code = suggest_main([str(video), "--labels-dir", str(tmp_path / "labels"), "--review-dir", str(tmp_path / "review")])
    assert code == 0
    lab = load_labels(tmp_path / "labels" / "lecture.json")
    assert lab.status == "draft" and lab.duration == pytest.approx(18.0)
    assert [(s.start, s.end) for s in lab.slides] == [(0, 6), (6, 11), (11, 18)]
    assert (tmp_path / "review" / "lecture.jpg").exists()

    # refuses to overwrite without --force
    assert suggest_main([str(video), "--labels-dir", str(tmp_path / "labels"), "--review-dir", str(tmp_path / "review")]) == 1
