"""Tests for eval.run_eval: cached features must reproduce the real pipeline's picks."""

import json

import cv2
import pytest

from eval import run_eval
from eval.labels import load_labels
from eval.run_eval import Params, compute_features, evaluate, load_or_compute, no_coverage, parse_grid, pick_timestamps
from lectureframes.extractor import extract_frames
from lectureframes.selector import build_frame_metadata, select_lecture_frames
from tests.conftest import render_slide

SLIDES = [(1, 6), (2, 5), (3, 7)]   # (seed, seconds): slides at 0-6, 6-11, 11-18


@pytest.fixture
def lecture(tmp_path):
    """A generated 18 s, 3-slide video plus a reviewed label file pointing at it."""
    video = tmp_path / "lecture.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 360))
    if not writer.isOpened():
        pytest.skip("OpenCV build cannot write MJPG video")
    for seed, seconds in SLIDES:
        frame = render_slide(seed)
        for _ in range(seconds * 10):
            writer.write(frame)
    writer.release()

    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    (labels_dir / "lecture.json").write_text(json.dumps({
        "video_id": "lecture", "url": str(video), "duration": 18, "lecture_type": "slides",
        "status": "reviewed",
        "slides": [{"start": 0, "end": 6}, {"start": 6, "end": 11}, {"start": 11, "end": 18}],
    }))
    return video, labels_dir


def run(capsys, labels_dir, tmp_path, *extra, coverage_fn=no_coverage):
    code = run_eval.main(
        ["--labels-dir", str(labels_dir), "--cache-dir", str(tmp_path / "cache"), "--interval", "1", *extra],
        coverage_fn=coverage_fn,
    )
    return code, capsys.readouterr().out


@pytest.mark.parametrize("method,change", [("pixel", 0.05), ("pixel", 0.15), ("ssim", 0.2), ("ssim", 0.5)])
def test_cached_features_reproduce_real_pipeline(lecture, tmp_path, method, change):
    video, labels_dir = lecture
    labels = load_labels(labels_dir / "lecture.json")
    feats = compute_features(labels, 1.0, no_coverage, "none")

    frames = extract_frames(video, 1.0, tmp_path / "frames", show_progress=False)
    metas = build_frame_metadata(frames, {}, person_threshold=8.0, blur_threshold=50.0)
    real = [f.timestamp for f in select_lecture_frames(metas, change_threshold=change, method=method, show_progress=False)]

    assert pick_timestamps(feats, Params(change=change, method=method)) == real


def test_end_to_end_with_tuned_threshold_finds_every_slide(lecture, tmp_path, capsys):
    _, labels_dir = lecture
    code, out = run(capsys, labels_dir, tmp_path, "--change", "0.05")
    assert code == 0
    assert "lecture" in out and "1.000   1.000   1.000" in out


def test_default_threshold_merges_sparse_slides(lecture, tmp_path, capsys):
    # These text-on-white slides differ by ~0.07, under the default 0.15: they collapse into one pick.
    _, labels_dir = lecture
    _, out = run(capsys, labels_dir, tmp_path)
    assert "Missed slides:" in out
    labels = load_labels(labels_dir / "lecture.json")
    feats = load_or_compute(labels, 1.0, tmp_path / "cache", no_coverage, "none")
    score = evaluate([(labels, feats)], Params())[0].score
    assert score.n_picks == 1 and score.recall == pytest.approx(1 / 3)


def test_features_are_cached(lecture, tmp_path, capsys, monkeypatch):
    _, labels_dir = lecture
    calls = []
    real = run_eval.compute_features
    monkeypatch.setattr(run_eval, "compute_features", lambda *a, **k: calls.append(1) or real(*a, **k))
    run(capsys, labels_dir, tmp_path)
    run(capsys, labels_dir, tmp_path, "--change", "0.05")
    assert len(calls) == 1
    run(capsys, labels_dir, tmp_path, "--refresh")
    assert len(calls) == 2


def test_person_coverage_changes_the_pick(lecture, tmp_path, capsys):
    # A person blocks the last 3 seconds of slide 1, so its latest clean frame is at 2 s, not 5 s.
    _, labels_dir = lecture

    def coverage(frames):
        return {p: (30.0 if 3 <= t < 6 else 0.0) for t, p in frames}

    labels = load_labels(labels_dir / "lecture.json")
    feats = load_or_compute(labels, 1.0, tmp_path / "cache", coverage, "fake")
    assert pick_timestamps(feats, Params(change=0.05)) == [2.0, 10.0, 17.0]
    assert pick_timestamps(feats, Params(change=0.05, person=50.0)) == [5.0, 10.0, 17.0]


def test_grid_search_ranks_and_marks_defaults(lecture, tmp_path, capsys):
    _, labels_dir = lecture
    code, out = run(capsys, labels_dir, tmp_path, "--grid", "change=0.05,0.15 person=8 blur=50 method=pixel")
    assert code == 0
    assert "2 combinations" in out
    rows = [line for line in out.splitlines() if line.strip()[:1].isdigit()]
    assert "change=0.05" in rows[0] and "change=0.15" in rows[1] and "current defaults" in rows[1]


def test_parse_grid():
    g = parse_grid("change=0.1,0.2 method=ssim hash_distance=3,5")
    assert g["change"] == [0.1, 0.2] and g["method"] == ["ssim"] and g["hash_distance"] == [3, 5]
    assert g["person"] == [5.0, 8.0, 12.0, 20.0]   # untouched keys keep the default grid
    with pytest.raises(SystemExit):
        parse_grid("speed=fast")


def test_no_reviewed_labels(tmp_path, capsys):
    (tmp_path / "labels").mkdir()
    code, _ = run(capsys, tmp_path / "labels", tmp_path)
    assert code == 1


def test_json_output(lecture, tmp_path, capsys):
    _, labels_dir = lecture
    out_file = tmp_path / "results.json"
    run(capsys, labels_dir, tmp_path, "--change", "0.05", "--json", str(out_file))
    data = json.loads(out_file.read_text())
    assert data["params"]["change"] == 0.05
    assert data["lectures"][0]["f1"] == 1.0 and data["lectures"][0]["picks"] == [5.0, 10.0, 17.0]
