"""Draft a label file for a lecture so you only have to correct it, not write it.

Usage:
    python -m eval.suggest_labels "https://www.youtube.com/watch?v=VIDEO_ID"
    python -m eval.suggest_labels path/to/lecture.mp4 --type whiteboard

What it does:
1. Downloads the video (or uses a local file) and samples a frame every --interval seconds.
2. Marks a slide boundary wherever the change score between samples exceeds
   --threshold (default 0.05). This is far lower than the pipeline's 0.15 on
   purpose: deleting a wrong boundary is quicker than finding a missing one, and
   slides with little content on a plain background can differ by under 0.1.
3. Writes eval/labels/<video_id>.json with status "draft".
4. Writes a contact sheet to eval/review/<video_id>.jpg showing every suggested
   slide with its time range, plus a list of weaker changes worth checking.

Then open the video and the contact sheet side by side, fix the intervals,
add "ignore" spans if needed, and set "status" to "reviewed".
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from eval.labels import LECTURE_TYPES, youtube_id
from lectureframes.extractor import extract_frames
from lectureframes.selector import compute_pixel_difference

EVAL_DIR = Path(__file__).resolve().parent
THUMB_W, THUMB_H, COLS, BAR_H = 320, 180, 4, 26


@dataclass
class Suggestion:
    start: float
    end: float
    change_in: float          # change score at the boundary that opened this slide (0 for the first)
    frame: Path               # last sample inside the slide, for the contact sheet


def mmss(t: float) -> str:
    t = max(0.0, t)
    m, s = divmod(t, 60)
    h, m = divmod(int(m), 60)
    sec = f"{s:04.1f}" if s % 1 else f"{int(s):02d}"
    return f"{h:02d}:{m:02d}:{sec}" if h else f"{m:02d}:{sec}"


def video_duration(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or fps != fps:
            fps = 30.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        cap.release()
    return math.floor(frames / fps * 10) / 10 if frames > 0 else 0.0


def suggest_intervals(
    frames: Sequence[Tuple[float, Path]],
    diffs: Sequence[float],
    duration: float,
    threshold: float,
    min_length: float,
) -> List[Suggestion]:
    """Turn sampled frames and consecutive change scores into slide intervals.

    diffs[i] is the change between frames[i] and frames[i + 1]. A boundary is placed at
    frames[i + 1] when diffs[i] > threshold. Slides shorter than min_length (usually
    transition frames) are merged into the slide before them.
    """
    if not frames:
        return []
    starts = [(frames[0][0], 0.0, 0)]
    for i, d in enumerate(diffs):
        if d > threshold:
            starts.append((frames[i + 1][0], d, i + 1))

    out: List[Suggestion] = []
    for k, (start, change, first_idx) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else duration
        last_idx = (starts[k + 1][2] - 1) if k + 1 < len(starts) else len(frames) - 1
        out.append(Suggestion(start, end, change, frames[last_idx][1]))

    merged: List[Suggestion] = []
    for s in out:
        if merged and s.end - s.start < min_length:
            merged[-1].end = s.end
        else:
            merged.append(s)
    return merged


def weak_changes(frames, diffs, threshold) -> List[Tuple[float, float]]:
    """Changes between half the threshold and the threshold: possible missed boundaries."""
    return [(frames[i + 1][0], d) for i, d in enumerate(diffs) if threshold / 2 < d <= threshold]


def contact_sheet(suggestions: Sequence[Suggestion], out_path: Path) -> None:
    rows = max(1, math.ceil(len(suggestions) / COLS))
    sheet = np.full((rows * (THUMB_H + BAR_H), COLS * THUMB_W, 3), 255, np.uint8)
    for n, s in enumerate(suggestions):
        img = cv2.imread(str(s.frame))
        if img is None:
            continue
        thumb = cv2.resize(img, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)
        r, c = divmod(n, COLS)
        y, x = r * (THUMB_H + BAR_H), c * THUMB_W
        sheet[y : y + THUMB_H, x : x + THUMB_W] = thumb
        label = f"#{n + 1}  {mmss(s.start)} - {mmss(s.end)}"
        cv2.putText(sheet, label, (x + 6, y + THUMB_H + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.rectangle(sheet, (x, y), (x + THUMB_W - 1, y + THUMB_H - 1), (200, 200, 200), 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def build_label_json(
    video_id: str, url: str, title: str, duration: float, lecture_type: str, suggestions: Sequence[Suggestion]
) -> dict:
    return {
        "_help": "Draft from eval.suggest_labels. Check every interval against the video and the contact sheet in eval/review/, then set status to \"reviewed\". See eval/README.md.",
        "video_id": video_id,
        "url": url,
        "title": title,
        "duration": duration,
        "lecture_type": lecture_type,
        "status": "draft",
        "labeller": "",
        "notes": "",
        "slides": [
            {
                "start": mmss(s.start),
                "end": mmss(s.end),
                "note": f"suggested #{n + 1}" + (f", change {s.change_in:.2f}" if n else ""),
            }
            for n, s in enumerate(suggestions)
        ],
        "ignore": [],
    }


def resolve_source(source: str, workdir: Path) -> Tuple[Path, str, str, str]:
    """Return (video_path, video_id, url, title) for a URL or a local file."""
    local = Path(source)
    if local.exists():
        return local, local.stem, str(local), local.stem

    vid = youtube_id(source)
    if not vid:
        raise SystemExit(f"Not a local file or a recognisable YouTube URL: {source}")
    from lectureframes.downloader import download_video  # imported here so local files need no yt-dlp

    print(f"Downloading {source} ...")
    result = download_video(url=source, output_dir=workdir)
    return result.file_path, vid, source, result.title


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Draft a slide-label file for a lecture video.")
    ap.add_argument("source", help="YouTube URL or local video file")
    ap.add_argument("--type", dest="lecture_type", choices=LECTURE_TYPES, default="slides")
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between samples (default 1.0)")
    ap.add_argument("--threshold", type=float, default=0.05, help="change score for a suggested boundary (default 0.05)")
    ap.add_argument("--min-length", type=float, default=2.0, help="merge suggested slides shorter than this (s)")
    ap.add_argument("--labels-dir", type=Path, default=EVAL_DIR / "labels")
    ap.add_argument("--review-dir", type=Path, default=EVAL_DIR / "review")
    ap.add_argument("--force", action="store_true", help="overwrite an existing label file")
    args = ap.parse_args(argv)

    workdir = Path(tempfile.mkdtemp(prefix="lf_labels_"))
    try:
        video, vid, url, title = resolve_source(args.source, workdir)
        out_json = args.labels_dir / f"{vid}.json"
        if out_json.exists() and not args.force:
            print(f"{out_json} already exists. Use --force to overwrite it.", file=sys.stderr)
            return 1

        duration = video_duration(video)
        frames = extract_frames(video, args.interval, workdir / "frames", show_progress=True)
        if not frames:
            print("No frames could be read from the video.", file=sys.stderr)
            return 1
        diffs = [compute_pixel_difference(a[1], b[1]) for a, b in zip(frames, frames[1:])]
        suggestions = suggest_intervals(frames, diffs, duration, args.threshold, args.min_length)

        args.labels_dir.mkdir(parents=True, exist_ok=True)
        data = build_label_json(vid, url, title, duration, args.lecture_type, suggestions)
        out_json.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        sheet = args.review_dir / f"{vid}.jpg"
        contact_sheet(suggestions, sheet)

        print(f"\n{len(suggestions)} suggested slides in {mmss(duration)} of video:")
        for n, s in enumerate(suggestions, 1):
            print(f"  #{n:<3} {mmss(s.start):>9} - {mmss(s.end):<9}" + (f"  (change {s.change_in:.2f})" if n > 1 else ""))
        weak = weak_changes(frames, diffs, args.threshold)
        if weak:
            print("\nWeaker changes that might also be slide boundaries:")
            for t, d in weak:
                print(f"  {mmss(t):>9}  change {d:.2f}")
        print(f"\nDraft labels:  {out_json}\nContact sheet: {sheet}")
        print('Next: check each interval against the video, fix it, then set "status": "reviewed".')
        return 0
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
