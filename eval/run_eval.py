"""Score LectureFrames against the labelled lectures in eval/labels/.

Usage:
    python -m eval.run_eval                       # current defaults, all reviewed labels
    python -m eval.run_eval --change 0.10 --method ssim
    python -m eval.run_eval --grid                # threshold grid search
    python -m eval.run_eval --video KyGMB6jsNng --show-picks

How it stays fast: the slow, threshold-independent work (download, frame sampling,
YOLO person coverage, sharpness, change scores, perceptual hashes) is computed once
per lecture and cached in eval/cache/<video_id>/. Scoring a new set of thresholds
then only re-runs the selection logic, using the real functions in
lectureframes.selector, so the scores match what the pipeline would pick.
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import imagehash
from PIL import Image

from eval.labels import LectureLabels, load_all
from eval.metrics import Score, macro_f1, micro_total, score_picks
from eval.suggest_labels import mmss
from lectureframes.config import DEFAULT_CONFIG
from lectureframes.extractor import extract_frames
from lectureframes.quality import compute_blur_score
from lectureframes.selector import (
    build_frame_metadata,
    compute_pixel_difference,
    compute_ssim_difference,
    select_lecture_frames,
)

EVAL_DIR = Path(__file__).resolve().parent
CACHE_VERSION = 1

CoverageFn = Callable[[List[tuple]], Dict[Path, float]]


# ---------------------------------------------------------------- parameters


@dataclass(frozen=True)
class Params:
    """The selection thresholds being evaluated."""

    change: float = DEFAULT_CONFIG.content_change_threshold
    person: float = DEFAULT_CONFIG.person_area_threshold
    blur: float = DEFAULT_CONFIG.blur_threshold
    method: str = "pixel"
    hash_distance: int = DEFAULT_CONFIG.duplicate_hash_distance

    def short(self) -> str:
        return (
            f"change={self.change:g} person={self.person:g} blur={self.blur:g} "
            f"method={self.method} hash={self.hash_distance}"
        )


# ---------------------------------------------------------------- features (cached)


@dataclass
class Features:
    """Everything selection needs for one lecture, independent of thresholds."""

    video_id: str
    interval: float
    timestamps: List[float]
    coverage: List[float]
    blur: List[float]
    diff_pixel: List[float]
    diff_ssim: List[float]
    phash: List[str]
    coverage_source: str

    def frame_paths(self) -> List[Path]:
        # Selection only uses paths as identifiers; the images are not needed after caching.
        return [Path(f"{self.video_id}/frame_{i:05d}") for i in range(len(self.timestamps))]


def yolo_coverage(frames: List[tuple]) -> Dict[Path, float]:
    from lectureframes.person_filter import PersonFilter  # imported lazily: loads ultralytics

    pf = PersonFilter(
        model_name=DEFAULT_CONFIG.yolo_model,
        area_threshold=100.0,  # keep every frame; only the coverage values are needed
        batch_size=DEFAULT_CONFIG.batch_size,
    )
    return pf.filter(frames, show_progress=True).coverage


def no_coverage(frames: List[tuple]) -> Dict[Path, float]:
    return {p: 0.0 for _, p in frames}


def obtain_video(labels: LectureLabels, workdir: Path) -> Path:
    local = Path(labels.url)
    if local.exists():
        return local
    from lectureframes.downloader import download_video  # imported lazily: needs yt-dlp

    print(f"  downloading {labels.url}")
    return download_video(url=labels.url, output_dir=workdir).file_path


def compute_features(
    labels: LectureLabels, interval: float, coverage_fn: CoverageFn, coverage_source: str
) -> Features:
    workdir = Path(tempfile.mkdtemp(prefix=f"lf_eval_{labels.video_id}_"))
    try:
        video = obtain_video(labels, workdir)
        frames = extract_frames(video, interval, workdir / "frames", show_progress=True)
        if not frames:
            raise RuntimeError(f"{labels.video_id}: no frames could be read")
        paths = [p for _, p in frames]
        coverage = coverage_fn(frames)
        hashes = []
        for p in paths:
            with Image.open(p) as img:
                hashes.append(str(imagehash.phash(img)))
        return Features(
            video_id=labels.video_id,
            interval=interval,
            timestamps=[t for t, _ in frames],
            coverage=[float(coverage.get(p, 0.0)) for p in paths],
            blur=[compute_blur_score(p) for p in paths],
            diff_pixel=[compute_pixel_difference(a, b) for a, b in zip(paths, paths[1:])],
            diff_ssim=[compute_ssim_difference(a, b) for a, b in zip(paths, paths[1:])],
            phash=hashes,
            coverage_source=coverage_source,
        )
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def cache_path(cache_dir: Path, video_id: str, interval: float, coverage_source: str) -> Path:
    return cache_dir / video_id / f"features_i{interval:g}_{coverage_source}.json"


def load_or_compute(
    labels: LectureLabels,
    interval: float,
    cache_dir: Path,
    coverage_fn: CoverageFn,
    coverage_source: str,
    refresh: bool = False,
) -> Features:
    path = cache_path(cache_dir, labels.video_id, interval, coverage_source)
    if path.exists() and not refresh:
        data = json.loads(path.read_text())
        if data.get("cache_version") == CACHE_VERSION:
            data.pop("cache_version")
            return Features(**data)
    print(f"Computing features for {labels.video_id} (interval {interval:g}s, coverage: {coverage_source})")
    feats = compute_features(labels, interval, coverage_fn, coverage_source)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"cache_version": CACHE_VERSION, **asdict(feats)}))
    return feats


# ---------------------------------------------------------------- selection + scoring


def pick_timestamps(feats: Features, params: Params) -> List[float]:
    """Run the real selection code on cached features and return the picked timestamps."""
    paths = feats.frame_paths()
    blur_by_path = dict(zip(paths, feats.blur))
    metas = build_frame_metadata(
        frames=list(zip(feats.timestamps, paths)),
        person_coverage=dict(zip(paths, feats.coverage)),
        person_threshold=params.person,
        blur_threshold=params.blur,
        blur_fn=blur_by_path.__getitem__,
    )
    selected = select_lecture_frames(
        metas,
        change_threshold=params.change,
        method=params.method,  # type: ignore[arg-type]
        show_progress=False,
        diffs=feats.diff_pixel if params.method == "pixel" else feats.diff_ssim,
        hash_lookup={p: imagehash.hex_to_hash(h) for p, h in zip(paths, feats.phash)},
        max_hash_distance=params.hash_distance,
    )
    return [f.timestamp for f in selected]


@dataclass
class LectureResult:
    labels: LectureLabels
    picks: List[float]
    score: Score


def evaluate(dataset: Sequence[tuple], params: Params) -> List[LectureResult]:
    """dataset: (labels, features) pairs."""
    out = []
    for labels, feats in dataset:
        picks = pick_timestamps(feats, params)
        out.append(LectureResult(labels, picks, score_picks(picks, labels)))
    return out


# ---------------------------------------------------------------- reporting


def report(results: Sequence[LectureResult], params: Params, show_picks: bool = False) -> str:
    lines = [f"Parameters: {params.short()}", ""]
    header = f"{'video':<13}{'type':<11}{'slides':>7}{'picks':>7}{'ok':>5}{'dup':>5}{'none':>6}{'P':>8}{'R':>8}{'F1':>8}"
    lines += [header, "-" * len(header)]
    for r in results:
        s = r.score
        lines.append(
            f"{r.labels.video_id:<13}{r.labels.lecture_type:<11}{s.n_true:>7}{s.n_picks:>7}{s.n_correct:>5}"
            f"{s.n_duplicates:>5}{s.n_no_slide:>6}{s.precision:>8.3f}{s.recall:>8.3f}{s.f1:>8.3f}"
        )
    total = micro_total([r.score for r in results])
    lines.append("-" * len(header))
    lines.append(
        f"{'all (pooled)':<24}{total.n_true:>7}{total.n_picks:>7}{total.n_correct:>5}{total.n_duplicates:>5}"
        f"{total.n_no_slide:>6}{total.precision:>8.3f}{total.recall:>8.3f}{total.f1:>8.3f}"
    )
    lines.append(f"{'mean of per-lecture F1':<70}{macro_f1([r.score for r in results]):>8.3f}")

    missed = [(r, i) for r in results for i in r.score.missed_slides]
    if missed:
        lines += ["", "Missed slides:"]
        for r, i in missed:
            sl = r.labels.slides[i]
            lines.append(f"  {r.labels.video_id}  #{i + 1}  {mmss(sl.start)} - {mmss(sl.end)}" + (f"  ({sl.note})" if sl.note else ""))
    if show_picks:
        lines += ["", "Picks:"]
        for r in results:
            kinds = r.score.pick_kinds
            lines.append(f"  {r.labels.video_id}: " + ", ".join(f"{mmss(t)} {k}" for t, k in zip(sorted(r.picks), kinds)))
    return "\n".join(lines)


def parse_grid(spec: Optional[str]) -> Dict[str, list]:
    """'change=0.1,0.15 person=5,8' -> {'change': [0.1, 0.15], 'person': [5.0, 8.0]}."""
    grid = {
        "change": [0.05, 0.08, 0.10, 0.12, 0.15, 0.18],
        "person": [5.0, 8.0, 12.0, 20.0],
        "blur": [30.0, 50.0, 80.0],
        "method": ["pixel", "ssim"],
    }
    if not spec:
        return grid
    for part in spec.split():
        key, _, values = part.partition("=")
        if key not in ("change", "person", "blur", "method", "hash_distance") or not values:
            raise SystemExit(f"Bad --grid entry {part!r}: use e.g. change=0.1,0.15 person=5,8 method=pixel,ssim")
        conv = str if key == "method" else (int if key == "hash_distance" else float)
        grid[key] = [conv(v) for v in values.split(",")]
    return grid


def grid_search(dataset, grid: Dict[str, list], top: int) -> str:
    keys = list(grid)
    rows = []
    for combo in itertools.product(*(grid[k] for k in keys)):
        params = Params(**dict(zip(keys, combo)))
        scores = [r.score for r in evaluate(dataset, params)]
        total = micro_total(scores)
        rows.append((macro_f1(scores), total.f1, total.precision, total.recall, params))
    rows.sort(key=lambda r: (r[0], r[1]), reverse=True)

    default = Params()
    default_rank = next((i for i, r in enumerate(rows, 1) if r[4] == default), None)
    n = len(dataset)
    lines = [f"Grid search: {len(rows)} combinations over {n} lecture{'s' if n != 1 else ''}, ranked by mean per-lecture F1", ""]
    lines.append(f"{'rank':>4}  {'mean F1':>8}{'pooled F1':>10}{'P':>8}{'R':>8}  parameters")
    for rank, (mf1, f1, p, r, params) in enumerate(rows[:top], 1):
        mark = "  <- current defaults" if params == default else ""
        lines.append(f"{rank:>4}  {mf1:>8.3f}{f1:>10.3f}{p:>8.3f}{r:>8.3f}  {params.short()}{mark}")
    if default_rank and default_rank > top:
        mf1, f1, p, r, params = rows[default_rank - 1]
        lines.append(f"{default_rank:>4}  {mf1:>8.3f}{f1:>10.3f}{p:>8.3f}{r:>8.3f}  {params.short()}  <- current defaults")
    elif default_rank is None:
        lines.append("(current defaults are not in this grid)")
    lines += ["", "With fewer than ~8 labelled lectures, treat small differences as noise."]
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI


def main(argv: Optional[List[str]] = None, coverage_fn: Optional[CoverageFn] = None) -> int:
    ap = argparse.ArgumentParser(description="Score LectureFrames against labelled lectures.")
    ap.add_argument("--labels-dir", type=Path, default=EVAL_DIR / "labels")
    ap.add_argument("--cache-dir", type=Path, default=EVAL_DIR / "cache")
    ap.add_argument("--video", nargs="*", help="only these video ids")
    ap.add_argument("--include-drafts", action="store_true", help="also score labels not yet reviewed")
    ap.add_argument("--interval", type=float, default=DEFAULT_CONFIG.frame_interval, help="sampling interval (s)")
    ap.add_argument("--no-yolo", action="store_true", help="skip person detection (coverage 0 everywhere)")
    ap.add_argument("--refresh", action="store_true", help="recompute cached features")
    d = Params()
    ap.add_argument("--change", type=float, default=d.change)
    ap.add_argument("--person", type=float, default=d.person)
    ap.add_argument("--blur", type=float, default=d.blur)
    ap.add_argument("--method", choices=("pixel", "ssim"), default=d.method)
    ap.add_argument("--hash-distance", type=int, default=d.hash_distance)
    ap.add_argument("--grid", nargs="?", const="", default=None, help="grid search; optionally e.g. \"change=0.1,0.15 person=5,8\"")
    ap.add_argument("--top", type=int, default=10, help="grid rows to show")
    ap.add_argument("--show-picks", action="store_true", help="list every pick and how it was scored")
    ap.add_argument("--json", type=Path, help="also write results to this JSON file")
    args = ap.parse_args(argv)

    labels = load_all(args.labels_dir, reviewed_only=not args.include_drafts)
    if args.video:
        labels = [lab for lab in labels if lab.video_id in set(args.video)]
    if not labels:
        status = "labelled" if args.include_drafts else "reviewed"
        print(f"No {status} lectures found in {args.labels_dir}. See eval/README.md to label one.", file=sys.stderr)
        return 1

    if coverage_fn is None:
        coverage_fn = no_coverage if args.no_yolo else yolo_coverage
    source = "none" if args.no_yolo else "yolo"
    dataset = [
        (lab, load_or_compute(lab, args.interval, args.cache_dir, coverage_fn, source, args.refresh)) for lab in labels
    ]
    print()

    if args.grid is not None:
        print(grid_search(dataset, parse_grid(args.grid), args.top))
        return 0

    params = Params(args.change, args.person, args.blur, args.method, args.hash_distance)
    results = evaluate(dataset, params)
    print(report(results, params, show_picks=args.show_picks))
    if args.no_yolo:
        print("\nNote: --no-yolo treats every frame as person-free, so person filtering is not being measured.")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            "params": asdict(params),
            "interval": args.interval,
            "coverage": source,
            "lectures": [
                {"video_id": r.labels.video_id, "picks": sorted(r.picks), "precision": r.score.precision,
                 "recall": r.score.recall, "f1": r.score.f1, "pick_kinds": r.score.pick_kinds,
                 "missed_slides": r.score.missed_slides}
                for r in results
            ],
        }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
