"""Main entry point and CLI for LectureFrames.

Coordinates the complete end-to-end pipeline:
1. Downloads the YouTube video locally (max 720p) into a temp folder.
2. Extracts candidate frames at regular intervals (default 3s) using OpenCV.
3. Evaluates person occlusion (YOLOv8n) and sharpness (Laplacian variance).
4. Detects content change points to segment the lecture into stable periods.
5. Selects the last clean frame before each change (or least-blocked frame marked 'partial').
6. Exports selected frames to a printable note-taking PDF (with clickable YouTube timestamp links)
   and a compressed ZIP archive.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List, Optional

# Enable direct script execution (e.g., `python lectureframes/main.py`)
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lectureframes.config import Config, DEFAULT_CONFIG
from lectureframes.downloader import VideoDownloadError, download_video
from lectureframes.exporter import ExporterOptions, PDFExporter, create_frames_zip
from lectureframes.extractor import extract_frames
from lectureframes.person_filter import PersonFilter
from lectureframes.quality import compute_blur_score
from lectureframes.selector import FrameMetadata, SelectedFrame, select_lecture_frames


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for LectureFrames.

    Args:
        args: Optional list of argument strings. Defaults to sys.argv[1:].

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        prog="lectureframes",
        description="Extract clean lecture slides and screenshots from YouTube into a note-ready PDF.",
    )

    parser.add_argument(
        "url",
        nargs="?",
        type=str,
        default="",
        help="YouTube video URL to process (e.g. 'https://www.youtube.com/watch?v=...').",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Launch the interactive FastAPI web application.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to run the web server on (default: 8000).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_CONFIG.output_dir,
        help=f"Output directory for extracted frames and artifacts (default: {DEFAULT_CONFIG.output_dir}).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=DEFAULT_CONFIG.frame_interval,
        help=f"Frame extraction interval in seconds (default: {DEFAULT_CONFIG.frame_interval}s).",
    )
    parser.add_argument(
        "--person-threshold",
        type=float,
        default=DEFAULT_CONFIG.person_area_threshold,
        help=f"Max allowable person area percentage before frame is discarded (default: {DEFAULT_CONFIG.person_area_threshold}%%).",
    )
    parser.add_argument(
        "--blur-threshold",
        type=float,
        default=DEFAULT_CONFIG.blur_threshold,
        help=f"Laplacian variance blur threshold (default: {DEFAULT_CONFIG.blur_threshold}).",
    )
    parser.add_argument(
        "--change-threshold",
        type=float,
        default=getattr(DEFAULT_CONFIG, "content_change_threshold", 0.15),
        help=f"Pixel difference threshold for content change detection (default: {getattr(DEFAULT_CONFIG, 'content_change_threshold', 0.15)}).",
    )
    parser.add_argument(
        "--change-method",
        choices=["pixel", "ssim"],
        default="pixel",
        help="Metric to detect content changes: 'pixel' (normalized mean absolute diff) or 'ssim'.",
    )
    parser.add_argument(
        "--layout",
        choices=["notes-right", "notes-below"],
        default=getattr(DEFAULT_CONFIG, "layout", "notes-right"),
        help="PDF note-taking layout: 'notes-right' (slide left, lines right) or 'notes-below' (slide top, lines bottom).",
    )
    parser.add_argument(
        "--images-only",
        action="store_true",
        default=getattr(DEFAULT_CONFIG, "images_only", False),
        help="Only export selected slide images and ZIP archive, skipping PDF creation.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=DEFAULT_CONFIG.debug,
        help="Debug mode: print frame scores, change points, and save rejected frames.",
    )
    parser.add_argument(
        "--max-resolution",
        type=int,
        default=720,
        help="Maximum vertical resolution for downloaded video (default: 720).",
    )

    return parser.parse_args(args)


def run_pipeline(
    url: str,
    output_dir: Path,
    interval_seconds: float = 3.0,
    person_threshold: float = 8.0,
    blur_threshold: float = 50.0,
    change_threshold: float = 0.15,
    change_method: str = "pixel",
    layout: str = "notes-right",
    images_only: bool = False,
    debug: bool = False,
    max_resolution: int = 720,
) -> int:
    """Run the complete download, frame extraction, quality analysis, selection, and PDF export pipeline.

    Args:
        url: Target YouTube video URL.
        output_dir: Base output directory.
        interval_seconds: Seconds between extracted frames.
        person_threshold: Max allowable person area percentage (0-100%).
        blur_threshold: Minimum Laplacian variance score for sharpness.
        change_threshold: Content change difference threshold.
        change_method: 'pixel' or 'ssim'.
        layout: 'notes-right' or 'notes-below'.
        images_only: If True, skips PDF generation.
        debug: Whether to print diagnostic metrics and save debug frames.
        max_resolution: Max vertical resolution for video download.

    Returns:
        Exit code (0 for success, non-zero for error).
    """
    output_dir = Path(output_dir)
    frames_dir = output_dir / "frames"
    temp_dir = output_dir / "temp"
    rejected_dir = output_dir / "rejected"

    print("=" * 72)
    print("🎬 LectureFrames: Video to Note-Taking PDF Pipeline")
    print(f"🔗 Target URL          : {url}")
    print(f"⏱️  Frame Interval      : every {interval_seconds}s")
    print(f"👤 Person Threshold    : {person_threshold:.1f}%")
    print(f"🔍 Blur Threshold      : {blur_threshold:.1f}")
    print(f"✂️  Change Threshold    : {change_threshold:.2f} ({change_method})")
    print(f"📐 Layout Format       : {layout}")
    print(f"📦 Images Only Mode    : {'Yes' if images_only else 'No (Building PDF + ZIP)'}")
    print(f"🛠️  Debug Mode          : {'Enabled' if debug else 'Disabled'}")
    print(f"📁 Output Directory    : {output_dir.resolve()}")
    print("=" * 72)

    # -------------------------------------------------------------
    # 1. Download Video
    # -------------------------------------------------------------
    print("\n⬇️  Step 1/5: Downloading video stream (max 720p)...")
    try:
        download_result = download_video(
            url=url,
            output_dir=temp_dir,
            max_resolution=max_resolution,
        )
    except (ValueError, VideoDownloadError) as err:
        print(f"\n❌ Download Error: {err}", file=sys.stderr)
        return 1
    except Exception as err:
        print(f"\n❌ Unexpected error during download: {err}", file=sys.stderr)
        return 1

    print(f"✅ Download complete: \"{download_result.title}\"")
    print(f"   Video stored at: {download_result.file_path}")

    # -------------------------------------------------------------
    # 2. Extract Candidate Frames
    # -------------------------------------------------------------
    print(f"\n🎞️  Step 2/5: Extracting frames every {interval_seconds}s using OpenCV...")
    try:
        extracted = extract_frames(
            video_path=download_result.file_path,
            interval_seconds=interval_seconds,
            output_dir=frames_dir,
            show_progress=True,
        )
    except Exception as err:
        print(f"\n❌ Frame Extraction Error: {err}", file=sys.stderr)
        return 1

    count_extracted = len(extracted)
    print(f"✅ Extracted frames count: {count_extracted}")

    if count_extracted == 0:
        print("⚠️ No frames extracted from video.")
        return 0

    # -------------------------------------------------------------
    # 3. Analyze Person Occlusion & Sharpness
    # -------------------------------------------------------------
    print(f"\n👤 Step 3/5: Analyzing frame quality (YOLOv8n person detection & blur scores)...")
    person_filter = PersonFilter(
        model_name=DEFAULT_CONFIG.yolo_model,
        area_threshold=person_threshold,
        batch_size=getattr(DEFAULT_CONFIG, "batch_size", 16),
    )

    filter_result = person_filter.filter(
        frames=extracted,
        debug=debug,
        debug_dir=rejected_dir,
        show_progress=True,
    )

    person_areas: dict[Path, float] = {r.file_path: r.person_area_percent for r in filter_result.rejected}
    clean_person_paths: set[Path] = {p for _, p in filter_result.passed}

    # Build FrameMetadata for all candidate frames
    frame_metas: List[FrameMetadata] = []
    clean_frames_count = 0

    for ts, path in extracted:
        person_area = person_areas.get(path, 0.0)
        blur_val = compute_blur_score(path)

        is_p_clean = path in clean_person_paths
        is_sharp = blur_val >= blur_threshold

        meta = FrameMetadata(
            timestamp=ts,
            file_path=path,
            person_area_percent=person_area,
            blur_score=blur_val,
            is_person_clean=is_p_clean,
            is_sharp=is_sharp,
        )
        frame_metas.append(meta)

        if meta.is_clean:
            clean_frames_count += 1

    print(f"✅ Evaluated {len(frame_metas)} frames: {clean_frames_count} clean, {len(frame_metas) - clean_frames_count} occluded or blurry")

    # -------------------------------------------------------------
    # 4. Content Change Detection & Optimal Frame Selection
    # -------------------------------------------------------------
    print(f"\n🎯 Step 4/5: Segmenting content changes & selecting latest clean frames...")
    selected_frames: List[SelectedFrame] = select_lecture_frames(
        frames=frame_metas,
        change_threshold=change_threshold,
        method=change_method,  # type: ignore[arg-type]
        debug=debug,
        show_progress=True,
    )

    clean_selected = sum(1 for f in selected_frames if f.status == "clean")
    partial_selected = sum(1 for f in selected_frames if f.status == "partial")

    print(f"✅ Selected {len(selected_frames)} representative slides ({clean_selected} clean, {partial_selected} partial).")

    if not selected_frames:
        print("⚠️ No slides selected.")
        return 0

    # -------------------------------------------------------------
    # 5. Export to ZIP and Note-Taking PDF
    # -------------------------------------------------------------
    print(f"\n📦 Step 5/5: Exporting artifacts...")

    # 5a. Always create the ZIP archive of selected slides
    zip_path = output_dir / "slides.zip"
    create_frames_zip(frames=selected_frames, output_zip_path=zip_path)
    print(f"✅ Saved ZIP of selected slides: {zip_path.resolve()}")

    pdf_path = None
    if not images_only:
        pdf_path = output_dir / "lecture_notes.pdf"
        exporter = PDFExporter(ExporterOptions(layout=layout))  # type: ignore[arg-type]
        exporter.build_pdf(
            frames=selected_frames,
            output_pdf_path=pdf_path,
            video_title=download_result.title,
            video_url=url,
        )
        print(f"📄 Generated Note-Taking PDF   : {pdf_path.resolve()}")
    else:
        print("ℹ️  Skipped PDF generation (--images-only specified).")

    # -------------------------------------------------------------
    # Final Summary Table & Output
    # -------------------------------------------------------------
    print("\n" + "=" * 72)
    print("📊 PIPELINE STAGE SUMMARY:")
    print(f"   • Total Extracted Frames    : {count_extracted:>4}")
    print(f"   • Clean Candidate Frames    : {clean_frames_count:>4} ({clean_frames_count / count_extracted * 100:.1f}%)")
    print(f"   • Stable Content Segments   : {len(selected_frames):>4}")
    print(f"   • Final Selected Slides     : {len(selected_frames):>4}")
    print(f"     - Fully Clean Slides      : {clean_selected:>4} (last clean frame before change)")
    print(f"     - Partial (Least-Blocked) : {partial_selected:>4} (fallback when no clean frame existed)")
    print("=" * 72)

    print("\n✨ Curated Lecture Slides:")
    print(f"   {'#':<3} {'Timestamp':<12} {'Filename':<22} {'Status':<10} {'Person %':<10} {'Sharpness'}")
    print("   " + "-" * 66)
    for idx, sf in enumerate(selected_frames, start=1):
        m = int(sf.timestamp // 60)
        s = sf.timestamp % 60
        ts_str = f"{m:02d}:{s:04.1f}s"
        status_tag = f"[{sf.status.upper()}]"
        print(
            f"   {idx:<3} {ts_str:<12} {sf.file_path.name:<22} {status_tag:<10} "
            f"{sf.person_area_percent:>6.1f}%    {sf.blur_score:>8.1f}"
        )

    print("\n🎉 Output Deliverables:")
    print(f"   • Slides ZIP Archive : {zip_path.resolve()}")
    if pdf_path:
        print(f"   • Note-Taking PDF    : {pdf_path.resolve()}")

    if debug and rejected_dir.exists() and list(rejected_dir.glob("*.jpg")):
        print(f"   • Debug Rejections   : {rejected_dir.resolve()}")

    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """CLI execution entry point.

    Args:
        argv: Optional command-line arguments.

    Returns:
        Exit code (0 for success, non-zero for error).
    """
    args = parse_args(argv)

    if args.serve:
        import uvicorn

        print(f"🚀 Launching LectureFrames Web Application on http://127.0.0.1:{args.port}")
        uvicorn.run("app:app", host="127.0.0.1", port=args.port, reload=False)
        return 0

    if not args.url:
        print("❌ Error: A YouTube URL must be provided, or run with --serve to launch the web app.", file=sys.stderr)
        print("   Example: python main.py --serve", file=sys.stderr)
        return 1

    return run_pipeline(
        url=args.url,
        output_dir=args.output,
        interval_seconds=args.interval,
        person_threshold=args.person_threshold,
        blur_threshold=args.blur_threshold,
        change_threshold=args.change_threshold,
        change_method=args.change_method,
        layout=args.layout,
        images_only=args.images_only,
        debug=args.debug,
        max_resolution=args.max_resolution,
    )


if __name__ == "__main__":
    sys.exit(main())
