"""LectureFrames Web Application powered by FastAPI.

Provides an interactive web interface for users to:
1. Input a YouTube URL and adjust parameters.
2. Monitor real-time background processing status (downloading, extracting, filtering, selecting, exporting).
3. Preview curated slides in a responsive card grid.
4. Selectively remove unwanted slides with instant PDF and ZIP re-generation.
5. Download finalized note-taking PDFs and ZIP archives.
6. Automatically cleans up temporary video files and discarded frames.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import re
import shutil
import threading
from typing import Any, Dict, List, Optional
import uuid

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, HttpUrl

from lectureframes.config import DEFAULT_CONFIG
from lectureframes.downloader import VideoDownloadError, download_video
from lectureframes.exporter import (
    ExporterOptions,
    PDFExporter,
    create_frames_zip,
    format_timestamp,
    make_youtube_timestamp_url,
)
from lectureframes.extractor import extract_frames
from lectureframes.person_filter import PersonFilter
from lectureframes.quality import compute_blur_score
from lectureframes.selector import FrameMetadata, SelectedFrame, select_lecture_frames

app = FastAPI(
    title="LectureFrames Web App",
    description="Extract clean lecture slides and whiteboard notes into note-ready PDFs.",
    version="1.0.0",
)

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Paths
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
JOBS_DIR = BASE_DIR / "output" / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

# Mount static folder
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory job state store
JOBS: Dict[str, Dict[str, Any]] = {}


class GenerateRequest(BaseModel):
    url: str
    interval: float = 3.0
    person_threshold: float = 8.0
    blur_threshold: float = 50.0
    change_threshold: float = 0.15
    layout: str = "notes-right"


class RebuildRequest(BaseModel):
    keep_frame_ids: List[int]


def sanitize_filename(name: str) -> str:
    """Sanitize video title for safe file downloads."""
    clean = re.sub(r"[^\w\s-]", "", name).strip()
    return re.sub(r"[-\s]+", "_", clean)[:60] or "lecture"


def process_lecture_job(job_id: str, req: GenerateRequest) -> None:
    """Execute the end-to-end processing pipeline in a background worker thread."""
    job = JOBS.get(job_id)
    if not job:
        return

    job_dir = JOBS_DIR / job_id
    temp_dir = job_dir / "temp"
    frames_dir = job_dir / "frames"
    selected_dir = job_dir / "selected"

    temp_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    selected_dir.mkdir(parents=True, exist_ok=True)

    try:
        # ---------------------------------------------------------
        # Step 1: Downloading Video
        # ---------------------------------------------------------
        job["status"] = "downloading"
        job["progress"] = 15
        job["stage_message"] = "Downloading YouTube stream (max 720p)..."
        job["stage_detail"] = "Connecting with yt-dlp"

        download_res = download_video(
            url=req.url,
            output_dir=temp_dir,
            max_resolution=720,
        )

        job["video_title"] = download_res.title
        video_file = download_res.file_path

        # ---------------------------------------------------------
        # Step 2: Extracting Frames
        # ---------------------------------------------------------
        job["status"] = "extracting"
        job["progress"] = 35
        job["stage_message"] = f"Extracting candidate frames every {req.interval:.1f}s..."
        job["stage_detail"] = "Sampling video stream with OpenCV"

        extracted = extract_frames(
            video_path=video_file,
            interval_seconds=req.interval,
            output_dir=frames_dir,
            show_progress=False,
        )

        if not extracted:
            raise RuntimeError("No frames could be extracted from the video stream.")

        # Clean up the downloaded video file immediately to free disk space
        try:
            if video_file.exists():
                video_file.unlink()
        except Exception:
            pass

        # ---------------------------------------------------------
        # Step 3: Person Occlusion & Blur Detection
        # ---------------------------------------------------------
        job["status"] = "filtering"
        job["progress"] = 55
        job["stage_message"] = "Filtering instructor occlusion & blur..."
        job["stage_detail"] = "Running YOLOv8n and Laplacian variance focus evaluation"

        pf = PersonFilter(
            model_name=DEFAULT_CONFIG.yolo_model,
            area_threshold=req.person_threshold,
            batch_size=getattr(DEFAULT_CONFIG, "batch_size", 16),
        )
        filter_res = pf.filter(extracted, show_progress=False)

        person_areas = {r.file_path: r.person_area_percent for r in filter_res.rejected}
        clean_person_paths = {p for _, p in filter_res.passed}

        frame_metas: List[FrameMetadata] = []
        for ts, path in extracted:
            area_pct = person_areas.get(path, 0.0)
            blur_score = compute_blur_score(path)
            meta = FrameMetadata(
                timestamp=ts,
                file_path=path,
                person_area_percent=area_pct,
                blur_score=blur_score,
                is_person_clean=path in clean_person_paths,
                is_sharp=blur_score >= req.blur_threshold,
            )
            frame_metas.append(meta)

        # ---------------------------------------------------------
        # Step 4: Content Change Detection & Slide Selection
        # ---------------------------------------------------------
        job["status"] = "selecting"
        job["progress"] = 75
        job["stage_message"] = "Detecting content changes & selecting optimal slides..."
        job["stage_detail"] = "Finding slide culmination points before transitions"

        selected_frames: List[SelectedFrame] = select_lecture_frames(
            frames=frame_metas,
            change_threshold=req.change_threshold,
            method="pixel",
            debug=False,
            show_progress=False,
        )

        if not selected_frames:
            raise RuntimeError("No suitable slide frames were identified in the lecture.")

        # Copy selected frames to the permanent selected_dir
        frame_items = []
        curated_selected_frames: List[SelectedFrame] = []

        for idx, sf in enumerate(selected_frames, start=1):
            dest_file = selected_dir / sf.file_path.name
            shutil.copy2(sf.file_path, dest_file)

            updated_sf = SelectedFrame(
                timestamp=sf.timestamp,
                file_path=dest_file,
                status=sf.status,
                person_area_percent=sf.person_area_percent,
                blur_score=sf.blur_score,
                segment_id=sf.segment_id,
                segment_start_ts=sf.segment_start_ts,
                segment_end_ts=sf.segment_end_ts,
            )
            curated_selected_frames.append(updated_sf)

            frame_items.append(
                {
                    "id": idx,
                    "timestamp": sf.timestamp,
                    "timestamp_str": format_timestamp(sf.timestamp),
                    "filename": sf.file_path.name,
                    "image_url": f"/api/jobs/{job_id}/frames/{sf.file_path.name}",
                    "youtube_url": make_youtube_timestamp_url(req.url, sf.timestamp),
                    "status": sf.status,
                    "person_area": sf.person_area_percent,
                    "blur_score": sf.blur_score,
                }
            )

        job["selected_frames_objects"] = curated_selected_frames
        job["frames"] = frame_items

        # Clean up temporary frames folder and temp directory
        shutil.rmtree(frames_dir, ignore_errors=True)
        shutil.rmtree(temp_dir, ignore_errors=True)

        # ---------------------------------------------------------
        # Step 5: Export Note-Taking PDF and ZIP
        # ---------------------------------------------------------
        job["status"] = "exporting"
        job["progress"] = 90
        job["stage_message"] = "Rendering printable PDF and ZIP archive..."
        job["stage_detail"] = "Compiling ReportLab notebook layout"

        pdf_path = job_dir / "lecture_notes.pdf"
        zip_path = job_dir / "slides.zip"

        exporter = PDFExporter(ExporterOptions(layout=req.layout))  # type: ignore[arg-type]
        exporter.build_pdf(
            frames=curated_selected_frames,
            output_pdf_path=pdf_path,
            video_title=job["video_title"],
            video_url=req.url,
        )

        create_frames_zip(
            frames=curated_selected_frames,
            output_zip_path=zip_path,
        )

        job["pdf_path"] = str(pdf_path)
        job["zip_path"] = str(zip_path)
        job["status"] = "completed"
        job["progress"] = 100
        job["stage_message"] = "Processing complete!"
        job["stage_detail"] = f"Ready: {len(curated_selected_frames)} slides curated."

    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
        job["stage_message"] = "Failed"
        job["stage_detail"] = str(e)
        # Attempt temp cleanup on failure
        shutil.rmtree(temp_dir, ignore_errors=True)
        shutil.rmtree(frames_dir, ignore_errors=True)


# =====================================================================
# API Endpoints
# =====================================================================


@app.get("/")
def get_index():
    """Serve the single-page application frontend."""
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/jobs")
def create_job(req: GenerateRequest, background_tasks: BackgroundTasks):
    """Start a new background lecture extraction job."""
    if not req.url or not req.url.strip():
        raise HTTPException(status_code=400, detail="A valid YouTube URL is required.")

    job_id = uuid.uuid4().hex[:10]
    JOBS[job_id] = {
        "id": job_id,
        "url": req.url.strip(),
        "layout": req.layout,
        "status": "queued",
        "progress": 0,
        "stage_message": "Queued",
        "stage_detail": "Waiting for worker",
        "video_title": "",
        "frames": [],
        "selected_frames_objects": [],
        "pdf_path": None,
        "zip_path": None,
        "error": None,
        "created_at": datetime.now().isoformat(),
    }

    # Run processing asynchronously in background
    thread = threading.Thread(target=process_lecture_job, args=(job_id, req), daemon=True)
    thread.start()

    return {"job_id": job_id, "status": "queued"}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str):
    """Fetch current status, progress, and slide preview list for a job."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    return {
        "id": job["id"],
        "status": job["status"],
        "progress": job["progress"],
        "stage_message": job["stage_message"],
        "stage_detail": job.get("stage_detail", ""),
        "video_title": job["video_title"],
        "frames": job["frames"],
        "error": job["error"],
    }


@app.post("/api/jobs/{job_id}/rebuild")
def rebuild_deliverables(job_id: str, req: RebuildRequest):
    """Rebuild the PDF and ZIP when the user removes one or more slides from the preview."""
    job = JOBS.get(job_id)
    if not job or job["status"] != "completed":
        raise HTTPException(status_code=400, detail="Job must be completed before rebuilding.")

    full_objs: List[SelectedFrame] = job.get("selected_frames_objects", [])
    current_frames: List[Dict[str, Any]] = job.get("frames", [])

    # Filter to only the requested frame IDs
    keep_set = set(req.keep_frame_ids)
    filtered_objs = [obj for idx, obj in enumerate(full_objs, start=1) if idx in keep_set]
    filtered_frames = [f for f in current_frames if f["id"] in keep_set]

    if not filtered_objs:
        raise HTTPException(status_code=400, detail="Cannot rebuild with zero slides selected.")

    job_dir = JOBS_DIR / job_id
    pdf_path = job_dir / "lecture_notes.pdf"
    zip_path = job_dir / "slides.zip"

    # Re-render PDF with remaining slides
    exporter = PDFExporter(ExporterOptions(layout=job["layout"]))  # type: ignore[arg-type]
    exporter.build_pdf(
        frames=filtered_objs,
        output_pdf_path=pdf_path,
        video_title=job["video_title"],
        video_url=job["url"],
    )

    # Re-create ZIP with remaining slides
    create_frames_zip(
        frames=filtered_objs,
        output_zip_path=zip_path,
    )

    job["frames"] = filtered_frames
    return {"status": "ok", "remaining_slides": len(filtered_objs)}


@app.get("/api/jobs/{job_id}/frames/{filename}")
def get_frame_image(job_id: str, filename: str):
    """Serve a preview image for a slide card."""
    frame_path = JOBS_DIR / job_id / "selected" / filename
    if not frame_path.exists():
        raise HTTPException(status_code=404, detail="Frame image not found.")
    return FileResponse(frame_path, media_type="image/jpeg")


@app.get("/api/jobs/{job_id}/download/pdf")
def download_pdf(job_id: str):
    """Download the finalized note-taking PDF document."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    pdf_file = JOBS_DIR / job_id / "lecture_notes.pdf"
    if not pdf_file.exists():
        raise HTTPException(status_code=404, detail="PDF file not found.")

    title_slug = sanitize_filename(job.get("video_title", "lecture"))
    return FileResponse(
        pdf_file,
        media_type="application/pdf",
        filename=f"{title_slug}_notes.pdf",
    )


@app.get("/api/jobs/{job_id}/download/zip")
def download_zip(job_id: str):
    """Download the ZIP archive of selected slides."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    zip_file = JOBS_DIR / job_id / "slides.zip"
    if not zip_file.exists():
        raise HTTPException(status_code=404, detail="ZIP archive not found.")

    title_slug = sanitize_filename(job.get("video_title", "lecture"))
    return FileResponse(
        zip_file,
        media_type="application/zip",
        filename=f"{title_slug}_slides.zip",
    )


if __name__ == "__main__":
    import uvicorn

    print("🚀 Starting LectureFrames Web App on http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)
