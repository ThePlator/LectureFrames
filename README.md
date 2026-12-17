# LectureFrames 🎓📸

**LectureFrames** is a 100% local, free Python tool that extracts clean lecture slides, whiteboard captures, and screen-share content directly from YouTube lecture videos and compiles them into a printable, note-ready PDF.

No transcripts, no expensive LLM APIs, and no cloud processing required.

> **Intended use:** a personal study tool for lectures you are allowed to download and keep. Check the video's licence and YouTube's Terms of Service before processing someone else's content.

📐 **How the maths works:** every equation the code runs, with derivations and worked examples, is on the wiki page [Mathematics of LectureFrames](https://github.com/ThePlator/LectureFrames/wiki/Mathematics-of-LectureFrames). Planned improvements are tracked in the [roadmap issue](https://github.com/ThePlator/LectureFrames/issues/17).

---

## 💡 How It Works

```
YouTube URL ──► Video Downloader (yt-dlp + ffmpeg)
                     │
                     ▼
           Frame Extractor (OpenCV)
                     │
                     ▼
   Person Coverage (YOLOv8n)  ──► % of frame covered by people
   Sharpness (Laplacian var.) ──► flags motion blur & transitions
                     │
                     ▼
   Change Detection           ──► splits the video into one segment per slide
                     │
                     ▼
   Frame Selection            ──► last clean frame per segment,
                     │              or least-blocked sharp frame (PARTIAL)
                     ▼
   Duplicate Merge            ──► perceptual hashing (imagehash)
                     │
                     ▼
   PDF Exporter               ──► ReportLab note-taking PDF
```

Each page in the resulting PDF provides a high-resolution slide screenshot with structured, lined note-taking space beside or below it.

---

## 🛠️ Prerequisites

1. **Python 3.11 or higher**
2. **ffmpeg**: Required by `yt-dlp` and `OpenCV` to download, remux, and process video streams.

---

## 📦 Installation

### Step 1: Install `ffmpeg`

Ensure `ffmpeg` is installed and available in your system's `PATH`:

- **Ubuntu / Debian**:
  ```bash
  sudo apt update
  sudo apt install -y ffmpeg
  ```

- **Fedora**:
  ```bash
  sudo dnf install -y ffmpeg
  ```

- **Arch Linux**:
  ```bash
  sudo pacman -S ffmpeg
  ```

- **macOS (via Homebrew)**:
  ```bash
  brew install ffmpeg
  ```

- **Windows**:
  - Using **winget**:
    ```powershell
    winget install Gyan.FFmpeg
    ```
  - Using **Chocolatey**:
    ```powershell
    choco install ffmpeg
    ```
  - Or manually download a build from [gyan.dev/ffmpeg/builds](https://www.gyan.dev/ffmpeg/builds/) and add its `bin` directory to your System `PATH`.

Verify your installation:
```bash
ffmpeg -version
```

---

### Step 2: Clone & Set Up Virtual Environment

```bash
# Navigate to the project directory
cd Yt_Notes

# Create a virtual environment with Python 3.11+
python3 -m venv .venv

# Activate the virtual environment
# On Linux / macOS:
source .venv/bin/activate

# On Windows (cmd):
.venv\Scripts\activate.bat

# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
```

---

### Step 3: Install Python Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note on YOLOv8**: When first executed, `ultralytics` will automatically fetch the lightweight `yolov8n.pt` (~6 MB) weights file to your local cache.

---

## 📁 Project Structure

```text
.
├── app.py                    # FastAPI web application (background jobs, preview, rebuild)
├── main.py                   # Root CLI launcher (also `--serve` for the web app)
├── config.py                 # Convenience import for configuration settings
├── requirements.txt          # Python library dependencies
├── README.md                 # Setup and usage guide
├── static/
│   └── index.html            # Web app frontend
├── docs/                     # LaTeX technical specification and maths write-up (.tex sources)
└── lectureframes/
    ├── __init__.py           # Package exports and version metadata
    ├── config.py             # Default adjustable configuration parameters
    ├── downloader.py         # YouTube video acquisition via yt-dlp
    ├── extractor.py          # Frame sampling via OpenCV
    ├── person_filter.py      # Person coverage via YOLOv8n
    ├── quality.py            # Sharpness (variance of the Laplacian)
    ├── selector.py           # Change detection, segment frame selection, duplicate merging
    ├── exporter.py           # Note-taking PDF and ZIP generation using ReportLab
    └── main.py               # CLI interface and orchestration pipeline
```

---

## ⚙️ Configuration (`config.py`)

You can adjust defaults in `lectureframes/config.py` or override them via CLI flags:

| Setting | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `frame_interval` | `float` | `3.0` | Seconds between extracted frame samples. |
| `person_area_threshold` | `float` | `8.0` | Max allowable person bounding box area (%) of the frame before the slide is considered occluded and dropped. |
| `blur_threshold` | `float` | `50.0` | Laplacian variance threshold. Lower scores indicate motion blur or out-of-focus camera work. |
| `content_change_threshold` | `float` | `0.15` | Normalized pixel difference to detect slide transitions and whiteboard wipes. |
| `layout` | `str` | `notes-right` | Note layout: `notes-right` (slide on left, lined area on right) or `notes-below` (slide on top, notes below). |
| `images_only` | `bool` | `False` | Skip PDF creation and only output selected slide images and ZIP archive. |
| `output_dir` | `Path` | `output` | Directory where downloaded videos, temp frames, and final PDFs will be saved. |

---

## 🌐 Interactive Web Application

LectureFrames includes a complete FastAPI web interface with a responsive UI:

```bash
# Launch the web application
python app.py
# or
python main.py --serve
```

Then open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser.

### Web App Features:
- **Intuitive UI**: Paste any YouTube lecture URL and click **Generate Notes**.
- **Adjustable Parameters**: Toggle Advanced Options to tweak sampling interval, person occlusion threshold, and note layout (`notes-right` or `notes-below`).
- **Live Background Progress**: Real-time progress bar tracking video download, OpenCV extraction, YOLO person filtering, change detection, and PDF generation.
- **Interactive Slide Preview Grid**: View thumbnails with timestamps, focus sharpness scores, and clean/partial status badges.
- **Selective Slide Removal**: Remove any redundant or unwanted slides with a single click — the PDF and ZIP automatically rebuild with the updated selection.
- **Direct Downloads**: One-click download buttons for `lecture_notes.pdf` and `slides.zip`.
- **Automatic Temp Cleanup**: Temporary video files and unselected raw frames are cleaned up to preserve disk space.

---

## 🚀 CLI Usage

```bash
# Run help to view all CLI options
python main.py --help

# Generate a note-taking PDF with default settings (notes-right layout)
python main.py "https://www.youtube.com/watch?v=EXAMPLE_ID"

# Generate with notes-below layout
python main.py "https://www.youtube.com/watch?v=EXAMPLE_ID" --layout notes-below

# Export only images and ZIP archive (skip PDF)
python main.py "https://www.youtube.com/watch?v=EXAMPLE_ID" --images-only

# Debug mode: view change points, blur scores, and save rejected occluded frames
python main.py "https://www.youtube.com/watch?v=EXAMPLE_ID" --debug
```

---

## 🧪 Benchmark Results & Real-World Accuracy Testing

LectureFrames was evaluated against three distinct lecture formats: a live stage presentation slide lecture, a physical whiteboard lecture with an instructor occluding the board, and a technical code/screen-recording tutorial.

> **Early results.** These are three hand-checked videos, run before the selection fixes in [#16](https://github.com/ThePlator/LectureFrames/pull/16). A labelled evaluation with precision, recall and F1 across more lectures is planned in [#3](https://github.com/ThePlator/LectureFrames/issues/3) and will replace this table.

### Benchmark Comparison

| Metric / Stage | 📽️ 1. Slide Lecture | 📐 2. Whiteboard Lecture | 💻 3. Screen Tutorial |
| :--- | :--- | :--- | :--- |
| **Video Title** | *How to start a presentation* | *Physics lessons with Jacob Bowman* | *GitHub for Beginners: Clone, Install, and Run Any Repository* |
| **YouTube URL** | [LrjlW00kkws](https://www.youtube.com/watch?v=LrjlW00kkws) | [KyGMB6jsNng](https://www.youtube.com/watch?v=KyGMB6jsNng) | [V6teSKKwvy4](https://www.youtube.com/watch?v=V6teSKKwvy4) |
| **Duration** | 3m 27s (207s) | 45s (45s) | 3m 43s (223s) |
| **Sampling Interval** | 4.0s | 3.0s | 5.0s |
| **Extracted Frames** | 52 frames | 15 frames | 45 frames |
| **Frames Clean After Person Filter** | 3 frames (5.8%) | 0 frames (0.0%) | 38 frames (84.4%) |
| **Frames Dropped by Person Filter** | 49 occluded frames (94.2%) | 15 occluded frames (100.0%) | 7 occluded frames (15.6%) |
| **Content Segments Detected** | 3 segments | 1 segment | 4 segments |
| **Final Selected Slides** | **3 slides** | **1 slide** | **4 slides** |
| **Slide Status Breakdown** | 2 `[CLEAN]`, 1 `[PARTIAL]` (29.8% occlusion) | 1 `[PARTIAL]` (47.4% occlusion) | 4 `[CLEAN]` (100% clean) |
| **Total Processing Time** | **22.99s** | **10.06s** | **15.17s** |

---

### 🔍 Reproducing These Runs

The frames from these runs were inspected locally. `output/` is git-ignored, so the files are not part of the repository. To reproduce them, run any of the URLs above with `--debug`:

```bash
python main.py "https://www.youtube.com/watch?v=KyGMB6jsNng" --interval 3 --debug
```

Sampled frames are written to `output/frames/`. Debug mode also saves every frame rejected by the person filter to `output/rejected/`, with its bounding boxes and coverage percentage drawn on, and prints the change score and selection reason for every segment.

#### Key Algorithmic Behaviors Verified:
1. **Accurate Person Filtering (YOLOv8n)**: In the slide lecture, the presenter repeatedly moved across the projection screen. The YOLO person detector accurately flagged 49 out of 52 frames as occluded (person area > 8%), ensuring the notes are not covered by the speaker's body.
2. **Graceful Partial Fallback**: In the whiteboard lecture, the presenter never fully stepped out of the camera frame. Instead of failing with an empty document, the selector identified the stable content segment and selected the *least-blocked* frame (at 47.4% occlusion, when the teacher leaned farthest away from the equation) and clearly flagged it as `[PARTIAL]`.
3. **Screen Content Preservation**: For screen recordings, the algorithm retained all 4 code milestones (cloning repo, npm install, editing config, starting server) with 100% sharpness (Laplacian scores up to 2548.0) and rejected transient setup camera clips.

---

### 🎯 Recommended Default Values Rationale

Based on the empirical test results across slide, whiteboard, and screen captures, the default settings in `lectureframes/config.py` are optimized as follows:

| Parameter | Recommended Default | Rationale |
| :--- | :---: | :--- |
| `frame_interval` | `3.0s` | Generates ~20 frames per minute. Fast enough to capture brief moments when a lecturer steps away from the board or slide, without overwhelming CPU inference throughput. |
| `person_area_threshold` | `8.0%` | Tolerates small corner picture-in-picture (PIP) webcam overlays (< 7%) without discarding useful slides, while reliably filtering out instructors walking across slides or standing in front of boards (> 8-10%). |
| `blur_threshold` | `50.0` | Clear screen recordings and slides score between 500 and 3,000+. Minimalist whiteboards with white backgrounds score between 80 and 250. Motion blur and wipe transitions drop below 40. Setting the threshold to 50 filters out blur without discarding minimalist whiteboard notes. |
| `content_change_threshold` | `0.15` | Normalized pixel difference of 0.15 cleanly separates slide transitions and board erasures from subtle presenter gestures or cursor movements. |

---

## 🧪 Running the Tests

The unit tests use synthetic slides drawn with OpenCV, so they need no video download and no YOLO weights:

```bash
pip install -r requirements-dev.txt
pytest
```

They cover person coverage, sharpness, change detection, segmentation, frame selection, duplicate merging, frame sampling and the timestamp helpers. GitHub Actions runs them on every pull request.

---

## 🛡️ Robust Error Handling

LectureFrames includes built-in safeguards for common edge cases:

1. **Missing `ffmpeg` Check (`FFmpegNotFoundError`)**:
   - Before downloading or extracting frames, LectureFrames checks `shutil.which("ffmpeg")`.
   - If missing, it raises a clean error message detailing exact installation commands for your platform instead of a confusing subprocess crash.

2. **Long Video Guardrail (`VideoTooLongError`)**:
   - YouTube videos exceeding 3 hours (10,800 seconds) are rejected prior to downloading video data.
   - Prevents unexpected disk exhaustion, out-of-memory errors, and excessive processing times on full-day conference recordings.

3. **Private, Unavailable, or Age-Restricted Videos (`VideoDownloadError`)**:
   - Safely catches yt-dlp download and metadata errors (e.g. HTTP 403, private videos, deleted links, or sign-in requirements) and provides clear, human-readable terminal and UI messages.

