"""Video downloader module using yt-dlp.

Downloads YouTube videos locally up to a maximum resolution (e.g. 720p)
into a temporary folder and retrieves video metadata.
Includes validation for ffmpeg presence, video accessibility (private/unavailable),
and maximum duration limits (3 hours).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, NamedTuple, Optional
import yt_dlp

MAX_VIDEO_DURATION_SECONDS = 3 * 3600  # 3 hours limit


class DownloadResult(NamedTuple):
    """Result of a video download.

    Attributes:
        file_path: Local filesystem path to the downloaded video file.
        title: Clean title of the video.
    """

    file_path: Path
    title: str


@dataclass
class VideoInfo:
    """Metadata for a YouTube video.

    Attributes:
        id: YouTube video identifier.
        title: Title of the video.
        duration: Video duration in seconds.
        file_path: Optional local path to downloaded file.
        resolution: Video resolution (e.g., '1280x720').
    """

    id: str
    title: str
    duration: float
    file_path: Optional[Path] = None
    resolution: Optional[str] = None


class VideoDownloadError(Exception):
    """Raised when video downloading or metadata extraction fails."""

    pass


class VideoTooLongError(VideoDownloadError):
    """Raised when the video exceeds the 3-hour duration limit."""

    pass


class FFmpegNotFoundError(VideoDownloadError):
    """Raised when the ffmpeg binary is not found on the system."""

    pass


def check_ffmpeg_installed() -> None:
    """Ensure ffmpeg is installed and available in system PATH.

    Raises:
        FFmpegNotFoundError: If ffmpeg is not located.
    """
    if not shutil.which("ffmpeg"):
        raise FFmpegNotFoundError(
            "ffmpeg is not installed or not found in system PATH. "
            "LectureFrames requires ffmpeg to process and decode video streams. "
            "Please install ffmpeg (e.g., 'sudo apt install ffmpeg' or 'brew install ffmpeg')."
        )


def _get_node_runtime() -> Optional[str]:
    """Locate Node.js executable if available for yt-dlp n-challenge solving."""
    node_path = shutil.which("node")
    if not node_path:
        fallback = Path("/home/theplator/.nvm/versions/node/v24.18.0/bin/node")
        if fallback.exists():
            node_path = str(fallback)
    return node_path


def get_video_info(url: str) -> VideoInfo:
    """Fetch video metadata from YouTube without downloading the video stream.

    Args:
        url: The YouTube video URL.

    Returns:
        VideoInfo containing the title, ID, duration, and stream details.

    Raises:
        ValueError: If the URL is empty or invalid.
        VideoDownloadError: If yt-dlp fails to extract info or video is private/unavailable.
    """
    if not url or not isinstance(url, str) or not url.strip():
        raise ValueError("A valid non-empty YouTube URL must be provided.")

    ydl_opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extractor_args": {"youtube": {"player_client": ["android", "web"]}},
    }
    node_path = _get_node_runtime()
    if node_path:
        ydl_opts["js_runtimes"] = {"node": {"path": node_path}}

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url.strip(), download=False)
            if not info:
                raise VideoDownloadError(f"Unable to retrieve metadata for URL: {url}")

            if info.get("is_live"):
                raise VideoDownloadError("Live streams cannot be processed. Please provide an on-demand video URL.")

            return VideoInfo(
                id=info.get("id", ""),
                title=info.get("title", "Untitled Video"),
                duration=float(info.get("duration") or 0.0),
                resolution=f"{info.get('width', '?')}x{info.get('height', '?')}",
            )
    except yt_dlp.utils.DownloadError as e:
        err_msg = str(e).lower()
        if "private" in err_msg:
            raise VideoDownloadError(f"Video '{url}' is private and cannot be accessed.") from e
        elif "unavailable" in err_msg or "this video is unavailable" in err_msg:
            raise VideoDownloadError(f"Video '{url}' is unavailable. Please check the YouTube link.") from e
        elif "sign in" in err_msg or "confirm your age" in err_msg:
            raise VideoDownloadError(f"Video '{url}' requires sign-in (age-restricted or private).") from e
        raise VideoDownloadError(f"Failed to access YouTube video '{url}': {e}") from e
    except Exception as e:
        if isinstance(e, VideoDownloadError):
            raise
        raise VideoDownloadError(f"Failed to fetch video information for '{url}': {e}") from e


def download_video(
    url: str,
    output_dir: Optional[Path | str] = None,
    max_resolution: int = 720,
    max_duration_seconds: float = MAX_VIDEO_DURATION_SECONDS,
) -> DownloadResult:
    """Download a YouTube video at max 720p into a temporary folder.

    Validates that:
    1. ffmpeg is installed on the system.
    2. The video is public and accessible.
    3. The video duration does not exceed max_duration_seconds (default: 3 hours).

    Args:
        url: Target YouTube video URL.
        output_dir: Directory to save the video. If None, a dedicated temp directory is used.
        max_resolution: Maximum vertical resolution (default: 720).
        max_duration_seconds: Maximum allowed video length in seconds (default: 10,800s / 3 hrs).

    Returns:
        DownloadResult containing (file_path, video_title).

    Raises:
        FFmpegNotFoundError: If ffmpeg is not found on system PATH.
        VideoTooLongError: If the video duration exceeds max_duration_seconds.
        VideoDownloadError: If download fails or video is private/unavailable.
    """
    # 1. Verify ffmpeg presence
    check_ffmpeg_installed()

    if not url or not isinstance(url, str) or not url.strip():
        raise ValueError("A valid non-empty YouTube URL must be provided.")

    # 2. Check video metadata and duration before downloading
    info_meta = get_video_info(url)
    if info_meta.duration > max_duration_seconds:
        hours = info_meta.duration / 3600.0
        raise VideoTooLongError(
            f"Video duration ({hours:.1f} hours) exceeds the maximum allowed limit of 3.0 hours."
        )

    # Establish output directory (dedicated temp folder if None)
    if output_dir is None:
        target_dir = Path(tempfile.gettempdir()) / "lectureframes_temp"
    else:
        target_dir = Path(output_dir)

    target_dir.mkdir(parents=True, exist_ok=True)

    # Format selector prioritizing AVC/H.264 up to max_resolution (for universal OpenCV compatibility)
    format_selector = (
        f"bestvideo[height<={max_resolution}][vcodec^=avc]+bestaudio[acodec^=mp4a]/"
        f"best[height<={max_resolution}][vcodec^=avc]/"
        f"bestvideo[height<={max_resolution}]+bestaudio/"
        f"best[height<={max_resolution}]/"
        "best"
    )

    ydl_opts: dict[str, Any] = {
        "format": format_selector,
        "outtmpl": str(target_dir / "%(id)s.%(ext)s"),
        "merge_output_format": "mp4",
        "quiet": True,
        "no_warnings": True,
        "extractor_args": {"youtube": {"player_client": ["android", "web"]}},
    }

    node_path = _get_node_runtime()
    if node_path:
        ydl_opts["js_runtimes"] = {"node": {"path": node_path}}

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url.strip(), download=True)
            if not info:
                raise VideoDownloadError(f"Download returned empty info for URL: {url}")

            title = info.get("title", info_meta.title)
            video_id = info.get("id", info_meta.id)

            # Identify the final downloaded file path
            expected_filename = ydl.prepare_filename(info)
            candidate_path = Path(expected_filename)

            if candidate_path.exists():
                return DownloadResult(file_path=candidate_path, title=title)

            # Check if merged into .mp4
            mp4_candidate = candidate_path.with_suffix(".mp4")
            if mp4_candidate.exists():
                return DownloadResult(file_path=mp4_candidate, title=title)

            # Search target_dir for matching video_id
            for match in target_dir.glob(f"{video_id}.*"):
                if match.is_file():
                    return DownloadResult(file_path=match, title=title)

            raise VideoDownloadError(
                f"Video downloaded successfully, but the output file could not be found in {target_dir}."
            )

    except yt_dlp.utils.DownloadError as e:
        err_msg = str(e).lower()
        if "private" in err_msg:
            raise VideoDownloadError(f"Video '{url}' is private.") from e
        elif "unavailable" in err_msg or "this video is unavailable" in err_msg:
            raise VideoDownloadError(f"Video '{url}' is unavailable.") from e
        raise VideoDownloadError(f"Failed to download YouTube video '{url}': {e}") from e
    except Exception as e:
        if isinstance(e, VideoDownloadError):
            raise
        raise VideoDownloadError(f"Unexpected error while downloading '{url}': {e}") from e
