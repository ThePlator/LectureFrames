"""LectureFrames: Extract clean lecture slides and whiteboard notes from YouTube videos.

No transcripts, no LLMs. Runs entirely locally and produces note-ready PDFs.
"""

from lectureframes.config import Config, DEFAULT_CONFIG

__version__ = "0.1.0"
__all__ = ["Config", "DEFAULT_CONFIG", "__version__"]
