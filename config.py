"""Root-level configuration shortcut for LectureFrames.

Re-exports Config and DEFAULT_CONFIG from lectureframes.config.
"""

from lectureframes.config import DEFAULT_CONFIG, Config

__all__ = ["Config", "DEFAULT_CONFIG"]
