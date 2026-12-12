"""scuti_stt_whisper: faster-whisper transcription library, CPU only.

``import scuti_stt_whisper`` stays fast: heavy packages are imported inside
functions. Public names: :data:`BUILDS`, :data:`DEFAULT_BUILD`,
:func:`download`, :class:`Whisper`, :class:`Word`, :class:`Segment`,
:class:`Transcript` and :func:`decode_audio`.
"""

from .audio import decode_audio
from .engine import BUILDS, DEFAULT_BUILD, Whisper, download, Segment, Transcript, Word

__all__ = [
    "BUILDS",
    "DEFAULT_BUILD",
    "Whisper",
    "download",
    "Segment",
    "Transcript",
    "Word",
    "decode_audio",
]
