"""faster-whisper (CTranslate2) transcription library, CPU only.

``download`` fetches the ``Systran/faster-whisper-base.en`` files
(model.bin, config.json, tokenizer.json, vocabulary.txt) into a folder.
``Whisper.load`` loads them with ``local_files_only=True`` and
``Whisper.transcribe`` decodes the audio bytes with PyAV (any container it
reads) and turns them into a :class:`Transcript`.

One transcription runs at a time per ``Whisper`` (an :class:`asyncio.Lock`
guards inference). Blocking work (loading, decoding, the model call) runs in a
worker thread via :func:`asyncio.to_thread`. Heavy packages are imported inside
functions so importing this package stays fast.
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .audio import decode_audio

_log = logging.getLogger(__name__)

BUILDS = ("int8", "float32")
DEFAULT_BUILD = "int8"  # build is the compute_type; both use the same files

FILES = ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")
_BASE = "https://huggingface.co/Systran/faster-whisper-base.en/resolve/main/"


@dataclass(frozen=True)
class Word:
    """One word with its start and end times (seconds)."""

    start: float
    end: float
    word: str


@dataclass(frozen=True)
class Segment:
    """One transcript segment."""

    id: int
    start: float
    end: float
    text: str
    words: tuple[Word, ...]


@dataclass(frozen=True)
class Transcript:
    """A complete transcription."""

    text: str
    language: str
    duration: float
    segments: tuple[Segment, ...]


async def download(
    folder: str | os.PathLike[str],
    build: str = DEFAULT_BUILD,
    *,
    client: Any = None,  # httpx.AsyncClient | None
) -> Path:
    """Download the base.en weights into `folder` and return it.

    Each file is streamed to `<name>.part` then moved into place with
    :func:`os.replace`. Existing files are skipped. A failed download raises
    :class:`RuntimeError`.
    """
    import httpx

    if build not in BUILDS:
        raise ValueError(f"build must be one of {', '.join(BUILDS)}, not {build!r}")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    own = client is None
    client = client or httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=30.0))
    try:
        for name in FILES:
            target = folder / name
            if target.is_file():
                continue
            part = folder / f"{name}.part"
            try:
                async with client.stream("GET", _BASE + name, follow_redirects=True) as response:
                    try:
                        response.raise_for_status()
                    except httpx.HTTPStatusError as exc:
                        raise RuntimeError(
                            f"download of {name} failed: {exc.response.status_code} {exc.response.reason_phrase}"
                        ) from exc
                    with part.open("wb") as handle:
                        async for chunk in response.aiter_bytes():
                            await asyncio.to_thread(handle.write, chunk)
                os.replace(part, target)
            except (httpx.HTTPError, OSError) as exc:
                try:
                    part.unlink()
                except OSError:
                    pass
                raise RuntimeError(f"download of {name} failed") from exc
    finally:
        if own:
            await client.aclose()
    return folder


class Whisper:
    """One loaded faster-whisper model that transcribes one clip at a time."""

    def __init__(self, model: Any, *, build: str, english_only: bool) -> None:
        self._model = model
        self._build = build
        self._english_only = english_only
        self._lock = asyncio.Lock()

    @classmethod
    async def load(
        cls,
        folder: str | os.PathLike[str],
        build: str = DEFAULT_BUILD,
        *,
        cpu_threads: int = 0,
        english_only: bool = True,
    ) -> "Whisper":
        """Load the downloaded weights in `folder` (CPU only, local_files_only=True).

        Raises :class:`ValueError` when `build` is not one of :data:`BUILDS` and
        :class:`FileNotFoundError` when `model.bin` is missing.
        """
        if build not in BUILDS:
            raise ValueError(f"build must be one of {', '.join(BUILDS)}, not {build!r}")
        folder = Path(folder)
        if not (folder / "model.bin").is_file():
            raise FileNotFoundError(f"model weights missing under {folder}: model.bin not found")

        from faster_whisper import WhisperModel

        def build_model() -> Any:
            return WhisperModel(
                str(folder),
                device="cpu",
                compute_type=build,
                cpu_threads=cpu_threads,
                local_files_only=True,
            )

        try:
            model = await asyncio.to_thread(build_model)
        except Exception as exc:
            raise RuntimeError("Whisper failed to load") from exc
        return cls(model, build=build, english_only=english_only)

    async def transcribe(
        self,
        audio: bytes,
        *,
        language: str | None = None,
        beam_size: int = 1,
        temperature: float = 0.0,
        word_timestamps: bool = False,
        vad_filter: bool = False,
    ) -> Transcript:
        """Transcribe an audio file (any container PyAV reads) into a :class:`Transcript`.

        `audio` is decoded to 16 kHz mono float32 samples with :func:`decode_audio`.
        With ``english_only`` (the default) any language but ``None``, ``""``,
        ``"auto"`` and ``"en"`` is a :class:`ValueError`. ``beam_size`` below 1
        becomes 1. Segments are read to the end inside the worker thread.
        """
        if self._english_only and language not in (None, "", "auto", "en"):
            raise ValueError(f"this model only knows English, not {language!r}")
        code = None if language in (None, "", "auto") else language
        beam_size = max(beam_size, 1)

        async with self._lock:
            try:
                return await asyncio.to_thread(
                    self._run, audio, code, beam_size, temperature, word_timestamps, vad_filter
                )
            except ValueError:
                raise
            except Exception as exc:
                raise RuntimeError("transcription failed") from exc

    def _run(
        self,
        audio: bytes,
        language: str | None,
        beam_size: int,
        temperature: float,
        word_timestamps: bool,
        vad_filter: bool,
    ) -> Transcript:
        samples = decode_audio(audio)
        segments, info = self._model.transcribe(
            samples,
            language=language,
            beam_size=beam_size,
            word_timestamps=word_timestamps,
            temperature=temperature,
            vad_filter=vad_filter,
        )
        segments = list(segments)  # read to the end inside the worker thread
        out: list[Segment] = []
        for index, segment in enumerate(segments):
            words = tuple(Word(w.start, w.end, w.word.strip()) for w in (segment.words or []))
            out.append(Segment(index, segment.start, segment.end, segment.text.strip(), words))
        text = " ".join(segment.text for segment in out if segment.text)
        duration = round(float(getattr(info, "duration", 0.0) or 0.0), 2)
        return Transcript(text, getattr(info, "language", "en") or "en", duration, tuple(out))
