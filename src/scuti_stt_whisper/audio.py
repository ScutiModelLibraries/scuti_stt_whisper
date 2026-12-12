"""Decode uploaded audio for transcription."""

from __future__ import annotations

from io import BytesIO


def decode_audio(data: bytes) -> object:  # numpy NDArray[np.float32]
    """Decode any audio file to 16 kHz mono float32 samples with PyAV.

    Raises :class:`ValueError` when the bytes are not decodable audio.
    """
    import av
    import numpy as np

    SAMPLE_RATE = 16000

    try:
        container = av.open(BytesIO(data))
    except av.error.FFmpegError as exc:
        raise ValueError("uploaded file is not decodable audio") from exc
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)
    chunks: list = []
    try:
        if not container.streams.audio:
            raise ValueError("uploaded file is not decodable audio")
        for frame in container.decode(audio=0):
            for plane in resampler.resample(frame):
                chunks.append(plane.to_ndarray())
    except av.error.FFmpegError as exc:
        raise ValueError("uploaded file is not decodable audio") from exc
    finally:
        container.close()
    if not chunks:
        raise ValueError("uploaded audio holds no frames")
    return np.concatenate([chunk[0] for chunk in chunks]).astype("float32")
