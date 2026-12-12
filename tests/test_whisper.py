import asyncio
import sys
import types

import httpx
import pytest


def _handler(request):
    if request.url.host != "cdn.test":
        return httpx.Response(302, headers={"location": "https://cdn.test" + request.url.path})
    return httpx.Response(200, content=b"weights")


@pytest.fixture
def hub(monkeypatch):
    """Every AsyncClient, the library's own or the caller's, talks to the fake hub."""
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda *a, **kw: real(*a, transport=httpx.MockTransport(_handler), **kw))


def check_download(download, build, expected, folder):
    async def go():
        await download(folder / "own", build)
        async with httpx.AsyncClient() as client:
            await download(folder / "passed", build, client=client)

    asyncio.run(go())
    for root in ("own", "passed"):
        for name in expected:
            assert (folder / root / name).read_bytes() == b"weights"
    assert not list(folder.rglob("*.part"))
    with pytest.raises(ValueError):
        asyncio.run(download(folder, "../nope"))

from scuti_stt_whisper import Whisper, download, engine

FILES = ["model.bin", "config.json", "tokenizer.json", "vocabulary.txt"]


def test_download(hub, tmp_path):
    check_download(download, "int8", FILES, tmp_path)


def test_transcribe(monkeypatch, hub, tmp_path):
    word = types.SimpleNamespace(start=0.0, end=0.5, word=" hello")
    segment = types.SimpleNamespace(start=0.0, end=1.0, text=" hello ", words=[word])

    class Model:
        def __init__(self, *a, **kw):
            assert kw["local_files_only"] and kw["device"] == "cpu"

        def transcribe(self, samples, **kw):
            assert kw["beam_size"] == 1
            if samples == "boom":
                raise KeyError("engine")
            return iter([segment]), types.SimpleNamespace(language="en", duration=1.0)

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=Model))
    monkeypatch.setattr(engine, "decode_audio", lambda data: data.decode())

    async def go():
        with pytest.raises(FileNotFoundError):
            await Whisper.load(tmp_path)
        await download(tmp_path)
        model = await Whisper.load(tmp_path)
        result = await model.transcribe(b"ok", beam_size=0, word_timestamps=True)
        assert result.text == "hello" and result.segments[0].words[0].word == "hello"
        with pytest.raises(ValueError):
            await model.transcribe(b"ok", language="fr")
        with pytest.raises(RuntimeError):
            await model.transcribe(b"boom")

    asyncio.run(go())
