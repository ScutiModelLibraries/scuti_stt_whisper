# scuti_stt_whisper

Whisper speech-to-text as a library: load the `Systran/faster-whisper-base.en` weights
from a folder and transcribe audio on the CPU, int8 or float32. No web server, no tokens,
no settings — other projects install it and call it. Weights are never fetched at
inference time; call `download()` once to fetch them from Hugging Face.

## Install

```bash
uv add "scuti-stt-whisper @ git+https://github.com/ScutiModelLibraries/scuti_stt_whisper.git"
```

## Example

```python
import asyncio

from scuti_stt_whisper import DEFAULT_BUILD, download, Whisper

async def main() -> None:
    await download("whisper", DEFAULT_BUILD)
    model = await Whisper.load("whisper", DEFAULT_BUILD)
    audio = open("speech.mp3", "rb").read()
    transcript = await model.transcribe(audio, word_timestamps=True)
    print(transcript.text)
    for segment in transcript.segments:
        print(segment.start, segment.end, segment.text)

asyncio.run(main())
```

## Interface

`BUILDS = ("int8", "float32")` and `DEFAULT_BUILD = "int8"`. The build is the
`compute_type` passed to faster-whisper; both builds load the same files.

```python
await download(folder, build=DEFAULT_BUILD, *, client=None)
```
Fetches `model.bin`, `config.json`, `tokenizer.json` and `vocabulary.txt` from
https://huggingface.co/Systran/faster-whisper-base.en/resolve/main/ into `folder`.
Files already present are skipped; each is streamed to a `.part` file and moved into
place on success. `build` must be one of `BUILDS` (else `ValueError`). Returns
`Path(folder)`.

```python
model = await Whisper.load(folder, build=DEFAULT_BUILD, *, cpu_threads=0, english_only=True)
transcript = await model.transcribe(audio, *, language=None, beam_size=1, temperature=0.0,
                                    word_timestamps=False, vad_filter=False)
```
`load()` runs the model on the CPU with `local_files_only=True` and raises
`FileNotFoundError` when `model.bin` is missing from `folder`. `transcribe()` decodes
`audio` (any container PyAV reads) to 16 kHz mono samples and returns a `Transcript`.
With `english_only` (the default) any `language` but `None`, `""`, `"auto"` and `"en"`
is a `ValueError`; `beam_size` below 1 becomes 1. Calls on one instance run one at a
time.

`Transcript` holds `text`, `language`, `duration` and `segments`; each `Segment` holds
`id`, `start`, `end`, `text` and `words`; each `Word` holds `start`, `end` and `word`.
