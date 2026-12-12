# scuti_stt_whisper

faster-whisper transcription library: load `Systran/faster-whisper-base.en` weights
from a folder and transcribe audio on the CPU, int8 or float32. No web server,
admin page, tokens, settings files or Docker. Other projects install it and call it.

## Layout

- `pyproject.toml` — hatchling, `requires-python = ">=3.12"`, version `0.1.0`, src layout;
  only the dependencies this task names: `faster-whisper>=1.1`, `av>=14.0`, `numpy`,
  `httpx>=0.27`
- `src/scuti_stt_whisper/__init__.py` — exports the public names (`__all__`); code lives in
  `engine.py` and `audio.py` beside it
- `README.md` — what it does, how to install with `uv add`, one runnable asyncio example
- `AGENTS.md` and `CLAUDE.md` (exactly `@AGENTS.md`); `CHANGELOG.md` with the `0.1.0` entry
- `LICENSE` and `.gitignore` stay as they are

## Rules

- Public calls that load, transcribe or download are `async`; blocking work runs with
  `asyncio.to_thread`
- A `Whisper` instance guards inference with one `asyncio.Lock`, so calls on it run one
  at a time
- Import heavy model packages (`faster_whisper`, `av`, `numpy`) inside functions, so
  importing the package stays fast
- Errors are standard: `ValueError` bad input, `FileNotFoundError` missing weights,
  `RuntimeError` engine failure; messages hold no secrets and chain the cause
- No shared base package and no imports from LocalRouter

## download()

`download(folder, build=DEFAULT_BUILD, *, client=None)` streams each weight file
(`model.bin`, `config.json`, `tokenizer.json`, `vocabulary.txt`) to a `.part` file in
chunks (writes off the event loop), then `os.replace`s it, removing `.part` on failure
and skipping files that already exist. `build` must be one of `BUILDS`.

## Do not

Do not write or run tests, commit, create a branch or worktree, or touch files outside
this library.
