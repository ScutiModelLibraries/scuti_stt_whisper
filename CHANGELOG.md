# Changelog

## 0.1.0

The `STT_Whisper_Model` service became the `scuti_stt_whisper` library: no web server,
tokens or settings; just `Whisper.load()` and `Whisper.transcribe()` plus `download()`
for the weights. The service lives on at git tag `service-final`; this repo keeps only
the library, `pyproject.toml`, `README.md`, `AGENTS.md`, `CLAUDE.md`, `LICENSE` and
`.gitignore`.
