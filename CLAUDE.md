# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

A Windows desktop app for real-time English→Korean translation during Teams/Zoom meetings. Single-file Python/Tkinter application (`meeting_assistant.py`) that captures system audio, runs speech-to-text, and streams Korean translations.

## How to Run

```bash
# Install dependencies
pip install anthropic pyaudiowpatch faster-whisper numpy deepgram-sdk

# Run
python meeting_assistant.py
# Or use run.bat (launches windowless via pythonw)
```

## API Keys

Keys are loaded from `key.txt` in the project root (env vars take precedence):
```
ANTHROPIC_API_KEY=sk-ant-...
DEEPGRAM_API_KEY=...
```
**Never commit `key.txt`** — it contains real credentials.

## Architecture

Everything lives in `meeting_assistant.py` — a single `MeetingAssistant` class with three concurrent pipelines connected by queues:

```
[WASAPI Loopback] → audio_queue → [STT] → translate_queue → [Claude API] → UI
```

### Audio Capture
- Uses `pyaudiowpatch` to capture system output audio via WASAPI Loopback
- Auto-detects the default output device's loopback counterpart
- Stereo→mono conversion, 16kHz resampling for Whisper

### STT (Two Modes)
- **Whisper mode**: `faster-whisper` with GPU (CUDA float16) or CPU (int8). Models: base/small/medium/distil variants. Processes 5-second audio chunks from `audio_queue`.
- **Deepgram mode**: Streaming via `deepgram-sdk` v4+ with event-based API (`EventType.MESSAGE`). Shows interim results in gray, confirmed results in white.

### Translation
- Claude API via `anthropic` SDK with streaming (`messages.stream()` + `text_stream`)
- Token-by-token display in the Korean panel
- Supports Haiku and Sonnet model toggle
- Korean→English reverse translation uses meeting context (last 5 lines)

### Threading Model
- **Main thread**: Tkinter UI event loop
- **Audio thread**: `_capture_loop()` or `_deepgram_loop()`
- **STT thread**: `_stt_loop()` (Whisper mode only)
- **Translation thread**: `_translate_loop()`
- All UI updates go through `self.root.after(0, callback)` for thread safety

### GPU Setup
`_setup_cuda_path()` adds nvidia cublas/cudnn bin directories to PATH at startup so `ctranslate2` can find CUDA DLLs. `detect_device()` checks CUDA availability.

## Key Patterns

- Lazy initialization: heavy components (PyAudio, Whisper, Claude client) load on first start, not at import
- Whisper hallucination filter: known false-positive phrases are skipped (empty, "Thank you.", etc.)
- UI uses `PanedWindow` with draggable sashes for resizable English/Korean/Input panels
- Font: Noto Sans KR for Korean text, Segoe UI for English, Consolas for mono
- Window is always-on-top with 95% opacity for overlay use during meetings

## Platform

Windows only (WASAPI Loopback is a Windows audio API). Requires Python 3.9+.
