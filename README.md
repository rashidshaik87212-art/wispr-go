# Wispr Go — Voice-First Udhaar Ledger

> **Don’t write it down. Just say it.**

Wispr Go is a voice-first digital *khata* (credit ledger) built for neighborhood *kirana* stores. Tap once, speak naturally in **English, Hinglish, Hindi/Marathi, Telugu, Tamil, or Kannada**, and the ledger updates balances, confirms entries aloud, and prepares polite WhatsApp reminders — hands-free.

## Features

- **Multilingual Voice & Text Commands**: Record credit (*udhaar*), payments/deductions, balance checks, weekly summaries, new customers, and undo/corrections using natural speech or typed commands across English, Hinglish, Hindi/Marathi (Devanagari), Telugu, Tamil, and Kannada.
- **Spoken Numbers & Ambiguity Checks**: Understands numeric and spoken Indian amounts (`"do sau chalis"`, `"sadhe teen sau"`, `"two forty"`), confirms entries `>= ₹1,000`, and disambiguates customers who share a name by locality.
- **Natural Neural Voice Replies**: Uses **ElevenLabs** (`eleven_multilingual_v2`) when an authorized API key is configured, with automatic fallback to local **Kokoro-82M ONNX** neural TTS (`tts_worker.py`) and browser `speechSynthesis`.
- **Interactive Ledger**: View total dues and per-customer history, add customers directly, add/remove amounts inline, clear balances, or delete individual entries.
- **Polite WhatsApp Reminders**: Generate non-shaming payment reminders, play them aloud, copy to clipboard, or open WhatsApp directly with automatic Indian phone number formatting (`+91`).
- **Offline-First Storage**: Customer accounts and transactions are stored locally in browser `IndexedDB` (`udhaar-ledger`).

## Project Structure

```text
wispr-go/
├── index.html          # Single-page web app (UI, IndexedDB storage, multilingual NLU, speech I/O)
├── server.js           # Node.js server (static hosting + /api/tts & /api/health)
├── tts_worker.py       # Persistent Kokoro ONNX neural TTS worker
├── requirements.txt    # Python dependencies for Kokoro neural TTS
├── Dockerfile          # Multi-runtime image (Node 22 + Python 3.12 + Kokoro ONNX models)
├── docker-compose.yml  # One-command container orchestration
├── .dockerignore       # Excludes local .env, .venv, and models from Docker build context
├── .env.example        # Sample environment variables
└── .gitignore          # Excludes .env, .venv/, models/, and caches
```

## Quick Start

### 1. Run with Docker Compose (Recommended)

```bash
cp .env.example .env   # Optional: add ELEVENLABS_API_KEY or customize PORT
docker compose up --build
```

Open `http://localhost:8080` in Chrome or Edge (the container includes Node.js, Python 3.12, `kokoro-onnx`, `soundfile`, and the Kokoro-82M ONNX model files).

### 2. Run Locally with Node.js (18+)

```bash
cp .env.example .env
# Optional: add your ElevenLabs API key (with Text-to-Speech permission) to .env
node server.js
```

To enable local Kokoro ONNX neural TTS without Docker:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
mkdir -p models
curl -fsSL -o models/kokoro-v1.0.int8.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx
curl -fsSL -o models/voices-v1.0.bin https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
node server.js
```

## Environment Variables

| Variable | Description | Default |
|---|---|---|
| `ELEVENLABS_API_KEY` | ElevenLabs API key with `text_to_speech` permission (optional) | — |
| `ELEVENLABS_VOICE_ID` | ElevenLabs voice ID | `EXAVITQu4vr4xnSDxMaL` |
| `KOKORO_HINDI_VOICE` | Kokoro voice for Hindi/Hinglish replies | `hf_alpha` |
| `KOKORO_EN_VOICE` | Kokoro voice for English replies | `bf_emma` |
| `KOKORO_SPEED` | Kokoro speech speed (`0.7`–`1.3`) | `0.98` |
| `PORT` | HTTP server port | `8080` |
