# voice-agent-v2 — Sub-500ms Real-Time Voice AI Agent + Coding-Agent Bridge

Full-duplex voice AI engine: persistent Deepgram WebSocket STT + Silero VAD (ONNX, auto-downloaded on first run) + Groq streaming LLM + 2-tier clause chunker + streaming TTS (Cartesia / ElevenLabs), with generation-token cancellation, layered barge-in, optional WebRTC AEC3 echo cancellation, and an integrated bridge for **Antigravity**, **Claude Code**, and **OpenCode**.

Groq always stays active for direct conversation, intent routing, selective spoken summaries of coding-agent replies, and automatic fallback whenever a coding agent is offline or turned off.

Package layout: `src/voice_agent/` (`audio/`, `vad/`, `providers/`, `pipeline/`, `observability/`), with per-agent adapters in `src/voice_agent/providers/agents/` (`base.py`, `antigravity.py`, `opencode.py`, `claude.py`, `router.py`, `regex_rules.py`), plus zero-dependency `scripts/antigravity_stop_hook.py`.

## Prerequisites

- **Python 3.11+** (Windows, macOS, or Linux)
- **Live voice mode:** `GROQ_API_KEY`, `DEEPGRAM_API_KEY`, and `CARTESIA_API_KEY` (or `ELEVENLABS_API_KEY`) in `.env`
- **Typed `--text` mode:** Only `GROQ_API_KEY` is required (no mic, STT, or TTS needed)
- **macOS / Linux audio:** Install PortAudio (`brew install portaudio` / `sudo apt install portaudio19-dev`) and grant microphone permission to your terminal

## Quickstart (Clone & Run)

### Windows (PowerShell)
```powershell
git clone https://github.com/Anantctrl/Voice-Agent.git
cd Voice-Agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env   # add your own API keys
```

### macOS / Linux
```bash
git clone https://github.com/Anantctrl/Voice-Agent.git
cd Voice-Agent
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env          # add your own API keys
```

### Run modes
```bash
# Hardware / pipeline checks (no API keys needed)
voice-agent --list-devices
voice-agent --check-mic
voice-agent --no-audio

# Typed interactive mode (only GROQ_API_KEY needed; works even when Antigravity is off)
voice-agent --text
voice-agent --text --agent antigravity

# Live full-duplex voice mode (with debug telemetry)
voice-agent --debug
voice-agent --agent antigravity --debug
# Or with WebRTC AEC3 echo cancellation enabled:
# Windows PowerShell: $env:AEC_ENABLED="1"; voice-agent --debug
# macOS / Linux:      AEC_ENABLED=1 voice-agent --debug
```
*(You can also use `python -m voice_agent.main` anywhere `voice-agent` is shown.)*

`silero_vad.onnx` auto-downloads on first run and is git-ignored.

## Connecting to Antigravity, OpenCode, or Claude Code

All coding-agent outputs flow through:

```text
Coding Agent -> ResponseRingBuffer -> Groq (selective spoken summary) -> TTS / --text stdout
```

If the selected agent is turned off or unreachable (`AGENT_AUTO_FALLBACK=1`, default), Voice-Agent automatically falls back to Groq so you can keep talking or texting without interruption.

### Antigravity adapter (`agy -p`) + `Stop` hook
- Runs **`agy -p <prompt> --output-format json`** (or `stream-json` via `AGENT_ANTIGRAVITY_OUTPUT_FORMAT=stream-json`).
- Reuses **`--conversation <id>`** on every follow-up turn until you say `"new chat"`, `"delete chat"`, or `"delete all chats"`. If a saved ID is stale or belongs to the desktop app store (`conversation ... not found`), it automatically clears the ID and retries once fresh.
- Install `agy` and sign in once with your Google account — no `GEMINI_API_KEY` needed. If `agy` is not installed, `AGENT_AUTO_FALLBACK=1` routes seamlessly to Groq.
- Pair with the optional passive **`Stop` hook** to also hear finished desktop-app replies (`agy`'s own turns are deduplicated so they never double-speak):

```bash
voice-agent --install-hook     # safely merges into ~/.gemini/config/hooks.json
voice-agent --uninstall-hook   # removes only the voice-agent-bridge entry
```

### Routing (Hybrid 3-tier)
1. **Regex fast paths** (`agents/regex_rules.py`) handle exact switch/control commands and trivial acks in 0 ms with zero LLM tokens.
2. **Groq structured output** (`agents/router.py`, strict `json_schema`) routes paraphrased intents, STT typos, and single-call inline chat replies.
3. **Scored gate fallback** (`score_dispatch()`) keeps routing reliable whenever the structured router is disabled, times out, or errors.

### OpenCode & Claude Code
- **OpenCode:** Works automatically when `opencode` is installed and authenticated (`--agent opencode`).
- **Claude Code:** Works automatically when `claude` CLI is installed and authenticated (`--agent claude`).

## Voice / Text Commands

- **Switch backend:** `"switch to antigravity"`, `"switch to opencode"`, `"switch to claude"`, `"switch to groq"` (or `"default mode"`)
- **Switch model:** `"switch model to pro"`, `"use sonnet"`, `"what model am I using"`, `"list models"`
- **Conversations:** `"list chats"`, `"select number 2"`, `"continue in <name>"`, `"listen to all chats"`, `"new chat"`, `"delete chat"`, `"delete all chats"`
- **Control & status:** `"cancel the request"`, `"check buffer"`, `"connection status"`

## Development & Verification

```bash
pytest -q
ruff check .
mypy src
```

Never commit `.env` or live API keys. Use `.env.example` as the blank configuration template.
