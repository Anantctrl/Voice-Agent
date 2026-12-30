# voice-agent-v2 — Sub-500ms Real-Time Voice AI Agent + Antigravity Bridge

Full-duplex voice AI engine: persistent Deepgram WebSocket STT + Silero VAD (ONNX, auto-downloaded on first run) + Groq streaming LLM + 2-tier clause chunker + streaming TTS (Cartesia / ElevenLabs), with generation-token cancellation, layered barge-in, optional WebRTC AEC3 echo cancellation, an `AckMessageQueue` with acknowledgements/retries/dead-lettering, and a dedicated **Google Antigravity** bridge (local `agy` CLI, passive `Stop` hook, or separate Docker container).

Groq always stays active for direct conversation, intent routing, selective spoken summaries of Antigravity replies, and automatic fallback whenever Antigravity is offline or turned off.

Package layout: `src/voice_agent/` (`audio/`, `vad/`, `providers/`, `pipeline/`, `observability/`, `services/`), with the Antigravity adapter and hybrid router in `src/voice_agent/providers/agents/` (`base.py`, `antigravity.py`, `router.py`, `regex_rules.py`), reliable delivery queue in `src/voice_agent/providers/message_queue.py`, containerized HTTP bridge in `src/voice_agent/services/antigravity_server.py`, plus zero-dependency `scripts/antigravity_stop_hook.py`.

## Prerequisites

- **Python 3.11+** (Windows, macOS, or Linux)
- **Live voice mode:** `GROQ_API_KEY`, `DEEPGRAM_API_KEY`, and `CARTESIA_API_KEY` (or `ELEVENLABS_API_KEY`) in `.env`
- **Typed `--text` mode:** Only `GROQ_API_KEY` is required (no mic, STT, or TTS needed)
- **macOS / Linux audio:** Install PortAudio (`brew install portaudio` / `sudo apt install portaudio19-dev`) and grant microphone permission to your terminal
- **Docker (optional):** Docker Engine + Docker Compose v2 if running Voice-Agent and Antigravity in separate containers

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

## Connecting to Antigravity (Developer Setup)

All Antigravity replies flow through:

```text
Voice / Text
  -> AgentBridgeLLM (3-tier router)
  -> Antigravity (local `agy -p` OR remote `antigravity-service` container)
  -> ResponseRingBuffer
  -> AckMessageQueue (ACK / NACK / backoff retry / dead-letter)
  -> Groq (selective spoken summary, cached across retries)
  -> TTS / --text stdout
```

If Antigravity is not installed, signed out, or unreachable (`AGENT_AUTO_FALLBACK=1`, default), Voice-Agent automatically falls back to Groq so you can keep talking or texting without interruption.

### Option A: Local Host (`agy` CLI + optional `Stop` hook)

1. **Install the Antigravity CLI (`agy`):**
   - **macOS / Linux:**
     ```bash
     curl -fsSL https://antigravity.google/cli/install.sh | bash
     ```
     *(Installs to `~/.local/bin/agy`, which Voice-Agent detects automatically.)*
   - **Windows:** Follow the official CLI guide at https://antigravity.google/docs/cli/reference.md. Voice-Agent checks `PATH` and `%LOCALAPPDATA%\agy\bin\agy.exe`.
   - Verify installation:
     ```bash
     agy --version
     ```
2. **Authenticate once:**
   ```bash
   agy
   ```
   Complete the Google sign-in prompt once. No `GEMINI_API_KEY` is needed.
3. **Configure `.env`** (copy from `.env.example`):
   ```env
   GROQ_API_KEY=your_groq_key
   DEEPGRAM_API_KEY=your_deepgram_key        # live voice mode only
   CARTESIA_API_KEY=your_cartesia_key        # or ELEVENLABS_API_KEY with TTS_PROVIDER=elevenlabs

   AGENT_BACKEND=antigravity
   AGENT_AUTO_FALLBACK=1
   AGENT_ANTIGRAVITY_OUTPUT_FORMAT=json      # "json" | "stream-json"
   AGENT_HOOK_ENABLED=1
   AGENT_HOOK_PORT=8765
   # Optional queue tuning:
   # AGENT_QUEUE_CAPACITY=32
   # AGENT_QUEUE_MAX_ATTEMPTS=4
   # AGENT_QUEUE_VISIBILITY_TIMEOUT_S=45
   ```
4. **(Optional) Install the passive `Stop` hook** to also hear finished replies from the Antigravity desktop app/IDE:
   ```bash
   voice-agent --install-hook     # safely merges into ~/.gemini/config/hooks.json
   voice-agent --uninstall-hook   # removes only the voice-agent-bridge entry
   ```
   Restart or reload Antigravity if hooks are cached. Voice-Agent listens on `http://127.0.0.1:8765/hook/antigravity` with a per-process token in `~/.voice_agent/hook_endpoint.json`, and deduplicates `agy`'s own turns so they never double-speak.
5. **Run and verify:**
   ```bash
   voice-agent --agent antigravity --debug          # live voice
   voice-agent --text --agent antigravity           # typed mode (no mic/STT/TTS)
   ```
   Say or type `"connection status"` and `"queue status"` to confirm:
   - `agy_cli` is active,
   - `Stop` hook is `listening` (if enabled), and
   - `AckMessageQueue` counters (`queued`, `in_flight`, `acked`, `retried`, `dead_letter`) are healthy.

**How `agy` sessions behave:**
- Reuses **`--conversation <id>`** on every follow-up turn until you say `"new chat"`, `"delete chat"`, or `"delete all chats"`.
- If a saved ID is stale or belongs to the desktop IDE store (`conversation ... not found`), `AntigravityAdapter` clears it and retries once fresh automatically.
- **Store separation:** The `agy` CLI stores transcripts under `~/.gemini/antigravity-cli/`, separate from the Antigravity desktop app/IDE tabs (`~/.gemini/antigravity/`). Tasks sent via `agy -p` appear in the CLI store (and Voice-Agent logs), not inside an open desktop chat tab. The `Stop` hook is strictly **one-way** (desktop reply → Voice-Agent TTS).

### Option B: Docker Compose (Two Separate Containers)

Runs **Voice-Agent** and **Antigravity** in isolated containers over a private Compose bridge network (`voice-net`):

| Service | Container | Dockerfile | Purpose |
|---|---|---|---|
| `voice-agent` | `voice-agent-core` | `Dockerfile.voice-agent` | Groq chat/router/summaries, `AckMessageQueue`, `ResponseRingBuffer`, chat store (mounts `.env` at runtime only) |
| `antigravity-service` | `voice-agent-antigravity` | `Dockerfile.antigravity` | Zero-dependency HTTP bridge on `:8780` wrapping Linux `agy` CLI (no `.env` API keys required) |

1. **Ensure `.env` exists** in the repo root (with at least `GROQ_API_KEY`; `.dockerignore` ensures `.env` is never baked into images and never mounted into `antigravity-service`).
2. **Build and start the Antigravity container:**
   ```bash
   docker compose up -d --build antigravity-service
   ```
   *(On a slow/offline network, you can build the container skeleton first with `docker compose build --build-arg INSTALL_AGY=0 antigravity-service` — `voice-agent` will cleanly receive HTTP `503` and fall back to Groq until `agy` is installed.)*
3. **Authenticate `agy` once inside the container** (persisted in the `antigravity_data` volume):
   ```bash
   docker compose exec antigravity-service agy
   ```
4. **Verify health from the host:**
   ```bash
   curl http://127.0.0.1:8780/health
   ```
   Expect `{"ok": true, "service": "antigravity", "cli_available": true, "active_path": "agy_cli", ...}`.
5. **Run Voice-Agent connected to `antigravity-service`:**
   ```bash
   docker compose run --rm voice-agent
   ```
   Compose automatically sets `AGENT_ANTIGRAVITY_SERVICE_URL=http://antigravity-service:8780`, disables the host loopback hook (`AGENT_HOOK_ENABLED=0`), and waits until `antigravity-service` reports `healthy`.
   *(Windows Docker Desktop has no native mic/speaker passthrough, so the container defaults to `--text --agent antigravity`.)*

**Optional service auth:** Set `AGENT_ANTIGRAVITY_SERVICE_TOKEN` in your shell or `.env` to require the `X-Bridge-Token` header on `POST /ask` and `POST /reset` (`GET /health` remains unauthenticated for Docker healthchecks).

**`antigravity-service` HTTP endpoints:**
- `GET /health` — returns service status and whether `agy` is available (no auth).
- `POST /ask` — body `{"prompt": "...", "model": "", "conversation_id": "", "output_format": "json"}`; returns `{"ok": true, "text": "...", "conversation_id": "...", "status": "done"}` (or `503` if `agy` is unavailable, triggering Groq fallback).
- `POST /reset` — clears the server's default conversation ID.

### Routing (Hybrid 3-tier)
1. **Regex fast paths** (`agents/regex_rules.py`) handle exact switch/control commands and trivial acks in 0 ms with zero LLM tokens.
2. **Groq structured output** (`agents/router.py`, strict `json_schema`) routes paraphrased intents, STT typos, and single-call inline chat replies.
3. **Scored gate fallback** (`score_dispatch()`) keeps routing reliable whenever the structured router is disabled, times out, or errors.

### Message Queue with Acknowledgements (`AckMessageQueue`)
- Serializes proactive deliveries (detached `agy -p` completions and `Stop` hook replies) so replies never race or vanish when a turn is busy.
- Lifecycle: `queued` → `in_flight` (visibility timeout lease) → `acked`, or `nack` (exponential backoff retry up to `max_attempts`, then moved to `dead_letter` while keeping buffer events available for `"check buffer"`).
- Caches generated Groq summaries on the message so retries never make duplicate Groq calls.

### Troubleshooting
- **Antigravity offline / not signed in:** Check `agy --version` (local) or `curl http://127.0.0.1:8780/health` (Docker). With `AGENT_AUTO_FALLBACK=1`, Groq continues answering automatically.
- **Voice prompts not visible in Antigravity Desktop UI:** Expected — `agy -p` writes to `~/.gemini/antigravity-cli/`, not the desktop IDE chat tabs. Check Voice-Agent terminal logs (`[bridge]` / `[antigravity full response]`) or the CLI transcript directory.
- **Desktop replies not spoken aloud locally:** Run `voice-agent --install-hook`, make sure `AGENT_HOOK_ENABLED=1`, and check `"listen to all chats"` if a specific conversation is pinned.
- **Docker `agy` download drops (133 MB tarball):** Build with `--build-arg INSTALL_AGY=0` first and rebuild with `INSTALL_AGY=1` on a steadier connection.

### Official Antigravity Links
- Hub: https://antigravity.google
- Full Docs Index (`llms.txt`): https://antigravity.google/llms.txt
- Getting Started: https://antigravity.google/docs/getting-started.md
- CLI Reference & Best Practices: https://antigravity.google/docs/cli/reference.md · https://antigravity.google/docs/cli/best-practices.md
- Hooks: https://antigravity.google/docs/hooks.md
- Skills, Rules, Plugins & MCP: https://antigravity.google/docs/skills.md · https://antigravity.google/docs/rules.md · https://antigravity.google/docs/plugins.md · https://antigravity.google/docs/mcp.md
- Permissions & Sandbox: https://antigravity.google/docs/permissions.md · https://antigravity.google/docs/sandbox.md
- Python SDK: https://github.com/google-antigravity/antigravity-sdk-python

## Observability & Load Testing (Prometheus, Grafana, Locust, k6)

### Prometheus & Grafana (live metrics)
- **`antigravity-service`** exposes `GET /metrics` on `:8780` (`antigravity_cli_available`, `antigravity_in_flight_requests`, `antigravity_requests_total`, `antigravity_request_duration_seconds_*`).
- **`voice-agent`** exposes `GET /metrics` on `:9108` when `METRICS_ENABLED=1` (enabled automatically in Docker Compose; exports `voice_agent_events_total`, `voice_agent_ttfa_ms`, `voice_agent_buffer_*`, `voice_agent_queue_*`, and `voice_agent_bridge_backend_info`).
- **Start monitoring:**
  ```bash
  docker compose up -d antigravity-service prometheus grafana
  ```
  - Prometheus UI: `http://127.0.0.1:9090` (config: `monitoring/prometheus/prometheus.yml`)
  - Grafana UI: `http://127.0.0.1:3000` (default `admin` / `admin`, override via `GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD`; auto-loads **Voice-Agent & Antigravity Overview** dashboard from `monitoring/grafana/dashboards/voice-agent.json`).

### Locust (Python load testing)
```bash
# Via Docker Compose web UI (http://127.0.0.1:8089):
docker compose --profile loadtest up locust

# Or locally (pip install -e ".[loadtest]"):
EXPECT_UNAVAILABLE=1 locust -f loadtest/locustfile.py --host http://127.0.0.1:8780 --headless -u 5 -r 1 -t 20s
```

### Grafana k6 (JS load testing with thresholds)
```bash
# Via Docker Compose (profiles keep load tests off during normal `up`):
docker compose --profile loadtest run --rm k6

# Override load parameters:
K6_VUS=10 K6_DURATION=60s EXPECT_UNAVAILABLE=0 docker compose --profile loadtest run --rm k6
```
*(Set `EXPECT_UNAVAILABLE=1` when `antigravity-service` was built with `INSTALL_AGY=0` so expected HTTP `503` responses pass checks cleanly.)*

## Voice / Text Commands

- **Switch backend:** `"switch to antigravity"`, `"switch to groq"` (or `"default mode"`)
- **Switch model:** `"switch model to pro"`, `"switch model to flash"`, `"what model am I using"`, `"list models"`
- **Conversations:** `"list chats"`, `"select number 2"`, `"continue in <name>"`, `"listen to all chats"`, `"new chat"`, `"delete chat"`, `"delete all chats"`
- **Control & status:** `"cancel the request"`, `"check buffer"`, `"queue status"`, `"connection status"`

## Development & Verification

```bash
pytest -q
ruff check .
mypy src
```

Never commit `.env` or live API keys. Use `.env.example` as the blank configuration template.
