# Problem 6 — `/health` reports healthy while `/ask` is failing

**Severity:** Medium (operational)
**Component:** `src/voice_agent/services/antigravity_server.py:272-283, 432-463`; `Dockerfile.antigravity` healthcheck

## Problem

`/health` only reports process/CLI presence (`connection_status()` → `shutil.which("agy")`) plus concurrency counters. It does not reflect recent `/ask` outcomes.

- During quota exhaustion: `/health` returned `ok:true, cli_available:true, active_path:"agy_cli", active_asks:0` while every `/ask` returned `502` (`Individual quota reached...`).
- `agy` unauthenticated/expired token, broken browser/network, or upstream outage behaves the same: container stays `healthy`.
- Docker `HEALTHCHECK` hits `/health` every 10 s and passes.

## Observed behaviour (Dec 2026)

```text
GET /health -> {"ok": true, "cli_available": true, "active_asks": 0, "saturated": false, ...}
POST /ask   -> 502 {"ok": false, "code": "agent_error", "error": "Antigravity error: Individual quota reached..."}
docker ps   -> voice-agent-antigravity Up ... (healthy)
```

## Why this matters in this project

- Operations/restart logic trust Docker health; a stuck/auth-expired agent container looks fine and receives traffic.
- Problem 1 notes `/health` did not reflect saturation either; this extends that gap to upstream/auth failures.

## Suggested fix

1. Keep `/health` cheap for liveness; add `/ready` or readiness fields: `last_success_at`, `last_error_code`, `consecutive_failures`, `degraded`.
2. Consider failing readiness after N consecutive `/ask` upstream failures (not client 4xx / concurrency 429).
3. Optionally expose an explicit `/health?deep=1` active check; do not run `agy` per Docker probe.
