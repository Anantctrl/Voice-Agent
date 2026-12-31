# Problem 1 — Unbounded concurrency / no backpressure in `antigravity-service`

**Severity:** High
**Component:** `src/voice_agent/services/antigravity_server.py` (container `voice-agent-antigravity`, port 8780)

## Problem

The Antigravity HTTP bridge accepts every incoming connection and runs `agy -p` for each
`POST /ask` without any concurrency limit, queue, or rate limit:

- `AntigravityServiceServer.start()` creates a plain `asyncio.start_server(...)`
  (`antigravity_server.py:73-76`); every client connection becomes an independent task.
- `_handle_client()` builds a new `AntigravityAdapter` and calls `await adapter.ask(prompt)`
  (`antigravity_server.py:196-204`). There is no `asyncio.Semaphore`, worker pool,
  queue, or `429`/`503` rejection path.
- Each `/ask` spawns an `agy` process and blocks up to `ANTIGRAVITY_TIMEOUT_S`
  (default `120s`, `docker-compose.yml:13`).

## Observed behaviour (Docker stress test, Dec 2026)

Requests: `POST http://127.0.0.1:8780/ask`, unique prompt per request,
`"conversation_id": ""`, `output_format: "json"`.

| Wave | Concurrency | Result | Wall time | Latency (min / p50 / max) |
|---|---|---|---|---|
| burst5  | 5  | 5/5 OK   | 11.25s | 9.3 / 9.6 / 11.2s |
| burst10 | 10 | 10/10 OK | 14.23s | 7.2 / 8.3 / 14.2s |
| burst20 | 20 | 20/20 OK | 20.75s | 6.6 / 11.8 / 20.8s |
| burst40 | 40 | 40/40 OK | 41.14s | 9.9 / 17.8 / 41.1s |
| burst80 | 80 | **0/80 OK** | 153.11s | all ≈153s |

Every request in the 80-concurrent burst returned HTTP 502:

```json
{"ok": false, "code": "agent_error", "error": "Agent command timed out after 120s"}
```

- Latency degrades continuously with concurrency (median 9.6s → 17.8s from 5 → 40 concurrent).
- At 80 concurrent, all requests exceed the 120s timeout and fail together — a hard cliff.
- `/health` stayed `200 OK` and the container stayed `healthy` the whole time.
- A single follow-up request succeeded in 10.01s, so the service does not crash; it just
  cannot drain work in time.
- Container memory grew from ~190 MiB idle to ~444 MiB after the waves (~274 MiB after
  recovery); `agy` child processes did not linger.

## Why this matters in this project

Normal traffic from `voice-agent-core` cannot generate 80 concurrent calls:

- Text mode (what the Docker `voice-agent-core` runs) is strictly sequential
  (`main.py:509-528`) — max 1 in-flight `/ask`.
- Voice mode allows one active turn (`session.py:766-767`), so normal use is 1; barge-in
  can detach jobs and exceed 1 (`agent_bridge.py:650-667`) but not realistically 80.
- However, port `127.0.0.1:8780` is published on the host and `AGENT_ANTIGRAVITY_SERVICE_TOKEN`
  is empty by default (no auth), so any local process/script can send unbounded parallel
  requests directly to the bridge — which is what the stress test did.

## Is this realistic in production?

**As normal steady-state traffic: no.** The project is single-user and single-core:

- Text mode (the Docker default) is strictly sequential — max 1 in-flight `/ask`
  (`main.py:509-528`).
- Voice mode allows one active turn at a time (`session.py:766-767`). Barge-in can detach a
  job and start another (`agent_bridge.py:650-667`), so realistic peak for one user is
  roughly 2–3, not 80.
- Each `voice-agent-core` has its own bridge URL and adapter; there is no fan-out,
  scheduler, or background job system calling `/ask`.

The 80-burst was a synthetic stress test sent directly to the published port, bypassing
`voice-agent-core`. It tests beyond the design envelope, not average traffic.

**As an overload/failure scenario: yes, it is possible in production**, and a
production-ready system should handle it gracefully rather than fail as a whole:

1. **Misbehaving/local clients:** `127.0.0.1:8780` is published and unauthenticated by
   default (`AGENT_ANTIGRAVITY_SERVICE_TOKEN` empty). Any local script, plugin, or leftover
   process can hit it directly.
2. **Multi-client/fan-out deployments:** if several `voice-agent-core` instances or an API
   gateway share one `antigravity-service`, concurrency scales with clients and 40–80
   concurrent is reachable.
3. **Retry storms / bursts:** clients with timeouts shorter than the server's ~153s error
   path retry while the original request is still running, multiplying in-flight work;
   startup bursts after downtime do the same.
4. **Upstream quota:** each request spawns an `agy` call to Google's backend; even 40
   concurrent could hit upstream rate limits before the 120s local timeout.

**What production-readiness would require** (and what the stress test showed is missing):
bounded concurrency (a semaphore/worker pool sized to expected users × headroom, e.g.
8–16 for single-user), fast-fail `429`/`503` instead of accepting everything and timing out
at 120s, health/readiness that reflects saturation, per-request logging and metrics, and
memory monitoring. The `default_conversation_id` leak found in the same test run is a real
bug that can occur in normal single-user use and is unrelated to the 80-request load.

## Additional related gaps

- No request/error logging in `antigravity_server.py`: the 80 failures left zero entries in
  `docker logs voice-agent-antigravity` (only startup lines).
- `/health` does not reflect `/ask` saturation, so the Docker healthcheck reports healthy
  while every `/ask` is timing out.
- The 502s arrive at ~153s (120s CLI timeout + ~33s overhead), so clients with a shorter
  timeout give up without receiving the server's error body.

## Suggested fix

1. Add a bounded semaphore / worker pool around `adapter.ask(...)` (e.g.
   `asyncio.Semaphore(max_concurrent_requests)`, default 8–16) and return HTTP `429` or `503`
   with `{"ok": false, "code": "busy", "error": "..."}` when saturated (or queue with a
   bounded wait).
2. Log each request's prompt length, duration, status, and error (never log tokens/secrets).
3. Make `/health` optionally report in-flight count / saturation.
4. Set `AGENT_ANTIGRAVITY_SERVICE_TOKEN` when the port is reachable by untrusted local
   processes, and keep the bind to `127.0.0.1`.
