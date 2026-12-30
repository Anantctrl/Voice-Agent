# Fixed — Antigravity bridge hardening

Solution commit: `c8a1ef9` (see `solution.patch`).

## What changed

- **Backpressure:** `antigravity_server.py` caps concurrent `/ask` at 8 (`ANTIGRAVITY_MAX_CONCURRENT`); excess returns `429 {"ok":false,"code":"busy"}` in <60ms instead of timing out. Health/metrics expose active/saturated/rejected counts.
- **Conversation isolation:** only requests omitting `conversation_id` update `default_conversation_id`; explicit `""` no longer leaks into other callers.
- **Detached barge-in jobs:** capped at 3 in `agent_bridge.py`; oldest is cancelled; `aclose()` cancels all.
- **Observability:** per-request logs; `/metrics` on antigravity `:8780` and core `:9108`; Prometheus + Grafana compose services; Locust + k6 load tests.
- **Timeout margin:** client `timeout_s + 15s`, server `timeout_s + 2s`.

## Verification

- `pytest -q`: **160 passed** · `ruff check .`: clean · `mypy src`: clean.
- Stress retest (same 7 waves): `burst5` 5/5; every wave admits exactly 8 and rejects the rest with fast 429; `burst80` done in **10.6s** (72×429 + 8 upstream) vs old **153s / 0-80**.
- Health stayed 200; memory flat 182→193 MiB (old: →444 MiB); logs/metrics now record `200=5, 429=162, 502=48`.
- After `burst5`, upstream Antigravity quota hit (`Individual quota reached`, resets ~146h) — all admitted calls after that returned 502 quota error, so successful completions couldn't be re-stressed.

## Known gaps

- **504 branch is unreachable on the real path:** `run_cli()` raises `RuntimeError` at `timeout_s` before `wait_for(timeout_s+2)` fires → still HTTP 502. The unit test fakes a sleep, so it misses this.
- Load tests can mask failure: k6/Locust count 429/503 as success by default; locust sets `VOICE_AGENT_METRICS_URL` without depending on `voice-agent`.
- 429 maps to generic `RuntimeError` in the bridge; no Groq fallback (only 503 does).
- Metrics: raw request path used as `endpoint` label (cardinality); `/metrics` unauthenticated; text-mode `ttfa_ms` measures full turn; summary lacks `_sum`.
- Detached jobs share one adapter conversation state; cancellation race if `_active_job` was replaced.
- `INSTALL_AGY=1` Docker rebuild fails here; container 2 was verified with the new code, `voice-agent-core` still runs the old image.

Raw retest data: `stress_fixed_results.json`.
