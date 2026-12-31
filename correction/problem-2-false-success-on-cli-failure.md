# Problem 2 — Bridge reports HTTP 200 success when `agy` actually failed

**Severity:** High
**Component:** `src/voice_agent/providers/agents/antigravity.py:40-57, 114-137, 275-281` (bridge adapter)

## Problem

`AntigravityAdapter.ask()` checks the exit code too late and only treats one status value as failure:

- `parse_agy_json()` returns `AgentResult(text=raw, status="done")` whenever stdout is not a single JSON object, even if `rc != 0`.
- `_result_from_obj()` only treats `status == "ERROR"` (or `is_error`) as error. Any other status (e.g. `FAILED`, `CANCELLED`) with empty `response` falls back to returning the raw stdout string as `text` with `status="done"`.
- In `ask()`: `if rc != 0 and not parsed.text:` only raises when stdout is empty. Non-empty plain-text stdout with `rc != 0` falls through to `return parsed.text` → server returns `200 {"ok": true, "text": "..."}`.

## Observed behaviour (adapter probe, Dec 2026)

Monkeypatched `run_cli` in `bridge_failure_probe.py`:

```json
{"case": "rc2_plain_stdout", "result": "RETURNED_SUCCESS", "reply": "panic: transport crashed", "last_status": "done"}
{"case": "rc0_unknown_status", "result": "RETURNED_SUCCESS", "reply": "{\"conversation_id\": \"c1\", \"status\": \"FAILED\", \"response\": \"\"}", "last_status": "done"}
```

Both cases should raise; instead the bridge would return HTTP `200 ok:true` with garbage as the assistant reply.

## Why this matters in this project

- Any `agy` crash, panic, version mismatch, or stdout warning printed outside JSON silently turns a failed run into a successful completion for `voice-agent-core`.
- The core ring buffer records `200` content as a normal assistant reply; no fallback/error surfacing occurs.
- Worst failure class: silent false success, invisible to metrics (`ask 200`), logs (`status=200`), and operator.

## Suggested fix

1. In `ask()`: treat `rc != 0` as failure unconditionally. Keep `parsed.text` when it came from a real `status == "error"` payload; otherwise include `stderr`/`stdout` tail.
2. In `_result_from_obj()`: allow-list success statuses (`SUCCESS`, `OK`, `DONE`, empty); treat anything else with empty `response` as error; do not use raw JSON stdout as `fallback` on error.
3. When `output_format == "json"` and stdout fails to parse, treat as protocol error rather than returning raw text as success.
4. Add unit tests for `rc != 0` + plain stdout, `rc != 0` + empty stdout, and unknown `status`.
