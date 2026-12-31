# Problem 7 — Minor bridge hardening gaps

**Severity:** Low
**Component:** `src/voice_agent/services/antigravity_server.py`

## Issues

| Area | Issue | Reference |
|---|---|---|
| Unhandled JSON recursion | Deeply nested JSON raises `RecursionError` from `json.loads`; handler catches only `UnicodeDecodeError` / `JSONDecodeError` → unhandled task exception, connection reset, metric records 500. | `antigravity_server.py:303-309` |
| Chunked bodies unsupported | Only `Content-Length` is read; `Transfer-Encoding: chunked` yields empty body → `400 prompt is required`. | `antigravity_server.py:204-217` |
| Unauthenticated metrics | `/health` and `/metrics` are handled before token auth; `/metrics` stays public when `ANTIGRAVITY_SERVICE_TOKEN` is set. | `antigravity_server.py:261-283, 285` |
| Startup config parsing | `int()` / `float()` on `ANTIGRAVITY_*` env values without fallback; malformed value crashes service at startup (crash loop). | `antigravity_server.py:434-444` |
| Raw stdout fallback | Non-JSON stdout is returned as a successful reply (see Problem 2). | `antigravity.py:40-57, 111` |

## Observed behaviour

- NUL/oversize prompts and malformed JSON were probed live; recursion/chunked/config gaps are code-path findings.
- Health stayed `ok` throughout all probes.

## Suggested fix

1. Catch `RecursionError` / `Exception` around body JSON parse and return `400 invalid json`.
2. Either support chunked decoding or reject `Transfer-Encoding` with clear `400`/`501`.
3. Move auth check before `/metrics` (or document intentional public metrics).
4. Validate env into typed config with defaults/clear startup error.
5. Add tests for each gap.
