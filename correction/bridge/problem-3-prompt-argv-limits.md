# Problem 3 — Oversized or NUL prompt returns 502 `agent_error` instead of 400

**Severity:** Medium
**Component:** `src/voice_agent/services/antigravity_server.py:31, 315-321`; `src/voice_agent/providers/agents/antigravity.py:184-190`

## Problem

The HTTP layer allows up to `MAX_BODY_BYTES = 2 MB`, but the prompt is passed to `agy` as a single `argv` element (`agy -p <prompt>`). Linux limits one argument to `MAX_ARG_STRLEN` ≈ 128 KiB and forbids NUL bytes.

- No prompt byte-length or NUL validation in `/ask`.
- `create_subprocess_exec` raises `OSError(E2BIG)` / `ValueError("embedded null byte")`.
- Server catches it as generic `Exception` → HTTP `502 {"ok": false, "code": "agent_error", "error": "..."}` instead of a client error.

## Observed behaviour (live bridge probe, Dec 2026)

| Request | Status | Elapsed | Body |
|---|---|---|---|
| `{"prompt": "a" × 140000}` | 502 | 0.13 s | `[Errno 7] Argument list too long: '/home/appuser/.local/bin/agy'` |
| `{"prompt": "hello\u0000world"}` | 502 | 0.04 s | `embedded null byte` |
| `{"prompt": ""}` | 400 | 0.03 s | `prompt is required` |

Bridge stayed healthy afterwards (`active_asks=0`), so this is error-classification/validation, not a crash.

## Why this matters in this project

- Core sends normal short transcripts, so this is mostly reachable by direct clients/scripts or pathological long voice transcripts (e.g. pasted logs/files).
- A client error is mislabeled as upstream failure; retries/fallbacks may be triggered for input that can never succeed.
- The 2 MB body limit advertises capacity the process layer cannot actually accept.

## Suggested fix

1. In `/ask`: reject `"\x00" in prompt` and `len(prompt.encode("utf-8")) > MAX_PROMPT_BYTES` (e.g. `100_000`) with `400`/`413` and a clear `code` (`invalid_prompt` / `prompt_too_long`).
2. Align `MAX_BODY_BYTES` documentation with the real argv ceiling, or pass large prompts via stdin/file if `agy` supports it.
3. Add tests for oversized and NUL prompts asserting 4xx and no 502.
