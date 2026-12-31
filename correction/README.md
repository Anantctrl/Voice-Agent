# correction

Problems found while testing the Dockerized Voice-Agent stack (Dec 2026).

| # | Name | File | Status |
|---|---|---|---|
| 1 | Unbounded concurrency / no backpressure in `antigravity-service` | `concurrency/problem-1-unbounded-concurrency.md` | Fixed (`max_concurrent_requests` + HTTP `429` + `504` timeout) |
| 2 | Adapter reports success when `agy` actually failed | `problem-2-false-success-on-cli-failure.md` | Fixed (`rc != 0` always fails + status allow-list + strict JSON) |
| 3 | Oversized or NUL prompt returns 502 instead of 400 (bridge) | `bridge/problem-3-prompt-argv-limits.md` | Fixed (`validate_prompt`: NUL -> `400`, >100 KB UTF-8 -> `413`) |
| 4 | Timeout/cancel kills only direct `agy`; helpers keep pipes open (adapter runner) | `problem-4-orphan-child-pipes.md` | Fixed (process-group kill on timeout/cancel/stop + `stdin=DEVNULL`) |
| 5 | `default_conversation_id` race and `/reset` resurrection (bridge) | `bridge/problem-5-default-conversation-race.md` | Fixed (`_session_epoch` + HTTP `409 session_busy` fast-fail) |
| 6 | `/health` reports healthy while `/ask` is failing (bridge) | `bridge/problem-6-shallow-health-check.md` | Fixed (enriched `/health` liveness + `/ready` `503` readiness probe) |
| 7 | Minor bridge hardening gaps | `bridge/problem-7-minor-hardening.md` | Fixed (`RecursionError` -> `400`, `Transfer-Encoding` -> `501`, validated env config, `/metrics` auth choice documented) |

All fixes are benchmarked side-by-side in the isolated `solver` sub-container (`Dockerfile.solver`, `docker compose --profile solver run --rm solver`, running `scripts/experiment_approaches.py` with zero `.env` and zero `agy` quota).

Note: the 80-concurrent burst is a synthetic overload test (not normal traffic for this
single-user architecture), but it is a legitimate production-readiness concern for shared,
exposed, or bursty deployments. See the "Is this realistic in production?" section in
`problem-1-unbounded-concurrency.md`.

Other observations recorded during the same test run (historical baseline — current status noted):

- **Conversation-state race / context leak:** **Fixed** — explicit `"conversation_id": ""` is isolated, and omitted-key races / `/reset` resurrection are prevented via `_session_epoch` + HTTP `409 session_busy`.
- **Detached background jobs:** **Fixed** — `AgentBridgeLLM.max_detached_jobs` caps and cancels oldest detached tasks on barge-in and on `aclose()`.
- **Timeout mismatch:** **Fixed** — `run_cli` propagates `TimeoutError`, server enforces `timeout_s + 2.0` returning HTTP `504`, and remote client uses `timeout_s + 5.0`.
- **No request/error logging / shallow health:** **Fixed** — `_log_request` logs `/ask`, `/reset`, and `>=400` responses; `/health` exposes degradation fields while `/ready` returns `503` when CLI is unavailable or degraded.
- **Memory growth** after heavy load (~190 MiB → ~444 MiB, partially retained): bounded by `max_concurrent_requests` + `429` fast-fail.
