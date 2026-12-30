# correction

Problems found while testing the Dockerized Voice-Agent stack (Dec 2026).

| # | Name | File |
|---|---|---|
| 1 | Unbounded concurrency / no backpressure in `antigravity-service` | `problem-1-unbounded-concurrency.md` |

Note: the 80-concurrent burst is a synthetic overload test (not normal traffic for this
single-user architecture), but it is a legitimate production-readiness concern for shared,
exposed, or bursty deployments. See the "Is this realistic in production?" section in
`problem-1-unbounded-concurrency.md`.

Other observations recorded during the same test run:

- **Conversation-state race / context leak:** the bridge's `default_conversation_id` is
  overwritten by every successful `/ask`, even when the caller passes
  `"conversation_id": ""` to start fresh; later requests that omit `conversation_id`
  silently join that conversation.
- **Detached background jobs:** in voice mode, barge-in detaches the in-flight
  `adapter.ask` task (`agent_bridge.py:650-667`) and starts a new one with no cap; only the
  latest job is tracked by `_active_job`, and all share the adapter's `conversation_id`.
- **Timeout mismatch:** server returns 502 at ~153s while internal timeout is 120s and
  `_ask_remote` uses `timeout_s + 5.0`.
- **No request/error logging** in the bridge; health stays green during `/ask` outages.
- **Memory growth** after heavy load (~190 MiB → ~444 MiB, partially retained).
