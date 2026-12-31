# Problem 5 — `default_conversation_id` race and `/reset` resurrection

**Severity:** Medium (direct `/ask` clients only; core sends explicit ID)
**Component:** `src/voice_agent/services/antigravity_server.py:291-295, 345-350, 402-405`

## Problem

`default_conversation_id` is shared mutable state updated after a request completes:

- Callers that omit the `conversation_id` key read `self.default_conversation_id` when their request starts and write `adapter.conversation_id` back after completion.
- Two concurrent omitted-key requests both start from the same old conversation ID and run against the same `agy` conversation in parallel; last finisher wins the default.
- If `POST /reset` runs while an omitted-key request is in flight, the completing request writes the conversation ID back, resurrecting the session after reset.
- Explicit `"conversation_id": ""` isolation was fixed in current code (`has_conv_key` check) and is covered by tests.

## Observed behaviour

Code-path analysis (no live probe needed); deterministic with a controlled fake adapter:

```text
A: reads default="conv-1"  ── runs ── writes default="conv-1"  (after /reset)
B: reads default="conv-1"  ── runs in parallel with A on same conversation
POST /reset: default=""
```

Scope: `voice-agent-core` always sends `"conversation_id": self.conversation_id` (even `""`), so normal core traffic is isolated. Direct scripts/curl clients omitting the key hit this.

## Suggested fix

1. Add a session generation/epoch counter incremented by `/reset`; only write back `default_conversation_id` if the generation is unchanged.
2. Serialize or reject concurrent default-session requests (e.g. allow one active default-session request, return 429/409 for a second).
3. Alternatively require explicit `conversation_id` or treat omitted as fresh per request.
4. Add tests: two gated concurrent requests omitting key; `/reset` during in-flight request stays cleared.
