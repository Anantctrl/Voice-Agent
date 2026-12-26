"""Groq structured-output intent router (replaces large regex rule tables)."""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any, Literal

from voice_agent.providers.agents.base import AgentBackend

log = logging.getLogger("voice_agent.router")

RouteAction = Literal[
    "dispatch",
    "ask_confirm",
    "chat",
    "waiting",
    "ack",
    "cancel",
    "switch_backend",
    "switch_model",
    "cancel_request",
    "delete_chat",
    "delete_all_chats",
    "list_chats",
    "continue_chat",
    "unpin_chat",
    "new_chat",
    "flush_buffer",
    "queue_status",
    "model_status",
    "list_models",
    "connection_status",
]

ALLOWED_ACTIONS: tuple[RouteAction, ...] = (
    "dispatch",
    "ask_confirm",
    "chat",
    "waiting",
    "ack",
    "cancel",
    "switch_backend",
    "switch_model",
    "cancel_request",
    "delete_chat",
    "delete_all_chats",
    "list_chats",
    "continue_chat",
    "unpin_chat",
    "new_chat",
    "flush_buffer",
    "queue_status",
    "model_status",
    "list_models",
    "connection_status",
)

_ALLOWED_SET = frozenset(ALLOWED_ACTIONS)
_ALLOWED_BACKENDS = frozenset({"groq", "antigravity", "claude", "opencode"})
_TRIVIAL_ACKS = frozenset({
    "ok", "okay", "k", "alright", "cool", "nice", "sure", "yep", "yup",
    "yeah", "yes", "no", "nope", "hm", "hmm", "mm", "mhm", "done", "got it",
})

ROUTE_JSON_SCHEMA: dict[str, Any] = {
    "name": "voice_route",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": list(ALLOWED_ACTIONS)},
            "backend": {
                "anyOf": [
                    {"type": "string", "enum": ["groq", "antigravity", "claude", "opencode"]},
                    {"type": "null"},
                ]
            },
            "model": {"type": ["string", "null"]},
            "query": {"type": ["string", "null"]},
            "reply": {"type": ["string", "null"]},
            "confidence": {"type": "number"},
            "reason": {"type": "string"},
        },
        "required": [
            "action",
            "backend",
            "model",
            "query",
            "reply",
            "confidence",
            "reason",
        ],
        "additionalProperties": False,
    },
}

ROUTER_SYSTEM_PROMPT = (
    "You classify spoken or typed utterances for a Voice-Agent bridge controlling "
    "coding agents (antigravity, claude, opencode) and direct chat (groq). "
    "Determine intent by meaning, tolerating STT typos ('end gravity'/'and gravity'/"
    "'integrity'/'anteriority' = antigravity, 'grok'/'default mode' = groq, "
    "'open code' = opencode). "
    "Rules: "
    "'switch/go/move to <agent>' -> switch_backend (set backend). "
    "'switch model to <name>' / 'use pro/sonnet/flash' -> switch_model (set model, optional backend). "
    "'select/open/continue <chat name or number>' -> continue_chat (put name/number in query). "
    "'listen to all chats' / 'unpin' -> unpin_chat. "
    "'cancel/stop/abort the running task' -> cancel_request. "
    "'how are you connected' / 'connection status' -> connection_status. "
    "'check buffer' / 'read latest response' -> flush_buffer (never for short echo fragments). "
    "New coding, file, terminal, MCP, report, or inspection tasks, AND requests to "
    "send/text/tell/say/ask something to the active coding agent (e.g. 'send hi to "
    "antigravity', 'text hi', 'ask a report on it', 'create a report') -> dispatch "
    "(put the concise message/task in query when helpful). "
    "Ambiguous utterances -> ask_confirm. "
    "Short greetings/smalltalk/meta questions -> chat, and fill 'reply' with 1 concise "
    "conversational sentence strictly grounded in the provided bridge state and buffer snapshot "
    "(never invent missing outputs). "
    "Bare acknowledgements ('okay', 'cool') -> ack. Waiting phrases ('still waiting') -> waiting. "
    "Short mangled STT fragments ('Gravity. Squire.') -> chat or ack, never dispatch. "
    "When Pending confirmation is not 'none': 'yes'/'send it'/'go ahead' -> dispatch "
    "(and set query to the pending utterance); 'answer yourself'/'use groq' -> chat; "
    "'no'/'skip'/'don't send' -> cancel."
)


@dataclass(frozen=True)
class RouteDecision:
    """Validated structured routing output produced by :class:`GroqRouter`."""

    action: RouteAction
    backend: AgentBackend | None = None
    model: str | None = None
    query: str | None = None
    reply: str | None = None
    confidence: float = 0.0
    reason: str = "structured_router"


def parse_route_decision(raw: str) -> RouteDecision | None:
    """Validate structured JSON output into a :class:`RouteDecision`."""
    s = (raw or "").strip()
    if not s:
        return None
    try:
        data = json.loads(s)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    action = str(data.get("action") or "").strip().lower()
    if action not in _ALLOWED_SET:
        return None
    raw_backend = data.get("backend")
    backend: AgentBackend | None = (
        raw_backend  # type: ignore[assignment]
        if isinstance(raw_backend, str) and raw_backend in _ALLOWED_BACKENDS
        else None
    )
    raw_model = data.get("model")
    model = raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else None
    raw_query = data.get("query")
    query = raw_query.strip() if isinstance(raw_query, str) and raw_query.strip() else None
    raw_reply = data.get("reply")
    reply = raw_reply.strip() if isinstance(raw_reply, str) and raw_reply.strip() else None
    raw_conf = data.get("confidence", 0.0)
    try:
        conf = max(0.0, min(1.0, float(raw_conf)))
    except (TypeError, ValueError):
        conf = 0.0
    reason = str(data.get("reason") or "structured_router").strip()
    return RouteDecision(
        action=action,  # type: ignore[arg-type]
        backend=backend,
        model=model,
        query=query,
        reply=reply,
        confidence=round(conf, 2),
        reason=reason,
    )


def fallback_route(user_text: str) -> RouteDecision:
    """Minimal regex-free fallback when Groq structured routing is off or fails."""
    cleaned = " ".join((user_text or "").lower().strip(" .,!?\"'").split())
    if not cleaned or cleaned in _TRIVIAL_ACKS:
        return RouteDecision(action="ack", confidence=0.0, reason="fallback:ack")
    return RouteDecision(action="ask_confirm", confidence=0.45, reason="fallback:confirm")


class GroqRouter:
    """Calls Groq with strict ``json_schema`` structured output for intent routing."""

    def __init__(
        self,
        client: Any,
        model: str,
        *,
        timeout_s: float = 3.5,
        max_tokens: int = 512,
        reasoning_effort: str | None = "low",
    ):
        self.client = client
        self.model = model
        self.timeout_s = max(0.5, float(timeout_s))
        self.max_tokens = max(128, int(max_tokens))
        self.reasoning_effort = reasoning_effort

    async def route(
        self,
        user_text: str,
        *,
        active_backend: AgentBackend,
        active_model: str,
        buffer_snapshot: str,
        pending_confirm: str | None = None,
    ) -> RouteDecision | None:
        """Return a structured :class:`RouteDecision`, or ``None`` on timeout/error."""
        user_content = (
            f"Active backend: {active_backend}\n"
            f"Active model: {active_model or 'default'}\n"
            f"Pending confirmation: {pending_confirm or 'none'}\n"
            f"Latest buffer event: {buffer_snapshot}\n"
            f"User utterance: {user_text}"
        )

        async def _call() -> str:
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": ROUTE_JSON_SCHEMA,
                },
                "temperature": 0.0,
                "max_tokens": self.max_tokens,
            }
            if self.reasoning_effort:
                try:
                    resp = await self.client.chat.completions.create(
                        **kwargs, reasoning_effort=self.reasoning_effort
                    )
                except Exception as e:
                    if "reasoning_effort" not in str(e).lower():
                        raise
                    resp = await self.client.chat.completions.create(**kwargs)
            else:
                resp = await self.client.chat.completions.create(**kwargs)
            return str(resp.choices[0].message.content or "")

        task = asyncio.create_task(_call())
        try:
            done, pending = await asyncio.wait({task}, timeout=self.timeout_s)
            if not done:
                for p in pending:
                    p.cancel()
                    p.add_done_callback(
                        lambda t: t.exception() if not t.cancelled() else None
                    )
                log.debug("router timeout after %.1fs on %r", self.timeout_s, user_text[:40])
                return None
            return parse_route_decision(task.result())
        except asyncio.CancelledError:
            task.cancel()
            raise
        except Exception as e:
            log.debug("router error (%s): %s", type(e).__name__, str(e)[:180])
            return None
