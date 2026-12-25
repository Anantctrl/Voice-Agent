"""Voice bridge connecting Voice-Agent to Antigravity, Claude Code, and OpenCode.

Architecture (keeps Groq in the loop — never removes it):
  - ``groq`` mode (default): streams straight from ``GroqStreamingLLM`` (0 extra latency).
  - ``antigravity`` / ``claude`` / ``opencode`` modes:
      1. Sends the user's spoken transcript to the selected coding agent.
      2. Prints the full raw response to the terminal via ``on_raw_response``.
      3. Feeds the truncated response to Groq with a selective voice-summary
         system prompt (no code blocks, diffs, stack traces, or long file lists).
      4. Streams Groq's crisp spoken summary directly into the chunker + TTS.

Users can select a backend via ``--agent`` / ``AGENT_BACKEND`` or switch by voice
(e.g. "switch to opencode", "use claude", "switch to antigravity", "use groq").
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
import urllib.error
import urllib.request
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any, Literal

from voice_agent.providers.chat_store import (
    SavedChat,
    VoiceChatStore,
    derive_chat_title,
    fuzzy_match_title,
    make_chat_id,
)
from voice_agent.providers.hook_receiver import HookResponseEvent
from voice_agent.providers.llm_groq import GroqStreamingLLM
from voice_agent.providers.response_buffer import (
    BufferTrigger,
    ResponseRingBuffer,
    ResponseStatus,
    clip_head_tail,
)

AgentBackend = Literal["groq", "antigravity", "claude", "opencode"]
DispatchIntent = Literal["dispatch", "ask_confirm", "waiting", "cancel", "chat", "ack"]
BridgeCommand = Literal[
    "cancel_request",
    "delete_chat",
    "delete_all_chats",
    "list_chats",
    "continue_chat",
    "unpin_chat",
    "new_chat",
    "flush_buffer",
    "model_status",
    "list_models",
    "connection_status",
]

DISPATCH_PASS_THRESHOLD = 0.65
DISPATCH_ASK_THRESHOLD = 0.35

_ANTIGRAVITY_PAT = r"(?:anti[\s-]*gravity|end\s*gravity|and\s*gravity|anty\s*gravity)"
_BACKEND_ALIASES: dict[str, AgentBackend] = {
    "antigravity": "antigravity",
    "anti gravity": "antigravity",
    "anti-gravity": "antigravity",
    "end gravity": "antigravity",
    "and gravity": "antigravity",
    "anty gravity": "antigravity",
    "claude": "claude",
    "claude code": "claude",
    "opencode": "opencode",
    "open code": "opencode",
    "groq": "groq",
    "grok": "groq",
    "grock": "groq",
    "default mode": "groq",
}

MODEL_ALIASES: dict[AgentBackend, dict[str, str]] = {
    "antigravity": {
        "flash": "flash",
        "flash lite": "flash_lite",
        "flash-lite": "flash_lite",
        "flash_lite": "flash_lite",
        "lite": "flash_lite",
        "pro": "pro",
    },
    "claude": {
        "sonnet": "sonnet",
        "opus": "opus",
        "haiku": "haiku",
    },
    "opencode": {},
    "groq": {},
}


def resolve_model_name(backend: AgentBackend, spoken_model: str) -> str:
    """Normalize a spoken model name (known alias or raw custom model string)."""
    cleaned = re.sub(r"\s+", " ", (spoken_model or "").strip().strip(".,!?\"'"))
    if not cleaned:
        return ""
    key = cleaned.lower()
    aliases = MODEL_ALIASES.get(backend, {})
    if key in aliases:
        return aliases[key]
    return cleaned


@dataclass(frozen=True)
class DispatchDecision:
    """Scored routing decision for coding-agent modes."""

    action: DispatchIntent
    score: float
    reason: str

_ALLOWED_ROUTER_ACTIONS = frozenset({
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
    "model_status",
    "list_models",
    "connection_status",
    "dispatch",
    "ask_confirm",
    "chat",
    "waiting",
})

_LLM_ROUTER_PROMPT = (
    "You classify a spoken voice utterance for a Voice-Agent bridge controlling "
    "coding agents (antigravity, claude, opencode) and direct chat (groq). "
    "Understand the user's INTENT by meaning — do NOT depend on exact keywords. "
    "Handle paraphrases, leading echo fragments (like 'Today.' or 'Done.'), and "
    "STT typos ('end gravity' / 'and gravity' / 'integrity' after 'switch to' "
    "often mean 'antigravity'; 'open code' means 'opencode'). "
    "Phrases like 'go to the antigravity', 'open claude', 'move to opencode', "
    "'switch to default mode', or 'switch to grok' are switch_backend (NEVER "
    "dispatch or switch_model). "
    "'kill what you were doing' = cancel_request, 'bring back our earlier talk' / "
    "'select <chat name or number>' / 'open conversation 2' = continue_chat (put "
    "the conversation name or number in query), 'listen to all chats' / 'unpin "
    "conversation' = unpin_chat, 'wipe everything we discussed' = delete_all_chats, "
    "'move to the faster brain' / 'use pro' = switch_model, "
    "'hand this to anthropic' = switch_backend claude. "
    "Short mangled STT fragments (like 'Gravity. Squire.') or bare backend names "
    "are 'chat' or 'waiting', NEVER 'dispatch'. "
    "Questions about model availability or 'can you see the X model' are "
    "model_status or list_models or chat (answer about bridge state, NEVER say "
    "you lack visual capabilities). "
    "Use 'chat' ONLY for pure smalltalk, meta-questions about active mode/model, "
    "or follow-ups about an ALREADY-buffered result — NEVER refuse a new coding "
    "or inspection task (e.g. 'I want to know the Windows MCP server...' MUST be "
    "'dispatch', not 'chat'). "
    "Return ONLY one compact JSON object with keys: "
    '"action", "backend", "model", "query", and optional "reply" (1 crisp '
    "conversational sentence ONLY when action is 'chat', using ONLY the provided "
    "bridge state and latest buffer status — NEVER pretend a response is ready or "
    "invent missing outputs; say 'check the Antigravity UI' if reply text isn't "
    "available). "
    "If the user explicitly asks whether the last response finished or to read "
    "the last response, use 'flush_buffer' — NEVER use 'flush_buffer' for short "
    "fragments like 'and here.'. "
    "Questions about whether Antigravity is connected or how the bridge is "
    "connected are 'connection_status'. "
    "Allowed action values: switch_backend, switch_model, cancel_request, "
    "delete_chat, delete_all_chats, list_chats, continue_chat, unpin_chat, new_chat, "
    "flush_buffer, model_status, list_models, connection_status, dispatch, "
    "ask_confirm, chat, waiting. "
    "Output JSON only — no prose or markdown."
)


def parse_router_json(raw: str) -> dict[str, str] | None:
    """Safely parse the Groq NLU router's JSON output into a validated dict."""
    s = (raw or "").strip()
    if not s:
        return None
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    action = str(data.get("action") or "").strip().lower()
    if action not in _ALLOWED_ROUTER_ACTIONS:
        return None
    raw_backend = re.sub(r"\s+", " ", str(data.get("backend") or "").strip().lower())
    backend = _BACKEND_ALIASES.get(raw_backend, "")
    model = str(data.get("model") or "").strip()
    query = str(data.get("query") or "").strip()
    out = {"action": action, "backend": backend, "model": model, "query": query}
    reply = str(data.get("reply") or "").strip()
    if reply:
        out["reply"] = reply
    return out


DEFAULT_VOICE_SUMMARY_PROMPT = (
    "You have a feature of a voice AI agent acting as the spoken interface for "
    "a coding AI agent ({agent_name}). Do NOT read the whole response verbatim. "
    "Give selective, crisp, conversational text (1-3 short sentences) meant to "
    "be heard aloud: summarize ONLY what is actually in the provided response, "
    "the key outcome or error, and any question or decision the user needs to "
    "answer. Never invent results or claim success if the text says full reply "
    "text is only available in the UI or that it timed out. Skip code blocks, "
    "diffs, stack traces, JSON payloads, and long file lists. Never use bullet "
    "points, markdown, tables, or emojis."
)


class AgentUnavailableError(RuntimeError):
    """Raised when a coding-agent CLI/SDK/API is not installed or configured."""


def truncate_for_voice_summary(text: str, max_chars: int = 6000) -> str:
    """Smart head+tail slice so huge diffs/logs don't blow Groq context or TTFT."""
    return clip_head_tail(text, max_chars=max_chars)


def parse_opencode_jsonl(raw: str) -> str:
    """Extract assistant text from `opencode run --format json` JSONL output."""
    texts: list[str] = []
    errors: list[str] = []
    saw_json = False
    for line in (raw or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(evt, dict):
            continue
        saw_json = True
        etype = evt.get("type")
        if etype == "text":
            part = evt.get("part") or {}
            chunk = part.get("text") if isinstance(part, dict) else evt.get("text")
            if isinstance(chunk, str) and chunk:
                texts.append(chunk)
        elif etype == "error":
            err = evt.get("error") or evt.get("message") or str(evt)
            errors.append(str(err))
    if texts:
        return "".join(texts).strip()
    if errors:
        return f"OpenCode error: {'; '.join(errors)}"
    if saw_json:
        return ""
    return (raw or "").strip()


def parse_claude_json(raw: str) -> str:
    """Extract assistant text from `claude -p --output-format json` output."""
    s = (raw or "").strip()
    if not s:
        return ""
    try:
        data = json.loads(s)
    except json.JSONDecodeError:
        return s
    if isinstance(data, dict):
        result = data.get("result")
        if isinstance(result, str) and result.strip():
            return result.strip()
        if data.get("is_error"):
            return f"Claude error: {data.get('error') or data.get('message') or s}"
    return s


_SWITCH_PATTERNS: list[tuple[re.Pattern[str], AgentBackend]] = [
    (re.compile(rf"\b(?:switch|connect|change|go|move|use|talk)\s+(?:to\s+(?:the\s+)?)?{_ANTIGRAVITY_PAT}\b", re.I), "antigravity"),
    (re.compile(r"\b(?:switch|connect|change|go|move|use|talk)\s+(?:to\s+(?:the\s+)?)?(?:claude(?:\s+code)?)\b", re.I), "claude"),
    (re.compile(r"\b(?:switch|connect|change|go|move|use|talk)\s+(?:to\s+(?:the\s+)?)?(?:open\s*code)\b", re.I), "opencode"),
    (re.compile(r"\b(?:switch|connect|change|go|move|use|talk)\s+(?:to\s+(?:the\s+)?)?(?:groq|grok|grock|(?:normal|direct|default|voice)\s+mode)\b", re.I), "groq"),
]


def detect_agent_switch(user_text: str) -> AgentBackend | None:
    """Detect a short voice command asking to switch the active backend."""
    text = (user_text or "").strip()
    if not text or len(text.split()) > 10:
        return None
    for pat, target in _SWITCH_PATTERNS:
        if pat.search(text):
            return target
    return None


_KNOWN_MODEL_PREFIX = (
    r"(?:gemini|flash(?:[\s_-]?lite)?|pro|sonnet|opus|haiku|gpt|qwen|llama|"
    r"hydrogen|helium|deepseek|mistral|o[134])"
)
_REAL_MODEL_HINT_RE = re.compile(
    rf"^(?:{_KNOWN_MODEL_PREFIX}\b|claude[-_]|anthropic/|openai/|[a-z0-9._-]+/[a-z0-9._-]+)|[0-9._:/-]",
    re.I,
)


def _is_suspicious_model_name(backend: AgentBackend, resolved: str, user_text: str) -> bool:
    """True when the router likely misheard a backend/word as a model name (e.g. 'integrity')."""
    low = (resolved or "").strip().lower()
    if not low:
        return True
    known = {v.lower() for v in MODEL_ALIASES.get(backend, {}).values()}
    if low in known:
        return False
    # Explicitly saying "model" trusts custom names like "Gemini hydrogen".
    if re.search(r"\bmodel\b", user_text, re.I):
        return False
    return not _REAL_MODEL_HINT_RE.search(low)
_MODEL_SWITCH_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "switch antigravity model to pro" / "switch the end gravity model to helium one"
    re.compile(
        rf"\b(?:switch|change|set|use)\s+(?:the\s+)?(?P<agent>{_ANTIGRAVITY_PAT}|claude(?:\s+code)?|open\s*code|groq)\s+model\s+(?:to\s+)?(?P<model>[a-zA-Z0-9._:/ -]{{1,40}})",
        re.I,
    ),
    # "switch model to hydrogen" / "use model pro in antigravity"
    re.compile(
        rf"\b(?:switch|change|set|use)\s+(?:the\s+)?model\s+(?:to\s+)?(?P<model>[a-zA-Z0-9._:/ -]{{1,40}}?)(?:\s+(?:in|on|for)\s+(?P<agent>{_ANTIGRAVITY_PAT}|claude(?:\s+code)?|open\s*code|groq))?\s*[.!?]*$",
        re.I,
    ),
    # "use sonnet on claude" / "use flash lite for antigravity"
    re.compile(
        rf"\b(?:switch|change|set|use)\s+(?P<model>[a-zA-Z0-9._:/ -]{{1,32}}?)\s+(?:in|on|for)\s+(?P<agent>{_ANTIGRAVITY_PAT}|claude(?:\s+code)?|open\s*code|groq)\s*[.!?]*$",
        re.I,
    ),
    # "switch to gemini hydrogen" / "switch to pro" / "use sonnet" (no word 'model')
    re.compile(
        rf"\b(?:switch|change|set|use)\s+(?:to\s+)?(?P<model>{_KNOWN_MODEL_PREFIX}(?:[a-zA-Z0-9._:/ -]{{0,28}})?)(?:\s+(?:in|on|for)\s+(?P<agent>{_ANTIGRAVITY_PAT}|claude(?:\s+code)?|open\s*code|groq))?\s*[.!?]*$",
        re.I,
    ),
)


def detect_model_switch(user_text: str) -> tuple[AgentBackend | None, str] | None:
    """Detect a voice command asking to switch the model for an agent."""
    text = (user_text or "").strip()
    if not text or len(text.split()) > 12:
        return None
    for pat in _MODEL_SWITCH_PATTERNS:
        m = pat.search(text)
        if not m:
            continue
        raw_agent = re.sub(r"\s+", " ", (m.group("agent") or "").lower()).strip()
        raw_agent = raw_agent.replace("claude code", "claude")
        agent = _BACKEND_ALIASES.get(raw_agent) if raw_agent else None
        raw_model = (m.group("model") or "").strip(" .,!?\"'")
        if not raw_model:
            continue
        return agent, raw_model
    return None


_CMD_DELETE_ALL_RE = re.compile(
    r"\b(?:delete|clear|wipe|remove|erase)\s+(?:all|every)\s+(?:the\s+|my\s+)?(?:voice\s+)?(?:chats?|conversations?|history)\b",
    re.I,
)
_CMD_DELETE_CHAT_RE = re.compile(
    r"\b(?:delete|clear|remove|erase)\s+(?:(?:the|this|my|last|previous|current|voice|ai|agent)\s+)*(?:chat|conversation|request)\b",
    re.I,
)
_CMD_CANCEL_REQ_RE = re.compile(
    r"\b(?:cancel|abort|stop)\s+(?:the\s+|this\s+|that\s+|my\s+|active\s+|current\s+|last\s+|pending\s+)*(?:request|task|job|command|run)\b",
    re.I,
)
_CMD_LIST_CHATS_RE = re.compile(
    r"\b(?:list|show|what\s+are)\s+(?:all\s+|the\s+|my\s+|previous\s+|saved\s+|recent\s+)*(?:voice\s+)?(?:chats?|conversations?)\b|"
    r"^(?:previous|saved|recent|my)\s+(?:voice\s+)?(?:chats?|conversations?)$",
    re.I,
)
_CMD_CONTINUE_CHAT_RE = re.compile(
    r"\b(?:continue|resume|reopen|select|choose|pick|open|go\s+back\s+to|switch\s+(?:back\s+)?to)"
    r"(?:\s+(?:in|to))?\s+(?:the\s+|my\s+)?(?:previous|last|old|saved|voice|particular|specific)?\s*"
    r"(?:voice\s+)?(?:chat|conversation|thread)(?:\s+(?P<query>[a-zA-Z0-9 #_-]{1,50}))?|"
    r"\b(?:select|choose|pick|open|continue)\s+(?:number|chat|conversation|#)\s*(?P<num>\d+|first|second|third|fourth|fifth|one|two|three|four|five)\b|"
    r"\b(?:select|choose|pick|open|continue)\s+the\s+(?P<ord>first|second|third|fourth|fifth)\s+(?:one|chat|conversation)?\b|"
    r"\b(?:continue|resume|reopen)\s+in\s+(?:the\s+|my\s+)?(?P<in_query>[a-zA-Z0-9 #_-]{3,50})\b",
    re.I,
)
_CMD_UNPIN_CHAT_RE = re.compile(
    r"\b(?:unpin|clear\s+(?:the\s+)?(?:chat|conversation)\s+(?:pin|selection)|"
    r"listen\s+to\s+all\s+(?:the\s+)?(?:chats?|conversations?)|"
    r"all\s+(?:antigravity\s+)?conversations?\s+mode)\b",
    re.I,
)
_ORDINAL_MAP: dict[str, int] = {
    "1": 0, "one": 0, "first": 0, "1st": 0,
    "2": 1, "two": 1, "second": 1, "2nd": 1,
    "3": 2, "three": 2, "third": 2, "3rd": 2,
    "4": 3, "four": 3, "fourth": 3, "4th": 3,
    "5": 4, "five": 4, "fifth": 4, "5th": 4,
    "6": 5, "six": 5, "sixth": 5, "6th": 5,
    "7": 6, "seven": 6, "seventh": 6, "7th": 6,
    "8": 7, "eight": 7, "eighth": 7, "8th": 7,
    "9": 8, "nine": 8, "ninth": 8, "9th": 8,
    "10": 9, "ten": 9, "tenth": 9, "10th": 9,
}


def _parse_ordinal_index(query: str) -> int | None:
    """Parse ``'2'``, ``'number 2'``, ``'second'``, etc. into a 0-based index."""
    cleaned = re.sub(
        r"\b(?:number|no|num|chat|conversation|thread|option|the|one)\b|[#.,!?]",
        " ",
        (query or "").lower(),
    )
    toks = cleaned.split()
    if len(toks) == 1:
        if toks[0] in _ORDINAL_MAP:
            return _ORDINAL_MAP[toks[0]]
        if toks[0].isdigit():
            n = int(toks[0])
            return n - 1 if n >= 1 else None
    return None
_CMD_NEW_CHAT_RE = re.compile(
    r"\b(?:start|create|open|begin)\s+(?:a\s+)?new\s+(?:voice\s+)?(?:chat|conversation)\b|^new\s+(?:voice\s+)?chat$",
    re.I,
)
_CMD_FLUSH_BUFFER_RE = re.compile(
    r"\b(?:check|read|flush|summarize|drain|show)\s+(?:the\s+|my\s+)?(?:circular\s+)?(?:response\s+)?buffer\b|"
    r"\b(?:read|give\s+me)\s+(?:the\s+)?(?:pending|buffered|latest)\s+(?:responses?|updates?|results?)\b",
    re.I,
)
_CMD_MODEL_STATUS_RE = re.compile(
    r"\b(?:what|which)\s+model\s+(?:am\s+i|are\s+we|is\s+(?:active|selected|running|it))\b|"
    r"^(?:current|active)\s+model$",
    re.I,
)
_CMD_LIST_MODELS_RE = re.compile(
    r"\b(?:list|show|give|what\s+are)\s+(?:(?:all|the|me)\s+)*models?\b.*\b(?:in|for|of|available|listed)\b|"
    r"\b(?:available|supported|listed)\s+models?\b",
    re.I,
)
_CMD_CONN_STATUS_RE = re.compile(
    r"\b(?:connection|bridge)\s+status\b|"
    r"\bhow\s+(?:is|are)\s+(?:it|you)\s+connected(?:\s+to\s+[\w\s-]+)?\b|"
    r"\b(?:is\s+)?(?:anti[\s-]*gravity|claude|open\s*code)\s+(?:connected|online|running|reachable)\b",
    re.I,
)


def detect_bridge_command(user_text: str) -> tuple[BridgeCommand, str] | None:
    """Detect voice control commands for request cancellation, chats, buffer, and model info."""
    raw = (user_text or "").strip()
    if not raw or len(raw.split()) > 16:
        return None
    norm = _normalize_utterance(raw)
    if _CMD_DELETE_ALL_RE.search(norm):
        return ("delete_all_chats", "")
    if _CMD_CANCEL_REQ_RE.search(norm):
        return ("cancel_request", "")
    if _CMD_DELETE_CHAT_RE.search(norm):
        return ("delete_chat", "")
    if _CMD_UNPIN_CHAT_RE.search(norm):
        return ("unpin_chat", "")
    if _CMD_NEW_CHAT_RE.search(norm):
        return ("new_chat", "")
    m = _CMD_CONTINUE_CHAT_RE.search(norm)
    if m:
        query = (
            m.group("query")
            or m.group("num")
            or m.group("ord")
            or m.group("in_query")
            or ""
        ).strip()
        if query.lower() in {"please", "now", "again"}:
            query = ""
        return ("continue_chat", query)
    if _CMD_LIST_CHATS_RE.search(norm):
        return ("list_chats", "")
    if _CMD_FLUSH_BUFFER_RE.search(norm):
        return ("flush_buffer", "")
    if _CMD_MODEL_STATUS_RE.search(norm):
        return ("model_status", "")
    if _CMD_LIST_MODELS_RE.search(norm):
        return ("list_models", norm)
    if _CMD_CONN_STATUS_RE.search(norm):
        return ("connection_status", norm)
    return None


_LEADING_FILLERS_RE = re.compile(
    r"^(?:(?:okay|ok|okey|alright|all\s+right|well|so|um+|uh+|ah+|eh+|hm+|hmm+|"
    r"yeah|yep|yup|yes|right|hey|hi|hello|yo|listen|bro|man|actually|just)\b[\s,.!?]*)+",
    re.I,
)
_PUNCT_RE = re.compile(r"[^\w\s']+")
_ACK_EXACT = frozenset({
    "ok", "okay", "okey", "k", "alright", "all right", "fine", "good", "great",
    "cool", "nice", "sure", "yep", "yup", "yeah", "yes", "no", "nope", "nah",
    "got it", "i got it", "understood", "makes sense", "sounds good", "fair enough",
    "noted", "right", "exactly", "true", "indeed", "done", "ready", "go ahead",
    "continue", "hm", "hmm", "mm", "mhm", "uh huh", "uhhuh",
    "oh", "ah", "wow", "oops", "happening", "testing", "test", "one two",
})
_GREETING_RE = re.compile(
    r"^(?:(?:ready|ok|okay|alright|hey|hi|hello|yo)\s+)*"
    r"(?:hello|hi|hey|yo|good\s+(?:morning|afternoon|evening)|morning|afternoon|evening)"
    r"(?:\s+(?:there|again|everyone|friend|buddy|bro|man|all))?$",
    re.I,
)
_WAITING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:i(?:'?m|\s+am)\s+)?(?:just\s+|still\s+)?waiting"
        r"(?:\s+(?:here|now|bro|man|for\s+(?:(?:the|your|a|an)\s+)?"
        r"(?:response|reply|answer|result|output|update|it|that|"
        r"antigravity|claude|opencode)))*$",
        re.I,
    ),
    re.compile(r"^(?:please\s+)?take\s+your\s+time(?:\s+no\s+rush)?$", re.I),
    re.compile(r"^(?:just\s+)?hold\s+on(?:\s+(?:a\s+)?(?:sec|second|moment|minute))?$", re.I),
    re.compile(r"^(?:wait|one\s+(?:sec|second|moment|minute)|just\s+a\s+(?:sec|second|moment|minute))$", re.I),
    re.compile(r"^(?:any\s+update(?:s)?|what(?:'s|\s+is)\s+(?:the\s+)?status|status(?:\s+update)?|is\s+it\s+done(?:\s+yet)?|are\s+you\s+done(?:\s+yet)?|still\s+(?:working|running|thinking|processing)|why\s+is\s+it\s+taking\s+(?:so\s+)?long|how\s+long(?:\s+will\s+it\s+take)?)$", re.I),
)
_CANCEL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:stop|stop\s+(?:it|that|now|talking)|cancel|cancel\s+(?:it|that)|"
        r"never\s*mind|forget\s+(?:it|that)|don'?t\s+send\s+(?:it|that)|"
        r"leave\s+it|drop\s+it|abort|nevermind)$",
        re.I,
    ),
)
_CHAT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:thanks|thank\s+you|thx)(?:\s+(?:a\s+lot|so\s+much|very\s+much|bro|man))?$", re.I),
    re.compile(r"^(?:how\s+are\s+you(?:\s+doing)?(?:\s+today)?|how(?:'s|\s+is)\s+it\s+going|what(?:'s|\s+is)\s+up)$", re.I),
    re.compile(r"^(?:can\s+you\s+hear\s+me|do\s+you\s+hear\s+me|are\s+you\s+(?:there|still\s+there|listening|awake|online)|you\s+there)$", re.I),
    re.compile(r"^(?:who\s+are\s+you|what\s+are\s+you|what\s+can\s+you\s+do|who\s+am\s+i\s+talking\s+to)$", re.I),
    re.compile(r"^(?:just\s+(?:checking|testing)(?:\s+(?:in|the\s+mic|microphone))?)$", re.I),
)
# Questions about the voice bridge itself (which agent/mode is active, whether
# a message was sent, etc.) must be answered by Groq — never forwarded to a
# coding agent.
_META_STATUS_RE = re.compile(
    r"\b(?:are\s+you\s+(?:in|on|using|connected\s+to)|"
    r"which\s+(?:agent|backend|mode|model)|"
    r"what\s+(?:agent|backend|mode|model)\s+(?:are|is)|"
    r"am\s+i\s+(?:in|on|talking\s+to)|"
    r"did\s+you\s+(?:send|forward|hear|get)|"
    r"have\s+you\s+sent)\b",
    re.I,
)
_CONFIRM_YES_RE = re.compile(
    r"^(?:yes|yeah|yep|yup|sure|please\s+do|go\s+ahead|send\s+(?:it|that)|"
    r"do\s+it|forward\s+(?:it|that)|pass\s+(?:it|that)|confirmed?)$",
    re.I,
)
_CONFIRM_NO_RE = re.compile(
    r"^(?:no|nope|nah|don'?t|do\s+not|no\s+thanks|skip|cancel|never\s*mind|"
    r"nevermind|leave\s+it)$",
    re.I,
)
_CONFIRM_SELF_RE = re.compile(
    r"^(?:you\s+answer|answer\s+(?:it\s+)?yourself|answer\s+(?:me|directly)|"
    r"do\s+it\s+yourself|handle\s+it\s+yourself|yourself|you\s+do\s+it|"
    r"use\s+groq|groq\s+answer|just\s+you|ask\s+groq|tell\s+me\s+yourself)$",
    re.I,
)
_TASK_VERB_RE = re.compile(
    r"\b(?:fix|debug|edit|update|change|modify|add|create|build|write|make|"
    r"remove|delete|drop|refactor|rename|move|clean|optimize|review|audit|"
    r"check|inspect|look|read|open|find|search|grep|list|show|run|execute|"
    r"test|verify|install|uninstall|upgrade|commit|push|pull|merge|branch|"
    r"checkout|diff|log|explain|summarize|compare|analyze|plan|design|deploy|"
    r"start|restart|kill|configure|set|wire|connect|implement|patch|revert|"
    r"solve|repair|migrate|format|lint|typecheck)\b",
    re.I,
)
_DOMAIN_ANCHOR_RE = re.compile(
    r"(?:\b(?:project|repo|repository|codebase|code|file|files|folder|dir|directory|"
    r"function|class|method|variable|module|package|bug|bugs|error|errors|issue|issues|"
    r"crash|exception|traceback|test|tests|pytest|ruff|mypy|lint|typecheck|build|"
    r"git|branch|commit|pr|pull\s+request|diff|log|logs|api|endpoint|server|client|"
    r"config|env|prompt|pipeline|session|bridge|chunker|validator|aec|vad|stt|tts|"
    r"deepgram|cartesia|elevenlabs|groq|voice\s*agent|voiceagent|opencode|claude|"
    r"antigravity|anti\s*gravity|readme|pyproject|script|terminal|command|dependency|"
    r"dependencies|database|schema|query|route|component|page|button|layout|style|"
    r"css|html|json|yaml|toml|sql|regex)\b|"
    r"\.[a-z]{1,4}\b|[/\\])",
    re.I,
)
_TASK_FRAMING_RE = re.compile(
    r"\b(?:please|could\s+you|can\s+you|would\s+you|help\s+me|"
    r"tell\s+(?:antigravity|anti\s*gravity|claude|open\s*code)\s+to|"
    r"ask\s+(?:antigravity|anti\s*gravity|claude|open\s*code)\s+to|"
    r"send\s+(?:this|that)\s+to)\b",
    re.I,
)
_NON_CODE_PHRASE_RE = re.compile(
    r"\b(?:open\s+the\s+ui|the\s+ui|weather|joke|story|song|time\s+is\s+it|"
    r"what\s+time|date\s+is\s+it|who\s+is|capital\s+of|recipe|translate)\b",
    re.I,
)


def _is_title_worthy(text: str) -> bool:
    """Ignore bare greetings/acks/single words when naming saved voice chats."""
    norm = _normalize_utterance(text)
    if not norm or norm in _ACK_EXACT or _GREETING_RE.match(norm):
        return False
    return len(norm.split()) >= 2


def _normalize_utterance(text: str) -> str:
    cleaned = _PUNCT_RE.sub(" ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def score_dispatch(
    user_text: str,
    *,
    confidence: float | None = None,
    pass_threshold: float = DISPATCH_PASS_THRESHOLD,
    ask_threshold: float = DISPATCH_ASK_THRESHOLD,
) -> DispatchDecision:
    """Compute a transparent 0.0..1.0 score deciding whether to forward to a coding agent.

    Bands:
      - ``score >= pass_threshold`` (0.65): ``dispatch`` straight to the agent.
      - ``ask_threshold <= score < pass_threshold`` (0.35–0.64): ``ask_confirm``
        (confused zone — ask the user before spawning a coding agent).
      - ``score < ask_threshold`` (< 0.35): ``chat`` (Groq answers directly).
    """
    raw = (user_text or "").strip()
    norm = _normalize_utterance(raw)
    if not norm:
        return DispatchDecision("ack", 0.0, "empty")
    if norm in _ACK_EXACT:
        return DispatchDecision("ack", 0.0, "exact_ack")

    # Strip leading discourse fillers ("Okay.", "Well,", "Um,") to inspect core intent.
    stripped_raw = _LEADING_FILLERS_RE.sub("", raw).strip()
    core = _normalize_utterance(stripped_raw) or norm

    for pat in _WAITING_PATTERNS:
        if pat.match(norm) or pat.match(core):
            return DispatchDecision("waiting", 0.0, "waiting_status")
    for pat in _CANCEL_PATTERNS:
        if pat.match(norm) or pat.match(core):
            return DispatchDecision("cancel", 0.0, "cancel_command")
    if _GREETING_RE.match(norm) or _GREETING_RE.match(core):
        return DispatchDecision("chat", 0.0, "greeting")
    for pat in _CHAT_PATTERNS:
        if pat.match(norm) or pat.match(core):
            return DispatchDecision("chat", 0.0, "smalltalk")
    if _META_STATUS_RE.search(norm):
        return DispatchDecision("chat", 0.05, "meta_status")

    if core in _ACK_EXACT:
        return DispatchDecision("ack", 0.0, "filler_ack")

    core_words = core.split()
    if len(core_words) < 2:
        return DispatchDecision("ack", 0.0, "single_word")

    score = 0.20
    reasons: list[str] = []

    has_verb = bool(_TASK_VERB_RE.search(core))
    # Search raw text for domain anchors so file extensions (`.py`) and paths (`src/`) survive.
    has_anchor = bool(_DOMAIN_ANCHOR_RE.search(raw))
    has_framing = bool(_TASK_FRAMING_RE.search(norm))
    has_non_code = bool(_NON_CODE_PHRASE_RE.search(norm))

    if has_verb:
        score += 0.35
        reasons.append("+verb")
    if has_anchor:
        score += 0.30
        reasons.append("+anchor")
    if has_framing:
        score += 0.15
        reasons.append("+framing")
    if len(core_words) >= 6:
        score += 0.10
        reasons.append("+detail")

    if has_non_code and not (has_anchor and not re.search(r"\bopen\s+the\s+ui\b", norm)):
        score -= 0.30
        reasons.append("-non_code")
    if len(core_words) <= 2 and not (has_verb and has_anchor):
        score -= 0.25
        reasons.append("-short")
    elif not has_anchor and has_verb:
        score -= 0.15
        reasons.append("-no_anchor")
    if confidence is not None and confidence < 0.72:
        score -= 0.15
        reasons.append("-low_conf")

    score = round(max(0.0, min(1.0, score)), 2)
    reason_str = ",".join(reasons) or "base"

    if score >= pass_threshold:
        return DispatchDecision("dispatch", score, reason_str)
    if score >= ask_threshold:
        return DispatchDecision("ask_confirm", score, reason_str)
    if len(core_words) <= 2 and not has_verb and "?" not in raw:
        return DispatchDecision("ack", score, reason_str)
    return DispatchDecision("chat", score, reason_str)


def classify_agent_intent(user_text: str) -> DispatchIntent:
    """Return just the action label from :func:`score_dispatch`."""
    return score_dispatch(user_text).action


def _close_proc_transport(proc: asyncio.subprocess.Process) -> None:
    """Close underlying Windows Proactor pipe transport to prevent GC warnings."""
    transport = getattr(proc, "_transport", None)
    if transport is not None:
        with contextlib.suppress(Exception):
            transport.close()


async def _run_cli(cmd: list[str], cwd: str | None = None,
                   timeout_s: float = 120.0) -> tuple[int, str, str]:
    """Run a CLI subprocess asynchronously and kill it cleanly on cancellation."""
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=cwd or None,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except asyncio.CancelledError:
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.kill()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(proc.wait(), 2.0)
        _close_proc_transport(proc)
        raise
    except TimeoutError as e:
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.kill()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(proc.wait(), 2.0)
        _close_proc_transport(proc)
        raise RuntimeError(f"Agent command timed out after {timeout_s:.0f}s") from e
    return (
        int(proc.returncode or 0),
        stdout_b.decode("utf-8", errors="replace"),
        stderr_b.decode("utf-8", errors="replace"),
    )


def _resolve_opencode_executable() -> str | None:
    # Prefer the native binary inside npm's global node_modules to avoid
    # Windows `.cmd` wrapper pipe-hang / orphan-child issues.
    appdata = os.environ.get("APPDATA", "")
    if appdata:
        native = os.path.join(appdata, "npm", "node_modules", "opencode-ai", "bin", "opencode.exe")
        if os.path.isfile(native):
            return native
    return _resolve_executable("opencode.exe", "opencode", "opencode.cmd")


def _resolve_executable(*names: str) -> str | None:
    for name in names:
        path = shutil.which(name)
        if path:
            return path
    return None


class OpenCodeRunner:
    """Runs OpenCode in headless JSON mode (`opencode run --format json`)."""

    name = "opencode"

    def __init__(self, cwd: str | None = None, timeout_s: float = 120.0, model: str = ""):
        self.cwd = cwd or None
        self.timeout_s = timeout_s
        self.model = model
        self._has_session = False

    def reset_session(self) -> None:
        self._has_session = False

    async def ask(self, prompt: str) -> str:
        exe = _resolve_opencode_executable()
        if exe is None:
            raise AgentUnavailableError("OpenCode CLI is not installed or not on PATH.")
        cmd = [exe, "run", "--format", "json"]
        if self.model:
            cmd.extend(["--model", self.model])
        if self._has_session:
            cmd.append("--continue")
        if self.cwd:
            cmd.extend(["--dir", self.cwd])
        cmd.append(prompt)
        rc, out, err = await _run_cli(cmd, cwd=self.cwd, timeout_s=self.timeout_s)
        parsed = parse_opencode_jsonl(out)
        if rc != 0 and not parsed:
            raise RuntimeError(f"OpenCode failed (exit {rc}): {(err or out)[:240]}")
        self._has_session = True
        return parsed or (err.strip() or "OpenCode returned an empty response.")


class ClaudeCodeRunner:
    """Runs Claude Code in headless JSON mode (`claude -p --output-format json`)."""

    name = "claude"

    def __init__(self, cwd: str | None = None, timeout_s: float = 120.0, model: str = ""):
        self.cwd = cwd or None
        self.timeout_s = timeout_s
        self.model = model
        self._has_session = False

    def reset_session(self) -> None:
        self._has_session = False

    async def ask(self, prompt: str) -> str:
        exe = _resolve_executable("claude.cmd", "claude.exe", "claude")
        if exe is None:
            raise AgentUnavailableError(
                "Claude Code CLI is not installed or not on PATH."
            )
        cmd = [exe, "-p", "--output-format", "json"]
        if self.model:
            cmd.extend(["--model", self.model])
        if self._has_session:
            cmd.append("--continue")
        cmd.append(prompt)
        rc, out, err = await _run_cli(cmd, cwd=self.cwd, timeout_s=self.timeout_s)
        parsed = parse_claude_json(out)
        if rc != 0 and not parsed:
            raise RuntimeError(f"Claude Code failed (exit {rc}): {(err or out)[:240]}")
        self._has_session = True
        return parsed or (err.strip() or "Claude Code returned an empty response.")


class AntigravityRunner:
    """Connects to Antigravity via `agy` CLI, Python SDK, or local HTTP service."""

    name = "antigravity"

    def __init__(
        self,
        cwd: str | None = None,
        timeout_s: float = 120.0,
        model: str = "",
        api_key: str = "",
        poll_interval_s: float = 1.5,
        hook_grace_s: float = 3.0,
    ):
        self.cwd = cwd or None
        self.timeout_s = timeout_s
        self.model = model
        self.api_key = api_key
        self.poll_interval_s = max(0.01, float(poll_interval_s))
        self.hook_grace_s = max(0.0, float(hook_grace_s))
        self.last_conversation_id = ""
        self.selected_conversation_title = ""
        self._sdk_agent: Any = None
        self._sdk_cm: Any = None
        self._sdk_model: str = ""
        self._hook_waiters: dict[str, asyncio.Future[HookResponseEvent]] = {}
        self._recent_hook_events: dict[str, HookResponseEvent] = {}

    def connection_status(self) -> dict[str, Any]:
        """Describe which sanctioned Antigravity transport is currently available."""
        cli_exe = _resolve_executable("agy.cmd", "agy.exe", "agy")
        api_key = (self.api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        sdk_installed = False
        if api_key:
            try:
                import google.antigravity  # noqa: F401
            except ImportError:
                sdk_installed = False
            else:
                sdk_installed = True
        addr = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
        csrf = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
        cs_ready = bool(addr and csrf)
        if cli_exe is not None:
            active = "agy_cli"
        elif sdk_installed:
            active = "sdk"
        elif cs_ready:
            active = "conversation_service"
        else:
            active = "offline"
        return {
            "cli_available": cli_exe is not None,
            "sdk_available": sdk_installed,
            "conversation_service_configured": cs_ready,
            "active_path": active,
            "selected_conversation": self.selected_conversation_title,
        }

    def deliver_hook_response(self, event: HookResponseEvent) -> bool:
        """Deliver a Stop hook payload to a waiting voice turn, if any.

        Returns ``True`` if an active ``_ask_conversation_service`` call consumed
        it, or ``False`` if it arrived unsolicited (e.g. typed in the UI).
        """
        cid = (event.conversation_id or "").strip()
        if not cid:
            return False
        waiter = self._hook_waiters.get(cid)
        if waiter is not None and not waiter.done():
            waiter.set_result(event)
            return True
        if len(self._recent_hook_events) >= 32:
            oldest = next(iter(self._recent_hook_events))
            self._recent_hook_events.pop(oldest, None)
        self._recent_hook_events[cid] = event
        return False

    def reset_session(self) -> None:
        self.last_conversation_id = ""
        # Reset SDK session on next ask() so a new/deleted chat starts cleanly.
        self._sdk_agent = None
        self._sdk_cm = None
        self._sdk_model = ""

    def _service_post(self, addr: str, csrf: str, method: str, body: dict[str, Any]) -> dict[str, Any]:
        url = f"http://{addr}/product.v1.ConversationService/{method}"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Connect-Protocol-Version": "1",
                "x-antigravity-csrf-token": csrf,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:200]
            raise RuntimeError(f"Antigravity API HTTP {e.code}: {detail}") from e

    async def list_conversations(self, limit: int = 10) -> list[dict[str, str]]:
        """List recent interactive Antigravity conversations via local HTTP API."""
        addr = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
        csrf = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
        if not (addr and csrf):
            return []
        try:
            res = await asyncio.to_thread(
                self._service_post, addr, csrf, "ListConversations",
                {"pageSize": max(1, min(limit, 50)), "includeArchived": False},
            )
        except Exception:
            return []
        out: list[dict[str, str]] = []
        for conv in res.get("conversations") or []:
            if not isinstance(conv, dict):
                continue
            cid = str(conv.get("id") or "")
            ann = conv.get("annotations") or {}
            st = conv.get("state") or {}
            title = str(ann.get("title") or st.get("summary") or "Untitled conversation")
            run_state = str(st.get("runState") or "")
            if cid:
                out.append({"id": cid, "title": title, "run_state": run_state})
        return out[:limit]

    async def delete_conversation(self, conv_id: str) -> bool:
        cid = (conv_id or self.last_conversation_id).strip()
        if not cid:
            return False
        addr = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
        csrf = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
        if not (addr and csrf):
            return False
        try:
            await asyncio.to_thread(self._service_post, addr, csrf, "DeleteConversation", {"conversationId": cid})
            if cid == self.last_conversation_id:
                self.last_conversation_id = ""
            return True
        except Exception:
            return False

    async def _ask_cli(self, exe: str, prompt: str) -> str:
        cmd = [exe]
        if self.model:
            cmd.extend(["--model", self.model])
        cmd.extend(["-p", prompt])
        rc, out, err = await _run_cli(cmd, cwd=self.cwd, timeout_s=self.timeout_s)
        text = out.strip()
        if rc != 0 and not text:
            raise RuntimeError(f"Antigravity CLI failed (exit {rc}): {(err or out)[:240]}")
        return text or (err.strip() or "Antigravity returned an empty response.")

    async def _ask_sdk(self, prompt: str, api_key: str) -> str:
        from google.antigravity import Agent, CapabilitiesConfig, LocalAgentConfig

        # Recreate the SDK agent if the user switched model or reset the chat.
        if self._sdk_agent is None or self._sdk_model != self.model:
            if self._sdk_cm is not None:
                with contextlib.suppress(Exception):
                    await self._sdk_cm.__aexit__(None, None, None)
                self._sdk_cm = None
                self._sdk_agent = None
            kwargs: dict[str, Any] = {
                "capabilities": CapabilitiesConfig(),
                "api_key": api_key,
            }
            if self.cwd:
                kwargs["workspaces"] = [self.cwd]
            if self.model:
                kwargs["model"] = self.model
            if self.last_conversation_id:
                kwargs["conversation_id"] = self.last_conversation_id
            cfg = LocalAgentConfig(**kwargs)
            self._sdk_cm = Agent(cfg)
            self._sdk_agent = await self._sdk_cm.__aenter__()
            self._sdk_model = self.model
            conv_id = getattr(self._sdk_agent, "conversation_id", None)
            if conv_id:
                self.last_conversation_id = str(conv_id)
        response = await self._sdk_agent.chat(prompt)
        parts: list[str] = []
        async for token in response:
            parts.append(str(token))
        return "".join(parts).strip()

    async def _ask_conversation_service(self, addr: str, csrf: str, prompt: str) -> str:
        async def _run_poll() -> str:
            title_ctx = (self.selected_conversation_title or "").strip()
            conv_prompt = (
                f"[Context: follow-up from Antigravity conversation '{title_ctx}']\n{prompt}"
                if title_ctx
                else prompt
            )
            payload: dict[str, Any] = {
                "title": f"Voice: {title_ctx[:32]}" if title_ctx else "Voice Agent Request",
                "model": self.model or "flash",
                "tags": ["voice-agent"],
                "prompt": [{"text": conv_prompt}],
            }
            proj = os.environ.get("ANTIGRAVITY_PROJECT_ID")
            if proj:
                payload["projectId"] = proj
            created = await asyncio.to_thread(self._service_post, addr, csrf, "CreateConversation", payload)
            conv = created.get("conversation") or {}
            conv_id = conv.get("id")
            if not conv_id:
                return "Started an Antigravity conversation, but no conversation ID was returned."
            self.last_conversation_id = str(conv_id)
            early = self._recent_hook_events.pop(self.last_conversation_id, None)
            if early is not None:
                return early.text
            loop = asyncio.get_running_loop()
            waiter: asyncio.Future[HookResponseEvent] = loop.create_future()
            self._hook_waiters[self.last_conversation_id] = waiter
            summary = (conv.get("state") or {}).get("summary") or ""
            not_found_retries = 0
            try:
                while True:
                    try:
                        hook_evt = await asyncio.wait_for(
                            asyncio.shield(waiter), timeout=self.poll_interval_s
                        )
                        return hook_evt.text
                    except TimeoutError:
                        pass
                    try:
                        got = await asyncio.to_thread(
                            self._service_post, addr, csrf, "GetConversation", {"conversationId": conv_id}
                        )
                    except RuntimeError as e:
                        # Local server can briefly return 404 right after CreateConversation.
                        if "HTTP 404" in str(e) and not_found_retries < 2:
                            not_found_retries += 1
                            continue
                        raise
                    not_found_retries = 0
                    state = got.get("state") or (got.get("conversation") or {}).get("state") or {}
                    summary = state.get("summary") or summary
                    if state.get("runState") == "RUN_STATE_IDLE":
                        # Give the Stop hook a brief window to POST the final reply text.
                        if self.hook_grace_s > 0:
                            try:
                                hook_evt = await asyncio.wait_for(
                                    asyncio.shield(waiter), timeout=self.hook_grace_s
                                )
                                return hook_evt.text
                            except TimeoutError:
                                pass
                        note = f" ({summary})" if summary else ""
                        return (
                            f"Antigravity finished conversation {conv_id}{note}. "
                            "No Stop hook reply arrived — verify ~/.gemini/config/hooks.json "
                            "or check the Antigravity UI for full text."
                        )
            finally:
                if self._hook_waiters.get(self.last_conversation_id) is waiter:
                    self._hook_waiters.pop(self.last_conversation_id, None)

        hard_timeout = min(self.timeout_s, 20.0)
        try:
            return await asyncio.wait_for(_run_poll(), timeout=hard_timeout)
        except TimeoutError:
            return (
                f"Antigravity is still working after {hard_timeout:.0f} seconds. "
                "Please check the Antigravity UI for progress."
            )

    async def ask(self, prompt: str) -> str:
        exe = _resolve_executable("agy.cmd", "agy.exe", "agy")
        if exe is not None:
            return await self._ask_cli(exe, prompt)
        api_key = (self.api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if api_key:
            try:
                import google.antigravity  # noqa: F401
            except ImportError:
                pass
            else:
                return await self._ask_sdk(prompt, api_key=api_key)
        addr = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
        csrf = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
        if addr and csrf:
            return await self._ask_conversation_service(addr, csrf, prompt)
        raise AgentUnavailableError(
            "Antigravity is not connected yet. Set GEMINI_API_KEY for the "
            "installed google-antigravity SDK, install the agy CLI, or run "
            "inside Antigravity with ANTIGRAVITY_LS_ADDRESS and "
            "ANTIGRAVITY_CSRF_TOKEN set."
        )

    async def aclose(self) -> None:
        if self._sdk_cm is not None:
            with contextlib.suppress(Exception):
                await self._sdk_cm.__aexit__(None, None, None)
            self._sdk_cm = None
            self._sdk_agent = None


class AgentBridgeLLM:
    """Drop-in LLM facade: routes turns to Groq directly OR Agent -> Groq summary."""

    def __init__(
        self,
        groq_llm: GroqStreamingLLM,
        *,
        backend: AgentBackend = "groq",
        summary_prompt_template: str = DEFAULT_VOICE_SUMMARY_PROMPT,
        workdir: str = "",
        timeout_s: float = 120.0,
        max_summary_chars: int = 6000,
        models: dict[str, str] | None = None,
        buffer_capacity: int = 16,
        buffer_trigger_count: int = 1,
        buffer_max_wait_s: float = 2.0,
        chat_store: VoiceChatStore | None = None,
        enable_llm_router: bool = False,
        auto_fallback_to_groq: bool = True,
        gemini_api_key: str = "",
        runners: dict[str, Any] | None = None,
        on_raw_response: Callable[[str, str], None] | None = None,
        on_backend_change: Callable[[AgentBackend], None] | None = None,
        on_model_change: Callable[[AgentBackend, str], None] | None = None,
        on_dispatch_skipped: Callable[[str, DispatchIntent, str], None] | None = None,
        on_dispatch_decision: Callable[[str, DispatchDecision, str], None] | None = None,
        on_buffer_event: Callable[[str], None] | None = None,
        on_chats_list: Callable[[list[SavedChat]], None] | None = None,
        on_unsolicited_summary: Callable[[AsyncIterator[str]], None] | None = None,
    ):
        self.groq = groq_llm
        self.backend: AgentBackend = backend
        self.summary_prompt_template = summary_prompt_template
        self.max_summary_chars = max_summary_chars
        self.on_raw_response = on_raw_response
        self.on_backend_change = on_backend_change
        self.on_model_change = on_model_change
        self.on_dispatch_skipped = on_dispatch_skipped
        self.on_dispatch_decision = on_dispatch_decision
        self.on_buffer_event = on_buffer_event
        self.on_chats_list = on_chats_list
        self.on_unsolicited_summary = on_unsolicited_summary
        self.enable_llm_router = enable_llm_router
        self.auto_fallback_to_groq = auto_fallback_to_groq
        self.hook_listening_url = ""
        self._last_task_pending = False
        self._last_turn_used_groq = False
        self._ack_idx = 0
        self._pending_confirm: str | None = None
        self._active_job: asyncio.Task[str] | None = None
        self._active_job_agent: AgentBackend = backend
        self._active_job_prompt: str = ""
        self.models: dict[AgentBackend, str] = {
            "groq": groq_llm.model,
            "antigravity": "",
            "claude": "",
            "opencode": "",
        }
        if models:
            for k, v in models.items():
                if k in self.models and v:
                    self.models[k] = v  # type: ignore[index]
        self.response_buffer = ResponseRingBuffer(
            capacity=buffer_capacity,
            trigger_count=buffer_trigger_count,
            max_wait_s=buffer_max_wait_s,
        )
        self.chat_store = chat_store if chat_store is not None else VoiceChatStore(path=None)
        self.current_chat_id = make_chat_id()
        self.current_chat_title = ""
        self.selected_antigravity_conv_id = ""
        self.selected_antigravity_conv_title = ""
        self._last_listed_items: list[tuple[str, str, str]] = []
        # Dedicated Groq instance for selective voice summarization so normal
        # Groq chat history and agent summary calls never pollute each other.
        self.summarizer = GroqStreamingLLM(
            api_key=groq_llm.client.api_key,
            model=groq_llm.model,
            system_prompt=summary_prompt_template.format(agent_name=backend),
            temperature=0.3,
            max_tokens=groq_llm.max_tokens,
            reasoning_effort=groq_llm.reasoning_effort,
        )
        self.runners: dict[str, Any] = runners if runners is not None else {
            "opencode": OpenCodeRunner(cwd=workdir, timeout_s=timeout_s, model=self.models["opencode"]),
            "claude": ClaudeCodeRunner(cwd=workdir, timeout_s=timeout_s, model=self.models["claude"]),
            "antigravity": AntigravityRunner(
                cwd=workdir,
                timeout_s=timeout_s,
                model=self.models["antigravity"],
                api_key=gemini_api_key,
            ),
        }
        for b, runner in self.runners.items():
            if b in self.models and self.models[b] and hasattr(runner, "model"):  # type: ignore[operator]
                runner.model = self.models[b]  # type: ignore[index]

    def set_backend(self, backend: AgentBackend) -> None:
        self.backend = backend
        if self.on_backend_change is not None:
            with contextlib.suppress(Exception):
                self.on_backend_change(backend)

    def set_model(self, backend: AgentBackend, model_name: str) -> str:
        resolved = resolve_model_name(backend, model_name)
        self.models[backend] = resolved
        if backend == "groq":
            self.groq.model = resolved
            self.summarizer.model = resolved
        else:
            runner = self.runners.get(backend)
            if runner is not None and hasattr(runner, "model"):
                runner.model = resolved
        if self.on_model_change is not None:
            with contextlib.suppress(Exception):
                self.on_model_change(backend, resolved)
        return resolved

    def _emit_buffer(self, msg: str) -> None:
        if self.on_buffer_event is not None:
            with contextlib.suppress(Exception):
                self.on_buffer_event(msg)

    def receive_hook_event(self, event: HookResponseEvent) -> bool:
        """Route an Antigravity Stop hook reply to an active turn or ring buffer.

        Returns ``True`` when consumed by a waiting ``_ask_conversation_service``
        turn, or ``False`` when pushed as an unsolicited app reply (triggering
        ``on_unsolicited_summary`` when buffer conditions are met).
        """
        ag_runner = self.runners.get("antigravity")
        deliver = getattr(ag_runner, "deliver_hook_response", None)
        if callable(deliver) and bool(deliver(event)):
            self._emit_buffer(
                f"hook matched active antigravity turn ({len(event.text)} chars)"
            )
            return True

        if (
            self.selected_antigravity_conv_id
            and event.conversation_id
            and event.conversation_id != self.selected_antigravity_conv_id
        ):
            self._emit_buffer(
                f"hook ignored (pinned to '{self.selected_antigravity_conv_title}')"
            )
            return False

        self._last_task_pending = False
        if self.on_raw_response is not None:
            with contextlib.suppress(Exception):
                self.on_raw_response("antigravity", event.text)
        self.response_buffer.push(
            "antigravity",
            event.prompt or "(Antigravity app turn)",
            event.text,
            model=event.model or self.models.get("antigravity", ""),
            status=event.status,
            chat_id=self.current_chat_id,
        )
        st = self.response_buffer.stats()
        self._emit_buffer(
            f"hook pushed antigravity ({event.status}) "
            f"pending={st['pending']}/{st['trigger_count']} ring={st['size']}/{st['capacity']}"
        )
        if event.prompt and _is_title_worthy(event.prompt):
            self._snapshot_chat(title_hint=event.prompt)
        trigger = self.response_buffer.check_trigger()
        if trigger.should_trigger and self.on_unsolicited_summary is not None:
            # Mark summarized eagerly before async playback starts so a second
            # hook or active voice turn can never double-summarize these events.
            self.response_buffer.mark_summarized(trigger.events)
            with contextlib.suppress(Exception):
                self.on_unsolicited_summary(self._summarize_trigger(trigger))
        return False

    def _reset_groq_history(self) -> None:
        sys_msg = self.groq.history[0] if self.groq.history else {"role": "system", "content": ""}
        self.groq.history = [sys_msg]
        self.groq._pending_user = None

    def _snapshot_chat(self, *, title_hint: str = "") -> None:
        if not self.current_chat_title and title_hint:
            self.current_chat_title = derive_chat_title(title_hint)
        if not self.current_chat_title:
            return
        runner = self.runners.get(self.backend)
        ext_id = str(getattr(runner, "last_conversation_id", "") or "") if runner is not None else ""
        self.chat_store.upsert(SavedChat(
            chat_id=self.current_chat_id,
            title=self.current_chat_title,
            backend=self.backend,
            model=self.models.get(self.backend, ""),
            external_session_id=ext_id,
            groq_history=list(self.groq.history),
        ))

    async def cancel_active_request(self) -> bool:
        """Cancel any currently running coding-agent subprocess/poll task."""
        job = self._active_job
        if job is None or job.done():
            self._last_task_pending = False
            return False
        agent = self._active_job_agent or self.backend
        prompt = self._active_job_prompt
        job.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await job
        self._active_job = None
        self._active_job_agent = self.backend
        self._active_job_prompt = ""
        self._last_task_pending = False
        evt = self.response_buffer.push(
            agent,
            prompt or "(cancelled request)",
            f"Cancelled active {agent} request.",
            model=self.models.get(agent, ""),
            status="cancelled",
            chat_id=self.current_chat_id,
        )
        self.response_buffer.mark_summarized([evt])
        self._emit_buffer(f"cancelled {agent} job (event #{evt.event_id})")
        return True

    async def _delete_remote_if_supported(self, chat: SavedChat | None) -> bool:
        if chat is None or chat.backend != "antigravity" or not chat.external_session_id:
            return False
        runner = self.runners.get("antigravity")
        deleter = getattr(runner, "delete_conversation", None)
        if callable(deleter):
            return bool(await deleter(chat.external_session_id))
        return False

    async def warmup(self) -> bool:
        return await self.groq.warmup()

    async def aclose(self) -> None:
        if self._active_job is not None and not self._active_job.done():
            self._active_job.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._active_job
        await self.groq.aclose()
        await self.summarizer.aclose()
        for runner in self.runners.values():
            aclose = getattr(runner, "aclose", None)
            if callable(aclose):
                with contextlib.suppress(Exception):
                    await aclose()

    def _summarize_prompt(self, agent_name: str, user_text: str, raw_response: str) -> str:
        clipped = truncate_for_voice_summary(raw_response, max_chars=self.max_summary_chars)
        return (
            f"Agent: {agent_name}\n"
            f"User request: {user_text}\n\n"
            f"Full {agent_name} response:\n{clipped}\n\n"
            "Give ONLY the selective spoken voice summary now."
        )

    async def _summarize_trigger(self, trigger: BufferTrigger) -> AsyncIterator[str]:
        if not trigger.events:
            return
        agents = sorted({e.agent for e in trigger.events})
        label = agents[0] if len(agents) == 1 else ", ".join(agents)
        self._emit_buffer(
            f"trigger={trigger.reason} -> summarizing {len(trigger.events)} "
            f"event(s) via Groq ({label})"
        )
        self.summarizer.history = [{
            "role": "system",
            "content": self.summary_prompt_template.format(agent_name=label),
        }]
        self.summarizer._pending_user = None
        prompt = self.response_buffer.format_for_groq(
            trigger.events, max_chars=self.max_summary_chars
        )
        self.response_buffer.mark_summarized(trigger.events)
        async for tok in self.summarizer.stream_response(prompt):
            yield tok

    def _latest_buffer_snapshot(self) -> str:
        """Compact ground-truth summary of the latest circular-buffer event."""
        st = self.response_buffer.stats()
        pending = self.response_buffer.pending_events()
        all_items = list(self.response_buffer._ring)
        if not all_items:
            return f"none (pending={st['pending']}/{st['trigger_count']}, ring=0/{st['capacity']})"
        last = all_items[-1]
        snippet = clip_head_tail(last.raw_text, max_chars=260).replace("\n", " ")
        return (
            f"agent={last.agent} status={last.status} summarized={last.summarized} "
            f"pending={len(pending)}/{st['trigger_count']} ring={st['size']}/{st['capacity']} "
            f"text={snippet!r}"
        )

    async def _route_with_groq(self, user_text: str) -> dict[str, str] | None:
        """Keyword-free NLU fallback via Groq JSON classification.

        Uses an explicit task + `asyncio.wait()` so a slow or hung HTTP stream
        cleanup can never stall a turn silently past the 2.5s budget.
        """
        if not self.enable_llm_router:
            return None
        prev_history = self.summarizer.history
        prev_pending = self.summarizer._pending_user
        prev_max_tokens = self.summarizer.max_tokens
        self.summarizer.history = [{"role": "system", "content": _LLM_ROUTER_PROMPT}]
        self.summarizer._pending_user = None
        self.summarizer.max_tokens = min(prev_max_tokens, 192)
        chunks: list[str] = []
        buf_snap = self._latest_buffer_snapshot()
        self._emit_buffer(f"router start on {user_text[:40]!r}")

        async def _collect() -> str:
            async for tok in self.summarizer.stream_response(
                f"Active backend: {self.backend}\n"
                f"Active model: {self.models.get(self.backend) or 'default'}\n"
                "Antigravity API tiers: flash_lite, flash, pro\n"
                f"Latest buffer event: {buf_snap}\n"
                f"User utterance: {user_text}"
            ):
                chunks.append(tok)
            return "".join(chunks)

        task = asyncio.create_task(_collect())
        try:
            done, pending = await asyncio.wait({task}, timeout=2.5)
            if not done:
                for p in pending:
                    p.cancel()
                    p.add_done_callback(
                        lambda t: t.exception() if not t.cancelled() else None
                    )
                self._emit_buffer(f"router timeout after 2.5s on {user_text[:40]!r} — using score gate")
                return None
            raw = task.result()
        except asyncio.CancelledError:
            task.cancel()
            self._emit_buffer(f"router cancelled on {user_text[:40]!r}")
            raise
        except Exception as e:
            self._emit_buffer(f"router error ({type(e).__name__}) — using score gate")
            return None
        finally:
            self.summarizer.history = prev_history
            self.summarizer._pending_user = prev_pending
            self.summarizer.max_tokens = prev_max_tokens
        return parse_router_json(raw)

    async def _run_agent_turn(self, agent_name: AgentBackend, user_text: str) -> AsyncIterator[str]:
        runner = self.runners[agent_name]
        model_used = self.models.get(agent_name, "")
        # Speak an immediate acknowledgment so the user never hears dead air
        # while a coding agent runs tools or thinks.
        yield f"On it, sending that to {agent_name}. "
        job: asyncio.Task[str] = asyncio.create_task(runner.ask(user_text))
        self._active_job = job
        self._active_job_agent = agent_name
        self._active_job_prompt = user_text
        status: ResponseStatus = "done"
        raw_reply = ""
        try:
            raw_reply = await job
        except asyncio.CancelledError:
            if not job.done():
                job.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await job
            raise
        except AgentUnavailableError as e:
            self._last_task_pending = False
            if self.on_raw_response is not None:
                with contextlib.suppress(Exception):
                    self.on_raw_response(agent_name, str(e))
            if self.auto_fallback_to_groq:
                self._emit_buffer(f"{agent_name} unavailable -> falling back to Groq")
                yield f"{agent_name} looks offline right now, so I'll answer directly with Groq. "
                async for tok in self._fallback_to_groq(agent_name, user_text, str(e)):
                    yield tok
                return
            yield f"{agent_name} is not available right now. {e}"
            return
        except (urllib.error.URLError, ConnectionError, OSError) as e:
            self._last_task_pending = False
            err_msg = f"{type(e).__name__}: {str(e)[:180]}"
            if self.on_raw_response is not None:
                with contextlib.suppress(Exception):
                    self.on_raw_response(agent_name, err_msg)
            if self.auto_fallback_to_groq:
                self._emit_buffer(f"{agent_name} unreachable -> falling back to Groq")
                yield f"I couldn't reach {agent_name}, so I'll answer directly with Groq instead. "
                async for tok in self._fallback_to_groq(agent_name, user_text, err_msg):
                    yield tok
                return
            status = "error"
            raw_reply = f"{agent_name} hit an error: {err_msg}"
        except Exception as e:
            status = "error"
            raw_reply = f"{agent_name} hit an error: {type(e).__name__}: {str(e)[:180]}"
        finally:
            if self._active_job is job:
                self._active_job = None
                self._active_job_agent = self.backend
                self._active_job_prompt = ""

        if status == "done" and "still working after" in raw_reply.lower():
            status = "timeout"
        self._last_task_pending = status == "timeout"

        if self.on_raw_response is not None:
            with contextlib.suppress(Exception):
                self.on_raw_response(agent_name, raw_reply)

        self.response_buffer.push(
            agent_name,
            user_text,
            raw_reply,
            model=model_used,
            status=status,
            chat_id=self.current_chat_id,
        )
        st = self.response_buffer.stats()
        self._emit_buffer(
            f"pushed {agent_name} ({status}) pending={st['pending']}/{st['trigger_count']} "
            f"ring={st['size']}/{st['capacity']}"
        )
        self._snapshot_chat(title_hint=user_text)

        trigger = self.response_buffer.check_trigger()
        if not trigger.should_trigger:
            yield (
                f"Saved {agent_name}'s response in the buffer "
                f"({st['pending']} of {st['trigger_count']} ready). "
                "Say 'check buffer' anytime to hear the summary."
            )
            return

        if status == "error":
            # Still mark summarized via _summarize_trigger so Groq explains the error briefly.
            self.response_buffer.mark_summarized(trigger.events)
            self._emit_buffer(f"trigger={trigger.reason} -> error surfaced immediately")
            yield f"{agent_name} ran into an error. Please check the terminal for details."
            return

        async for tok in self._summarize_trigger(trigger):
            yield tok

    async def _fallback_to_groq(
        self, agent_name: str, user_text: str, reason: str
    ) -> AsyncIterator[str]:
        """Keep voice and text chat working via Groq when a coding agent is off."""
        self._last_turn_used_groq = True
        note = (
            f"[Voice bridge fallback: '{agent_name}' is currently offline/unavailable "
            f"({reason[:120]}). Answer the user directly and concisely as the voice "
            "assistant without claiming a coding agent ran.]\n"
        )
        try:
            async for tok in self.groq.stream_response(f"{note}{user_text}"):
                yield tok
        finally:
            if self.groq._pending_user is not None:
                self.groq._pending_user = user_text

    def _emit_decision(self, agent_name: str, decision: DispatchDecision, text: str) -> None:
        if self.on_dispatch_decision is not None:
            with contextlib.suppress(Exception):
                self.on_dispatch_decision(agent_name, decision, text)
        if decision.action != "dispatch" and self.on_dispatch_skipped is not None:
            with contextlib.suppress(Exception):
                self.on_dispatch_skipped(agent_name, decision.action, text)

    def _clear_conversation_pin(self) -> None:
        self.selected_antigravity_conv_id = ""
        self.selected_antigravity_conv_title = ""
        ag_runner = self.runners.get("antigravity")
        if ag_runner is not None and hasattr(ag_runner, "selected_conversation_title"):
            ag_runner.selected_conversation_title = ""

    def _pin_antigravity_conversation(self, conv_id: str, title: str) -> None:
        self.selected_antigravity_conv_id = conv_id
        self.selected_antigravity_conv_title = title
        self.current_chat_title = title
        ag_runner = self.runners.get("antigravity")
        if ag_runner is not None:
            if hasattr(ag_runner, "last_conversation_id"):
                ag_runner.last_conversation_id = conv_id
            if hasattr(ag_runner, "selected_conversation_title"):
                ag_runner.selected_conversation_title = title

    async def _fetch_antigravity_conversations(self, limit: int = 20) -> list[dict[str, str]]:
        ag_runner = self.runners.get("antigravity")
        lister = getattr(ag_runner, "list_conversations", None)
        if not callable(lister):
            return []
        try:
            items = await lister(limit=limit)
            return list(items) if items else []
        except Exception:
            return []

    async def _handle_bridge_command(self, cmd: BridgeCommand, arg: str) -> AsyncIterator[str]:
        if cmd == "unpin_chat":
            had = self.selected_antigravity_conv_title
            self._clear_conversation_pin()
            if had:
                yield f"Unpinned '{had}'. I'll listen to replies from all Antigravity conversations again."
            else:
                yield "No conversation is pinned right now — I'm already listening to all of them."
            return

        if cmd == "cancel_request":
            cancelled = await self.cancel_active_request()
            if cancelled:
                yield "Done — I cancelled that active request."
            elif self._pending_confirm is not None:
                self._pending_confirm = None
                yield "Okay, I cancelled the pending confirmation."
            elif self._last_task_pending:
                self._last_task_pending = False
                yield (
                    f"Cleared the pending flag here. If {self.backend} is still running in its UI, "
                    "you can stop it there too."
                )
            else:
                yield "There isn't an active request running right now."
            return

        if cmd == "delete_all_chats":
            removed = self.chat_store.delete_all()
            self.response_buffer.clear()
            self._reset_groq_history()
            self._pending_confirm = None
            self._last_task_pending = False
            self.current_chat_id = make_chat_id()
            self.current_chat_title = ""
            self._clear_conversation_pin()
            for chat in removed:
                await self._delete_remote_if_supported(chat)
            for runner in self.runners.values():
                reset = getattr(runner, "reset_session", None)
                if callable(reset):
                    reset()
            count = len(removed)
            yield (
                f"Deleted all {count} saved chats and cleared memory."
                if count
                else "Cleared the current chat memory — there were no saved chats left."
            )
            return

        if cmd == "delete_chat":
            target = self.chat_store.delete(self.current_chat_id)
            if target is None:
                target = self.chat_store.latest()
                if target is not None:
                    self.chat_store.delete(target.chat_id)
            self.response_buffer.clear_chat(target.chat_id if target else self.current_chat_id)
            self._reset_groq_history()
            self._pending_confirm = None
            self._last_task_pending = False
            self.current_chat_id = make_chat_id()
            self.current_chat_title = ""
            self._clear_conversation_pin()
            runner = self.runners.get(self.backend)
            reset = getattr(runner, "reset_session", None)
            if callable(reset):
                reset()
            if target is not None:
                await self._delete_remote_if_supported(target)
                yield f"Deleted chat '{target.title}' and started fresh."
            else:
                yield "Cleared the current chat memory and started fresh."
            return

        if cmd == "new_chat":
            self._snapshot_chat()
            self._reset_groq_history()
            self._pending_confirm = None
            self._last_task_pending = False
            self.current_chat_id = make_chat_id()
            self.current_chat_title = ""
            self._clear_conversation_pin()
            runner = self.runners.get(self.backend)
            reset = getattr(runner, "reset_session", None)
            if callable(reset):
                reset()
            yield f"Started a brand new voice chat in {self.backend} mode."
            return

        if cmd == "list_chats":
            # Query live Antigravity conversations when in antigravity mode.
            if self.backend == "antigravity" or "antigravity" in (arg or "").lower():
                ag_chats = await self._fetch_antigravity_conversations(limit=10)
                if ag_chats:
                    self._last_listed_items = [
                        ("antigravity", c["id"], c["title"]) for c in ag_chats
                    ]
                    if self.on_chats_list is not None:
                        with contextlib.suppress(Exception):
                            self.on_chats_list([
                                SavedChat(chat_id=c["id"][:8], title=c["title"], backend="antigravity")
                                for c in ag_chats
                            ])
                    names = ", ".join(f"{i}: {c['title']}" for i, c in enumerate(ag_chats[:5], start=1))
                    extra = f", and {len(ag_chats) - 5} more" if len(ag_chats) > 5 else ""
                    yield (
                        f"Your Antigravity conversations are {names}{extra}. "
                        "Say 'select number' or the conversation name to pick one."
                    )
                    return
            chats = self.chat_store.list_recent(limit=10)
            self._last_listed_items = [
                (c.backend, c.chat_id, c.title) for c in chats
            ]
            if self.on_chats_list is not None:
                with contextlib.suppress(Exception):
                    self.on_chats_list(chats)
            if not chats:
                yield "You don't have any saved chats yet."
                return
            names = ", ".join(f"{i}: {c.title}" for i, c in enumerate(chats[:5], start=1))
            extra = f", and {len(chats) - 5} more" if len(chats) > 5 else ""
            yield f"Your recent chats are {names}{extra}. Say 'select number' or the chat name to jump back in."
            return

        if cmd == "continue_chat":
            clean_arg = (arg or "").strip()
            ag_chats = (
                await self._fetch_antigravity_conversations(limit=20)
                if self.backend == "antigravity" or "antigravity" in clean_arg.lower()
                else []
            )

            # 1. Ordinal selection ("select number 2", "open the second one").
            ord_idx = _parse_ordinal_index(clean_arg) if clean_arg else None
            if ord_idx is not None:
                if not self._last_listed_items and ag_chats:
                    self._last_listed_items = [
                        ("antigravity", c["id"], c["title"]) for c in ag_chats
                    ]
                if not self._last_listed_items:
                    self._last_listed_items = [
                        (c.backend, c.chat_id, c.title) for c in self.chat_store.list_recent(limit=10)
                    ]
                if 0 <= ord_idx < len(self._last_listed_items):
                    src_backend, item_id, item_title = self._last_listed_items[ord_idx]
                    if src_backend == "antigravity" and any(c["id"] == item_id for c in ag_chats):
                        self.set_backend("antigravity")
                        self._pin_antigravity_conversation(item_id, item_title)
                        yield (
                            f"Selected Antigravity conversation '{item_title}'. "
                            "I'll speak its replies here; new voice tasks open a fresh thread in Antigravity's API."
                        )
                        return
                    saved = self.chat_store.get(item_id)
                    if saved is not None:
                        self.current_chat_id = saved.chat_id
                        self.current_chat_title = saved.title
                        if saved.backend in self.models:
                            self.set_backend(saved.backend)  # type: ignore[arg-type]
                        if saved.model and saved.backend in self.models:
                            self.set_model(saved.backend, saved.model)  # type: ignore[arg-type]
                        if saved.groq_history:
                            self.groq.history = list(saved.groq_history)
                            self.groq._pending_user = None
                        if saved.backend == "antigravity" and saved.external_session_id:
                            self._pin_antigravity_conversation(saved.external_session_id, saved.title)
                        yield f"Resumed your chat '{saved.title}' on {saved.backend}. Go ahead whenever you're ready!"
                        return
                yield (
                    f"I don't have a number {ord_idx + 1} in the list. "
                    "Say 'list chats' to hear the numbered options."
                )
                return

            # 2. Fuzzy match against live Antigravity conversations first.
            if clean_arg and ag_chats:
                matched_ag_id = fuzzy_match_title(
                    clean_arg, [(c["id"], c["title"]) for c in ag_chats]
                )
                if matched_ag_id is not None:
                    matched = next(c for c in ag_chats if c["id"] == matched_ag_id)
                    self.set_backend("antigravity")
                    self._pin_antigravity_conversation(matched["id"], matched["title"])
                    yield (
                        f"Selected Antigravity conversation '{matched['title']}'. "
                        "I'll speak its replies here; new voice tasks open a fresh thread in Antigravity's API."
                    )
                    return

            # 3. Match saved local chats (only fall back to latest when user gave NO name).
            chosen = self.chat_store.find_by_query(clean_arg) if clean_arg else None
            if chosen is None and clean_arg:
                yield (
                    f"I couldn't find a conversation matching '{clean_arg}'. "
                    "Say 'list chats' to hear the numbered options."
                )
                return
            if chosen is None:
                chosen = self.chat_store.latest(exclude_id=self.current_chat_id)
            if chosen is None:
                chosen = self.chat_store.latest()
            if chosen is None:
                yield "I couldn't find a previous chat to continue yet."
                return
            self.current_chat_id = chosen.chat_id
            self.current_chat_title = chosen.title
            if chosen.backend in self.models:
                self.set_backend(chosen.backend)  # type: ignore[arg-type]
            if chosen.model and chosen.backend in self.models:
                self.set_model(chosen.backend, chosen.model)  # type: ignore[arg-type]
            if chosen.groq_history:
                self.groq.history = list(chosen.groq_history)
                self.groq._pending_user = None
            if chosen.backend == "antigravity" and chosen.external_session_id:
                self._pin_antigravity_conversation(chosen.external_session_id, chosen.title)
            else:
                runner = self.runners.get(self.backend)
                if runner is not None and chosen.external_session_id and hasattr(runner, "last_conversation_id"):
                    runner.last_conversation_id = chosen.external_session_id
            yield f"Resumed your previous chat '{chosen.title}' on {chosen.backend}. Go ahead whenever you're ready!"
            return

        if cmd == "flush_buffer":
            trigger = self.response_buffer.check_trigger(force=True)
            if not trigger.should_trigger:
                items = list(self.response_buffer._ring)
                if not items:
                    yield "The response buffer is empty right now — nothing pending."
                    return
                last = items[-1]
                if last.status == "timeout":
                    yield (
                        f"Your last {last.agent} request timed out after 20 seconds, "
                        f"so please check the {last.agent} UI for progress."
                    )
                elif last.status == "cancelled":
                    yield f"Your last {last.agent} request was cancelled."
                else:
                    yield (
                        f"Nothing new is pending. The last {last.agent} response "
                        f"({last.status}) was already summarized."
                    )
                return
            async for tok in self._summarize_trigger(trigger):
                yield tok
            return

        if cmd == "model_status":
            cur = self.models.get(self.backend, "") or "default"
            yield f"You're on {self.backend} using the {cur} model."
            return

        if cmd == "list_models":
            target_b: AgentBackend = self.backend
            for phrase, name in _BACKEND_ALIASES.items():
                if phrase in arg:
                    target_b = name
                    break
            aliases = sorted(set(MODEL_ALIASES.get(target_b, {}).values()))
            if aliases:
                yield (
                    f"For {target_b}, known model aliases are {', '.join(aliases)}. "
                    "You can also say 'switch model to' with any custom model name."
                )
            else:
                yield (
                    f"{target_b} accepts any model name supported by its CLI or API. "
                    "Just say 'switch model to' followed by the model name."
                )
            return

        if cmd == "connection_status":
            ag_runner = self.runners.get("antigravity")
            status_fn = getattr(ag_runner, "connection_status", None)
            ag_info = status_fn() if callable(status_fn) else {}
            active_path = str(ag_info.get("active_path") or "offline")
            hook_state = "listening" if self.hook_listening_url else "off"
            pinned = self.selected_antigravity_conv_title
            pin_note = f", pinned to '{pinned}'" if pinned else ""
            st = self.response_buffer.stats()
            fb = "on" if self.auto_fallback_to_groq else "off"
            yield (
                f"Active backend is {self.backend}. Antigravity transport is "
                f"{active_path}, Stop hook is {hook_state}{pin_note}, Groq fallback "
                f"is {fb}, and buffer holds {st['size']} of {st['capacity']} events."
            )
            return

    async def stream_response(self, user_text: str) -> AsyncIterator[str]:
        self._last_turn_used_groq = False

        # 1. Model switching works from ANY mode (including groq).
        model_cmd = detect_model_switch(user_text)
        if model_cmd is not None:
            req_backend, raw_model = model_cmd
            target_backend: AgentBackend = req_backend or self.backend
            resolved = self.set_model(target_backend, raw_model)
            known = MODEL_ALIASES.get(target_backend, {})
            if target_backend == "antigravity" and resolved not in set(known.values()):
                yield (
                    f"Switched {target_backend} model to {resolved}. "
                    "Heads up, the standard Antigravity tiers are flash, flash lite, and pro."
                )
            else:
                yield f"Switched {target_backend} model to {resolved}."
            return

        # 2. Control commands (cancel, delete chat, delete all, continue, list, buffer, model status).
        bridge_cmd = detect_bridge_command(user_text)
        if bridge_cmd is not None:
            async for tok in self._handle_bridge_command(bridge_cmd[0], bridge_cmd[1]):
                yield tok
            return

        # 3. Backend switching works from ANY mode.
        target = detect_agent_switch(user_text)
        if target is not None:
            self.set_backend(target)
            self._last_task_pending = False
            self._pending_confirm = None
            if target == "groq":
                yield "Switched back to Groq. What's on your mind?"
            else:
                yield f"Switched to {target}. Ready whenever you are!"
            return

        if not self.current_chat_title and _is_title_worthy(user_text):
            self.current_chat_title = derive_chat_title(user_text)

        if self.backend == "groq":
            self._last_turn_used_groq = True
            self._pending_confirm = None
            async for tok in self.groq.stream_response(user_text):
                yield tok
            return

        agent_name = self.backend
        norm = _normalize_utterance(user_text)
        stripped = _normalize_utterance(_LEADING_FILLERS_RE.sub("", user_text)) or norm

        # Resolve an earlier "confused -> ask user" confirmation before scoring fresh.
        if self._pending_confirm is not None:
            pending = self._pending_confirm
            if _CONFIRM_YES_RE.match(norm) or _CONFIRM_YES_RE.match(stripped):
                self._pending_confirm = None
                self._emit_decision(agent_name, DispatchDecision("dispatch", 1.0, "user_confirmed"), pending)
                async for tok in self._run_agent_turn(agent_name, pending):
                    yield tok
                return
            if _CONFIRM_SELF_RE.match(norm) or _CONFIRM_SELF_RE.match(stripped):
                self._pending_confirm = None
                self._last_turn_used_groq = True
                self._emit_decision(agent_name, DispatchDecision("chat", 0.0, "user_chose_groq"), pending)
                async for tok in self.groq.stream_response(pending):
                    yield tok
                return
            if _CONFIRM_NO_RE.match(norm) or _CONFIRM_NO_RE.match(stripped):
                self._pending_confirm = None
                self._emit_decision(agent_name, DispatchDecision("cancel", 0.0, "user_declined"), pending)
                yield f"Okay, I won't send that to {agent_name}."
                return
            # User moved on to something else; clear stale pending prompt and score normally.
            self._pending_confirm = None

        decision = score_dispatch(user_text)
        # Keyword-free Groq NLU router: runs on any non-trivial utterance (no
        # magic trigger words required) whenever deterministic fast paths didn't
        # already settle it. Falls back cleanly to `score_dispatch()` on error/timeout.
        trivial_reasons = {"empty", "exact_ack", "filler_ack", "single_word", "greeting", "waiting_status", "cancel_command"}
        if self.enable_llm_router and decision.reason not in trivial_reasons:
            routed = await self._route_with_groq(user_text)
            if routed is not None:
                act = routed["action"]
                if act == "switch_model" and routed["model"]:
                    tb: AgentBackend = (
                        routed["backend"] if routed["backend"] in self.models else agent_name  # type: ignore[assignment]
                    )
                    candidate = resolve_model_name(tb, routed["model"])
                    if _is_suspicious_model_name(tb, candidate, user_text):
                        self._emit_decision(tb, DispatchDecision("ask_confirm", 0.45, "llm_router:suspicious_model"), user_text)
                        yield (
                            f"I heard '{candidate}' — did you actually want to switch the "
                            f"{tb} model to '{candidate}', or did you mean a backend like {tb}?"
                        )
                        return
                    resolved = self.set_model(tb, routed["model"])
                    self._emit_decision(tb, DispatchDecision("chat", 1.0, "llm_router:switch_model"), user_text)
                    known = MODEL_ALIASES.get(tb, {})
                    if tb == "antigravity" and resolved not in set(known.values()):
                        yield (
                            f"Switched {tb} model to {resolved}. "
                            "Heads up, the standard Antigravity tiers are flash, flash lite, and pro."
                        )
                    else:
                        yield f"Switched {tb} model to {resolved}."
                    return
                if act == "switch_backend" and routed["backend"] in self.models:
                    target_b: AgentBackend = routed["backend"]  # type: ignore[assignment]
                    self.set_backend(target_b)
                    self._last_task_pending = False
                    self._pending_confirm = None
                    self._emit_decision(target_b, DispatchDecision("chat", 1.0, "llm_router:switch_backend"), user_text)
                    yield (
                        "Switched back to Groq. What's on your mind?"
                        if target_b == "groq"
                        else f"Switched to {target_b}. Ready whenever you are!"
                    )
                    return
                if act in (
                    "cancel_request",
                    "delete_chat",
                    "delete_all_chats",
                    "list_chats",
                    "continue_chat",
                    "unpin_chat",
                    "new_chat",
                    "flush_buffer",
                    "model_status",
                    "list_models",
                    "connection_status",
                ):
                    self._emit_decision(agent_name, DispatchDecision("chat", 1.0, f"llm_router:{act}"), user_text)
                    arg = routed["query"] or routed["backend"]
                    async for tok in self._handle_bridge_command(act, arg):  # type: ignore[arg-type]
                        yield tok
                    return
                if act == "chat" and routed.get("reply"):
                    # Single-call fast path: router already answered concisely with bridge state.
                    self._last_turn_used_groq = True
                    self.groq._pending_user = user_text
                    self._emit_decision(agent_name, DispatchDecision("chat", 0.15, "llm_router:chat_inline"), user_text)
                    yield routed["reply"]
                    return
                if act in ("dispatch", "ask_confirm", "chat", "waiting"):
                    decision = DispatchDecision(
                        act,  # type: ignore[arg-type]
                        0.85 if act == "dispatch" else (0.50 if act == "ask_confirm" else 0.15),
                        f"llm_router:{act}",
                    )
        self._emit_decision(agent_name, decision, user_text)
        intent = decision.action

        if intent == "ask_confirm":
            self._pending_confirm = user_text
            short = user_text.strip()[:80].rstrip(".?!")
            yield (
                f"I'm not quite sure — should I send \"{short}\" to {agent_name}, "
                "or should I just answer it myself?"
            )
            return

        if intent == "chat":
            # Always share compact active bridge state with Groq on chat turns
            # while in coding-agent mode (without polluting saved chat history).
            self._last_turn_used_groq = True
            mode_note = (
                f"[Voice bridge status: active backend is '{agent_name}', "
                f"model='{self.models.get(agent_name) or 'default'}'. "
                "Antigravity API tiers: flash_lite, flash, pro. "
                f"Latest buffer event: {self._latest_buffer_snapshot()}. "
                "Answer concisely as the voice interface without launching a coding agent, "
                "claiming you lack vision, or inventing results not in the buffer.]\n"
            )
            try:
                async for tok in self.groq.stream_response(f"{mode_note}{user_text}"):
                    yield tok
            finally:
                # Keep saved chat history free of the internal status note.
                if self.groq._pending_user is not None:
                    self.groq._pending_user = user_text
            return

        if intent == "waiting":
            if self._last_task_pending:
                yield (
                    f"I'm right here with you! {agent_name} is still working on that last request — "
                    "you can check its UI for progress, or just give me something new whenever you'd like."
                )
            else:
                yield (
                    f"No worries, I'm right here! I didn't bother {agent_name} with that. "
                    "Whenever you're ready, just let me know what we should work on."
                )
            return

        if intent == "cancel":
            cancelled = await self.cancel_active_request()
            if cancelled:
                yield f"Done — I cancelled the active {agent_name} request."
            else:
                yield f"No problem at all — I won't send anything to {agent_name}."
            return

        if intent == "ack":
            friendly_acks = (
                "Hey, I'm right here! What can I help you with?",
                f"Sounds good! Let me know anytime you want {agent_name} to jump on something.",
                "All good, I'm listening! What's next?",
                "Sure thing! Take your time and let me know what you'd like to do.",
            )
            reply = friendly_acks[self._ack_idx % len(friendly_acks)]
            self._ack_idx += 1
            yield reply
            return

        async for tok in self._run_agent_turn(agent_name, user_text):
            yield tok

    def commit_assistant(self, text: str) -> None:
        if self._last_turn_used_groq:
            self.groq.commit_assistant(text)
            self._snapshot_chat()
