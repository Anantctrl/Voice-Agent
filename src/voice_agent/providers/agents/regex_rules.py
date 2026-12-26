"""Deterministic regex fast-paths and scored dispatch gate.

Kept alongside :class:`voice_agent.providers.agents.router.GroqRouter` so:
  - exact control/switch commands run in 0 ms with zero LLM tokens,
  - trivial acks/greetings/waiting phrases never hit the network, and
  - ``score_dispatch()`` provides a rock-solid offline fallback whenever Groq
    structured-output routing is disabled, times out, or errors.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from voice_agent.providers.agents.base import MODEL_ALIASES, AgentBackend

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
    "queue_status",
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


@dataclass(frozen=True)
class DispatchDecision:
    """Scored routing decision for coding-agent modes."""

    action: DispatchIntent
    score: float
    reason: str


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


def is_suspicious_model_name(backend: AgentBackend, resolved: str, user_text: str) -> bool:
    """True when the router likely misheard a backend/word as a model name (e.g. 'integrity')."""
    low = (resolved or "").strip().lower()
    if not low:
        return True
    known = {v.lower() for v in MODEL_ALIASES.get(backend, {}).values()}
    if low in known:
        return False
    if re.search(r"\bmodel\b", user_text, re.I):
        return False
    return not _REAL_MODEL_HINT_RE.search(low)


_MODEL_SWITCH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"\b(?:switch|change|set|use)\s+(?:the\s+)?(?P<agent>{_ANTIGRAVITY_PAT}|claude(?:\s+code)?|open\s*code|groq)\s+model\s+(?:to\s+)?(?P<model>[a-zA-Z0-9._:/ -]{{1,40}})",
        re.I,
    ),
    re.compile(
        rf"\b(?:switch|change|set|use)\s+(?:the\s+)?model\s+(?:to\s+)?(?P<model>[a-zA-Z0-9._:/ -]{{1,40}}?)(?:\s+(?:in|on|for)\s+(?P<agent>{_ANTIGRAVITY_PAT}|claude(?:\s+code)?|open\s*code|groq))?\s*[.!?]*$",
        re.I,
    ),
    re.compile(
        rf"\b(?:switch|change|set|use)\s+(?P<model>[a-zA-Z0-9._:/ -]{{1,32}}?)\s+(?:in|on|for)\s+(?P<agent>{_ANTIGRAVITY_PAT}|claude(?:\s+code)?|open\s*code|groq)\s*[.!?]*$",
        re.I,
    ),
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
    r"\b(?:list|show|tell(?:\s+me)?|what\s+are)\s+(?:all\s+|the\s+|my\s+|previous\s+|saved\s+|recent\s+)*(?:voice\s+)?(?:chats?|conversations?)\b|"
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
_CMD_NEW_CHAT_RE = re.compile(
    r"\b(?:start|create|open|begin)\s+(?:a\s+)?new\s+(?:voice\s+)?(?:chat|conversation)\b|^new\s+(?:voice\s+)?chat$",
    re.I,
)
_CMD_FLUSH_BUFFER_RE = re.compile(
    r"\b(?:check|read|flush|summarize|drain|show)\s+(?:the\s+|my\s+)?(?:circular\s+)?(?:response\s+)?buffer\b|"
    r"\b(?:read|give\s+me)\s+(?:the\s+)?(?:pending|buffered|latest)\s+(?:responses?|updates?|results?)\b",
    re.I,
)
_CMD_QUEUE_STATUS_RE = re.compile(
    r"\b(?:queue|ack(?:nowledgement)?s?|dead\s*letter)\s+(?:status|stats?|health|info)\b|"
    r"\b(?:check|show|list)\s+(?:the\s+|my\s+)?(?:message\s+)?queue\b|"
    r"^(?:message\s+)?queue$",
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
_META_STATUS_RE = re.compile(
    r"\b(?:are\s+you\s+(?:in|on|using|connected\s+to)|"
    r"which\s+(?:agent|backend|mode|model)|"
    r"what\s+(?:agent|backend|mode|model)\s+(?:are|is)|"
    r"am\s+i\s+(?:in|on|talking\s+to)|"
    r"did\s+you\s+(?:send|forward|hear|get)|"
    r"have\s+you\s+sent)\b",
    re.I,
)
CONFIRM_YES_RE = re.compile(
    r"^(?:yes|yeah|yep|yup|sure|please\s+do|go\s+ahead|send\s+(?:it|that)|"
    r"do\s+it|forward\s+(?:it|that)|pass\s+(?:it|that)|confirmed?)$",
    re.I,
)
CONFIRM_NO_RE = re.compile(
    r"^(?:no|nope|nah|don'?t|do\s+not|no\s+thanks|skip|cancel|never\s*mind|"
    r"nevermind|leave\s+it)$",
    re.I,
)
CONFIRM_SELF_RE = re.compile(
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

TRIVIAL_DISPATCH_REASONS = frozenset({
    "empty",
    "exact_ack",
    "filler_ack",
    "single_word",
    "greeting",
    "waiting_status",
    "cancel_command",
})


def parse_ordinal_index(query: str) -> int | None:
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


def normalize_utterance(text: str) -> str:
    cleaned = _PUNCT_RE.sub(" ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def strip_leading_fillers(text: str) -> str:
    return normalize_utterance(_LEADING_FILLERS_RE.sub("", text or ""))


def is_title_worthy(text: str) -> bool:
    """Ignore bare greetings/acks/single words when naming saved voice chats."""
    norm = normalize_utterance(text)
    if not norm or norm in _ACK_EXACT or _GREETING_RE.match(norm):
        return False
    return len(norm.split()) >= 2


def detect_bridge_command(user_text: str) -> tuple[BridgeCommand, str] | None:
    """Detect voice control commands for request cancellation, chats, buffer, and status."""
    raw = (user_text or "").strip()
    if not raw or len(raw.split()) > 16:
        return None
    norm = normalize_utterance(raw)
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
    if _CMD_QUEUE_STATUS_RE.search(norm):
        return ("queue_status", "")
    if _CMD_MODEL_STATUS_RE.search(norm):
        return ("model_status", "")
    if _CMD_LIST_MODELS_RE.search(norm):
        return ("list_models", norm)
    if _CMD_CONN_STATUS_RE.search(norm):
        return ("connection_status", norm)
    return None


def score_dispatch(
    user_text: str,
    *,
    confidence: float | None = None,
    pass_threshold: float = DISPATCH_PASS_THRESHOLD,
    ask_threshold: float = DISPATCH_ASK_THRESHOLD,
) -> DispatchDecision:
    """Compute a transparent 0.0..1.0 score deciding whether to forward to a coding agent."""
    raw = (user_text or "").strip()
    norm = normalize_utterance(raw)
    if not norm:
        return DispatchDecision("ack", 0.0, "empty")
    if norm in _ACK_EXACT:
        return DispatchDecision("ack", 0.0, "exact_ack")

    stripped_raw = _LEADING_FILLERS_RE.sub("", raw).strip()
    core = normalize_utterance(stripped_raw) or norm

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
