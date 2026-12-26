"""Circular response buffer with Groq summarization trigger conditions.

All coding-agent outputs (OpenCode, Claude Code, Antigravity) are pushed into
a fixed-capacity ring buffer (`collections.deque(maxlen=capacity)`). Before
calling Groq for selective voice summarization, `check_trigger()` evaluates
whether the buffered events meet a flush condition:
  - ``error_urgent``: any event has ``status == "error"``
  - ``timeout``: any event has ``status == "timeout"``
  - ``buffer_full``: ring is at capacity with unsummarized events
  - ``count_threshold``: pending events >= ``trigger_count``
  - ``max_age``: oldest pending event waited >= ``max_wait_s``
  - ``user_pull``: explicit voice request ("check buffer" / "any updates?")
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Literal

ResponseStatus = Literal["done", "error", "timeout", "cancelled"]
TriggerReason = Literal[
    "none",
    "error_urgent",
    "timeout",
    "buffer_full",
    "count_threshold",
    "max_age",
    "user_pull",
]


@dataclass
class AgentResponseEvent:
    """Single coding-agent response stored inside the circular buffer."""

    event_id: int
    agent: str
    model: str
    prompt: str
    raw_text: str
    status: ResponseStatus = "done"
    chat_id: str = ""
    created_at: float = field(default_factory=time.monotonic)
    summarized: bool = False


@dataclass(frozen=True)
class BufferTrigger:
    """Result of evaluating circular-buffer trigger conditions for Groq."""

    should_trigger: bool
    reason: TriggerReason
    events: tuple[AgentResponseEvent, ...]


def clip_head_tail(text: str, max_chars: int = 6000) -> str:
    """Smart head+tail slice so huge diffs/logs stay within Groq's budget."""
    s = (text or "").strip()
    if len(s) <= max_chars or max_chars < 200:
        return s
    head = int(max_chars * 0.65)
    tail = max_chars - head
    omitted = len(s) - head - tail
    return f"{s[:head]}\n\n[... {omitted} characters omitted ...]\n\n{s[-tail:]}"


class ResponseRingBuffer:
    """Fixed-capacity circular buffer gating coding-agent replies to Groq."""

    def __init__(
        self,
        capacity: int = 16,
        trigger_count: int = 1,
        max_wait_s: float = 2.0,
    ):
        self.capacity = max(1, int(capacity))
        self.trigger_count = max(1, min(self.capacity, int(trigger_count)))
        self.max_wait_s = max(0.0, float(max_wait_s))
        self._ring: deque[AgentResponseEvent] = deque(maxlen=self.capacity)
        self._next_id = 1
        self.total_pushed = 0
        self.total_evicted = 0
        self.total_triggered = 0

    def __len__(self) -> int:
        return len(self._ring)

    def push(
        self,
        agent: str,
        prompt: str,
        raw_text: str,
        *,
        model: str = "",
        status: ResponseStatus = "done",
        chat_id: str = "",
        now: float | None = None,
    ) -> AgentResponseEvent:
        """Push a coding-agent response into the circular buffer."""
        if len(self._ring) == self.capacity:
            self.total_evicted += 1
        evt = AgentResponseEvent(
            event_id=self._next_id,
            agent=agent,
            model=model,
            prompt=prompt,
            raw_text=raw_text,
            status=status,
            chat_id=chat_id,
            created_at=time.monotonic() if now is None else now,
        )
        self._next_id += 1
        self.total_pushed += 1
        self._ring.append(evt)
        return evt

    def pending_events(self, *, exclude_ids: set[int] | None = None) -> list[AgentResponseEvent]:
        if not exclude_ids:
            return [e for e in self._ring if not e.summarized]
        return [e for e in self._ring if not e.summarized and e.event_id not in exclude_ids]

    def check_trigger(
        self,
        *,
        now: float | None = None,
        force: bool = False,
        exclude_ids: set[int] | None = None,
    ) -> BufferTrigger:
        """Check whether buffered events should trigger Groq summarization."""
        pending = self.pending_events(exclude_ids=exclude_ids)
        if not pending:
            return BufferTrigger(False, "none", ())

        ts = time.monotonic() if now is None else now
        reason: TriggerReason | None = None
        if force:
            reason = "user_pull"
        elif any(e.status == "error" for e in pending):
            reason = "error_urgent"
        elif any(e.status == "timeout" for e in pending):
            reason = "timeout"
        elif len(self._ring) == self.capacity:
            reason = "buffer_full"
        elif len(pending) >= self.trigger_count:
            reason = "count_threshold"
        elif (ts - pending[0].created_at) >= self.max_wait_s:
            reason = "max_age"

        if reason is None:
            return BufferTrigger(False, "none", ())
        self.total_triggered += len(pending)
        return BufferTrigger(True, reason, tuple(pending))

    def mark_summarized(self, events: tuple[AgentResponseEvent, ...] | list[AgentResponseEvent]) -> None:
        ids = {e.event_id for e in events}
        for evt in self._ring:
            if evt.event_id in ids:
                evt.summarized = True

    def clear(self) -> int:
        n = len(self._ring)
        self._ring.clear()
        return n

    def clear_chat(self, chat_id: str) -> int:
        if not chat_id:
            return 0
        kept = [e for e in self._ring if e.chat_id != chat_id]
        removed = len(self._ring) - len(kept)
        if removed:
            self._ring = deque(kept, maxlen=self.capacity)
        return removed

    def format_for_groq(
        self,
        events: tuple[AgentResponseEvent, ...] | list[AgentResponseEvent],
        *,
        max_chars: int = 6000,
    ) -> str:
        """Format one or more buffered responses into a single Groq summary prompt."""
        if not events:
            return ""
        if len(events) == 1:
            e = events[0]
            clipped = clip_head_tail(e.raw_text, max_chars=max_chars)
            model_info = f" (model={e.model})" if e.model else ""
            return (
                f"Agent: {e.agent}{model_info} | status={e.status}\n"
                f"User request: {e.prompt}\n\n"
                f"Full {e.agent} response:\n{clipped}\n\n"
                "Give ONLY the selective spoken voice summary now."
            )
        per_item = max(250, max_chars // len(events))
        sections: list[str] = []
        for idx, e in enumerate(events, start=1):
            model_info = f"/{e.model}" if e.model else ""
            clipped = clip_head_tail(e.raw_text, max_chars=per_item)
            sections.append(
                f"[{idx}] {e.agent}{model_info} ({e.status})\n"
                f"Request: {e.prompt}\n"
                f"Response: {clipped}"
            )
        joined = "\n\n".join(sections)
        return (
            f"{len(events)} coding-agent responses are ready from the circular buffer:\n\n"
            f"{joined}\n\n"
            "Give ONE concise selective spoken voice summary covering the key outcomes."
        )

    def stats(self) -> dict[str, int]:
        return {
            "size": len(self._ring),
            "capacity": self.capacity,
            "pending": len(self.pending_events()),
            "trigger_count": self.trigger_count,
            "total_pushed": self.total_pushed,
            "total_evicted": self.total_evicted,
            "total_triggered": self.total_triggered,
        }
