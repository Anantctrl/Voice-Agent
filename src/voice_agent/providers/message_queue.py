"""In-memory FIFO message queue with acknowledgements, retries, and dead-lettering.

Provides reliable at-least-once delivery for coding-agent summaries, detached
background completions, and passive Antigravity ``Stop`` hook events:

  1. Producers call ``enqueue()`` (non-blocking, optional ``dedup_key``).
  2. A single serialized consumer calls ``dequeue()``, marking the message
     ``in_flight`` with a visibility timeout lease.
  3. On confirmed delivery, the consumer calls ``ack(msg_id)``.
  4. On transient failure (e.g. session busy or TTS drop), the consumer calls
     ``nack(msg_id, reason=..., requeue=True)`` to retry with exponential
     backoff; after ``max_attempts`` failures (or ``requeue=False``), the
     message moves to the dead-letter queue for inspection.
  5. Expired ``in_flight`` leases are automatically reclaimed on ``dequeue()``
     and ``requeue_expired()``.
"""
from __future__ import annotations

import asyncio
import contextlib
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

MessageState = Literal["queued", "in_flight", "acked", "dead_letter"]
MessageKind = Literal["summary", "error", "notice"]
DeliveryResult = Literal["acked", "busy", "barge_in", "tts_error", "stopped"]


@dataclass
class QueuedMessage:
    """Single message managed by :class:`AckMessageQueue`."""

    msg_id: str
    source: str
    kind: MessageKind
    payload: Any
    state: MessageState = "queued"
    attempts: int = 0
    max_attempts: int = 4
    visibility_timeout_s: float = 45.0
    created_at: float = field(default_factory=time.monotonic)
    available_at: float = field(default_factory=time.monotonic)
    in_flight_since: float | None = None
    acked_at: float | None = None
    last_error: str = ""
    dedup_key: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class AckMessageQueue:
    """Async-safe FIFO queue supporting ACK, NACK, backoff retry, and DLQ."""

    def __init__(
        self,
        *,
        capacity: int = 32,
        max_attempts: int = 4,
        visibility_timeout_s: float = 45.0,
        retry_backoff_s: float = 1.5,
        max_backoff_s: float = 15.0,
        history_size: int = 32,
        on_event: Callable[[str], None] | None = None,
    ):
        self.capacity = max(1, int(capacity))
        self.max_attempts = max(1, int(max_attempts))
        self.visibility_timeout_s = max(0.1, float(visibility_timeout_s))
        self.retry_backoff_s = max(0.0, float(retry_backoff_s))
        self.max_backoff_s = max(self.retry_backoff_s, float(max_backoff_s))
        self.on_event = on_event

        self._pending: deque[QueuedMessage] = deque()
        self._in_flight: dict[str, QueuedMessage] = {}
        self._acked: deque[QueuedMessage] = deque(maxlen=max(1, int(history_size)))
        self._dead_letter: deque[QueuedMessage] = deque(maxlen=max(1, int(history_size)))
        self._active_dedup: dict[str, str] = {}
        self._wake: asyncio.Event | None = None
        self._next_id = 1

        self.total_enqueued = 0
        self.total_deduped = 0
        self.total_acked = 0
        self.total_nacked = 0
        self.total_retried = 0
        self.total_dead_lettered = 0
        self.total_evicted = 0

    def _emit(self, msg: str) -> None:
        if self.on_event is not None:
            with contextlib.suppress(Exception):
                self.on_event(msg)

    def _get_wake(self) -> asyncio.Event:
        if self._wake is None:
            self._wake = asyncio.Event()
        return self._wake

    def _notify(self) -> None:
        if self._wake is not None:
            self._wake.set()

    def _release_dedup(self, msg: QueuedMessage) -> None:
        if msg.dedup_key and self._active_dedup.get(msg.dedup_key) == msg.msg_id:
            del self._active_dedup[msg.dedup_key]

    def _move_to_dead_letter(self, msg: QueuedMessage, reason: str) -> None:
        msg.state = "dead_letter"
        msg.in_flight_since = None
        msg.last_error = reason
        self._release_dedup(msg)
        self._dead_letter.append(msg)
        self.total_dead_lettered += 1
        self._emit(
            f"dead-letter {msg.msg_id} ({msg.source}/{msg.kind}) "
            f"reason={reason or 'max_attempts'} attempts={msg.attempts}/{msg.max_attempts}"
        )

    def get(self, msg_id: str) -> QueuedMessage | None:
        """Look up an active (``queued`` or ``in_flight``) message by ID."""
        if msg_id in self._in_flight:
            return self._in_flight[msg_id]
        for msg in self._pending:
            if msg.msg_id == msg_id:
                return msg
        return None

    def enqueue(
        self,
        source: str,
        payload: Any,
        *,
        kind: MessageKind = "summary",
        max_attempts: int | None = None,
        visibility_timeout_s: float | None = None,
        dedup_key: str = "",
        now: float | None = None,
    ) -> QueuedMessage:
        """Enqueue a message for reliable delivery with acknowledgements."""
        if dedup_key and dedup_key in self._active_dedup:
            existing = self.get(self._active_dedup[dedup_key])
            if existing is not None:
                self.total_deduped += 1
                self._emit(f"dedup {existing.msg_id} ({source}/{kind}) key={dedup_key}")
                return existing
            del self._active_dedup[dedup_key]

        ts = time.monotonic() if now is None else now
        if len(self._pending) + len(self._in_flight) >= self.capacity and self._pending:
            evicted = self._pending.popleft()
            self.total_evicted += 1
            self._move_to_dead_letter(evicted, "queue_full")

        msg = QueuedMessage(
            msg_id=f"msg-{self._next_id}",
            source=source,
            kind=kind,
            payload=payload,
            max_attempts=self.max_attempts if max_attempts is None else max(1, int(max_attempts)),
            visibility_timeout_s=(
                self.visibility_timeout_s
                if visibility_timeout_s is None
                else max(0.1, float(visibility_timeout_s))
            ),
            created_at=ts,
            available_at=ts,
            dedup_key=dedup_key,
        )
        self._next_id += 1
        self.total_enqueued += 1
        self._pending.append(msg)
        if dedup_key:
            self._active_dedup[dedup_key] = msg.msg_id
        self._notify()
        self._emit(
            f"enqueued {msg.msg_id} ({source}/{kind}) "
            f"q={len(self._pending)} in_flight={len(self._in_flight)}"
        )
        return msg

    def _try_pop_ready(self, ts: float) -> QueuedMessage | None:
        for _ in range(len(self._pending)):
            msg = self._pending.popleft()
            if msg.available_at <= ts:
                msg.state = "in_flight"
                msg.attempts += 1
                msg.in_flight_since = ts
                self._in_flight[msg.msg_id] = msg
                self._emit(
                    f"dispatch {msg.msg_id} ({msg.source}/{msg.kind}) "
                    f"attempt={msg.attempts}/{msg.max_attempts} q={len(self._pending)}"
                )
                return msg
            self._pending.append(msg)
        return None

    def _next_ready_delay(self, ts: float) -> float | None:
        if not self._pending:
            return None
        earliest = min(m.available_at for m in self._pending)
        return max(0.01, earliest - ts)

    def requeue_expired(self, *, now: float | None = None) -> int:
        """Reclaim any ``in_flight`` messages whose visibility timeout expired."""
        ts = time.monotonic() if now is None else now
        expired_ids = [
            mid
            for mid, msg in self._in_flight.items()
            if msg.in_flight_since is not None
            and (ts - msg.in_flight_since) >= msg.visibility_timeout_s
        ]
        for mid in expired_ids:
            self.nack(mid, reason="visibility_timeout", requeue=True, delay_s=0.0, now=ts)
        return len(expired_ids)

    async def dequeue(
        self,
        *,
        wait_timeout_s: float = 0.0,
        now: float | None = None,
    ) -> QueuedMessage | None:
        """Return the next ready message as ``in_flight``, or ``None`` on timeout."""
        deadline = time.monotonic() + max(0.0, wait_timeout_s)
        while True:
            ts = time.monotonic() if now is None else now
            self.requeue_expired(now=ts)
            msg = self._try_pop_ready(ts)
            if msg is not None:
                return msg
            if wait_timeout_s <= 0.0:
                return None
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return None
            wake = self._get_wake()
            wake.clear()
            delay = self._next_ready_delay(ts)
            sleep_s = remaining if delay is None else min(remaining, delay)
            try:
                await asyncio.wait_for(wake.wait(), timeout=sleep_s)
            except TimeoutError:
                continue

    def ack(self, msg_id: str, *, now: float | None = None) -> bool:
        """Acknowledge successful delivery of ``msg_id``."""
        ts = time.monotonic() if now is None else now
        msg = self._in_flight.pop(msg_id, None)
        if msg is None:
            for idx, item in enumerate(self._pending):
                if item.msg_id == msg_id:
                    del self._pending[idx]
                    msg = item
                    break
        if msg is None:
            return False
        msg.state = "acked"
        msg.acked_at = ts
        msg.in_flight_since = None
        self._release_dedup(msg)
        self._acked.append(msg)
        self.total_acked += 1
        self._emit(
            f"ack {msg.msg_id} ({msg.source}/{msg.kind}) "
            f"attempt={msg.attempts} acked={self.total_acked} q={len(self._pending)}"
        )
        return True

    def nack(
        self,
        msg_id: str,
        *,
        reason: str = "",
        requeue: bool = True,
        delay_s: float | None = None,
        now: float | None = None,
    ) -> MessageState | None:
        """Negatively acknowledge ``msg_id``, retrying with backoff or dead-lettering."""
        ts = time.monotonic() if now is None else now
        msg = self._in_flight.pop(msg_id, None)
        if msg is None:
            return None
        self.total_nacked += 1
        msg.last_error = reason
        if requeue and msg.attempts < msg.max_attempts:
            delay = (
                max(0.0, float(delay_s))
                if delay_s is not None
                else min(self.max_backoff_s, self.retry_backoff_s * (2 ** max(0, msg.attempts - 1)))
            )
            msg.state = "queued"
            msg.in_flight_since = None
            msg.available_at = ts + delay
            self._pending.append(msg)
            self.total_retried += 1
            self._notify()
            self._emit(
                f"nack {msg.msg_id} ({msg.source}/{msg.kind}) "
                f"reason={reason or 'unknown'} attempt={msg.attempts}/{msg.max_attempts} "
                f"-> requeue in {delay:.1f}s"
            )
            return "queued"
        self._move_to_dead_letter(msg, reason or "max_attempts")
        return "dead_letter"

    def pending_messages(self) -> list[QueuedMessage]:
        return list(self._pending)

    def in_flight_messages(self) -> list[QueuedMessage]:
        return list(self._in_flight.values())

    def dead_letters(self) -> list[QueuedMessage]:
        return list(self._dead_letter)

    def clear(self) -> int:
        n = len(self._pending) + len(self._in_flight)
        self._pending.clear()
        self._in_flight.clear()
        self._active_dedup.clear()
        return n

    def stats(self) -> dict[str, int]:
        return {
            "queued": len(self._pending),
            "in_flight": len(self._in_flight),
            "acked": len(self._acked),
            "dead_letter": len(self._dead_letter),
            "total_enqueued": self.total_enqueued,
            "total_deduped": self.total_deduped,
            "total_acked": self.total_acked,
            "total_nacked": self.total_nacked,
            "total_retried": self.total_retried,
            "total_dead_lettered": self.total_dead_lettered,
            "total_evicted": self.total_evicted,
        }
