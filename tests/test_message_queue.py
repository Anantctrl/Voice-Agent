"""Tests for AckMessageQueue, bridge ACK/NACK integration, TTS retry, and proactive outcomes."""
from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import pytest
import websockets
from websockets.frames import Close

from voice_agent.pipeline.session import VoiceSessionCoordinator
from voice_agent.providers.agent_bridge import AgentBridgeLLM, detect_bridge_command
from voice_agent.providers.hook_receiver import HookResponseEvent
from voice_agent.providers.message_queue import AckMessageQueue
from voice_agent.providers.tts_cartesia import CartesiaStreamingTTS


class _CountingFakeGroq:
    def __init__(self, reply: str = "Concise spoken summary."):
        self.model = "openai/gpt-oss-20b"
        self.max_tokens = 256
        self.reasoning_effort = None
        self.history: list[dict[str, str]] = [{"role": "system", "content": "sys"}]
        self._pending_user: str | None = None
        self.calls = 0
        self._reply = reply

        class _Client:
            api_key = "test-key"

        self.client = _Client()

    async def stream_response(self, text: str) -> AsyncIterator[str]:
        self.calls += 1
        self._pending_user = text
        yield self._reply

    def commit_assistant(self, text: str) -> None:
        pass

    async def warmup(self) -> bool:
        return True

    async def aclose(self) -> None:
        pass


@pytest.mark.asyncio
async def test_ack_queue_fifo_nack_backoff_dlq_and_dedup() -> None:
    events: list[str] = []
    q = AckMessageQueue(
        capacity=3,
        max_attempts=2,
        retry_backoff_s=1.0,
        max_backoff_s=5.0,
        on_event=events.append,
    )

    m1 = q.enqueue("antigravity", "first", dedup_key="k1", now=10.0)
    m1_dup = q.enqueue("antigravity", "first-dup", dedup_key="k1", now=10.1)
    assert m1_dup.msg_id == m1.msg_id
    assert q.stats()["total_deduped"] == 1

    m2 = q.enqueue("opencode", "second", dedup_key="k2", now=10.2)
    got1 = await q.dequeue(now=10.5)
    assert got1 is not None and got1.msg_id == m1.msg_id
    assert got1.state == "in_flight" and got1.attempts == 1

    # NACK with backoff requeues; not immediately ready before available_at.
    st = q.nack(m1.msg_id, reason="session_busy", requeue=True, now=11.0)
    assert st == "queued"
    assert m1.available_at == pytest.approx(12.0)

    # m2 is ready immediately while m1 waits in backoff.
    got2 = await q.dequeue(now=11.1)
    assert got2 is not None and got2.msg_id == m2.msg_id
    assert q.ack(m2.msg_id, now=11.2) is True
    assert q.ack(m2.msg_id, now=11.3) is False

    # m1 becomes ready at t=12.0, fails final attempt -> dead_letter.
    got1_retry = await q.dequeue(now=12.0)
    assert got1_retry is not None and got1_retry.msg_id == m1.msg_id and got1_retry.attempts == 2
    st2 = q.nack(m1.msg_id, reason="tts_error", requeue=True, now=12.5)
    assert st2 == "dead_letter"
    assert len(q.dead_letters()) == 1
    assert q.dead_letters()[0].last_error == "tts_error"

    # Once dead-lettered, same dedup_key can be enqueued again.
    m3 = q.enqueue("antigravity", "fresh", dedup_key="k1", now=13.0)
    assert m3.msg_id != m1.msg_id

    stats = q.stats()
    assert stats["total_acked"] == 1
    assert stats["total_nacked"] == 2
    assert stats["total_retried"] == 1
    assert stats["total_dead_lettered"] == 1
    assert any("dead-letter" in e for e in events)


@pytest.mark.asyncio
async def test_ack_queue_visibility_timeout_capacity_eviction_and_wakeup() -> None:
    q = AckMessageQueue(capacity=2, max_attempts=2, visibility_timeout_s=5.0)
    m1 = q.enqueue("a", "one", now=0.0)
    m2 = q.enqueue("a", "two", now=0.1)

    in_flight = await q.dequeue(now=0.2)
    assert in_flight is not None and in_flight.msg_id == m1.msg_id

    # Overflow evicts oldest QUEUED item (m2), never the active in_flight item (m1).
    m3 = q.enqueue("a", "three", now=0.3)
    assert len(q.dead_letters()) == 1
    assert q.dead_letters()[0].msg_id == m2.msg_id
    assert q.dead_letters()[0].last_error == "queue_full"
    assert q.get(m1.msg_id) is not None and q.get(m3.msg_id) is not None

    # Visibility timeout reclaims m1 automatically.
    assert q.requeue_expired(now=4.0) == 0
    assert q.requeue_expired(now=5.5) == 1
    assert m1.state == "queued"

    # Dequeue wakes promptly when a new message is enqueued.
    q.clear()

    async def _late_enqueue() -> None:
        await asyncio.sleep(0.03)
        q.enqueue("antigravity", "late-arriving")

    producer = asyncio.create_task(_late_enqueue())
    woken = await q.dequeue(wait_timeout_s=1.0)
    await producer
    assert woken is not None and woken.payload == "late-arriving"


@pytest.mark.asyncio
async def test_bridge_queue_holds_buffer_pending_until_ack_and_caches_summary() -> None:
    assert detect_bridge_command("queue status") == ("queue_status", "")
    assert detect_bridge_command("check the message queue") == ("queue_status", "")

    bridge = AgentBridgeLLM(
        _CountingFakeGroq(),  # type: ignore[arg-type]
        backend="antigravity",
        enable_llm_router=False,
        use_message_queue=True,
        queue_max_attempts=3,
    )
    summarizer = _CountingFakeGroq(reply="Tests passed cleanly.")
    bridge.summarizer = summarizer  # type: ignore[assignment]

    bridge.receive_hook_event(
        HookResponseEvent(conversation_id="desk-1", prompt="run tests", text="All green.", step_index=1)
    )
    # Not eagerly marked summarized before ACK.
    assert len(bridge.response_buffer.pending_events()) == 1
    assert bridge.message_queue.stats()["queued"] == 1

    # Second concurrent hook event must not re-enqueue event #1.
    bridge.receive_hook_event(
        HookResponseEvent(conversation_id="desk-2", prompt="check lint", text="Lint clean.", step_index=2)
    )
    assert bridge.message_queue.stats()["queued"] == 2

    msg1 = await bridge.message_queue.dequeue()
    assert msg1 is not None
    spoken1 = "".join([tok async for tok in bridge.stream_queued_message(msg1)])
    assert spoken1 == "Tests passed cleanly."
    assert summarizer.calls == 1
    assert len(bridge.response_buffer.pending_events()) == 2

    # Transient failure -> NACK requeue; retry MUST reuse cached summary (0 extra Groq calls).
    assert bridge.nack_message(msg1.msg_id, reason="tts_error", requeue=True, delay_s=0.0) == "queued"
    assert len(bridge.response_buffer.pending_events()) == 2

    msg2 = await bridge.message_queue.dequeue()
    assert msg2 is not None and msg2.msg_id != msg1.msg_id  # FIFO rotated msg1 behind msg2
    assert bridge.ack_message(msg2.msg_id) is True

    msg1_retry = await bridge.message_queue.dequeue()
    assert msg1_retry is not None and msg1_retry.msg_id == msg1.msg_id
    spoken_retry = "".join([tok async for tok in bridge.stream_queued_message(msg1_retry)])
    assert spoken_retry == "Tests passed cleanly."
    assert summarizer.calls == 1  # cached!

    assert bridge.ack_message(msg1_retry.msg_id) is True
    assert bridge.response_buffer.pending_events() == []

    q_status = "".join([tok async for tok in bridge.stream_response("queue status")])
    assert "2 acknowledged" in q_status
    c_status = "".join([tok async for tok in bridge.stream_response("connection status")])
    assert "2 acked" in c_status


@pytest.mark.asyncio
async def test_bridge_detached_job_enqueues_with_ack_and_dead_letter_keeps_buffer() -> None:
    gate = asyncio.Event()

    class _DetachedAgy:
        name = "antigravity"
        model = ""
        conversation_id = ""

        def reset_session(self) -> None:
            self.conversation_id = ""

        def connection_status(self) -> dict[str, Any]:
            return {"active_path": "agy_cli"}

        async def ask(self, prompt: str) -> str:
            await gate.wait()
            return "Report ready."

    bridge = AgentBridgeLLM(
        _CountingFakeGroq(),  # type: ignore[arg-type]
        backend="antigravity",
        enable_llm_router=False,
        use_message_queue=True,
        adapters={"antigravity": _DetachedAgy()},  # type: ignore[dict-item]
    )
    bridge.summarizer = _CountingFakeGroq(reply="The report is ready.")  # type: ignore[assignment]

    gen = bridge.stream_response("create a report on auth.py")
    _ = await gen.__anext__()
    consumer = asyncio.create_task(gen.__anext__())
    await asyncio.sleep(0.02)
    consumer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await consumer

    gate.set()
    await asyncio.sleep(0.05)

    assert bridge.message_queue.stats()["queued"] == 1
    assert len(bridge.response_buffer.pending_events()) == 1
    msg = await bridge.message_queue.dequeue()
    assert msg is not None
    # Permanent NACK sends to dead-letter while leaving event in buffer for "check buffer".
    assert bridge.nack_message(msg.msg_id, reason="permanent", requeue=False) == "dead_letter"
    assert bridge.message_queue.stats()["dead_letter"] == 1
    assert len(bridge.response_buffer.pending_events()) == 1
    await bridge.aclose()


@pytest.mark.asyncio
async def test_cartesia_tts_retries_once_before_audio_but_not_after() -> None:
    import base64

    class _ClosedBeforeAudioWS:
        closed = False

        async def send(self, _data: str) -> None:
            pass

        def __aiter__(self):
            return self

        async def __anext__(self) -> str:
            raise websockets.ConnectionClosedError(Close(1011, "keepalive ping timeout"), None)

        async def close(self) -> None:
            self.closed = True

    class _HealthyWS:
        closed = False

        def __init__(self, fail_after_first: bool = False):
            self._items = [
                json.dumps({"context_id": "", "data": base64.b64encode(b"\x01\x02").decode()}),
            ]
            self._fail_after_first = fail_after_first
            self._sent_ctx = ""
            self._idx = 0

        async def send(self, data: str) -> None:
            self._sent_ctx = json.loads(data)["context_id"]

        def __aiter__(self):
            return self

        async def __anext__(self) -> str:
            if self._idx == 0:
                self._idx += 1
                item = json.loads(self._items[0])
                item["context_id"] = self._sent_ctx
                return json.dumps(item)
            if self._fail_after_first:
                raise websockets.ConnectionClosedError(Close(1011, "dropped mid-stream"), None)
            if self._idx == 1:
                self._idx += 1
                return json.dumps({"context_id": self._sent_ctx, "done": True})
            raise StopAsyncIteration

        async def close(self) -> None:
            self.closed = True

    tts = CartesiaStreamingTTS(api_key="k", voice_id="v")
    sockets: list[Any] = [_ClosedBeforeAudioWS(), _HealthyWS()]
    calls = 0

    async def _fake_get_ws():
        nonlocal calls
        ws = sockets[calls]
        calls += 1
        tts._ws = ws
        return ws

    tts._get_ws = _fake_get_ws  # type: ignore[method-assign]
    chunks = [c async for c in tts.synthesize_stream("hello world")]
    assert chunks == [b"\x01\x02"]
    assert calls == 2

    # Once audio has been yielded, ConnectionClosed MUST propagate (no duplicate speech).
    tts2 = CartesiaStreamingTTS(api_key="k", voice_id="v")
    calls2 = 0

    async def _fake_get_ws_mid():
        nonlocal calls2
        calls2 += 1
        ws = _HealthyWS(fail_after_first=True)
        tts2._ws = ws
        return ws

    tts2._get_ws = _fake_get_ws_mid  # type: ignore[method-assign]
    got: list[bytes] = []
    with pytest.raises(websockets.ConnectionClosedError):
        async for c in tts2.synthesize_stream("hello world"):
            got.append(c)
    assert got == [b"\x01\x02"]
    assert calls2 == 1


@pytest.mark.asyncio
async def test_session_speak_proactive_reports_busy_tts_error_and_acked() -> None:
    class _Audio:
        def __init__(self, busy: bool = False):
            self.output_queue: asyncio.Queue[bytes] = asyncio.Queue()
            self._busy = busy

        def is_playing(self) -> bool:
            return self._busy

    class _TTS:
        def __init__(self, mode: str):
            self._mode = mode

        async def synthesize_stream(self, _text: str):
            if self._mode == "error":
                raise RuntimeError("socket dead")
            yield b"\x00\x01"

    async def _one_sentence():
        yield "All tests passed."

    # Busy timeout -> "busy"
    s_busy = VoiceSessionCoordinator(_Audio(busy=True), None, None, None, _TTS("ok"))
    s_busy._running = True
    assert await s_busy.speak_proactive(_one_sentence(), wait_idle_s=0.05) is False
    assert s_busy.last_proactive_result == "busy"

    # TTS failure -> "tts_error" and does NOT record unspoken text
    s_err = VoiceSessionCoordinator(_Audio(busy=False), None, None, None, _TTS("error"))
    s_err._running = True
    assert await s_err.speak_proactive(_one_sentence(), wait_idle_s=0.1) is False
    assert s_err.last_proactive_result == "tts_error"
    assert s_err.state.last_assistant_text == ""

    # Success -> "acked" and records spoken text
    s_ok = VoiceSessionCoordinator(_Audio(busy=False), None, None, None, _TTS("ok"))
    s_ok._running = True
    assert await s_ok.speak_proactive(_one_sentence(), wait_idle_s=0.1) is True
    assert s_ok.last_proactive_result == "acked"
    assert s_ok.state.last_assistant_text == "All tests passed."
