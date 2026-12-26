"""Regression tests covering verified engineering-review fixes."""
from __future__ import annotations

import asyncio
import base64
import json
import time
from types import SimpleNamespace

import pytest

from voice_agent.audio.aec import WebRtcAec
from voice_agent.audio.device import AudioDeviceManager
from voice_agent.audio.speaker import SpeakerClassifier
from voice_agent.config import AgentConfig
from voice_agent.pipeline.chunker import AdaptiveClauseChunker
from voice_agent.pipeline.session import VoiceSessionCoordinator
from voice_agent.pipeline.validator import TranscriptValidator
from voice_agent.providers import llm_groq, stt_deepgram, tts_cartesia
from voice_agent.providers.llm_groq import GroqStreamingLLM
from voice_agent.providers.stt_deepgram import DeepgramPersistentSTT
from voice_agent.providers.tts_cartesia import (
    CartesiaStreamingTTS,
    _decode_audio_payload,
    create_tts_provider,
)


def test_drain_into_taps_aec_reference_exactly_once():
    mgr = AudioDeviceManager()
    mgr.enable_aec(WebRtcAec(), SpeakerClassifier())
    taps: list[int] = []
    orig = mgr._tap_reference
    mgr._tap_reference = lambda f: (taps.append(len(f)), orig(f))  # type: ignore[method-assign]
    mgr.output_queue.put_nowait(b"\x01\x00" * mgr.frame_size)
    out = bytearray(mgr.frame_bytes)
    mgr._drain_into(out)
    assert len(taps) == 1
    assert mgr._ref_q.qsize() == 1


def test_drain_into_preserves_pcm16_sample_alignment_on_odd_chunks():
    mgr = AudioDeviceManager()
    mgr.output_queue.put_nowait(b"\x01\x02" * mgr.frame_size + b"\x03")
    mgr.output_queue.put_nowait(b"\x04\x05" * mgr.frame_size)
    out1 = bytearray(mgr.frame_bytes)
    mgr._drain_into(out1)
    assert bytes(out1[-4:]) == b"\x01\x02\x01\x02"
    assert bytes(mgr._pending) == b"\x03"

    out2 = bytearray(mgr.frame_bytes)
    mgr._drain_into(out2)
    # Odd trailing byte 0x03 pairs with first byte 0x04 of next chunk.
    assert bytes(out2[:4]) == b"\x03\x04\x05\x04"
    assert len(mgr._pending) == 1  # remaining byte pairs with next chunk


def test_device_manager_retains_configured_device_indices():
    mgr = AudioDeviceManager(input_device=3, output_device=7)
    assert mgr.input_device == 3
    assert mgr.output_device == 7


def test_echo_matching_uses_word_boundaries_not_substrings():
    f = VoiceSessionCoordinator._is_likely_echo
    assert f("no", "I do not know") is False
    assert f("hi", "this is great") is False
    assert f("cat", "That is a vacation") is False
    assert f("Can I help you today?", "Hey there! How can I help you today?") is True
    assert VoiceSessionCoordinator._strip_echo_prefix("no", "I do not know") == "no"


def test_energy_barge_in_enforces_cooldown():
    class _Audio:
        def is_playing(self):
            return True

    s = VoiceSessionCoordinator(audio=_Audio(), vad=None, stt=None, llm=None, tts=None,  # type: ignore[arg-type]
                                barge_in_cooldown_s=0.5)
    for _ in range(10):
        s._update_echo(0.006, 0.10)
    assert s._energy_should_fire(0.05, 0.10, 10, episode_age_s=5.0) == "fast"
    s._last_barge_ts = time.monotonic()
    assert s._energy_should_fire(0.05, 0.10, 10, episode_age_s=5.0) is None


def test_chunker_keeps_decimals_abbreviations_and_hyphens():
    def run(tokens: list[str]) -> list[str]:
        c = AdaptiveClauseChunker()
        out: list[str] = []
        for tok in tokens:
            out.extend(c.push(tok))
        out.extend(c.flush())
        return out

    assert run(["The ", "price ", "is ", "3.14 ", "dollars."]) == ["The price is 3.14 dollars."]
    assert run(["e.g. ", "cats ", "and ", "dogs."]) == ["e.g. cats and dogs."]
    assert run(["A ", "well-known ", "rule ", "applies."]) == ["A well-known rule applies."]
    assert run(["Hello", " world", "!", " How", " are", " you?"]) == ["Hello world!", "How are you?"]


def test_validator_accepts_natural_repeated_allowlist_words():
    v = TranscriptValidator()
    assert v.validate("no no", confidence=0.99)[0] is True
    assert v.validate("yeah yeah yeah", confidence=0.99)[0] is True
    assert v.validate("built built") == (False, "incoherent")


def test_decode_audio_payload_prefers_base64_without_hex_collision():
    payload = "deadbeef" * 10  # valid base64 that happens to be hex characters
    assert _decode_audio_payload(payload) == base64.b64decode(payload)
    assert _decode_audio_payload("0xdeadbeef") == bytes.fromhex("deadbeef")


def test_create_tts_provider_propagates_sample_rate():
    cfg_c = AgentConfig(DEEPGRAM_API_KEY="x", GROQ_API_KEY="x", CARTESIA_API_KEY="x",
                        tts_provider="cartesia", sample_rate=24_000)
    assert create_tts_provider(cfg_c).sample_rate == 24_000

    cfg_e = AgentConfig(DEEPGRAM_API_KEY="x", GROQ_API_KEY="x", ELEVENLABS_API_KEY="x",
                        tts_provider="elevenlabs", sample_rate=24_000)
    tts_e = create_tts_provider(cfg_e)
    assert tts_e.sample_rate == 24_000
    assert tts_e._output_format() == "pcm_24000"  # type: ignore[attr-defined]


def test_groq_history_and_retry_narrowing():
    llm = GroqStreamingLLM(api_key="test-key", system_prompt="sys")

    class _Boom401(Exception):
        status_code = 401

    class _BadReasoning(Exception):
        status_code = 400

    calls = 0

    async def fake_create_401(**kwargs):
        nonlocal calls
        calls += 1
        raise _Boom401("unauthorized")

    async def run():
        nonlocal calls
        llm.client.chat.completions.create = fake_create_401  # type: ignore[method-assign]
        with pytest.raises(_Boom401):
            async for _ in llm.stream_response("hello"):
                pass
        assert calls == 1  # must NOT retry on 401
        # Cancelled/failed turn must not leave orphaned user message in history.
        assert [m["role"] for m in llm.history] == ["system"]

        # Unsupported reasoning_effort 400 DOES retry once without it.
        calls = 0

        async def fake_create_400(**kwargs):
            nonlocal calls
            calls += 1
            if "reasoning_effort" in kwargs:
                raise _BadReasoning("unsupported parameter: reasoning_effort")

            async def _gen():
                yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="ok"))])

            return _gen()

        llm.client.chat.completions.create = fake_create_400  # type: ignore[method-assign]
        tokens = [t async for t in llm.stream_response("hello")]
        assert tokens == ["ok"]
        assert calls == 2
        llm.commit_assistant("ok")
        assert [m["role"] for m in llm.history] == ["system", "user", "assistant"]

    asyncio.run(run())
    assert llm_groq._is_reasoning_effort_unsupported(TypeError("bad kw")) is True


def test_cartesia_reuses_persistent_ws_and_filters_context_id(monkeypatch):
    connects = 0

    class _FakeCartesiaWS:
        def __init__(self):
            self.closed = False
            self._queue: asyncio.Queue[str] = asyncio.Queue()

        async def send(self, payload: str):
            req = json.loads(payload)
            ctx = req["context_id"]
            # Emit one stale frame from an unrelated context, then real audio + done.
            self._queue.put_nowait(json.dumps({
                "context_id": "stale-ctx",
                "data": base64.b64encode(b"\xff\xff").decode(),
            }))
            self._queue.put_nowait(json.dumps({
                "context_id": ctx,
                "data": base64.b64encode(b"\x01\x00\x02\x00").decode(),
            }))
            self._queue.put_nowait(json.dumps({"context_id": ctx, "done": True}))

        async def close(self):
            self.closed = True

        def __aiter__(self):
            return self

        async def __anext__(self):
            return await self._queue.get()

    async def fake_connect(*args, **kwargs):
        nonlocal connects
        connects += 1
        return _FakeCartesiaWS()

    monkeypatch.setattr(tts_cartesia.websockets, "connect", fake_connect)

    async def run():
        tts = CartesiaStreamingTTS(api_key="k", voice_id="v")
        c1 = [b async for b in tts.synthesize_stream("first")]
        c2 = [b async for b in tts.synthesize_stream("second")]
        await tts.aclose()
        assert connects == 1  # reused across phrases
        assert c1 == [b"\x01\x00\x02\x00"]
        assert c2 == [b"\x01\x00\x02\x00"]

    asyncio.run(run())


def test_deepgram_does_not_double_invoke_handler_on_internal_type_error(monkeypatch):
    calls = 0

    class _WS:
        def __init__(self):
            self.msgs = [json.dumps({
                "channel": {"alternatives": [{"transcript": "hello world", "confidence": 0.9}]},
                "is_final": True,
                "speech_final": True,
            })]

        async def close(self):
            pass

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self.msgs:
                return self.msgs.pop(0)
            raise StopAsyncIteration

    seen_kwargs: list[dict] = []

    async def fake_connect(*args, **kwargs):
        seen_kwargs.append(kwargs)
        return _WS()

    monkeypatch.setattr(stt_deepgram.websockets, "connect", fake_connect)

    async def buggy_handler(text: str, conf: float | None = None):
        nonlocal calls
        calls += 1
        raise TypeError("internal bug")

    async def run():
        stt = DeepgramPersistentSTT("k", buggy_handler)
        await stt.connect()
        await asyncio.sleep(0.05)
        await stt.close()

    asyncio.run(run())
    assert calls == 1  # never retried with 1 arg
    assert "additional_headers" in seen_kwargs[0]


def test_session_start_preserves_existing_stt_callback():
    class _Audio:
        input_queue: asyncio.Queue = asyncio.Queue()
        output_queue: asyncio.Queue = asyncio.Queue()

        def start(self, loop):
            pass

        def stop(self):
            pass

    async def custom_cb(text: str, conf: float | None = None):
        pass

    class _STT:
        def __init__(self):
            self.on_turn_complete = custom_cb

        async def connect(self):
            pass

        async def close(self):
            pass

        async def send_audio(self, chunk):
            pass

    async def run():
        stt = _STT()
        s = VoiceSessionCoordinator(_Audio(), None, stt, None, None)  # type: ignore[arg-type]
        await s.start()
        assert stt.on_turn_complete is custom_cb
        await s.stop()

    asyncio.run(run())


def test_execute_turn_pipelines_llm_and_tts():
    events: list[str] = []

    class _Audio:
        def __init__(self):
            self.output_queue: asyncio.Queue = asyncio.Queue()

        def is_playing(self):
            return False

        def clear_playback(self):
            pass

    class _LLM:
        async def stream_response(self, prompt: str):
            events.append("llm:1")
            yield "Hello there friend! "
            await asyncio.sleep(0.01)
            events.append("llm:2")
            yield "Second sentence here."

        def commit_assistant(self, text: str):
            pass

    class _TTS:
        async def synthesize_stream(self, text: str):
            events.append(f"tts:start:{text}")
            await asyncio.sleep(0.05)
            yield b"\x01\x00" * 64
            events.append(f"tts:end:{text}")

    async def run():
        s = VoiceSessionCoordinator(_Audio(), None, None, _LLM(), _TTS())  # type: ignore[arg-type]
        s._running = True
        await s._execute_turn("hi", s.generation_id, turn_id=1)

    asyncio.run(run())
    # Producer emits sentence 2 BEFORE TTS finishes sentence 1.
    assert events.index("llm:2") < events.index("tts:end:Hello there friend!")


def test_cartesia_uses_current_endpoint_model_and_raises_on_error(monkeypatch):
    tts = CartesiaStreamingTTS(api_key="k", voice_id="v")
    assert tts._url().startswith("wss://api.cartesia.ai/tts/websocket?")
    assert "/v1" not in tts._url()
    assert tts.model_id == "sonic-latest"

    class _ErrWS:
        closed = False

        def __init__(self):
            self._msgs: asyncio.Queue[str] = asyncio.Queue()

        async def send(self, payload: str):
            ctx = json.loads(payload)["context_id"]
            self._msgs.put_nowait(json.dumps({
                "type": "error",
                "context_id": ctx,
                "status_code": 400,
                "error": "Model sunsetted",
                "done": True,
            }))

        async def close(self):
            self.closed = True

        def __aiter__(self):
            return self

        async def __anext__(self):
            return await self._msgs.get()

    async def fake_connect(*args, **kwargs):
        return _ErrWS()

    monkeypatch.setattr(tts_cartesia.websockets, "connect", fake_connect)

    async def run():
        with pytest.raises(RuntimeError, match="Model sunsetted"):
            async for _ in tts.synthesize_stream("hello"):
                pass

    asyncio.run(run())


def test_first_turn_cancels_background_warmup():
    class _Audio:
        def is_playing(self):
            return False

        def clear_playback(self):
            pass

    class _LLM:
        async def stream_response(self, prompt: str):
            yield "ok"

        def commit_assistant(self, text: str):
            pass

    class _TTS:
        async def synthesize_stream(self, text: str):
            yield b"\x01\x00" * 16

    cancelled = False

    async def fake_warmup():
        nonlocal cancelled
        try:
            await asyncio.sleep(10.0)
        except asyncio.CancelledError:
            cancelled = True
            raise

    async def run():
        s = VoiceSessionCoordinator(_Audio(), None, None, _LLM(), _TTS())  # type: ignore[arg-type]
        s._running = True
        s._warm_task = asyncio.create_task(fake_warmup())
        await asyncio.sleep(0)
        await s.on_turn_complete("hello there friend")
        await asyncio.gather(s._warm_task, return_exceptions=True)
        for t in list(s.active_tasks):
            await asyncio.gather(t, return_exceptions=True)
        assert cancelled is True

    asyncio.run(run())


def test_text_mode_does_not_fire_energy_barge_in():
    class _Audio:
        def __init__(self):
            self.input_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=64)
            self.playing = True
            self.cleared = 0

        def is_playing(self):
            return self.playing

        def playback_rms(self):
            return 0.15

        def playback_episode_age(self):
            return 5.0

        def input_stats(self):
            return {}

        def aec_stats(self):
            return {"enabled": False}

        def clear_playback(self):
            self.cleared += 1
            self.playing = False

        def pop_label(self):
            return None

    class _VAD:
        def is_speech(self, chunk):
            return True

    class _STT:
        on_turn_complete = None

        async def send_audio(self, chunk):
            pass

    async def run():
        audio = _Audio()
        s = VoiceSessionCoordinator(audio, _VAD(), _STT(), None, None,  # type: ignore[arg-type]
                                    barge_in_mode="text")
        for _ in range(10):
            s._update_echo(0.01, 0.15)
        s._running = True
        loud = (b"\x00\x30") * 512
        for _ in range(10):
            audio.input_queue.put_nowait(loud)
        ingest = asyncio.create_task(s._audio_ingest_loop())
        await asyncio.sleep(0.15)
        s._running = False
        ingest.cancel()
        await asyncio.gather(ingest, return_exceptions=True)
        assert s.generation_id == 0
        assert audio.cleared == 0

    asyncio.run(run())


def test_deepgram_flushes_turn_on_utterance_end(monkeypatch):
    class _WS:
        def __init__(self):
            self.msgs = [
                json.dumps({
                    "channel": {"alternatives": [{"transcript": "Hello there", "confidence": 0.95}]},
                    "is_final": True,
                    "speech_final": False,
                }),
                json.dumps({"type": "UtteranceEnd"}),
            ]

        async def close(self):
            pass

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self.msgs:
                return self.msgs.pop(0)
            raise StopAsyncIteration

    async def fake_connect(*args, **kwargs):
        return _WS()

    monkeypatch.setattr(stt_deepgram.websockets, "connect", fake_connect)
    got: list[tuple[str, float | None]] = []

    async def on_turn(text: str, conf: float | None = None):
        got.append((text, conf))

    async def run():
        stt = DeepgramPersistentSTT("k", on_turn)
        assert "utterance_end_ms=1000" in stt.ws_url
        await stt.connect()
        await asyncio.sleep(0.05)
        await stt.close()

    asyncio.run(run())
    assert got == [("Hello there", 0.95)]


def test_text_confirmed_barge_in_final_utterance_is_not_dropped_as_echo():
    class _Audio:
        def __init__(self):
            self.playing = True
            self.output_queue: asyncio.Queue[bytes] = asyncio.Queue()

        def is_playing(self):
            return self.playing

        def seconds_since_playback(self):
            return 0.1

        def clear_playback(self):
            self.playing = False

        def aec_stats(self):
            return {"enabled": True, "erle_db": 20.4}

    class _LLM:
        def __init__(self):
            self.prompts: list[str] = []

        async def stream_response(self, prompt: str):
            self.prompts.append(prompt)
            yield "ok"

        def commit_assistant(self, text: str):
            pass

    class _TTS:
        async def synthesize_stream(self, text: str):
            yield b"\x01\x00" * 16

    async def run():
        llm = _LLM()
        s = VoiceSessionCoordinator(_Audio(), None, None, llm, _TTS())  # type: ignore[arg-type]
        s._recent_assistant.append(
            "Sure thing! Let's chat like how AI works and what catches your eye."
        )
        s._recent_assistant.append(
            "Large language models learn patterns and statistical relationships."
        )
        s.state.status = "SPEAKING"  # type: ignore[assignment]
        await s.on_interim_text("Like, how it is related to machine")
        assert {"related", "machine"}.issubset(s._barge_novel_words)
        await s.on_turn_complete("Like, how it is related to machine learning?", confidence=0.99)
        for t in list(s.active_tasks):
            await t
        assert len(llm.prompts) == 1
        assert "related to machine learning" in llm.prompts[0]
        assert not s._barge_novel_words

    asyncio.run(run())


def test_single_word_barge_in_ignores_stale_mic_live():
    class _Audio:
        def __init__(self):
            self.playing = True
            self.cleared = 0

        def is_playing(self):
            return self.playing

        def clear_playback(self):
            self.cleared += 1
            self.playing = False

    async def run():
        audio = _Audio()
        s = VoiceSessionCoordinator(audio, None, None, None, None)  # type: ignore[arg-type]
        s.state.current_spoken = "On it, sending that to antigravity."
        s._echo_baseline = 0.0406
        s._mic_live = 0.135       # stale frozen peak from earlier turn
        s._mic_instant = 0.0002   # room is silent right now
        gen = s.generation_id
        await s.on_interim_text("Happening.")
        assert s.generation_id == gen
        assert audio.cleared == 0

    asyncio.run(run())


def test_stopword_echo_tail_does_not_bypass_question_shortcut():
    class _Audio:
        def is_playing(self):
            return False

        def seconds_since_playback(self):
            return 0.8

        def clear_playback(self):
            pass

    class _LLM:
        def __init__(self):
            self.prompts: list[str] = []

        async def stream_response(self, prompt: str):
            self.prompts.append(prompt)
            yield "ok"

    async def run():
        llm = _LLM()
        s = VoiceSessionCoordinator(_Audio(), None, None, llm, None)  # type: ignore[arg-type]
        s.state.last_assistant_text = "Could you let me know what you'd like me to handle for you?"
        s._recent_assistant.append(s.state.last_assistant_text)
        # Pure stopword echo tail ("For you.") MUST be dropped as echo.
        await s.on_turn_complete("For you.", confidence=0.98)
        assert llm.prompts == []
        # Genuine content answer ("Friday") MUST still be accepted.
        s.state.last_assistant_text = "Should I book it for Friday?"
        s._recent_assistant.append(s.state.last_assistant_text)
        await s.on_turn_complete("Friday", confidence=0.99)
        for t in list(s.active_tasks):
            await t
        assert llm.prompts == ["Friday"]

    asyncio.run(run())


def test_stale_recent_assistant_text_does_not_de_echo_idle_commands():
    class _Audio:
        def is_playing(self):
            return False

        def seconds_since_playback(self):
            return 2.5

        def clear_playback(self):
            pass

    class _LLM:
        def __init__(self):
            self.prompts: list[str] = []

        async def stream_response(self, prompt: str):
            self.prompts.append(prompt)
            yield "ok"

    async def run():
        llm = _LLM()
        s = VoiceSessionCoordinator(_Audio(), None, None, llm, None)  # type: ignore[arg-type]
        # Older turn read a chat title aloud; latest turn was a short confirmation.
        s._recent_assistant.append("Your saved chats are 2: Now text, hi to the current.")
        s.state.last_assistant_text = "Resumed 'Voice Agent Code Review' on antigravity."
        s._recent_assistant.append(s.state.last_assistant_text)
        await s.on_turn_complete("Now text hi to that.", confidence=0.95)
        for t in list(s.active_tasks):
            await t
        assert llm.prompts == ["Now text hi to that."]

    asyncio.run(run())
