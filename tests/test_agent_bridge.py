"""Unit tests for the Antigravity / Claude Code / OpenCode -> Groq voice bridge."""
from __future__ import annotations

import asyncio
import contextlib
import json

from voice_agent.providers.agent_bridge import (
    AgentAdapter,
    AgentBridgeLLM,
    AgentUnavailableError,
    AntigravityAdapter,
    ClaudeAdapter,
    GroqRouter,
    OpenCodeAdapter,
    classify_agent_intent,
    detect_agent_switch,
    detect_bridge_command,
    detect_model_switch,
    parse_agy_json,
    parse_claude_json,
    parse_opencode_jsonl,
    resolve_model_name,
    score_dispatch,
    truncate_for_voice_summary,
)
from voice_agent.providers.agents.router import (
    ROUTE_JSON_SCHEMA,
    parse_route_decision,
)
from voice_agent.providers.chat_store import SavedChat, VoiceChatStore
from voice_agent.providers.llm_groq import GroqStreamingLLM
from voice_agent.providers.response_buffer import ResponseRingBuffer


def test_parse_opencode_jsonl_extracts_text_and_ignores_tool_events():
    raw = "\n".join([
        json.dumps({"type": "step_start", "sessionID": "s1"}),
        json.dumps({"type": "tool_use", "part": {"tool": "read"}}),
        json.dumps({"type": "text", "part": {"type": "text", "text": "Fixed the bug. "}}),
        json.dumps({"type": "text", "part": {"type": "text", "text": "All tests pass."}}),
        json.dumps({"type": "step_finish"}),
    ])
    assert parse_opencode_jsonl(raw) == "Fixed the bug. All tests pass."
    err_raw = json.dumps({"type": "error", "error": "provider auth failed"})
    assert "provider auth failed" in parse_opencode_jsonl(err_raw)
    assert parse_opencode_jsonl("plain text fallback") == "plain text fallback"


def test_parse_claude_json_handles_result_error_and_fallback():
    ok = json.dumps({"result": "Updated auth.py and tests pass.", "is_error": False})
    assert parse_claude_json(ok) == "Updated auth.py and tests pass."
    bad = json.dumps({"is_error": True, "error": "rate limit"})
    assert "rate limit" in parse_claude_json(bad)
    assert parse_claude_json("not json") == "not json"


def test_truncate_for_voice_summary_preserves_short_and_clips_huge():
    short = "All 10 tests pass."
    assert truncate_for_voice_summary(short, max_chars=500) == short
    huge = "HEAD" * 500 + "MIDDLE" * 1500 + "TAIL" * 500
    out = truncate_for_voice_summary(huge, max_chars=1000)
    assert out.startswith("HEAD")
    assert out.endswith("TAIL")
    assert "characters omitted" in out


def test_detect_agent_switch_commands():
    assert detect_agent_switch("switch to opencode") == "opencode"
    assert detect_agent_switch("use open code") == "opencode"
    assert detect_agent_switch("connect to claude code") == "claude"
    assert detect_agent_switch("switch to anti gravity") == "antigravity"
    assert detect_agent_switch("Today. Go to the anti gravity.") == "antigravity"
    assert detect_agent_switch("use antigravity") == "antigravity"
    assert detect_agent_switch("switch to groq") == "groq"
    assert detect_agent_switch("normal mode") is None
    assert detect_agent_switch("use normal mode") == "groq"
    assert detect_agent_switch("explain how claude works inside a big voice pipeline today please") is None


def test_bridge_passes_direct_to_groq_in_groq_mode():
    groq = GroqStreamingLLM(api_key="test-key", system_prompt="sys")
    seen_groq: list[str] = []

    async def fake_stream(text: str):
        seen_groq.append(text)
        yield "direct "
        yield "reply"

    groq.stream_response = fake_stream  # type: ignore[method-assign]
    bridge = AgentBridgeLLM(groq, backend="groq", runners={})

    async def run():
        tokens = [t async for t in bridge.stream_response("hello there")]
        assert "".join(tokens) == "direct reply"
        assert seen_groq == ["hello there"]
        await bridge.aclose()

    asyncio.run(run())


def test_bridge_routes_to_agent_and_summarizes_selectively_with_groq():
    groq = GroqStreamingLLM(api_key="test-key", system_prompt="sys")
    summary_calls: list[tuple[str, str]] = []
    raw_seen: list[tuple[str, str]] = []

    class _FakeRunner:
        async def ask(self, prompt: str) -> str:
            assert prompt == "fix the login test"
            return "Edited auth.py:\n```python\ndef f(): pass\n```\nAll 42 tests passed. Should I push?"

    bridge = AgentBridgeLLM(
        groq,
        backend="opencode",
        runners={"opencode": _FakeRunner()},
        on_raw_response=lambda name, text: raw_seen.append((name, text)),
    )

    async def fake_summarizer(prompt: str):
        sys_msg = bridge.summarizer.history[0]["content"]
        summary_calls.append((sys_msg, prompt))
        yield "Fixed the login test and all 42 tests passed. Should I push?"

    bridge.summarizer.stream_response = fake_summarizer  # type: ignore[method-assign]

    async def run():
        tokens = [t async for t in bridge.stream_response("fix the login test")]
        assert tokens[0].startswith("On it, sending that to opencode.")
        out = "".join(tokens[1:])
        assert out == "Fixed the login test and all 42 tests passed. Should I push?"
        assert len(raw_seen) == 1
        assert raw_seen[0][0] == "opencode"
        assert "def f(): pass" in raw_seen[0][1]
        assert len(summary_calls) == 1
        sys_msg, user_msg = summary_calls[0]
        assert "voice AI agent" in sys_msg
        assert "opencode" in sys_msg
        assert "Do NOT read the whole response verbatim" in sys_msg
        assert "def f(): pass" in user_msg
        await bridge.aclose()

    asyncio.run(run())


def test_bridge_voice_switch_and_unavailable_fallback():
    groq = GroqStreamingLLM(api_key="test-key", system_prompt="sys")
    changes: list[str] = []

    class _MissingRunner:
        async def ask(self, prompt: str) -> str:
            raise AgentUnavailableError("Claude CLI not installed.")

    bridge = AgentBridgeLLM(
        groq,
        backend="opencode",
        runners={"claude": _MissingRunner()},
        auto_fallback_to_groq=False,
        on_backend_change=changes.append,
    )

    async def run():
        reply = "".join([t async for t in bridge.stream_response("switch to claude")])
        assert "claude" in reply.lower()
        assert bridge.backend == "claude"
        assert changes == ["claude"]

        fallback = "".join([t async for t in bridge.stream_response("check tests")])
        assert "not available" in fallback.lower()
        await bridge.aclose()

    asyncio.run(run())


def test_classify_agent_intent_blocks_filler_waiting_cancel_and_chat():
    # Waiting / status phrases must NOT launch coding-agent tasks.
    assert classify_agent_intent("Okay. I'm waiting.") == "waiting"
    assert classify_agent_intent("I am waiting for the response") == "waiting"
    assert classify_agent_intent("Take your time.") == "waiting"
    assert classify_agent_intent("Any update?") == "waiting"
    assert classify_agent_intent("Still working?") == "waiting"

    # Cancel / stop phrases.
    assert classify_agent_intent("stop") == "cancel"
    assert classify_agent_intent("Never mind") == "cancel"
    assert classify_agent_intent("okay, cancel that") == "cancel"

    # Greetings / chit-chat routed to Groq, not the coding agent.
    assert classify_agent_intent("Hello?") == "chat"
    assert classify_agent_intent("Ready. Hello.") == "chat"
    assert classify_agent_intent("Morning.") == "chat"
    assert classify_agent_intent("Thanks a lot") == "chat"
    assert classify_agent_intent("Can you hear me?") == "chat"
    assert classify_agent_intent("How are you doing?") == "chat"

    # Pure acks / stray 1-word STT fragments.
    assert classify_agent_intent("Okay.") == "ack"
    assert classify_agent_intent("Fine.") == "ack"
    assert classify_agent_intent("Happening.") == "ack"
    assert classify_agent_intent("Part?") == "ack"
    assert classify_agent_intent("right now") == "ack"

    # Real coding tasks / requests MUST dispatch (even when containing 'wait'/'stop').
    assert classify_agent_intent("Okay. Look into the project of VoiceAgent.") == "dispatch"
    assert classify_agent_intent("fix the login test") == "dispatch"
    assert classify_agent_intent("check tests") == "dispatch"
    assert classify_agent_intent("fix the waiting spinner in ui.py") == "dispatch"
    assert classify_agent_intent("fix the stop button handler") == "dispatch"
    assert classify_agent_intent("what does session.py do?") == "ask_confirm"  # question + file anchor (0.50)

    # Meta questions about the voice bridge & "Open the UI." must NOT go to Antigravity.
    meta = score_dispatch("Could you please tell, are you in anti gravity or not?")
    assert meta.action == "chat"
    assert meta.reason == "meta_status"
    assert meta.score < 0.35

    ui_cmd = score_dispatch("Open the UI.")
    assert ui_cmd.action in ("chat", "ack")
    assert ui_cmd.score < 0.35

    # Ambiguous turns land in the confused zone -> ask_confirm.
    ambig = score_dispatch("check something for me please")
    assert ambig.action == "ask_confirm"
    assert 0.35 <= ambig.score < 0.65

    header = score_dispatch("update the header color")
    assert header.action == "ask_confirm"
    assert 0.35 <= header.score < 0.65

    # Strong tasks clear the pass threshold cleanly.
    strong = score_dispatch("Okay. Look into the project of VoiceAgent.")
    assert strong.action == "dispatch"
    assert strong.score >= 0.65


def test_bridge_filters_waiting_and_chat_without_calling_agent():
    groq = GroqStreamingLLM(api_key="test-key", system_prompt="sys")
    agent_calls: list[str] = []
    groq_calls: list[str] = []
    skipped: list[tuple[str, str, str]] = []

    class _FakeRunner:
        async def ask(self, prompt: str) -> str:
            agent_calls.append(prompt)
            return "Antigravity is still working after 20 seconds. Please check the Antigravity UI for progress."

    async def fake_groq(prompt: str):
        groq_calls.append(prompt)
        yield "Yes, I can hear you clearly!"

    groq.stream_response = fake_groq  # type: ignore[method-assign]
    bridge = AgentBridgeLLM(
        groq,
        backend="antigravity",
        runners={"antigravity": _FakeRunner()},
        on_dispatch_skipped=lambda name, intent, text: skipped.append((name, intent, text)),
    )

    async def fake_summarizer(prompt: str):
        yield "Antigravity is still working on it."

    bridge.summarizer.stream_response = fake_summarizer  # type: ignore[method-assign]

    async def run():
        # 1. Filler/waiting BEFORE any pending task -> skipped, no agent call.
        r1 = "".join([t async for t in bridge.stream_response("Okay. I'm waiting.")])
        assert "didn't bother" in r1.lower()
        assert agent_calls == []

        # 2. Real task -> dispatched; timeout marks pending=True.
        r2 = "".join([t async for t in bridge.stream_response("Look into the project of VoiceAgent.")])
        assert "sending that to antigravity" in r2.lower()
        assert agent_calls == ["Look into the project of VoiceAgent."]
        assert bridge._last_task_pending is True

        # 3. Waiting AFTER pending timeout -> helpful status reply, NO new agent call.
        r3 = "".join([t async for t in bridge.stream_response("Okay. I'm waiting.")])
        assert "still working on that last request" in r3.lower()
        assert len(agent_calls) == 1

        # 4. Chit-chat -> handled by Groq directly with bridge status context, NO agent call.
        r4 = "".join([t async for t in bridge.stream_response("Can you hear me?")])
        assert r4 == "Yes, I can hear you clearly!"
        assert len(groq_calls) == 1
        assert groq_calls[0].endswith("Can you hear me?")
        assert "active backend is 'antigravity'" in groq_calls[0]
        assert len(agent_calls) == 1

        # 5. Pure acks -> friendly, varied local replies, NO agent call, NO Groq call.
        r5 = "".join([t async for t in bridge.stream_response("Fine.")])
        r6 = "".join([t async for t in bridge.stream_response("Okay.")])
        assert r5 != r6
        assert "what task to send" not in r5.lower()
        assert len(agent_calls) == 1
        assert len(groq_calls) == 1

        assert [s[1] for s in skipped] == ["waiting", "waiting", "chat", "ack", "ack"]
        await bridge.aclose()

    asyncio.run(run())


def test_bridge_asks_confirmation_when_confused_and_resolves_yes_self_no():
    groq = GroqStreamingLLM(api_key="test-key", system_prompt="sys")
    agent_calls: list[str] = []
    groq_calls: list[str] = []
    decisions: list[tuple[str, float]] = []

    class _FakeRunner:
        async def ask(self, prompt: str) -> str:
            agent_calls.append(prompt)
            return "Done checking."

    async def fake_groq(prompt: str):
        groq_calls.append(prompt)
        yield "Groq direct reply."

    groq.stream_response = fake_groq  # type: ignore[method-assign]
    bridge = AgentBridgeLLM(
        groq,
        backend="antigravity",
        runners={"antigravity": _FakeRunner()},
        on_dispatch_decision=lambda _n, d, _t: decisions.append((d.action, d.score)),
    )

    async def fake_summarizer(prompt: str):
        yield "Summary: done."

    bridge.summarizer.stream_response = fake_summarizer  # type: ignore[method-assign]

    async def run():
        # 1. Ambiguous -> asks user instead of dispatching.
        q1 = "".join([t async for t in bridge.stream_response("check something for me please")])
        assert "not quite sure" in q1.lower()
        assert "send" in q1.lower() and "antigravity" in q1.lower()
        assert agent_calls == []
        assert bridge._pending_confirm == "check something for me please"

        # 2. User says "send it" -> dispatches the saved request.
        r1 = "".join([t async for t in bridge.stream_response("yes send it")])
        assert "summary: done." in r1.lower()
        assert agent_calls == ["check something for me please"]
        assert bridge._pending_confirm is None

        # 3. Ambiguous again -> user says "do it yourself" -> Groq answers it.
        _ = [t async for t in bridge.stream_response("update the header color")]
        q2 = "".join([t async for t in bridge.stream_response("do it yourself")])
        assert q2 == "Groq direct reply."
        assert groq_calls[-1] == "update the header color"
        assert len(agent_calls) == 1

        # 3b. List models answers instantly without calling the coding agent.
        mlist = "".join([t async for t in bridge.stream_response("Give all the models that are listed in the anti gravity.")])
        assert "flash" in mlist.lower() and "pro" in mlist.lower()
        assert len(agent_calls) == 1

        # 4. Ambiguous again -> user says "no" -> cancelled cleanly.
        _ = [t async for t in bridge.stream_response("update the header color")]
        q3 = "".join([t async for t in bridge.stream_response("no")])
        assert "won't send" in q3.lower()
        assert len(agent_calls) == 1

        # 5. Meta-status question -> Groq receives active backend context note.
        _ = [t async for t in bridge.stream_response("are you in anti gravity or not?")]
        assert "active backend is 'antigravity'" in groq_calls[-1]
        assert len(agent_calls) == 1
        await bridge.aclose()

    asyncio.run(run())


def test_detect_model_switch_and_aliases():
    assert detect_model_switch("Switch the model to hydrogen.") == (None, "hydrogen")
    assert detect_model_switch("Switch the end gravity model to helium one.") == ("antigravity", "helium one")
    assert detect_model_switch("Switch to Gemini hydrogen.") == (None, "Gemini hydrogen")
    assert detect_model_switch("switch to pro") == (None, "pro")
    assert detect_model_switch("use sonnet") == (None, "sonnet")
    assert detect_model_switch("switch claude model to sonnet") == ("claude", "sonnet")
    assert detect_model_switch("use flash lite on antigravity") == ("antigravity", "flash lite")
    assert detect_model_switch("set opencode model to gpt-5") == ("opencode", "gpt-5")
    assert resolve_model_name("antigravity", "flash lite") == "flash_lite"
    assert resolve_model_name("claude", "Opus") == "opus"
    assert resolve_model_name("antigravity", "hydrogen") == "hydrogen"


def test_detect_bridge_commands():
    assert detect_bridge_command("cancel the request") == ("cancel_request", "")
    assert detect_bridge_command("stop active task") == ("cancel_request", "")
    assert detect_bridge_command("delete the chat") == ("delete_chat", "")
    assert detect_bridge_command("Could you please delete the voice AI agent request") == ("delete_chat", "")
    assert detect_bridge_command("delete all chats") == ("delete_all_chats", "")
    assert detect_bridge_command("list my previous chats") == ("list_chats", "")
    assert detect_bridge_command("continue the voice chat") == ("continue_chat", "")
    assert detect_bridge_command("continue chat auth") == ("continue_chat", "auth")
    assert detect_bridge_command("start a new chat") == ("new_chat", "")
    assert detect_bridge_command("check buffer") == ("flush_buffer", "")
    assert detect_bridge_command("what model am I using?") == ("model_status", "")


def test_response_ring_buffer_circular_eviction_and_triggers():
    buf = ResponseRingBuffer(capacity=3, trigger_count=2, max_wait_s=5.0)
    buf.push("opencode", "req1", "out1", now=10.0)
    t1 = buf.check_trigger(now=11.0)
    assert t1.should_trigger is False
    assert t1.reason == "none"

    # max_age trigger
    t_age = buf.check_trigger(now=16.0)
    assert t_age.should_trigger is True
    assert t_age.reason == "max_age"
    assert len(t_age.events) == 1

    # count_threshold trigger
    buf.push("claude", "req2", "out2", now=11.0)
    t2 = buf.check_trigger(now=11.5)
    assert t2.should_trigger is True
    assert t2.reason == "count_threshold"
    assert len(t2.events) == 2
    buf.mark_summarized(t2.events)
    assert buf.pending_events() == []

    # error_urgent trigger even when below trigger_count
    e_err = buf.push("antigravity", "req3", "boom", status="error", now=12.0)
    te = buf.check_trigger(now=12.1)
    assert te.should_trigger is True
    assert te.reason == "error_urgent"
    buf.mark_summarized([e_err])

    # Circular eviction when pushing past capacity=3
    buf.push("opencode", "req4", "out4", now=13.0)
    assert buf.total_evicted == 1
    assert len(buf) == 3

    # buffer_full trigger with pending event
    tf = buf.check_trigger(now=13.1)
    assert tf.should_trigger is True
    assert tf.reason == "buffer_full"
    formatted = buf.format_for_groq([e_err, tf.events[0]])
    assert "2 coding-agent responses" in formatted


def test_chat_store_persistence_and_delete(tmp_path):
    store_file = tmp_path / "chats.json"
    store = VoiceChatStore(path=store_file)
    c1 = SavedChat(
        chat_id="abc12345",
        title="VoiceAgent refactor",
        backend="antigravity",
        model="pro",
        external_session_id="conv-1",
        groq_history=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ],
    )
    c2 = SavedChat(chat_id="def67890", title="Claude bugfix", backend="claude", model="sonnet")
    store.upsert(c1)
    store.upsert(c2)

    reloaded = VoiceChatStore(path=store_file)
    assert len(reloaded.list_recent()) == 2
    assert reloaded.find_by_query("refactor") is not None
    assert reloaded.find_by_query("abc1") is not None
    assert reloaded.delete("abc12345") is not None
    assert len(reloaded.list_recent()) == 1
    assert len(reloaded.delete_all()) == 1
    assert reloaded.list_recent() == []


def test_bridge_model_switch_cancel_buffer_and_chat_lifecycle(tmp_path):
    groq = GroqStreamingLLM(api_key="test-key", system_prompt="sys")
    summary_prompts: list[str] = []
    deleted_remote: list[str] = []
    cancelled_inside = False

    class _FakeAgent:
        def __init__(self, name: str):
            self.name = name
            self.model = ""
            self.last_conversation_id = "conv-xyz" if name == "antigravity" else ""
            self.hang = False

        def reset_session(self):
            self.last_conversation_id = ""

        async def delete_conversation(self, conv_id: str) -> bool:
            deleted_remote.append(conv_id)
            return True

        async def ask(self, prompt: str) -> str:
            nonlocal cancelled_inside
            if self.hang:
                try:
                    await asyncio.sleep(5.0)
                except asyncio.CancelledError:
                    cancelled_inside = True
                    raise
            return f"{self.name}({self.model}): handled {prompt}"

    runners = {
        "antigravity": _FakeAgent("antigravity"),
        "claude": _FakeAgent("claude"),
        "opencode": _FakeAgent("opencode"),
    }
    store = VoiceChatStore(path=tmp_path / "chats.json")
    bridge = AgentBridgeLLM(
        groq,
        backend="antigravity",
        buffer_capacity=4,
        buffer_trigger_count=2,
        buffer_max_wait_s=60.0,
        chat_store=store,
        runners=runners,
    )

    async def fake_summarizer(prompt: str):
        summary_prompts.append(prompt)
        yield "Summarized buffered outputs."

    bridge.summarizer.stream_response = fake_summarizer  # type: ignore[method-assign]

    async def run():
        # 1. Switch models per agent.
        m1 = "".join([t async for t in bridge.stream_response("switch model to hydrogen")])
        assert "antigravity model to hydrogen" in m1.lower()
        assert runners["antigravity"].model == "hydrogen"

        m2 = "".join([t async for t in bridge.stream_response("switch claude model to sonnet")])
        assert "claude model to sonnet" in m2.lower()
        assert runners["claude"].model == "sonnet"

        m3 = "".join([t async for t in bridge.stream_response("use flash lite on opencode")])
        assert "opencode model to flash lite" in m3.lower()
        assert runners["opencode"].model == "flash lite"

        # 2. Circular buffer trigger_count=2: first response queues, second triggers Groq!
        r1 = "".join([t async for t in bridge.stream_response("fix the login test")])
        assert "1 of 2 ready" in r1.lower()
        assert summary_prompts == []

        r2 = "".join([t async for t in bridge.stream_response("check the pipeline tests")])
        assert "summarized buffered outputs" in r2.lower()
        assert len(summary_prompts) == 1
        assert "2 coding-agent responses" in summary_prompts[0]

        # 3. Cancel active running job.
        runners["antigravity"].hang = True
        gen = bridge.stream_response("refactor the session module")
        first = await gen.__anext__()
        assert "sending that to antigravity" in first.lower()
        pending_next = asyncio.create_task(gen.__anext__())
        await asyncio.sleep(0.05)
        cancel_reply = "".join([t async for t in bridge.stream_response("cancel the request")])
        assert "cancelled" in cancel_reply.lower()
        assert cancelled_inside is True
        with contextlib.suppress(StopAsyncIteration, asyncio.CancelledError):
            await pending_next
        runners["antigravity"].hang = False

        # 4. Chat save / new chat / list / continue / delete / delete all.
        first_chat_id = bridge.current_chat_id
        assert store.get(first_chat_id) is not None
        new_msg = "".join([t async for t in bridge.stream_response("start a new chat")])
        assert "brand new" in new_msg.lower()
        assert bridge.current_chat_id != first_chat_id

        listed = "".join([t async for t in bridge.stream_response("list chats")])
        assert "fix the login test" in listed.lower()

        resumed = "".join([t async for t in bridge.stream_response("continue the voice chat")])
        assert "resumed" in resumed.lower()
        assert bridge.current_chat_id == first_chat_id
        assert runners["antigravity"].last_conversation_id == "conv-xyz"

        deleted = "".join([t async for t in bridge.stream_response("delete the chat")])
        assert "deleted chat" in deleted.lower()
        assert deleted_remote == ["conv-xyz"]
        assert store.get(first_chat_id) is None

        wiped = "".join([t async for t in bridge.stream_response("delete all chats")])
        assert "cleared" in wiped.lower() or "deleted all" in wiped.lower()
        assert store.list_recent() == []
        await bridge.aclose()

    asyncio.run(run())


def test_parse_route_decision_and_groq_structured_router():
    parsed = parse_route_decision(
        json.dumps({
            "action": "switch_model",
            "backend": "antigravity",
            "model": "pro",
            "query": None,
            "reply": None,
            "confidence": 0.96,
            "reason": "user asked for pro",
        })
    )
    assert parsed is not None
    assert parsed.action == "switch_model"
    assert parsed.backend == "antigravity"
    assert parsed.model == "pro"
    assert parse_route_decision("not json") is None
    assert parse_route_decision('{"action":"made_up"}') is None

    # Verify GroqRouter passes strict json_schema structured output.
    captured_calls: list[dict] = []
    scripted: list[str] = [
        json.dumps({"action": "switch_model", "backend": "antigravity", "model": "pro", "query": None, "reply": None, "confidence": 0.95, "reason": "stronger"}),
        json.dumps({"action": "switch_model", "backend": "antigravity", "model": "integrity", "query": None, "reply": None, "confidence": 0.7, "reason": "stt"}),
        json.dumps({"action": "chat", "backend": None, "model": None, "query": None, "reply": "Antigravity tiers are flash lite, flash, and pro.", "confidence": 0.9, "reason": "meta"}),
        json.dumps({"action": "switch_backend", "backend": "claude", "model": None, "query": None, "reply": None, "confidence": 0.95, "reason": "anthropic"}),
        json.dumps({"action": "delete_all_chats", "backend": None, "model": None, "query": None, "reply": None, "confidence": 0.95, "reason": "wipe"}),
    ]

    class _FakeCompletions:
        async def create(self, **kwargs):
            captured_calls.append(kwargs)
            content = scripted.pop(0)

            class _Msg:
                pass

            class _Choice:
                message = _Msg()

            class _Resp:
                choices = [_Choice()]

            _Choice.message.content = content  # type: ignore[attr-defined]
            return _Resp()

    class _FakeClient:
        chat = type("_Chat", (), {"completions": _FakeCompletions()})()

    groq = GroqStreamingLLM(api_key="test-key", system_prompt="sys")

    class _FakeAgent:
        def __init__(self, name: str):
            self.name = name
            self.model = ""
            self.conversation_id = ""

        async def ask(self, prompt: str) -> str:
            return "ok"

        def reset_session(self) -> None:
            self.conversation_id = ""

        def connection_status(self) -> dict:
            return {"active_path": "fake"}

    adapters = {"antigravity": _FakeAgent("antigravity"), "claude": _FakeAgent("claude")}
    bridge = AgentBridgeLLM(
        groq,
        backend="antigravity",
        enable_llm_router=True,
        router=GroqRouter(client=_FakeClient(), model="openai/gpt-oss-20b"),
        adapters=adapters,  # type: ignore[arg-type]
    )
    groq_direct_calls: list[str] = []

    async def fake_groq_direct(prompt: str):
        groq_direct_calls.append(prompt)
        yield "fallback"

    bridge.groq.stream_response = fake_groq_direct  # type: ignore[method-assign]

    async def run():
        r1 = "".join([t async for t in bridge.stream_response("go with the stronger brain")])
        assert "pro" in r1.lower()
        assert adapters["antigravity"].model == "pro"
        assert captured_calls[0]["response_format"]["type"] == "json_schema"
        assert captured_calls[0]["response_format"]["json_schema"] == ROUTE_JSON_SCHEMA
        assert captured_calls[0]["response_format"]["json_schema"]["strict"] is True

        # Suspicious STT word ("integrity" without saying "model") MUST NOT overwrite model.
        r_sus = "".join([t async for t in bridge.stream_response("switch to integrity")])
        assert "integrity" in r_sus.lower() and "actually want" in r_sus.lower()
        assert adapters["antigravity"].model == "pro"

        # Inline reply answers in ONE Groq call and keeps clean user text in `_pending_user`.
        r_inline = "".join([t async for t in bridge.stream_response("can you see the gemini hydrogen model")])
        assert "flash lite, flash, and pro" in r_inline.lower()
        assert groq_direct_calls == []
        assert bridge.groq._pending_user == "can you see the gemini hydrogen model"

        r2 = "".join([t async for t in bridge.stream_response("hand this over to anthropic")])
        assert "claude" in r2.lower()
        assert bridge.backend == "claude"

        r3 = "".join([t async for t in bridge.stream_response("forget everything we spoke about")])
        assert "cleared" in r3.lower() or "deleted all" in r3.lower()
        await bridge.aclose()

    asyncio.run(run())


def test_router_timeout_skips_greetings_and_falls_back_to_score_dispatch(tmp_path):
    groq = GroqStreamingLLM(api_key="test-key", system_prompt="sys")

    class _HungCompletions:
        async def create(self, **kwargs):
            await asyncio.sleep(5.0)

    class _HungClient:
        chat = type("_Chat", (), {"completions": _HungCompletions()})()

    class _FakeAG:
        name = "antigravity"
        model = ""
        conversation_id = ""

        async def ask(self, prompt: str) -> str:
            return "ok"

        def reset_session(self) -> None:
            self.conversation_id = ""

        def connection_status(self) -> dict:
            return {"active_path": "agy_cli"}

    store = VoiceChatStore(path=tmp_path / "chats.json")
    bridge = AgentBridgeLLM(
        groq,
        backend="antigravity",
        enable_llm_router=True,
        chat_store=store,
        router=GroqRouter(client=_HungClient(), model="openai/gpt-oss-20b", timeout_s=0.5),
        adapters={"antigravity": _FakeAG()},  # type: ignore[arg-type]
    )

    async def fake_groq(prompt: str):
        yield "Hi!"

    bridge.groq.stream_response = fake_groq  # type: ignore[method-assign]

    async def run():
        # Greeting must NOT lock chat title to "Hello."
        _ = [t async for t in bridge.stream_response("Hello.")]
        assert bridge.current_chat_title == ""

        # Real non-greeting turn sets title cleanly and falls back to score_dispatch() on timeout.
        reply = "".join([t async for t in bridge.stream_response("Tell me a joke about python")])
        assert reply == "Hi!"
        assert bridge.current_chat_title == "Tell me a joke about python"

        # Ground-truth flush_buffer after a timeout never hallucinates "response is ready".
        bridge.response_buffer.push("antigravity", "get configs", "still working", status="timeout")
        bridge.response_buffer.mark_summarized(bridge.response_buffer.pending_events())
        flushed = "".join([t async for t in bridge.stream_response("check buffer")])
        assert "timeout" in flushed.lower()
        assert "already summarized" in flushed.lower()
        assert "response is complete" not in flushed.lower()
        await bridge.aclose()

    asyncio.run(run())


def test_antigravity_adapter_uses_agy_json_stream_json_and_recovers_stale_id(monkeypatch):
    # Single-shot JSON + stream-json parsing.
    single = parse_agy_json(json.dumps({
        "conversation_id": "conv-abc",
        "status": "SUCCESS",
        "response": "Fixed auth bug.",
    }))
    assert single.conversation_id == "conv-abc"
    assert single.text == "Fixed auth bug."
    assert single.status == "done"

    ndjson = "\n".join([
        json.dumps({"type": "init", "conversation_id": "conv-stream-9"}),
        json.dumps({"type": "step_update", "text": "checking..."}),
        json.dumps({"type": "result", "status": "SUCCESS", "response": "Final streamed answer."}),
    ])
    streamed = parse_agy_json(ndjson)
    assert streamed.conversation_id == "conv-stream-9"
    assert streamed.text == "Final streamed answer."

    seen_cmds: list[list[str]] = []

    async def fake_run_cli(cmd: list[str], *, cwd: str | None = None, timeout_s: float = 120.0):
        seen_cmds.append(list(cmd))
        n = len(seen_cmds)
        if "--conversation" in cmd and "stale-desktop-uuid" in cmd:
            return 1, json.dumps({
                "status": "ERROR",
                "error": 'conversation "stale-desktop-uuid" not found',
            }), ""
        if n == 6:
            return 1, json.dumps({"status": "ERROR", "error": "boom"}), ""
        return 0, json.dumps({
            "conversation_id": "agy-conv-2" if n == 5 else "agy-conv-1",
            "status": "SUCCESS",
            "response": f"reply #{n}",
        }), ""

    monkeypatch.setattr("voice_agent.providers.agents.antigravity.resolve_agy_executable", lambda: "C:/agy.exe")
    monkeypatch.setattr("voice_agent.providers.agents.antigravity.run_cli", fake_run_cli)

    adapter = AntigravityAdapter(cwd="D:/proj", model="flash")
    assert isinstance(adapter, AgentAdapter)

    async def run():
        r1 = await adapter.ask("first prompt")
        assert r1 == "reply #1"
        assert adapter.conversation_id == "agy-conv-1"
        assert "--output-format" in seen_cmds[0] and "json" in seen_cmds[0]
        assert "--conversation" not in seen_cmds[0]

        # Turn 2 and model switch MUST keep --conversation agy-conv-1.
        r2 = await adapter.ask("follow up")
        assert r2 == "reply #2"
        assert "--conversation" in seen_cmds[1] and "agy-conv-1" in seen_cmds[1]
        adapter.model = "pro"
        await adapter.ask("with pro")
        assert "--conversation" in seen_cmds[2] and "agy-conv-1" in seen_cmds[2]
        assert "--model" in seen_cmds[2] and "pro" in seen_cmds[2]

        # Stale desktop UUID self-heals by clearing conversation_id and retrying once fresh.
        adapter.conversation_id = "stale-desktop-uuid"
        r_heal = await adapter.ask("after restoring old chat")
        assert r_heal == "reply #5"
        assert "--conversation" in seen_cmds[3] and "stale-desktop-uuid" in seen_cmds[3]
        assert "--conversation" not in seen_cmds[4]
        assert adapter.conversation_id == "agy-conv-2"

        # Non-stale error status still raises RuntimeError.
        try:
            await adapter.ask("fail")
            raise AssertionError("expected RuntimeError")
        except RuntimeError as e:
            assert "boom" in str(e)

        # Explicit reset_session() starts a fresh conversation.
        adapter.reset_session()
        assert adapter.conversation_id == ""
        await adapter.ask("brand new")
        assert "--conversation" not in seen_cmds[6]

    asyncio.run(run())


def test_opencode_and_claude_adapters_satisfy_shared_protocol_and_sessions(monkeypatch):
    oc = OpenCodeAdapter()
    cl = ClaudeAdapter()
    ag = AntigravityAdapter()
    assert isinstance(oc, AgentAdapter)
    assert isinstance(cl, AgentAdapter)
    assert isinstance(ag, AgentAdapter)

    oc_cmds: list[list[str]] = []
    cl_cmds: list[list[str]] = []

    async def fake_oc(cmd: list[str], *, cwd: str | None = None, timeout_s: float = 120.0):
        oc_cmds.append(list(cmd))
        return 0, json.dumps({"type": "text", "sessionID": "oc-sess-1", "part": {"text": "ok"}}), ""

    async def fake_cl(cmd: list[str], *, cwd: str | None = None, timeout_s: float = 120.0):
        cl_cmds.append(list(cmd))
        return 0, json.dumps({"result": "ok", "session_id": "cl-sess-1"}), ""

    monkeypatch.setattr("voice_agent.providers.agents.opencode.resolve_opencode_executable", lambda: "opencode.exe")
    monkeypatch.setattr("voice_agent.providers.agents.opencode.run_cli", fake_oc)
    monkeypatch.setattr("voice_agent.providers.agents.claude.resolve_executable", lambda *a: "claude.exe")
    monkeypatch.setattr("voice_agent.providers.agents.claude.run_cli", fake_cl)

    async def run():
        await oc.ask("hi")
        await oc.ask("next")
        assert "--session" in oc_cmds[1] and "oc-sess-1" in oc_cmds[1]
        oc.reset_session()
        assert oc.conversation_id == ""

        await cl.ask("hi")
        await cl.ask("next")
        assert "--resume" in cl_cmds[1] and "cl-sess-1" in cl_cmds[1]
        cl.reset_session()
        assert cl.conversation_id == ""

    asyncio.run(run())
