"""Tests for the passive Antigravity Stop hook, offline fallback, text mode, and installer."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from voice_agent.providers.agent_bridge import (
    AgentBridgeLLM,
    AgentUnavailableError,
    AntigravityAdapter,
    detect_agent_switch,
    detect_bridge_command,
)
from voice_agent.providers.chat_store import (
    SavedChat,
    VoiceChatStore,
    fuzzy_match_title,
)
from voice_agent.providers.hook_receiver import (
    HOOK_PATH,
    AntigravityHookReceiver,
    HookResponseEvent,
    default_hook_script_path,
    format_hook_command,
    install_antigravity_hook,
    uninstall_antigravity_hook,
)

HOOK_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "antigravity_stop_hook.py"


class _FakeGroq:
    def __init__(self, reply: str = "Short spoken summary."):
        self.model = "openai/gpt-oss-120b"
        self.max_tokens = 256
        self.reasoning_effort = None
        self.history: list[dict[str, str]] = [{"role": "system", "content": "sys"}]
        self._pending_user: str | None = None
        self.seen_prompts: list[str] = []
        self._reply = reply

        class _Client:
            api_key = "test-key"

        self.client = _Client()

    async def stream_response(self, text: str):
        self._pending_user = text
        self.seen_prompts.append(text)
        yield self._reply

    def commit_assistant(self, text: str) -> None:
        pass

    async def warmup(self) -> bool:
        return True

    async def aclose(self) -> None:
        pass


def _post_json(url: str, body: dict[str, Any], token: str | None = None) -> tuple[int, dict[str, Any]]:
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["X-Voice-Agent-Token"] = token
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


@pytest.mark.asyncio
async def test_hook_receiver_auth_dedup_and_cleanup(tmp_path: Path) -> None:
    received: list[HookResponseEvent] = []
    ep = tmp_path / "hook_endpoint.json"
    rx = AntigravityHookReceiver(received.append, port=0, endpoint_path=ep)
    url = await rx.start()
    try:
        assert ep.is_file()
        meta = json.loads(ep.read_text(encoding="utf-8"))
        assert meta["url"] == url
        assert url.startswith("http://127.0.0.1:")
        assert url.endswith(HOOK_PATH)

        status, _ = await asyncio.to_thread(
            _post_json, url, {"conversationId": "c1", "text": "hello"}, "wrong"
        )
        assert status == 403
        assert received == []

        bad_url = url.replace(HOOK_PATH, "/wrong")
        status, _ = await asyncio.to_thread(
            _post_json, bad_url, {"conversationId": "c1", "text": "hello"}, rx.token
        )
        assert status == 404

        payload = {
            "conversationId": "c1",
            "text": "Tests passed: 130 ok.",
            "prompt": "run tests",
            "model": "flash",
            "terminationReason": "NO_TOOL_CALL",
            "stepIndex": 12,
        }
        status, body = await asyncio.to_thread(_post_json, url, payload, rx.token)
        assert status == 200
        assert body["ok"] is True
        assert len(received) == 1
        assert received[0].text == "Tests passed: 130 ok."
        assert received[0].status == "done"

        status, body = await asyncio.to_thread(_post_json, url, payload, rx.token)
        assert status == 200
        assert body.get("ignored") == "dup"
        assert len(received) == 1
    finally:
        await rx.stop()
    assert not ep.exists()


@pytest.mark.asyncio
async def test_stop_hook_script_extracts_truncated_reply_and_posts(tmp_path: Path) -> None:
    compact = tmp_path / "transcript.jsonl"
    full = tmp_path / "transcript_full.jsonl"
    compact.write_text(
        "\n".join([
            json.dumps({"type": "USER_INPUT", "step_index": 1, "content": "old"}),
            json.dumps({"type": "PLANNER_RESPONSE", "step_index": 2, "content": "stale reply"}),
            json.dumps({"type": "USER_INPUT", "step_index": 3, "content": "check repo"}),
            json.dumps({"type": "PLANNER_RESPONSE", "step_index": 4, "tool_calls": [{"name": "read_file"}]}),
            json.dumps({
                "type": "PLANNER_RESPONSE",
                "step_index": 5,
                "content": "trunc...",
                "truncated_fields": ["content"],
            }),
        ]),
        encoding="utf-8",
    )
    full.write_text(
        json.dumps({
            "type": "PLANNER_RESPONSE",
            "step_index": 5,
            "content": "Full untruncated Antigravity answer from transcript_full.",
        }) + "\n",
        encoding="utf-8",
    )

    received: list[HookResponseEvent] = []
    ep = tmp_path / "hook_endpoint.json"
    rx = AntigravityHookReceiver(received.append, port=0, endpoint_path=ep)
    await rx.start()
    try:
        stdin_payload = json.dumps({
            "conversationId": "conv-42",
            "lastUserInput": "check repo",
            "modelName": "auto",
            "terminationReason": "NO_TOOL_CALL",
            "transcriptPath": str(compact),
        })
        env = dict(os.environ)
        env["VOICE_AGENT_HOOK_ENDPOINT"] = str(ep)
        proc = await asyncio.to_thread(
            subprocess.run,
            [sys.executable, str(HOOK_SCRIPT)],
            input=stdin_payload,
            capture_output=True,
            text=True,
            env=env,
            timeout=5,
        )
        assert proc.returncode == 0
        assert json.loads(proc.stdout.strip()) == {"decision": "allow"}
        assert len(received) == 1
        assert received[0].conversation_id == "conv-42"
        assert received[0].text == "Full untruncated Antigravity answer from transcript_full."
        assert received[0].step_index == 5
    finally:
        await rx.stop()


def test_stop_hook_script_allows_cleanly_when_voice_agent_offline(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["VOICE_AGENT_HOOK_ENDPOINT"] = str(tmp_path / "missing.json")
    proc = subprocess.run(
        [sys.executable, str(HOOK_SCRIPT)],
        input="{}",
        capture_output=True,
        text=True,
        env=env,
        timeout=5,
    )
    assert proc.returncode == 0
    assert json.loads(proc.stdout.strip()) == {"decision": "allow"}


@pytest.mark.asyncio
async def test_stop_hook_script_does_not_leak_previous_turn_after_user_input(tmp_path: Path) -> None:
    compact = tmp_path / "transcript.jsonl"
    compact.write_text(
        "\n".join([
            json.dumps({"type": "PLANNER_RESPONSE", "step_index": 1, "content": "old answer"}),
            json.dumps({"type": "USER_INPUT", "step_index": 2, "content": "cancelled turn"}),
        ]),
        encoding="utf-8",
    )
    received: list[HookResponseEvent] = []
    ep = tmp_path / "hook_endpoint.json"
    rx = AntigravityHookReceiver(received.append, port=0, endpoint_path=ep)
    await rx.start()
    try:
        env = dict(os.environ)
        env["VOICE_AGENT_HOOK_ENDPOINT"] = str(ep)
        proc = await asyncio.to_thread(
            subprocess.run,
            [sys.executable, str(HOOK_SCRIPT)],
            input=json.dumps({"conversationId": "c9", "transcriptPath": str(compact)}),
            capture_output=True,
            text=True,
            env=env,
            timeout=5,
        )
        assert proc.returncode == 0
        assert json.loads(proc.stdout.strip()) == {"decision": "allow"}
        assert received == []
    finally:
        await rx.stop()


@pytest.mark.asyncio
async def test_bridge_unsolicited_hook_pushes_to_buffer_and_triggers_groq() -> None:
    groq = _FakeGroq(reply="Antigravity found two issues in auth.")
    emitted_streams: list[Any] = []
    raw_seen: list[tuple[str, str]] = []
    bridge = AgentBridgeLLM(
        groq,  # type: ignore[arg-type]
        backend="antigravity",
        enable_llm_router=False,
        buffer_capacity=4,
        buffer_trigger_count=1,
        on_raw_response=lambda name, text: raw_seen.append((name, text)),
        on_unsolicited_summary=emitted_streams.append,
    )
    fake_summarizer = _FakeGroq(reply="Antigravity found two issues in auth.")
    bridge.summarizer = fake_summarizer  # type: ignore[assignment]
    bridge.receive_hook_event(
        HookResponseEvent(
            conversation_id="ui-conv-1",
            prompt="audit auth.py",
            text="Detailed findings from the Antigravity desktop app.",
            step_index=9,
        )
    )
    assert raw_seen == [("antigravity", "Detailed findings from the Antigravity desktop app.")]
    assert len(bridge.response_buffer) == 1
    assert bridge.response_buffer.pending_events() == []
    assert len(emitted_streams) == 1
    spoken = "".join([tok async for tok in emitted_streams[0]])
    assert spoken == "Antigravity found two issues in auth."
    assert "Detailed findings from the Antigravity desktop app." in fake_summarizer.seen_prompts[0]


@pytest.mark.asyncio
async def test_select_saved_chat_by_name_and_number_and_pin_hooks(tmp_path: Path) -> None:
    assert (
        fuzzy_match_title(
            "voice agent code review about test",
            [("c1", "Voice Agent Code Review"), ("c2", "Database Migration Audit")],
        )
        == "c1"
    )
    store = VoiceChatStore(path=tmp_path / "chats.json")
    store.upsert(SavedChat(chat_id="c1", title="Voice Agent Code Review", backend="antigravity", external_session_id="ag-111"))
    store.upsert(SavedChat(chat_id="c2", title="Database Migration Audit", backend="antigravity", external_session_id="ag-222"))

    emitted: list[Any] = []
    bridge = AgentBridgeLLM(
        _FakeGroq(),  # type: ignore[arg-type]
        backend="antigravity",
        enable_llm_router=False,
        chat_store=store,
        on_unsolicited_summary=emitted.append,
    )
    bridge.summarizer = _FakeGroq(reply="Summary.")  # type: ignore[assignment]

    listed = "".join([tok async for tok in bridge.stream_response("list chats")])
    assert "1:" in listed and "2:" in listed

    # Select by name.
    picked = "".join([tok async for tok in bridge.stream_response("continue in the voice agent code review")])
    assert "Voice Agent Code Review" in picked
    assert bridge.selected_antigravity_conv_id == "ag-111"

    # Hook from a DIFFERENT conversation is ignored while pinned.
    bridge.receive_hook_event(HookResponseEvent(conversation_id="ag-222", text="Wrong tab", step_index=1))
    assert len(bridge.response_buffer) == 0

    # Hook from pinned conversation is accepted.
    bridge.receive_hook_event(HookResponseEvent(conversation_id="ag-111", text="Pinned reply", step_index=2))
    assert len(bridge.response_buffer) == 1
    assert len(emitted) == 1

    # Unpin clears filter.
    unpinned = "".join([tok async for tok in bridge.stream_response("listen to all chats")])
    assert "Unpinned" in unpinned
    assert bridge.selected_antigravity_conv_id == ""

    # Unknown name does NOT resume a random chat.
    miss = "".join([tok async for tok in bridge.stream_response("continue chat nonexistent topic")])
    assert "couldn't find a chat matching" in miss.lower()


def test_stt_aliases_and_idle_echo_guard() -> None:
    from voice_agent.pipeline.session import VoiceSessionCoordinator

    assert detect_agent_switch("Could you please switch to Grok?") == "groq"
    assert detect_agent_switch("Switch to default mode.") == "groq"
    assert detect_bridge_command("continue in the voice agent code review") == (
        "continue_chat",
        "voice agent code review",
    )
    ref = (
        "I heard 'default' — did you actually want to switch the antigravity model "
        "to 'default', or did you mean a backend like antigravity? Could you please clarify?"
    )
    assert VoiceSessionCoordinator._is_likely_echo("I mean, switching to Grok.", ref, threshold=0.6, require_bigram_short=True) is False
    assert VoiceSessionCoordinator._is_likely_echo("Could you please switch to Grok?", ref, threshold=0.6, require_bigram_short=True) is False
    assert VoiceSessionCoordinator._is_likely_echo("switch the antigravity model", ref, threshold=0.6, require_bigram_short=True) is True


@pytest.mark.asyncio
async def test_antigravity_off_auto_falls_back_to_groq_and_keeps_history_clean() -> None:
    class _OfflineAdapter:
        name = "antigravity"
        model = ""
        conversation_id = ""

        async def ask(self, prompt: str) -> str:
            raise AgentUnavailableError("agy CLI not installed.")

        def reset_session(self) -> None:
            pass

        def connection_status(self) -> dict[str, Any]:
            return {"active_path": "offline"}

    groq = _FakeGroq(reply="I'm Groq — Antigravity is off, but I can still help!")
    bridge = AgentBridgeLLM(
        groq,  # type: ignore[arg-type]
        backend="antigravity",
        enable_llm_router=False,
        adapters={"antigravity": _OfflineAdapter()},  # type: ignore[dict-item]
        auto_fallback_to_groq=True,
    )
    out = "".join([tok async for tok in bridge.stream_response("fix the failing unit tests in auth.py")])
    assert "offline" in out.lower()
    assert "I'm Groq — Antigravity is off, but I can still help!" in out
    assert bridge._last_turn_used_groq is True
    assert groq._pending_user == "fix the failing unit tests in auth.py"

    strict = AgentBridgeLLM(
        _FakeGroq(),  # type: ignore[arg-type]
        backend="antigravity",
        enable_llm_router=False,
        adapters={"antigravity": _OfflineAdapter()},  # type: ignore[dict-item]
        auto_fallback_to_groq=False,
    )
    strict_out = "".join([tok async for tok in strict.stream_response("fix the failing unit tests in auth.py")])
    assert "not available right now" in strict_out.lower()


@pytest.mark.asyncio
async def test_connection_status_reports_agy_cli_only(monkeypatch) -> None:
    monkeypatch.setattr("voice_agent.providers.agents.antigravity.resolve_agy_executable", lambda: None)
    adapter = AntigravityAdapter()
    assert adapter.connection_status()["active_path"] == "offline"

    monkeypatch.setattr("voice_agent.providers.agents.antigravity.resolve_agy_executable", lambda: "C:/agy.exe")
    assert adapter.connection_status()["active_path"] == "agy_cli"

    bridge = AgentBridgeLLM(
        _FakeGroq(),  # type: ignore[arg-type]
        backend="antigravity",
        enable_llm_router=False,
        adapters={"antigravity": adapter},
    )
    bridge.hook_listening_url = "http://127.0.0.1:8765/hook/antigravity"
    assert detect_bridge_command("connection status") == ("connection_status", "connection status")
    spoken = "".join([tok async for tok in bridge.stream_response("how are you connected to antigravity")])
    assert "agy_cli" in spoken
    assert "listening" in spoken


@pytest.mark.asyncio
async def test_hook_dedups_active_and_recent_agy_turns_but_keeps_desktop_hooks() -> None:
    class _SlowAgy:
        name = "antigravity"
        model = ""
        conversation_id = ""

        def reset_session(self) -> None:
            self.conversation_id = ""

        def connection_status(self) -> dict[str, Any]:
            return {"active_path": "agy_cli"}

        async def ask(self, prompt: str) -> str:
            # Simulate agy's own Stop hook firing right before CLI returns stdout.
            bridge.receive_hook_event(
                HookResponseEvent(
                    conversation_id="agy-cli-77",
                    prompt=prompt,
                    text="CLI turn reply from hook",
                    step_index=1,
                )
            )
            self.conversation_id = "agy-cli-77"
            return "CLI turn reply from stdout"

    emitted: list[Any] = []
    bridge = AgentBridgeLLM(
        _FakeGroq(reply="Summary"),  # type: ignore[arg-type]
        backend="antigravity",
        enable_llm_router=False,
        adapters={"antigravity": _SlowAgy()},  # type: ignore[dict-item]
        on_unsolicited_summary=emitted.append,
    )
    bridge.summarizer = _FakeGroq(reply="Summary.")  # type: ignore[assignment]

    _ = [tok async for tok in bridge.stream_response("fix the failing tests in auth.py")]
    # Own hook event fired mid-turn MUST NOT emit an unsolicited duplicate summary.
    assert emitted == []
    assert len(bridge.response_buffer) == 1

    # Late duplicate hook for the same agy conversation ID is also ignored.
    bridge.receive_hook_event(
        HookResponseEvent(conversation_id="agy-cli-77", prompt="other", text="late dup", step_index=2)
    )
    assert emitted == []
    assert len(bridge.response_buffer) == 1

    # Unrelated desktop-app conversation STILL flows through Stop hook -> buffer -> Groq.
    bridge.receive_hook_event(
        HookResponseEvent(conversation_id="desktop-app-99", prompt="audit app", text="Desktop reply", step_index=3)
    )
    assert len(emitted) == 1
    assert len(bridge.response_buffer) == 2


@pytest.mark.asyncio
async def test_hook_receiver_edge_cases_and_port_fallback(tmp_path: Path) -> None:
    received: list[HookResponseEvent] = []
    ep1 = tmp_path / "ep1.json"
    ep2 = tmp_path / "ep2.json"
    rx1 = AntigravityHookReceiver(received.append, port=0, endpoint_path=ep1)
    url1 = await rx1.start()
    rx2 = AntigravityHookReceiver(received.append, port=rx1.port, endpoint_path=ep2)
    url2 = await rx2.start()
    try:
        assert rx2.port != rx1.port
        assert url2.startswith("http://127.0.0.1:")

        status, _ = await asyncio.to_thread(
            _post_json, url1, {"conversationId": "e1", "text": "", "error": "boom"}, rx1.token
        )
        assert status == 200
        assert received[-1].status == "error"
        assert "boom" in received[-1].text

        status, _ = await asyncio.to_thread(
            _post_json,
            url1,
            {"conversationId": "c2", "text": "stopped", "terminationReason": "USER_CANCELED", "stepIndex": 2},
            rx1.token,
        )
        assert status == 200
        assert received[-1].status == "cancelled"

        req = urllib.request.Request(
            url1,
            data=b"{not-json",
            headers={"Content-Type": "application/json", "X-Voice-Agent-Token": rx1.token},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            await asyncio.to_thread(urllib.request.urlopen, req, timeout=2.0)
        assert exc.value.code == 400

        ep1.write_text(json.dumps({"url": url1, "token": "other-proc"}), encoding="utf-8")
    finally:
        await rx1.stop()
        await rx2.stop()
    assert ep1.exists()
    assert not ep2.exists()


@pytest.mark.asyncio
async def test_run_text_mode_works_offline_without_audio(monkeypatch, tmp_path: Path, capsys) -> None:
    from voice_agent.config import AgentConfig
    from voice_agent.main import run_text

    monkeypatch.setattr("voice_agent.main.GroqStreamingLLM", lambda **kw: _FakeGroq(reply="Hello from text mode!"))
    monkeypatch.setattr("voice_agent.providers.agents.antigravity.resolve_agy_executable", lambda: None)

    cfg = AgentConfig(
        _env_file=None,  # type: ignore[call-arg]
        GROQ_API_KEY="gq-test",
        agent_backend="antigravity",
        agent_chat_store_path=str(tmp_path / "chats.json"),
        agent_hook_enabled=False,
        agent_llm_router=False,
        agent_auto_fallback=True,
    )
    inputs = iter(["fix the auth module tests", "connection status", "quit"])
    rc = await run_text(cfg, input_fn=lambda _p="": next(inputs))
    assert rc == 0
    out = capsys.readouterr().out
    assert "Hello from text mode!" in out
    assert "offline" in out.lower()


def test_hook_installer_merge_quoting_and_uninstall(tmp_path: Path) -> None:
    assert default_hook_script_path().is_file()
    assert format_hook_command("C:\\py\\python.exe", "D:\\repo\\hook.py", is_windows=True) == (
        "C:\\py\\python.exe D:\\repo\\hook.py"
    )
    assert format_hook_command("C:\\My Py\\python.exe", "D:\\My Repo\\hook.py", is_windows=True) == (
        '"C:\\My Py\\python.exe" "D:\\My Repo\\hook.py"'
    )
    assert format_hook_command("/usr/bin/python3", "/home/jane doe/hook.py", is_windows=False) == (
        "/usr/bin/python3 '/home/jane doe/hook.py'"
    )

    hooks_file = tmp_path / "hooks.json"
    hooks_file.write_text(
        json.dumps({"existing-hook": {"Stop": [{"type": "command", "command": "echo hi"}]}}),
        encoding="utf-8",
    )
    script = tmp_path / "stop_hook.py"
    script.write_text("print('{}')\n", encoding="utf-8")

    target, cmd = install_antigravity_hook(
        hooks_path=hooks_file,
        script_path=script,
        python_exe="python",
        is_windows=True,
    )
    assert target == hooks_file
    assert "stop_hook.py" in cmd
    data = json.loads(hooks_file.read_text(encoding="utf-8"))
    assert "existing-hook" in data
    assert "voice-agent-bridge" in data

    assert uninstall_antigravity_hook(hooks_path=hooks_file) is True
    after = json.loads(hooks_file.read_text(encoding="utf-8"))
    assert "existing-hook" in after
    assert "voice-agent-bridge" not in after
    assert uninstall_antigravity_hook(hooks_path=hooks_file) is False


@pytest.mark.asyncio
async def test_config_allows_missing_deepgram_for_text_mode_and_guards_live(capsys) -> None:
    from voice_agent.config import AgentConfig
    from voice_agent.main import run_live

    cfg = AgentConfig(_env_file=None, GROQ_API_KEY="gq-only")  # type: ignore[call-arg]
    assert cfg.deepgram_api_key == ""
    rc = await run_live(cfg)
    assert rc == 2
    assert "DEEPGRAM_API_KEY is required" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_voice_barge_in_detaches_agy_job_and_delivers_summary() -> None:
    assert detect_bridge_command("Tell all the conversations.") == ("list_chats", "")
    assert detect_bridge_command("List all the conversations that are in the anti gravity.") == ("list_chats", "")

    gate = asyncio.Event()
    cancelled_inside = False

    class _DetachedAgy:
        name = "antigravity"
        model = ""
        conversation_id = ""

        def reset_session(self) -> None:
            self.conversation_id = ""

        def connection_status(self) -> dict[str, Any]:
            return {"active_path": "agy_cli"}

        async def ask(self, prompt: str) -> str:
            nonlocal cancelled_inside
            try:
                await gate.wait()
            except asyncio.CancelledError:
                cancelled_inside = True
                raise
            self.conversation_id = "agy-detached-1"
            return "Finished running the task."

    emitted: list[Any] = []
    bridge = AgentBridgeLLM(
        _FakeGroq(reply="Task finished cleanly."),  # type: ignore[arg-type]
        backend="antigravity",
        enable_llm_router=False,
        adapters={"antigravity": _DetachedAgy()},  # type: ignore[dict-item]
        on_unsolicited_summary=emitted.append,
    )
    bridge.summarizer = _FakeGroq(reply="Task finished cleanly.")  # type: ignore[assignment]

    gen = bridge.stream_response("fix the failing tests in auth.py")
    first = await gen.__anext__()
    assert "sending that to antigravity" in first.lower()

    # Simulate voice barge-in cancelling the spoken turn consumer mid-flight.
    consumer = asyncio.create_task(gen.__anext__())
    await asyncio.sleep(0.02)
    consumer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await consumer

    assert cancelled_inside is False
    # Release the background agy job and confirm it delivers via on_unsolicited_summary.
    gate.set()
    await asyncio.sleep(0.05)
    assert cancelled_inside is False
    assert len(emitted) == 1
    spoken = "".join([tok async for tok in emitted[0]])
    assert spoken == "Task finished cleanly."
    await bridge.aclose()
