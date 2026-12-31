"""Unit tests for the containerized Antigravity HTTP service and remote adapter."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

import httpx
import pytest

from voice_agent.providers.agents.antigravity import AntigravityAdapter
from voice_agent.providers.agents.base import AgentUnavailableError
from voice_agent.services.antigravity_server import AntigravityServiceServer


def _http_json(
    method: str,
    url: str,
    body: dict[str, Any] | None = None,
    token: str | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    if token is not None:
        headers["X-Bridge-Token"] = token
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


@pytest.mark.asyncio
async def test_antigravity_service_health_auth_ask_and_reset(monkeypatch) -> None:
    seen: list[tuple[str, str, str]] = []

    class _FakeAdapter:
        def __init__(
            self, cwd=None, timeout_s=120.0, model="", output_format="json", on_spawn=None, on_exit=None
        ):
            self.cwd = cwd
            self.model = model
            self.output_format = output_format
            self.conversation_id = ""
            self.last_result = None

        def connection_status(self) -> dict[str, Any]:
            return {"cli_available": True, "active_path": "agy_cli", "output_format": self.output_format}

        async def ask(self, prompt: str) -> str:
            seen.append((prompt, self.model, self.conversation_id))
            if prompt == "offline":
                raise AgentUnavailableError("agy missing")
            self.conversation_id = self.conversation_id or "conv-docker-1"
            return f"echo:{prompt}"

    monkeypatch.setattr("voice_agent.services.antigravity_server.AntigravityAdapter", _FakeAdapter)
    srv = AntigravityServiceServer(host="127.0.0.1", port=0, token="secret-tok")
    _, port = await srv.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # /health is unauthenticated for Docker HEALTHCHECK.
        code, health = await _run_sync(_http_json, "GET", f"{base}/health")
        assert code == 200
        assert health["ok"] is True
        assert health["service"] == "antigravity"

        # Missing/wrong token -> 403 on /ask.
        code, _ = await _run_sync(_http_json, "POST", f"{base}/ask", {"prompt": "hi"}, "wrong")
        assert code == 403

        # Remote adapter talks to the service end-to-end and keeps conversation_id.
        adapter = AntigravityAdapter(
            service_url=base, service_token="secret-tok", model="flash"
        )
        assert adapter.connection_status()["active_path"] == "remote_service"
        reply1 = await adapter.ask("hello container")
        assert reply1 == "echo:hello container"
        assert adapter.conversation_id == "conv-docker-1"

        reply2 = await adapter.ask("follow up")
        assert reply2 == "echo:follow up"
        assert seen[0] == ("hello container", "flash", "")
        assert seen[1] == ("follow up", "flash", "conv-docker-1")

        # 503 maps to AgentUnavailableError (triggers automatic Groq fallback).
        with pytest.raises(AgentUnavailableError):
            await adapter.ask("offline")

        # Reset clears server default conversation id.
        code, reset_body = await _run_sync(_http_json, "POST", f"{base}/reset", {}, "secret-tok")
        assert code == 200 and reset_body["ok"] is True
        assert srv.default_conversation_id == ""

        # Missing prompt -> 400.
        code, _ = await _run_sync(_http_json, "POST", f"{base}/ask", {"prompt": ""}, "secret-tok")
        assert code == 400
    finally:
        await srv.stop()


@pytest.mark.asyncio
async def test_remote_adapter_connect_error_raises_unavailable(monkeypatch) -> None:
    class _FailingClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "AsyncClient", _FailingClient)
    adapter = AntigravityAdapter(service_url="http://127.0.0.1:9999")
    with pytest.raises(AgentUnavailableError, match="unreachable"):
        await adapter.ask("hi")


async def _run_sync(fn, *args):
    import asyncio

    return await asyncio.to_thread(fn, *args)


@pytest.mark.asyncio
async def test_antigravity_service_backpressure_conv_isolation_and_timeout(monkeypatch) -> None:
    import asyncio

    gate = asyncio.Event()
    entered = 0

    class _ControlledAdapter:
        def __init__(
            self, cwd=None, timeout_s=120.0, model="", output_format="json", on_spawn=None, on_exit=None
        ):
            self.conversation_id = ""
            self.last_result = None

        def connection_status(self) -> dict[str, Any]:
            return {"cli_available": True, "active_path": "agy_cli", "output_format": "json"}

        async def ask(self, prompt: str) -> str:
            nonlocal entered
            if prompt == "hang":
                await asyncio.sleep(5.0)
                return "too late"
            if prompt == "hold":
                entered += 1
                await gate.wait()
                self.conversation_id = "conv-hold"
                return "held-ok"
            self.conversation_id = f"conv-{prompt}"
            return f"ok:{prompt}"

    monkeypatch.setattr(
        "voice_agent.services.antigravity_server.AntigravityAdapter",
        _ControlledAdapter,
    )
    srv = AntigravityServiceServer(
        host="127.0.0.1", port=0, timeout_s=0.1, max_concurrent_requests=1
    )
    _, port = await srv.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. Explicit conversation_id="" MUST NOT overwrite default_conversation_id.
        code, r1 = await _run_sync(_http_json, "POST", f"{base}/ask", {"prompt": "fresh", "conversation_id": ""})
        assert code == 200 and r1["conversation_id"] == "conv-fresh"
        assert srv.default_conversation_id == ""

        # Omitting conversation_id DOES update default_conversation_id.
        code, r2 = await _run_sync(_http_json, "POST", f"{base}/ask", {"prompt": "default"})
        assert code == 200 and r2["conversation_id"] == "conv-default"
        assert srv.default_conversation_id == "conv-default"

        # 2. Bounded concurrency: 1st request holds slot, 2nd fast-fails with HTTP 429.
        hold_task = asyncio.create_task(
            _run_sync(_http_json, "POST", f"{base}/ask", {"prompt": "hold", "conversation_id": ""})
        )
        for _ in range(30):
            if entered == 1:
                break
            await asyncio.sleep(0.01)
        assert entered == 1

        h_code, health = await _run_sync(_http_json, "GET", f"{base}/health")
        assert h_code == 200 and health["saturated"] is True and health["active_asks"] == 1

        busy_code, busy_body = await _run_sync(_http_json, "POST", f"{base}/ask", {"prompt": "burst"})
        assert busy_code == 429 and busy_body["code"] == "busy"
        assert "antigravity_rejected_total 1" in srv.render_metrics()

        # Remote adapter maps HTTP 429 -> AgentUnavailableError so Groq fallback triggers.
        remote = AntigravityAdapter(service_url=base)
        with pytest.raises(AgentUnavailableError, match="saturated"):
            await remote.ask("burst via adapter")

        gate.set()
        hold_code, _ = await hold_task
        assert hold_code == 200
        # Hold used explicit conversation_id="" so default stays untouched.
        assert srv.default_conversation_id == "conv-default"

        # 3. Server-side timeout returns HTTP 504 promptly.
        t_code, t_body = await _run_sync(_http_json, "POST", f"{base}/ask", {"prompt": "hang"})
        assert t_code == 504 and t_body["code"] == "timeout"
    finally:
        await srv.stop()


@pytest.mark.asyncio
async def test_bridge_caps_and_cancels_detached_background_jobs() -> None:
    import asyncio

    from voice_agent.providers.agent_bridge import AgentBridgeLLM

    cancelled: list[str] = []

    class _SlowAdapter:
        name = "antigravity"
        model = ""
        conversation_id = ""

        def reset_session(self) -> None:
            pass

        def connection_status(self) -> dict[str, Any]:
            return {"active_path": "remote_service"}

        async def ask(self, prompt: str) -> str:
            try:
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                cancelled.append(prompt)
                raise
            return f"done:{prompt}"

    class _FakeGroq:
        model = "m"
        max_tokens = 64
        reasoning_effort = None
        history: list[dict[str, str]] = [{"role": "system", "content": "sys"}]
        _pending_user: str | None = None

        class _Client:
            api_key = "k"

        client = _Client()

        async def aclose(self) -> None:
            pass

    bridge = AgentBridgeLLM(
        _FakeGroq(),  # type: ignore[arg-type]
        backend="antigravity",
        enable_llm_router=False,
        adapters={"antigravity": _SlowAdapter()},  # type: ignore[dict-item]
    )
    bridge.max_detached_jobs = 2

    for prompt in ("fix auth bug one", "fix auth bug two", "fix auth bug three"):
        gen = bridge.stream_response(prompt)
        await gen.__anext__()
        consumer = asyncio.create_task(gen.__anext__())
        await asyncio.sleep(0.02)
        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consumer

    await asyncio.sleep(0.02)
    assert len(bridge._detached_jobs) == 2
    assert "fix auth bug one" in cancelled

    await bridge.aclose()
    assert bridge._detached_jobs == []
    assert len(cancelled) == 3
