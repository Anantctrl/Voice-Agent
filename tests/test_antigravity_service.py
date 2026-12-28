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
        def __init__(self, cwd=None, timeout_s=120.0, model="", output_format="json"):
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
