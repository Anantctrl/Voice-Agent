"""Regression tests covering bridge & adapter fixes (Problems 2-7)."""
from __future__ import annotations

import asyncio
import contextlib
import ctypes
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from voice_agent.providers.agents.antigravity import (
    AntigravityAdapter,
    PromptValidationError,
    parse_agy_json,
    validate_prompt,
)
from voice_agent.providers.agents.base import run_cli
from voice_agent.services.antigravity_server import (
    AntigravityServiceServer,
    parse_service_config_from_env,
)


def _http_raw(
    method: str,
    url: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(url, data=body, headers=dict(headers or {}), method=method)
    try:
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return bool(ok) and code.value == 259  # STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        with contextlib.suppress(OSError):
            parts = stat_path.read_text(encoding="utf-8", errors="ignore").split(") ", 1)
            if len(parts) == 2 and parts[1].startswith("Z"):
                return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


# ---------------------------------------------------------------------------
# Problem 2: False HTTP 200 success on CLI failure
# ---------------------------------------------------------------------------

def test_parse_agy_json_strict_and_status_allowlist() -> None:
    non_json = parse_agy_json("Traceback: crash", strict=True)
    assert non_json.status == "error"

    unknown_status = parse_agy_json(
        json.dumps({"status": "QUOTA_EXCEEDED", "response": "Individual quota reached"}),
        strict=True,
    )
    assert unknown_status.status == "error"
    assert "quota" in unknown_status.text.lower()

    failed_empty = parse_agy_json(json.dumps({"status": "FAILED", "response": ""}), strict=True)
    assert failed_empty.status == "error"

    deep = "[" * 2000 + "]" * 2000
    deep_parsed = parse_agy_json(deep, strict=True)
    assert deep_parsed.status == "error"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rc", "stdout", "stderr", "match"),
    [
        (2, "ERROR: auth expired", "", "auth expired"),
        (1, json.dumps({"status": "FAILED", "response": "quota exceeded"}), "", "quota exceeded"),
        (0, json.dumps({"status": "FAILED", "response": ""}), "", "FAILED|error|empty"),
        (0, json.dumps({"status": "QUOTA_EXCEEDED", "response": "limit hit"}), "", "limit hit"),
        (0, "not valid json output", "", "json|non-json|protocol|error"),
    ],
)
async def test_antigravity_adapter_rejects_false_success(
    monkeypatch, rc: int, stdout: str, stderr: str, match: str
) -> None:
    monkeypatch.setattr(
        "voice_agent.providers.agents.antigravity.resolve_agy_executable",
        lambda: "fake-agy",
    )

    async def _fake_run_cli(cmd, **kwargs):
        return rc, stdout, stderr

    monkeypatch.setattr("voice_agent.providers.agents.antigravity.run_cli", _fake_run_cli)
    adapter = AntigravityAdapter(output_format="json")
    with pytest.raises(RuntimeError, match=f"(?i)({match})"):
        await adapter.ask("hello")


# ---------------------------------------------------------------------------
# Problem 3: Prompt validation (NUL / oversized UTF-8)
# ---------------------------------------------------------------------------

def test_validate_prompt_rejects_empty_nul_and_oversized() -> None:
    with pytest.raises(PromptValidationError) as exc_empty:
        validate_prompt("   ")
    assert exc_empty.value.status_code == 400

    with pytest.raises(PromptValidationError) as exc_nul:
        validate_prompt("hello\x00world")
    assert exc_nul.value.status_code == 400
    assert exc_nul.value.code == "invalid_prompt"

    # Multi-byte UTF-8: 40,000 chars * 3 bytes = 120,000 > 100,000 byte limit.
    with pytest.raises(PromptValidationError) as exc_big:
        validate_prompt("\u20ac" * 40_000)
    assert exc_big.value.status_code == 413
    assert exc_big.value.code == "prompt_too_long"

    assert validate_prompt("  ok  ") == "ok"


# ---------------------------------------------------------------------------
# Problem 4: Orphan child pipes killed on timeout + stop() pgid cleanup
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_run_cli_kills_pipe_inheriting_grandchild_on_timeout(tmp_path: Path) -> None:
    pid_file = tmp_path / "gc.pid"
    script = (
        "import pathlib, subprocess, sys, time\n"
        "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(10)'])\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(c.pid), encoding='utf-8')\n"
        "time.sleep(10)\n"
    )
    spawned: list[int] = []
    exited: list[int] = []
    with pytest.raises(TimeoutError):
        await run_cli(
            [sys.executable, "-c", script],
            timeout_s=0.4,
            on_spawn=spawned.append,
            on_exit=exited.append,
        )
    assert len(spawned) == 1 and exited == spawned
    await asyncio.sleep(0.15)
    gc_pid = int(pid_file.read_text(encoding="utf-8"))
    try:
        assert not _pid_alive(gc_pid)
    finally:
        if _pid_alive(gc_pid) and os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(gc_pid)], check=False)


@pytest.mark.asyncio
async def test_server_stop_terminates_active_pgids(monkeypatch) -> None:
    killed: list[int] = []
    monkeypatch.setattr(
        "voice_agent.services.antigravity_server.terminate_pgid",
        killed.append,
    )
    srv = AntigravityServiceServer(host="127.0.0.1", port=0)
    await srv.start()
    srv._active_pgids.update({4242, 4343})
    await srv.stop()
    assert sorted(killed) == [4242, 4343]
    assert not srv._active_pgids


# ---------------------------------------------------------------------------
# Problems 3, 5, 6, 7 integrated on AntigravityServiceServer
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_server_default_session_race_reset_and_cleanup(monkeypatch) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    class _RaceAdapter:
        def __init__(
            self, cwd="", timeout_s=120.0, model="", output_format="json", on_spawn=None, on_exit=None
        ):
            self.conversation_id = ""
            self.last_result = None

        def connection_status(self) -> dict[str, Any]:
            return {"cli_available": True, "active_path": "mock", "output_format": "json"}

        async def ask(self, prompt: str) -> str:
            if prompt == "slow":
                entered.set()
                await release.wait()
                self.conversation_id = "conv-stale"
                return "done"
            if prompt == "hang":
                await asyncio.sleep(5.0)
            self.conversation_id = "conv-explicit"
            return "explicit-ok"

    monkeypatch.setattr("voice_agent.services.antigravity_server.AntigravityAdapter", _RaceAdapter)
    srv = AntigravityServiceServer(
        host="127.0.0.1", port=0, timeout_s=0.1, max_concurrent_requests=4
    )
    _, port = await srv.start()
    base = f"http://127.0.0.1:{port}"
    hdrs = {"Content-Type": "application/json"}
    try:
        # Hold default session (omitted conversation_id).
        t1 = asyncio.create_task(
            asyncio.to_thread(
                _http_raw, "POST", f"{base}/ask", body=b'{"prompt":"slow"}', headers=hdrs
            )
        )
        await entered.wait()

        # Concurrent omitted-key call gets 409 session_busy fast.
        c_busy, b_busy = await asyncio.to_thread(
            _http_raw, "POST", f"{base}/ask", body=b'{"prompt":"collide"}', headers=hdrs
        )
        assert c_busy == 409 and b_busy["code"] == "session_busy"

        # Explicit conversation_id stays unblocked.
        c_exp, b_exp = await asyncio.to_thread(
            _http_raw,
            "POST",
            f"{base}/ask",
            body=b'{"prompt":"ok","conversation_id":"my-conv"}',
            headers=hdrs,
        )
        assert c_exp == 200 and b_exp["text"] == "explicit-ok"

        # /reset mid-flight bumps epoch so stale reply cannot resurrect default_conversation_id.
        c_rst, _ = await asyncio.to_thread(
            _http_raw, "POST", f"{base}/reset", body=b"{}", headers=hdrs
        )
        assert c_rst == 200

        release.set()
        # Wait for t1; since timeout_s is 0.1 and release took < 0.1s, or timeout releases lock.
        await t1
        assert srv.default_conversation_id == ""
        assert srv._default_session_active is False

        # Timed-out omitted-key request also releases _default_session_active.
        c_to, _ = await asyncio.to_thread(
            _http_raw, "POST", f"{base}/ask", body=b'{"prompt":"hang"}', headers=hdrs
        )
        assert c_to == 504
        assert srv._default_session_active is False
    finally:
        await srv.stop()


@pytest.mark.asyncio
async def test_server_readiness_validation_and_hardening(monkeypatch) -> None:
    class _HealthAdapter:
        def __init__(
            self, cwd="", timeout_s=120.0, model="", output_format="json", on_spawn=None, on_exit=None
        ):
            self.conversation_id = ""
            self.last_result = None

        def connection_status(self) -> dict[str, Any]:
            return {"cli_available": True, "active_path": "mock", "output_format": "json"}

        async def ask(self, prompt: str) -> str:
            if prompt == "boom":
                raise RuntimeError("agy rc=2: quota exhausted")
            self.conversation_id = "conv-ok"
            return "ok"

    monkeypatch.setattr("voice_agent.services.antigravity_server.AntigravityAdapter", _HealthAdapter)
    srv = AntigravityServiceServer(
        host="127.0.0.1", port=0, max_concurrent_requests=2, degraded_threshold=3
    )
    _, port = await srv.start()
    base = f"http://127.0.0.1:{port}"
    hdrs = {"Content-Type": "application/json"}
    try:
        # Problem 3: NUL -> 400, >100KB -> 413
        c_nul, b_nul = await asyncio.to_thread(
            _http_raw,
            "POST",
            f"{base}/ask",
            body=json.dumps({"prompt": "a\x00b"}).encode("utf-8"),
            headers=hdrs,
        )
        assert c_nul == 400 and b_nul["code"] == "invalid_prompt"

        c_big, b_big = await asyncio.to_thread(
            _http_raw,
            "POST",
            f"{base}/ask",
            body=json.dumps({"prompt": "x" * 110_000}).encode("utf-8"),
            headers=hdrs,
        )
        assert c_big == 413 and b_big["code"] == "prompt_too_long"

        # Problem 7: Deeply nested JSON -> 400 invalid_json
        c_rec, b_rec = await asyncio.to_thread(
            _http_raw,
            "POST",
            f"{base}/ask",
            body=(b"[" * 2000 + b"]" * 2000),
            headers=hdrs,
        )
        assert c_rec == 400 and b_rec["code"] == "invalid_json"

        # Problem 7: Transfer-Encoding: chunked -> 501 unsupported_encoding
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(
            b"POST /ask HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
        )
        await writer.drain()
        raw = await asyncio.wait_for(reader.read(), timeout=2.0)
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()
        assert raw.startswith(b"HTTP/1.1 501 ")
        assert b"unsupported_encoding" in raw

        # Problem 6: Client/protocol errors do NOT trip degraded or /ready 503.
        r_ok, rb_ok = await asyncio.to_thread(_http_raw, "GET", f"{base}/ready")
        assert r_ok == 200 and rb_ok["ready"] is True
        assert srv._consecutive_failures == 0

        # 3 upstream failures flip /ready -> 503 while /health stays 200.
        for _ in range(3):
            c_err, _ = await asyncio.to_thread(
                _http_raw, "POST", f"{base}/ask", body=b'{"prompt":"boom"}', headers=hdrs
            )
            assert c_err == 502

        h_code, h_body = await asyncio.to_thread(_http_raw, "GET", f"{base}/health")
        assert h_code == 200
        assert h_body["degraded"] is True
        assert h_body["consecutive_failures"] == 3
        assert h_body["last_error_code"] == "agent_error"

        r_deg, rb_deg = await asyncio.to_thread(_http_raw, "GET", f"{base}/ready")
        assert r_deg == 503 and rb_deg["ready"] is False and rb_deg["reason"] == "degraded"

        metrics = srv.render_metrics()
        assert "antigravity_degraded 1" in metrics
        assert "antigravity_consecutive_failures 3" in metrics
        assert "antigravity_active_pgids 0" in metrics

        # Subsequent 200 resets degraded and restores /ready -> 200.
        c_rec2, _ = await asyncio.to_thread(
            _http_raw, "POST", f"{base}/ask", body=b'{"prompt":"ping"}', headers=hdrs
        )
        assert c_rec2 == 200
        r_restored, rb_restored = await asyncio.to_thread(_http_raw, "GET", f"{base}/ready")
        assert r_restored == 200 and rb_restored["ready"] is True
        assert rb_restored["consecutive_failures"] == 0
        assert rb_restored["last_success_at"] is not None
    finally:
        await srv.stop()


def test_parse_service_config_from_env_validation() -> None:
    cfg = parse_service_config_from_env(
        {
            "ANTIGRAVITY_SERVICE_PORT": "8781",
            "ANTIGRAVITY_TIMEOUT_S": "45.5",
            "ANTIGRAVITY_MAX_CONCURRENT": "4",
            "ANTIGRAVITY_DEGRADED_THRESHOLD": "2",
        }
    )
    assert cfg["port"] == 8781
    assert cfg["timeout_s"] == 45.5
    assert cfg["max_concurrent_requests"] == 4
    assert cfg["degraded_threshold"] == 2

    for bad_env in (
        {"ANTIGRAVITY_SERVICE_PORT": "abc"},
        {"ANTIGRAVITY_SERVICE_PORT": "70000"},
        {"ANTIGRAVITY_TIMEOUT_S": "0"},
        {"ANTIGRAVITY_TIMEOUT_S": "nan"},
        {"ANTIGRAVITY_MAX_CONCURRENT": "0"},
        {"ANTIGRAVITY_DEGRADED_THRESHOLD": "-1"},
    ):
        with pytest.raises(ValueError):
            parse_service_config_from_env(bad_env)
