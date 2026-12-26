"""Local loopback HTTP receiver for Antigravity Stop hook payloads.

Binds strictly to ``127.0.0.1`` with a per-process random token saved in
``~/.voice_agent/hook_endpoint.json`` so the standalone Stop hook script can
deliver finished Antigravity replies straight into ``ResponseRingBuffer`` ->
Groq selective summary -> TTS with zero extra API keys and zero UI scraping.
"""
from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import os
import secrets
import shlex
import sys
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from voice_agent.providers.response_buffer import ResponseStatus

HOOK_PATH = "/hook/antigravity"
TOKEN_HEADER = "x-voice-agent-token"
MAX_BODY_BYTES = 2 * 1024 * 1024
_DEDUP_LIMIT = 256


@dataclass(frozen=True)
class HookResponseEvent:
    """Validated response payload pushed by the Antigravity Stop hook."""

    conversation_id: str
    text: str
    prompt: str = ""
    model: str = ""
    status: ResponseStatus = "done"
    termination_reason: str = ""
    error: str = ""
    step_index: int | None = None


def default_hook_endpoint_path() -> Path:
    return Path.home() / ".voice_agent" / "hook_endpoint.json"


def default_hooks_json_path() -> Path:
    return Path.home() / ".gemini" / "config" / "hooks.json"


def default_hook_script_path() -> Path:
    """Resolve ``scripts/antigravity_stop_hook.py`` relative to the repo checkout."""
    return Path(__file__).resolve().parents[3] / "scripts" / "antigravity_stop_hook.py"


def _quote_hook_part(part: str, *, is_windows: bool) -> str:
    if is_windows:
        if any(ch in part for ch in (' ', '\t', '&', '(', ')', '^')):
            return f'"{part}"'
        return part
    return shlex.quote(part)


def format_hook_command(
    python_exe: str | Path,
    script_path: str | Path,
    *,
    is_windows: bool | None = None,
) -> str:
    """Build a portable ``hooks.json`` command string for Windows or POSIX shells."""
    win = (os.name == "nt") if is_windows is None else is_windows
    py = _quote_hook_part(str(python_exe), is_windows=win)
    sc = _quote_hook_part(str(script_path), is_windows=win)
    return f"{py} {sc}"


def install_antigravity_hook(
    *,
    hooks_path: str | Path | None = None,
    script_path: str | Path | None = None,
    python_exe: str | Path | None = None,
    hook_name: str = "voice-agent-bridge",
    timeout: int = 5,
    is_windows: bool | None = None,
) -> tuple[Path, str]:
    """Install/update the official Antigravity ``Stop`` hook without wiping other hooks."""
    target = Path(hooks_path) if hooks_path else default_hooks_json_path()
    script = Path(script_path) if script_path else default_hook_script_path()
    if not script.is_file():
        raise FileNotFoundError(f"Stop hook script not found: {script}")
    py = python_exe or sys.executable
    cmd = format_hook_command(py, script, is_windows=is_windows)

    existing: dict[str, Any] = {}
    if target.is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            loaded = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
    existing[hook_name] = {
        "Stop": [
            {
                "type": "command",
                "command": cmd,
                "timeout": int(timeout),
            }
        ]
    }
    _write_json_atomic(target, existing)
    return target, cmd


def uninstall_antigravity_hook(
    *,
    hooks_path: str | Path | None = None,
    hook_name: str = "voice-agent-bridge",
) -> bool:
    """Remove only ``hook_name`` from ``hooks.json``, keeping all other hooks intact."""
    target = Path(hooks_path) if hooks_path else default_hooks_json_path()
    if not target.is_file():
        return False
    try:
        loaded = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(loaded, dict) or hook_name not in loaded:
        return False
    loaded.pop(hook_name, None)
    _write_json_atomic(target, loaded)
    return True


def _status_from_payload(termination_reason: str, error: str) -> ResponseStatus:
    reason = termination_reason.upper()
    if error or reason in ("ERROR", "MAX_TOKEN_BUDGET_EXCEEDED"):
        return "error"
    if reason == "USER_CANCELED":
        return "cancelled"
    return "done"


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)


def _format_http_response(status: int, reason: str, payload: dict[str, Any]) -> bytes:
    body = json.dumps(payload).encode("utf-8")
    return (
        f"HTTP/1.1 {status} {reason}\r\n"
        "Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        "Connection: close\r\n\r\n"
    ).encode("ascii") + body


class AntigravityHookReceiver:
    """Tiny asyncio HTTP server receiving Stop hook POSTs on loopback."""

    def __init__(
        self,
        on_event: Callable[[HookResponseEvent], None],
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        endpoint_path: Path | str | None = None,
        token: str | None = None,
    ):
        self.on_event = on_event
        self.host = host
        self.requested_port = int(port)
        self.endpoint_path = (
            Path(endpoint_path) if endpoint_path else default_hook_endpoint_path()
        )
        self.token = token or secrets.token_urlsafe(24)
        self.port: int = 0
        self.url: str = ""
        self._server: asyncio.AbstractServer | None = None
        self._seen_order: deque[tuple[str, int | str]] = deque(maxlen=_DEDUP_LIMIT)
        self._seen_set: set[tuple[str, int | str]] = set()

    async def start(self) -> str:
        """Start listening on loopback and publish the discovery file."""
        if self._server is not None:
            return self.url
        try:
            self._server = await asyncio.start_server(
                self._handle_client, self.host, self.requested_port
            )
        except OSError:
            if self.requested_port == 0:
                raise
            # Fall back to an ephemeral port if the default port is busy.
            self._server = await asyncio.start_server(self._handle_client, self.host, 0)
        sock = self._server.sockets[0]
        self.port = int(sock.getsockname()[1])
        self.url = f"http://{self.host}:{self.port}{HOOK_PATH}"
        _write_json_atomic(
            self.endpoint_path,
            {"url": self.url, "token": self.token, "pid": os.getpid()},
        )
        return self.url

    async def stop(self) -> None:
        """Stop listening and remove our discovery file (never another process's)."""
        server = self._server
        self._server = None
        if server is not None:
            server.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(server.wait_closed(), timeout=2.0)
        self._cleanup_endpoint_file()

    def _cleanup_endpoint_file(self) -> None:
        if not self.endpoint_path.exists():
            return
        with contextlib.suppress(Exception):
            data = json.loads(self.endpoint_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("token") == self.token:
                self.endpoint_path.unlink(missing_ok=True)

    def _mark_if_new(self, key: tuple[str, int | str]) -> bool:
        if key in self._seen_set:
            return False
        if len(self._seen_order) == _DEDUP_LIMIT:
            evicted = self._seen_order.popleft()
            self._seen_set.discard(evicted)
        self._seen_order.append(key)
        self._seen_set.add(key)
        return True

    async def _read_request(
        self, reader: asyncio.StreamReader
    ) -> tuple[str, str, dict[str, str], bytes] | None:
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=2.0)
        lines = head[:-4].decode("latin-1").split("\r\n")
        if not lines:
            return None
        parts = lines[0].split(" ")
        if len(parts) < 2:
            return None
        method, path = parts[0].upper(), parts[1].split("?", 1)[0]
        headers: dict[str, str] = {}
        for line in lines[1:]:
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
        try:
            content_len = int(headers.get("content-length", "0"))
        except ValueError:
            content_len = -1
        if content_len < 0 or content_len > MAX_BODY_BYTES:
            return method, path, headers, b""
        body = (
            await asyncio.wait_for(reader.readexactly(content_len), timeout=2.0)
            if content_len > 0
            else b""
        )
        return method, path, headers, body

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            req = await self._read_request(reader)
            if req is None:
                writer.write(_format_http_response(400, "Bad Request", {"ok": False}))
                await writer.drain()
                return
            method, path, headers, body = req
            if method != "POST" or path != HOOK_PATH:
                writer.write(_format_http_response(404, "Not Found", {"ok": False}))
                await writer.drain()
                return
            supplied = headers.get(TOKEN_HEADER, "")
            if not supplied or not hmac.compare_digest(supplied, self.token):
                writer.write(_format_http_response(403, "Forbidden", {"ok": False}))
                await writer.drain()
                return
            try:
                content_len = int(headers.get("content-length", "0"))
            except ValueError:
                content_len = -1
            if content_len < 0 or content_len > MAX_BODY_BYTES:
                writer.write(
                    _format_http_response(413, "Payload Too Large", {"ok": False})
                )
                await writer.drain()
                return
            try:
                payload = json.loads(body.decode("utf-8")) if body else {}
            except (UnicodeDecodeError, json.JSONDecodeError):
                writer.write(_format_http_response(400, "Bad Request", {"ok": False}))
                await writer.drain()
                return
            if not isinstance(payload, dict):
                writer.write(_format_http_response(400, "Bad Request", {"ok": False}))
                await writer.drain()
                return

            conv_id = str(payload.get("conversationId") or "").strip()
            text = str(payload.get("text") or "").strip()
            error = str(payload.get("error") or "").strip()
            prompt = str(payload.get("prompt") or "").strip()
            model = str(payload.get("model") or "").strip()
            term_reason = str(payload.get("terminationReason") or "").strip()
            raw_step = payload.get("stepIndex")
            step_index = int(raw_step) if isinstance(raw_step, int) else None
            if not text and error:
                text = f"Antigravity error: {error}"
            if not text:
                writer.write(
                    _format_http_response(200, "OK", {"ok": True, "ignored": "empty"})
                )
                await writer.drain()
                return

            dedup_key: tuple[str, int | str] = (
                conv_id,
                step_index if step_index is not None else hash(text),
            )
            if not self._mark_if_new(dedup_key):
                writer.write(
                    _format_http_response(200, "OK", {"ok": True, "ignored": "dup"})
                )
                await writer.drain()
                return

            evt = HookResponseEvent(
                conversation_id=conv_id,
                text=text,
                prompt=prompt,
                model=model,
                status=_status_from_payload(term_reason, error),
                termination_reason=term_reason,
                error=error,
                step_index=step_index,
            )
            with contextlib.suppress(Exception):
                self.on_event(evt)
            writer.write(_format_http_response(200, "OK", {"ok": True}))
            await writer.drain()
        except Exception:
            with contextlib.suppress(Exception):
                writer.write(
                    _format_http_response(500, "Internal Server Error", {"ok": False})
                )
                await writer.drain()
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
