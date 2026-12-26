"""OpenCode adapter using ``opencode run --format json`` (JSONL output)."""
from __future__ import annotations

import json
import os
from typing import Any

from voice_agent.providers.agents.base import (
    AgentBackend,
    AgentResult,
    AgentUnavailableError,
    resolve_executable,
    run_cli,
)


def resolve_opencode_executable() -> str | None:
    """Prefer npm's native ``opencode.exe`` on Windows to avoid ``.cmd`` pipe hangs."""
    appdata = os.environ.get("APPDATA", "")
    if appdata:
        native = os.path.join(
            appdata, "npm", "node_modules", "opencode-ai", "bin", "opencode.exe"
        )
        if os.path.isfile(native):
            return native
    return resolve_executable("opencode.exe", "opencode", "opencode.cmd")


def parse_opencode_jsonl(raw: str) -> str:
    """Extract assistant text from ``opencode run --format json`` JSONL output."""
    return parse_opencode_result(raw).text


def parse_opencode_result(raw: str) -> AgentResult:
    texts: list[str] = []
    errors: list[str] = []
    session_id = ""
    saw_json = False
    for line in (raw or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(evt, dict):
            continue
        saw_json = True
        sid = evt.get("sessionID") or evt.get("session_id")
        if isinstance(sid, str) and sid.strip():
            session_id = sid.strip()
        etype = evt.get("type")
        if etype == "text":
            part = evt.get("part") or {}
            chunk = part.get("text") if isinstance(part, dict) else evt.get("text")
            if isinstance(chunk, str) and chunk:
                texts.append(chunk)
        elif etype == "error":
            err = evt.get("error") or evt.get("message") or str(evt)
            errors.append(str(err))
    if texts:
        return AgentResult(text="".join(texts).strip(), conversation_id=session_id)
    if errors:
        return AgentResult(
            text=f"OpenCode error: {'; '.join(errors)}",
            conversation_id=session_id,
            status="error",
        )
    if saw_json:
        return AgentResult(text="", conversation_id=session_id)
    return AgentResult(text=(raw or "").strip(), conversation_id=session_id)


class OpenCodeAdapter:
    """Runs OpenCode in headless JSONL mode, reusing the same session until reset."""

    name: AgentBackend = "opencode"

    def __init__(self, cwd: str | None = None, timeout_s: float = 120.0, model: str = ""):
        self.cwd = cwd or None
        self.timeout_s = timeout_s
        self.model = model
        self.conversation_id = ""
        self._has_session = False

    def reset_session(self) -> None:
        self.conversation_id = ""
        self._has_session = False

    def connection_status(self) -> dict[str, Any]:
        exe = resolve_opencode_executable()
        return {
            "cli_available": exe is not None,
            "active_path": "opencode_cli" if exe is not None else "offline",
            "conversation_id": self.conversation_id,
        }

    async def ask(self, prompt: str) -> str:
        exe = resolve_opencode_executable()
        if exe is None:
            raise AgentUnavailableError("OpenCode CLI is not installed or not on PATH.")
        cmd = [exe, "run", "--format", "json"]
        if self.model:
            cmd.extend(["--model", self.model])
        if self.conversation_id:
            cmd.extend(["--session", self.conversation_id])
        elif self._has_session:
            cmd.append("--continue")
        if self.cwd:
            cmd.extend(["--dir", self.cwd])
        cmd.append(prompt)
        rc, out, err = await run_cli(cmd, cwd=self.cwd, timeout_s=self.timeout_s)
        parsed = parse_opencode_result(out)
        if parsed.conversation_id:
            self.conversation_id = parsed.conversation_id
        if rc != 0 and not parsed.text:
            raise RuntimeError(f"OpenCode failed (exit {rc}): {(err or out)[:240]}")
        self._has_session = True
        return parsed.text or (err.strip() or "OpenCode returned an empty response.")
