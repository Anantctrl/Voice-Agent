"""Claude Code adapter using ``claude -p --output-format json``."""
from __future__ import annotations

import json
from typing import Any

from voice_agent.providers.agents.base import (
    AgentBackend,
    AgentResult,
    AgentUnavailableError,
    resolve_executable,
    run_cli,
)


def parse_claude_json(raw: str) -> str:
    """Extract assistant text from ``claude -p --output-format json`` output."""
    return parse_claude_result(raw).text


def parse_claude_result(raw: str) -> AgentResult:
    s = (raw or "").strip()
    if not s:
        return AgentResult(text="")
    try:
        data = json.loads(s)
    except json.JSONDecodeError:
        return AgentResult(text=s)
    if isinstance(data, dict):
        sid = str(data.get("session_id") or data.get("conversation_id") or "").strip()
        result = data.get("result")
        if isinstance(result, str) and result.strip():
            return AgentResult(
                text=result.strip(),
                conversation_id=sid,
                status="error" if data.get("is_error") else "done",
                raw=data,
            )
        if data.get("is_error"):
            return AgentResult(
                text=f"Claude error: {data.get('error') or data.get('message') or s}",
                conversation_id=sid,
                status="error",
                raw=data,
            )
        return AgentResult(text=s, conversation_id=sid, raw=data)
    return AgentResult(text=s)


class ClaudeAdapter:
    """Runs Claude Code in headless JSON mode, reusing the same session until reset."""

    name: AgentBackend = "claude"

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
        exe = resolve_executable("claude.cmd", "claude.exe", "claude")
        return {
            "cli_available": exe is not None,
            "active_path": "claude_cli" if exe is not None else "offline",
            "conversation_id": self.conversation_id,
        }

    async def ask(self, prompt: str) -> str:
        exe = resolve_executable("claude.cmd", "claude.exe", "claude")
        if exe is None:
            raise AgentUnavailableError(
                "Claude Code CLI is not installed or not on PATH."
            )
        cmd = [exe, "-p", "--output-format", "json"]
        if self.model:
            cmd.extend(["--model", self.model])
        if self.conversation_id:
            cmd.extend(["--resume", self.conversation_id])
        elif self._has_session:
            cmd.append("--continue")
        cmd.append(prompt)
        rc, out, err = await run_cli(cmd, cwd=self.cwd, timeout_s=self.timeout_s)
        parsed = parse_claude_result(out)
        if parsed.conversation_id:
            self.conversation_id = parsed.conversation_id
        if rc != 0 and not parsed.text:
            raise RuntimeError(f"Claude Code failed (exit {rc}): {(err or out)[:240]}")
        self._has_session = True
        return parsed.text or (err.strip() or "Claude Code returned an empty response.")
