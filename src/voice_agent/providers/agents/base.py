"""Shared adapter contract and subprocess helpers for coding-agent backends."""
from __future__ import annotations

import asyncio
import contextlib
import shutil
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

AgentBackend = Literal["groq", "antigravity", "claude", "opencode"]

MODEL_ALIASES: dict[AgentBackend, dict[str, str]] = {
    "antigravity": {
        "flash": "flash",
        "flash lite": "flash_lite",
        "flash-lite": "flash_lite",
        "flash_lite": "flash_lite",
        "lite": "flash_lite",
        "pro": "pro",
    },
    "claude": {
        "sonnet": "sonnet",
        "opus": "opus",
        "haiku": "haiku",
    },
    "opencode": {},
    "groq": {},
}


def resolve_model_name(backend: AgentBackend, spoken_model: str) -> str:
    """Normalize a spoken model alias or preserve a custom model name."""
    cleaned = " ".join((spoken_model or "").strip().strip(".,!?\"'").split())
    if not cleaned:
        return ""
    aliases = MODEL_ALIASES.get(backend, {})
    return aliases.get(cleaned.lower(), cleaned)


class AgentUnavailableError(RuntimeError):
    """Raised when a coding-agent CLI is not installed or not on PATH."""


@dataclass(frozen=True)
class AgentResult:
    """Normalized reply returned by any coding-agent adapter."""

    text: str
    conversation_id: str = ""
    status: str = "done"
    raw: dict[str, Any] | None = None


@runtime_checkable
class AgentAdapter(Protocol):
    """Common interface implemented by Antigravity, OpenCode, and Claude adapters."""

    name: AgentBackend
    model: str
    conversation_id: str

    async def ask(self, prompt: str) -> str: ...

    def reset_session(self) -> None: ...

    def connection_status(self) -> dict[str, Any]: ...


def resolve_executable(*names: str) -> str | None:
    for name in names:
        path = shutil.which(name)
        if path:
            return path
    return None


def close_proc_transport(proc: asyncio.subprocess.Process) -> None:
    """Close Windows Proactor pipe transport to avoid GC warnings on teardown."""
    transport = getattr(proc, "_transport", None)
    if transport is not None:
        with contextlib.suppress(Exception):
            transport.close()


async def run_cli(
    cmd: list[str],
    *,
    cwd: str | None = None,
    timeout_s: float = 120.0,
) -> tuple[int, str, str]:
    """Run a CLI subprocess asynchronously and kill it cleanly on cancel/timeout."""
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=cwd or None,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(
            proc.communicate(), timeout=timeout_s
        )
    except asyncio.CancelledError:
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.kill()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(proc.wait(), 2.0)
        close_proc_transport(proc)
        raise
    except TimeoutError as e:
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.kill()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(proc.wait(), 2.0)
        close_proc_transport(proc)
        raise RuntimeError(f"Agent command timed out after {timeout_s:.0f}s") from e
    return (
        int(proc.returncode or 0),
        stdout_b.decode("utf-8", errors="replace"),
        stderr_b.decode("utf-8", errors="replace"),
    )
