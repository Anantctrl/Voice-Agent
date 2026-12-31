"""Shared adapter contract and subprocess helpers for coding-agent backends."""
from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import signal
import subprocess
import sys
from collections.abc import Callable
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


def _terminate_process_tree(proc: asyncio.subprocess.Process) -> None:
    """Kill the child process and any pipe-inheriting helper descendants."""
    pid = getattr(proc, "pid", None)
    if pid is None:
        return
    if sys.platform == "win32":
        # Windows: taskkill /T terminates child tree; fall back to direct kill.
        try:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
                check=False,
            )
            return
        except Exception:
            with contextlib.suppress(ProcessLookupError, OSError):
                proc.kill()
            return
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(pid, signal.SIGKILL)
        return
    with contextlib.suppress(ProcessLookupError, OSError):
        proc.kill()


def terminate_pgid(pgid: int) -> None:
    """Best-effort kill of a tracked POSIX process group (used on server stop)."""
    if sys.platform == "win32" or pgid <= 0:
        return
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(pgid, signal.SIGKILL)


async def run_cli(
    cmd: list[str],
    *,
    cwd: str | None = None,
    timeout_s: float = 120.0,
    on_spawn: Callable[[int], None] | None = None,
    on_exit: Callable[[int], None] | None = None,
) -> tuple[int, str, str]:
    """Run a CLI subprocess in its own process group and kill the full tree on timeout/cancel."""
    popen_kwargs: dict[str, Any] = {
        "stdin": asyncio.subprocess.DEVNULL,
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
        "cwd": cwd or None,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        popen_kwargs["start_new_session"] = True

    proc = await asyncio.create_subprocess_exec(*cmd, **popen_kwargs)
    pid = int(proc.pid or 0)
    if on_spawn is not None and pid > 0:
        with contextlib.suppress(Exception):
            on_spawn(pid)
    try:
        stdout_b, stderr_b = await asyncio.wait_for(
            proc.communicate(), timeout=timeout_s
        )
    except asyncio.CancelledError:
        _terminate_process_tree(proc)
        with contextlib.suppress(Exception):
            await asyncio.wait_for(proc.wait(), 2.0)
        close_proc_transport(proc)
        raise
    except TimeoutError as e:
        _terminate_process_tree(proc)
        with contextlib.suppress(Exception):
            await asyncio.wait_for(proc.wait(), 2.0)
        close_proc_transport(proc)
        raise TimeoutError(f"Agent command timed out after {timeout_s:.0f}s") from e
    finally:
        if on_exit is not None and pid > 0:
            with contextlib.suppress(Exception):
                on_exit(pid)
    return (
        int(proc.returncode or 0),
        stdout_b.decode("utf-8", errors="replace"),
        stderr_b.decode("utf-8", errors="replace"),
    )
