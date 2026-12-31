"""Antigravity adapter using ``agy -p`` with JSON output and ``--conversation``."""
from __future__ import annotations

import json
import os
from typing import Any, Literal

from voice_agent.providers.agents.base import (
    AgentBackend,
    AgentResult,
    AgentUnavailableError,
    resolve_executable,
    run_cli,
)

OutputFormat = Literal["json", "stream-json"]

# Safely below Linux MAX_ARG_STRLEN (~128 KiB) for a single `agy -p <prompt>` argv element.
MAX_PROMPT_BYTES = 100_000
_SUCCESS_STATUSES = frozenset({"", "SUCCESS", "OK", "DONE", "COMPLETED"})


class PromptValidationError(ValueError):
    """Client-side prompt error (NUL byte or oversized argv payload)."""

    def __init__(self, message: str, *, code: str = "invalid_prompt", status_code: int = 400):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def validate_prompt(prompt: str, *, max_bytes: int = MAX_PROMPT_BYTES) -> str:
    """Reject empty, NUL-containing, or argv-oversized prompts before spawning `agy`."""
    cleaned = (prompt or "").strip()
    if not cleaned:
        raise PromptValidationError("prompt is required", code="invalid_prompt", status_code=400)
    if "\x00" in cleaned:
        raise PromptValidationError(
            "prompt must not contain NUL bytes", code="invalid_prompt", status_code=400
        )
    byte_len = len(cleaned.encode("utf-8"))
    if byte_len > max_bytes:
        raise PromptValidationError(
            f"prompt exceeds {max_bytes} byte argv limit ({byte_len} bytes)",
            code="prompt_too_long",
            status_code=413,
        )
    return cleaned


def resolve_agy_executable() -> str | None:
    """Find ``agy`` on PATH or in default per-user install directories."""
    found = resolve_executable("agy.cmd", "agy.exe", "agy")
    if found is not None:
        return found
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        candidate = os.path.join(local_app, "agy", "bin", "agy.exe")
        if os.path.isfile(candidate):
            return candidate
    posix_candidate = os.path.join(os.path.expanduser("~"), ".local", "bin", "agy")
    if os.path.isfile(posix_candidate) and os.access(posix_candidate, os.X_OK):
        return posix_candidate
    return None


def _is_conversation_not_found(text: str, err: str) -> bool:
    combined = f"{text} {err}".lower()
    return "conversation" in combined and "not found" in combined


def parse_agy_json(raw: str, *, strict: bool = False) -> AgentResult:
    """Parse ``agy -p --output-format json`` or ``stream-json`` (NDJSON) output.

    Single-shot ``json`` emits one object with ``conversation_id``, ``status``,
    and ``response``. ``stream-json`` emits ``init`` / ``step_update`` /
    ``result`` lines; the final ``result`` line carries the concluding reply.
    When ``strict=True``, unparseable non-JSON stdout is treated as an error
    rather than returned as a successful assistant reply.
    """
    s = (raw or "").strip()
    if not s:
        return AgentResult(text="")

    # 1. Try single JSON object first (--output-format json).
    try:
        obj = json.loads(s)
    except (json.JSONDecodeError, RecursionError):
        obj = None
    if isinstance(obj, dict):
        return _result_from_obj(obj, fallback=s)

    # 2. Otherwise parse NDJSON events (--output-format stream-json).
    conv_id = ""
    status = "done"
    result_text = ""
    step_texts: list[str] = []
    errors: list[str] = []
    saw_json = False

    for line in s.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            evt = json.loads(line)
        except (json.JSONDecodeError, RecursionError):
            continue
        if not isinstance(evt, dict):
            continue
        saw_json = True
        cid = evt.get("conversation_id") or evt.get("conversationId")
        if isinstance(cid, str) and cid.strip():
            conv_id = cid.strip()
        etype = str(evt.get("type") or evt.get("event") or "").lower()
        if etype == "result":
            parsed = _result_from_obj(evt, fallback="")
            if parsed.text:
                result_text = parsed.text
            if parsed.status:
                status = parsed.status
            if parsed.conversation_id:
                conv_id = parsed.conversation_id
        elif etype == "error":
            errors.append(str(evt.get("error") or evt.get("message") or evt))
        else:
            chunk = evt.get("response") or evt.get("text")
            if isinstance(chunk, str) and chunk:
                step_texts.append(chunk)

    if result_text:
        return AgentResult(text=result_text, conversation_id=conv_id, status=status)
    if step_texts:
        return AgentResult(
            text="".join(step_texts).strip(), conversation_id=conv_id, status=status
        )
    if errors:
        return AgentResult(
            text=f"Antigravity error: {'; '.join(errors)}",
            conversation_id=conv_id,
            status="error",
        )
    if saw_json:
        return AgentResult(text="", conversation_id=conv_id, status=status)
    if strict:
        return AgentResult(
            text=f"Antigravity protocol error: non-JSON output: {s[:240]}",
            status="error",
        )
    return AgentResult(text=s)


def _result_from_obj(obj: dict[str, Any], *, fallback: str) -> AgentResult:
    conv_id = str(obj.get("conversation_id") or obj.get("conversationId") or "").strip()
    raw_status = str(obj.get("status") or "").strip().upper()
    is_error = bool(obj.get("is_error")) or raw_status not in _SUCCESS_STATUSES
    status = "error" if is_error else "done"

    resp = obj.get("response")
    if not isinstance(resp, str) or not resp.strip():
        structured = obj.get("structured_output")
        if structured is not None:
            resp = json.dumps(structured)
        elif isinstance(obj.get("result"), str) and obj["result"].strip():
            resp = obj["result"]
        elif is_error:
            err = obj.get("error") or obj.get("message") or f"status={raw_status or 'ERROR'}"
            resp = f"Antigravity error: {err}"
        else:
            resp = fallback
    return AgentResult(
        text=(resp or "").strip(),
        conversation_id=conv_id,
        status=status,
        raw=obj,
    )


class AntigravityAdapter:
    """Runs Antigravity via local ``agy -p`` or a remote ``antigravity-service`` container."""

    name: AgentBackend = "antigravity"

    def __init__(
        self,
        cwd: str | None = None,
        timeout_s: float = 120.0,
        model: str = "",
        output_format: OutputFormat = "json",
        service_url: str = "",
        service_token: str = "",
        on_spawn: Any = None,
        on_exit: Any = None,
    ):
        self.cwd = cwd or None
        self.timeout_s = timeout_s
        self.model = model
        self.output_format: OutputFormat = output_format
        self.service_url = (service_url or "").strip().rstrip("/")
        self.service_token = (service_token or "").strip()
        self._on_spawn = on_spawn
        self._on_exit = on_exit
        self.conversation_id = ""
        self.last_result: AgentResult | None = None

    def reset_session(self) -> None:
        self.conversation_id = ""
        self.last_result = None

    def connection_status(self) -> dict[str, Any]:
        if self.service_url:
            return {
                "cli_available": False,
                "active_path": "remote_service",
                "service_url": self.service_url,
                "output_format": self.output_format,
                "conversation_id": self.conversation_id,
            }
        exe = resolve_agy_executable()
        return {
            "cli_available": exe is not None,
            "active_path": "agy_cli" if exe is not None else "offline",
            "output_format": self.output_format,
            "conversation_id": self.conversation_id,
        }

    def _build_cmd(self, exe: str, prompt: str, conv_id: str) -> list[str]:
        cmd = [exe, "-p", prompt, "--output-format", self.output_format]
        if self.model:
            cmd.extend(["--model", self.model])
        if conv_id:
            cmd.extend(["--conversation", conv_id])
        return cmd

    async def _ask_remote(self, prompt: str) -> str:
        import httpx

        url = f"{self.service_url}/ask"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.service_token:
            headers["X-Bridge-Token"] = self.service_token
        payload = {
            "prompt": prompt,
            "model": self.model,
            "conversation_id": self.conversation_id,
            "output_format": self.output_format,
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s + 15.0) as client:
                resp = await client.post(url, json=payload, headers=headers)
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            raise AgentUnavailableError(
                f"Antigravity service unreachable at {self.service_url}: {e}"
            ) from e
        except httpx.TimeoutException as e:
            raise RuntimeError(
                f"Antigravity service timed out after {self.timeout_s:.0f}s"
            ) from e

        try:
            data = resp.json()
        except ValueError:
            data = {}
        if resp.status_code in (429, 503):
            default_msg = (
                "Antigravity service is busy right now."
                if resp.status_code == 429
                else "Antigravity service reported CLI unavailable."
            )
            raise AgentUnavailableError(str(data.get("error") or default_msg))
        if resp.status_code >= 400 or not data.get("ok", True):
            raise RuntimeError(
                str(data.get("error") or f"Antigravity service HTTP {resp.status_code}")
            )
        conv_id = str(data.get("conversation_id") or "").strip()
        text = str(data.get("text") or "").strip()
        status = str(data.get("status") or "done")
        self.last_result = AgentResult(
            text=text, conversation_id=conv_id, status=status, raw=data
        )
        if conv_id:
            self.conversation_id = conv_id
        return text or "Antigravity returned an empty response."

    async def ask(self, prompt: str) -> str:
        prompt = validate_prompt(prompt)
        if self.service_url:
            return await self._ask_remote(prompt)
        exe = resolve_agy_executable()
        if exe is None:
            raise AgentUnavailableError(
                "Antigravity CLI (`agy`) is not installed or not on PATH."
            )
        strict_json = self.output_format == "json"
        tried_conv_id = self.conversation_id
        run_kwargs: dict[str, Any] = {"cwd": self.cwd, "timeout_s": self.timeout_s}
        if self._on_spawn is not None:
            run_kwargs["on_spawn"] = self._on_spawn
        if self._on_exit is not None:
            run_kwargs["on_exit"] = self._on_exit
        rc, out, err = await run_cli(
            self._build_cmd(exe, prompt, tried_conv_id),
            **run_kwargs,
        )
        parsed = parse_agy_json(out, strict=strict_json)

        # Self-heal stale/desktop conversation UUIDs that aren't in agy's CLI store.
        if (
            tried_conv_id
            and (parsed.status == "error" or rc != 0)
            and _is_conversation_not_found(parsed.text or out, err)
        ):
            self.conversation_id = ""
            rc, out, err = await run_cli(
                self._build_cmd(exe, prompt, ""),
                **run_kwargs,
            )
            parsed = parse_agy_json(out, strict=strict_json)

        self.last_result = parsed
        if parsed.conversation_id:
            self.conversation_id = parsed.conversation_id
        if rc != 0:
            detail = (
                parsed.text
                if parsed.status == "error" and parsed.text
                else (err.strip() or out.strip() or f"exit {rc}")[:240]
            )
            raise RuntimeError(f"Antigravity CLI failed (exit {rc}): {detail}")
        if parsed.status == "error":
            raise RuntimeError(parsed.text or (err.strip() or "Antigravity CLI error."))
        return parsed.text or (err.strip() or "Antigravity returned an empty response.")
