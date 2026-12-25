"""Official Antigravity Stop hook sender for Voice-Agent (zero dependencies).

Configured in ``hooks.json`` under the ``Stop`` lifecycle event. When an
Antigravity turn finishes, Antigravity sends JSON on stdin with
``conversationId``, ``lastUserInput``, ``terminationReason``, ``error``, and
``transcriptPath``. This script extracts the finished turn's assistant reply
from ``transcriptPath`` (expanding ``truncated_fields`` from sibling
``transcript_full.jsonl`` when needed) and POSTs it to Voice-Agent's local
loopback receiver.

Always returns ``{"decision": "allow"}`` and exits cleanly within ~1s even
when Voice-Agent is not running, so Antigravity is never blocked or slowed.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

TOKEN_HEADER = "X-Voice-Agent-Token"


def _endpoint_path() -> Path:
    override = os.environ.get("VOICE_AGENT_HOOK_ENDPOINT", "").strip()
    if override:
        return Path(override)
    return Path.home() / ".voice_agent" / "hook_endpoint.json"


def _load_full_content(transcript_path: Path, step_index: int) -> str | None:
    full_path = transcript_path.with_name("transcript_full.jsonl")
    if not full_path.is_file():
        return None
    try:
        with full_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict) and obj.get("step_index") == step_index:
                    content = obj.get("content")
                    if isinstance(content, str) and content.strip():
                        return content.strip()
    except OSError:
        return None
    return None


def _is_user_entry(obj: dict[str, Any]) -> bool:
    t = str(obj.get("type") or "").upper()
    role = str(obj.get("role") or "").lower()
    return t == "USER_INPUT" or role == "user"


def _is_assistant_entry(obj: dict[str, Any]) -> bool:
    t = str(obj.get("type") or "").upper()
    role = str(obj.get("role") or "").lower()
    return t == "PLANNER_RESPONSE" or role == "assistant"


def extract_latest_reply(transcript_path: str | Path) -> tuple[str, int | None]:
    """Return ``(assistant_text, step_index)`` for the latest finished turn."""
    path = Path(transcript_path)
    if not path.is_file():
        return "", None
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "", None

    for raw_line in reversed(lines):
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            obj = json.loads(raw_line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        # Never leak an earlier turn's answer if this turn produced no text.
        if _is_user_entry(obj):
            return "", None
        if not _is_assistant_entry(obj):
            continue
        content = obj.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        raw_step = obj.get("step_index")
        step_index = int(raw_step) if isinstance(raw_step, int) else None
        truncated = obj.get("truncated_fields")
        if (
            step_index is not None
            and isinstance(truncated, list)
            and "content" in truncated
        ):
            full_text = _load_full_content(path, step_index)
            if full_text:
                return full_text, step_index
        return content.strip(), step_index
    return "", None


def _allow_and_exit() -> int:
    sys.stdout.write('{"decision": "allow"}\n')
    sys.stdout.flush()
    return 0


def main() -> int:
    try:
        ep_path = _endpoint_path()
        if not ep_path.is_file():
            return _allow_and_exit()
        endpoint = json.loads(ep_path.read_text(encoding="utf-8"))
        if not isinstance(endpoint, dict):
            return _allow_and_exit()
        url = str(endpoint.get("url") or "").strip()
        token = str(endpoint.get("token") or "").strip()
        if not url or not token:
            return _allow_and_exit()

        raw_in = sys.stdin.read()
        hook_data = json.loads(raw_in) if raw_in.strip() else {}
        if not isinstance(hook_data, dict):
            return _allow_and_exit()

        transcript_path = str(hook_data.get("transcriptPath") or "").strip()
        text, step_index = (
            extract_latest_reply(transcript_path) if transcript_path else ("", None)
        )
        error = str(hook_data.get("error") or "").strip()
        if not text and not error:
            return _allow_and_exit()

        payload = {
            "conversationId": str(hook_data.get("conversationId") or ""),
            "text": text,
            "prompt": str(hook_data.get("lastUserInput") or ""),
            "model": str(hook_data.get("modelName") or ""),
            "terminationReason": str(hook_data.get("terminationReason") or ""),
            "error": error,
            "stepIndex": step_index,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                TOKEN_HEADER: token,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=1.0):
            pass
    except (OSError, ValueError, urllib.error.URLError):
        pass
    except Exception:
        pass
    return _allow_and_exit()


if __name__ == "__main__":
    raise SystemExit(main())
