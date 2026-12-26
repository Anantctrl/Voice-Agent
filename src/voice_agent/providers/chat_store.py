"""Persistent chat store for resuming, listing, and deleting voice chats."""
from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def default_chat_store_path() -> Path:
    """Store chats outside the repo so saved transcripts are never committed."""
    return Path.home() / ".voice_agent" / "chats.json"


def make_chat_id() -> str:
    return uuid.uuid4().hex[:8]


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class SavedChat:
    """Serializable snapshot of a voice chat session across backends."""

    chat_id: str
    title: str
    backend: str = "groq"
    model: str = ""
    external_session_id: str = ""
    groq_history: list[dict[str, str]] = field(default_factory=list)
    updated_at: str = field(default_factory=_now_iso)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SavedChat:
        history_raw = data.get("groq_history")
        history: list[dict[str, str]] = []
        if isinstance(history_raw, list):
            for item in history_raw:
                if (
                    isinstance(item, dict)
                    and isinstance(item.get("role"), str)
                    and isinstance(item.get("content"), str)
                ):
                    history.append({"role": item["role"], "content": item["content"]})
        return cls(
            chat_id=str(data.get("chat_id") or make_chat_id()),
            title=str(data.get("title") or "Untitled chat"),
            backend=str(data.get("backend") or "groq"),
            model=str(data.get("model") or ""),
            external_session_id=str(data.get("external_session_id") or ""),
            groq_history=history,
            updated_at=str(data.get("updated_at") or _now_iso()),
        )


_MATCH_STOPWORDS = frozenset({
    "a", "an", "the", "in", "on", "of", "to", "for", "my", "our", "this", "that",
    "me", "i", "is", "it", "be", "and", "or", "with", "from", "into", "about",
    "chat", "conversation", "talk", "voice", "please", "now", "again", "back",
    "continue", "resume", "select", "choose", "pick", "open", "switch", "previous",
    "last", "old", "saved", "recent", "one",
})


def _query_tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return [w for w in words if w not in _MATCH_STOPWORDS]


def fuzzy_match_title(query: str, items: list[tuple[str, str]]) -> str | None:
    """Return the best matching ``item_id`` from ``[(item_id, title), ...]``.

    Matches exact ID prefix first, then substring, then content-word overlap so
    spoken queries like ``"voice agent code review about test"`` cleanly match
    ``"Voice Agent Code Review"``.
    """
    q = (query or "").strip().lower()
    if not q or not items:
        return None
    for item_id, _title in items:
        if item_id.lower().startswith(q):
            return item_id
    for item_id, title in items:
        if q in title.lower():
            return item_id
    q_toks = _query_tokens(q)
    if not q_toks:
        return None
    q_set = set(q_toks)
    best_id: str | None = None
    best_score = 0.0
    best_hits = 0
    for item_id, title in items:
        t_set = set(_query_tokens(title))
        if not t_set:
            continue
        hits = len(q_set & t_set)
        if hits == 0:
            continue
        # Score against both query and title so extra spoken tail words
        # ("...about test") don't kill a strong match to a concise title.
        title_cov = hits / len(t_set)
        query_cov = hits / len(q_set)
        score = max(title_cov, query_cov)
        if (hits >= 2 or title_cov >= 0.5) and (
            score > best_score or (score == best_score and hits > best_hits)
        ):
            best_score = score
            best_hits = hits
            best_id = item_id
    return best_id


def derive_chat_title(text: str, max_len: int = 48) -> str:
    clean = " ".join((text or "").strip().split())
    if not clean:
        return "Untitled chat"
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 3].rstrip() + "..."


class VoiceChatStore:
    """JSON-backed (or in-memory when ``path=None``) store of saved voice chats."""

    def __init__(self, path: str | Path | None = None, *, max_chats: int = 50):
        self.path: Path | None = Path(path) if path else None
        self.max_chats = max(1, int(max_chats))
        self._chats: dict[str, SavedChat] = {}
        if self.path is not None:
            self.load()

    def load(self) -> None:
        if self.path is None or not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        items = raw.get("chats") if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            return
        self._chats.clear()
        for entry in items:
            if isinstance(entry, dict):
                chat = SavedChat.from_dict(entry)
                self._chats[chat.chat_id] = chat

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"chats": [asdict(c) for c in self.list_recent(limit=self.max_chats)]}
        data = json.dumps(payload, indent=2, ensure_ascii=False)
        fd, tmp_name = tempfile.mkstemp(dir=str(self.path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(data)
            os.replace(tmp_name, self.path)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise

    def upsert(self, chat: SavedChat) -> SavedChat:
        chat.updated_at = _now_iso()
        self._chats[chat.chat_id] = chat
        # Enforce bounded chat count (drop oldest updated).
        if len(self._chats) > self.max_chats:
            ordered = sorted(self._chats.values(), key=lambda c: c.updated_at, reverse=True)
            self._chats = {c.chat_id: c for c in ordered[: self.max_chats]}
        self.save()
        return chat

    def get(self, chat_id: str) -> SavedChat | None:
        return self._chats.get(chat_id)

    def list_recent(self, limit: int = 10) -> list[SavedChat]:
        ordered = sorted(self._chats.values(), key=lambda c: c.updated_at, reverse=True)
        return ordered[: max(0, limit)]

    def latest(self, *, exclude_id: str | None = None) -> SavedChat | None:
        for chat in self.list_recent(limit=self.max_chats):
            if exclude_id and chat.chat_id == exclude_id:
                continue
            return chat
        return None

    def find_by_query(self, query: str) -> SavedChat | None:
        q = (query or "").strip().lower()
        if not q:
            return None
        recent = self.list_recent(limit=self.max_chats)
        matched_id = fuzzy_match_title(q, [(c.chat_id, c.title) for c in recent])
        if matched_id is not None:
            return self._chats.get(matched_id)
        for chat in recent:
            if q in chat.backend.lower():
                return chat
        return None

    def delete(self, chat_id: str) -> SavedChat | None:
        removed = self._chats.pop(chat_id, None)
        if removed is not None:
            self.save()
        return removed

    def delete_all(self) -> list[SavedChat]:
        removed = list(self._chats.values())
        self._chats.clear()
        self.save()
        return removed
