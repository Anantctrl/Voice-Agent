"""2-Tier Adaptive Clause Chunker (Component 5) — the sub-400 ms TTFA secret.

Tier 1 (first chunk fast-path): emit as soon as 4-6 words OR any clause
punctuation (,, ;, :, -, —) is seen. This gets the first phrase to TTS
within ~120 ms of LLM start instead of waiting for a full sentence.
Tier 2 (subsequent): wait for full sentence terminators (., !, ?, newline)
to preserve natural prosody.
"""
from __future__ import annotations

import re


class AdaptiveClauseChunker:
    CLAUSE_PUNCTUATION = (",", ";", ":", "-", "—")
    SENTENCE_PUNCTUATION = (".", "!", "?", "\n")
    FIRST_CHUNK_WORDS = 5
    FIRST_CHUNK_MIN_WORDS_WITH_CLAUSE = 2
    _ABBREVIATIONS = frozenset({
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "etc", "st",
        "eg", "ie", "e.g", "i.e", "u.s", "u.k", "no", "fig", "approx",
    })
    _CLAUSE_RE = re.compile(r"[,;:—]|(?<=\s)-(?=\s)")
    _SENTENCE_RE = re.compile(r"(?:\n|(?<!\d)(?:[.!?]+)(?=\s|$))")

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.is_first_chunk = True
        self.buffer = ""

    def _is_abbreviation(self, text_before_punct: str) -> bool:
        stripped = text_before_punct.rstrip()
        if not stripped:
            return True
        last_tok = stripped.split()[-1].lower().strip("\"'([{")
        return last_tok in self._ABBREVIATIONS

    def _find_sentence_end(self, buf: str) -> int | None:
        """Return slice end index of the first real sentence boundary, or None."""
        for m in self._SENTENCE_RE.finditer(buf):
            tok = m.group(0)
            if tok == "\n":
                return m.end()
            # Keep decimals like "3.14" and abbreviations like "e.g." intact.
            if tok.startswith(".") and tok == ".":
                before = buf[:m.start()]
                if self._is_abbreviation(before):
                    continue
            return m.end()
        return None

    def push(self, token: str) -> list[str]:
        self.buffer += token
        chunks: list[str] = []
        if self.is_first_chunk:
            words = self.buffer.strip().split()
            sent_end = self._find_sentence_end(self.buffer)
            has_clause = bool(self._CLAUSE_RE.search(self.buffer)) or sent_end is not None
            if (has_clause and len(words) >= self.FIRST_CHUNK_MIN_WORDS_WITH_CLAUSE) or \
               len(words) >= self.FIRST_CHUNK_WORDS:
                if sent_end is not None:
                    text = self.buffer[:sent_end].strip()
                    self.buffer = self.buffer[sent_end:].lstrip()
                else:
                    text = self.buffer.strip()
                    self.buffer = ""
                if text:
                    chunks.append(text)
                self.is_first_chunk = False
                if not self.buffer:
                    return chunks
        while True:
            sent_end = self._find_sentence_end(self.buffer)
            if sent_end is None:
                break
            text = self.buffer[:sent_end].strip()
            self.buffer = self.buffer[sent_end:].lstrip()
            if text:
                chunks.append(text)
        return chunks

    def flush(self) -> list[str]:
        rem = self.buffer.strip()
        self.buffer = ""
        self.is_first_chunk = False
        return [rem] if rem else []
