"""Paragraph and sentence-boundary chunker for multilingual English/Hindi/Hinglish YouTube scripts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List


@dataclass
class ScriptChunk:
    """Represents one synthesis unit mapped back to its paragraph and sentence position."""

    paragraph_idx: int
    chunk_idx: int
    text: str
    is_paragraph_end: bool


# Split on English/Devanagari sentence terminators while keeping punctuation attached.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;:\-—])\s+")


def split_paragraphs(script: str) -> List[str]:
    """Split a long-form script into clean non-empty paragraphs."""
    normalized = script.replace("\r\n", "\n").strip()
    if not normalized:
        return []
    blocks = re.split(r"\n\s*\n+", normalized)
    paragraphs: List[str] = []
    for block in blocks:
        # Collapse single line breaks inside the same paragraph into spaces.
        cleaned = re.sub(r"\s*\n\s*", " ", block).strip()
        if cleaned:
            paragraphs.append(cleaned)
    return paragraphs


def _split_long_sentence(sentence: str, max_chars: int) -> List[str]:
    """Break overly long sentences at clause boundaries or word boundaries."""
    if len(sentence) <= max_chars:
        return [sentence]

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
    chunks: List[str] = []
    current = ""
    for clause in clauses:
        if len(clause) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            # Last resort: word-level wrap so no chunk ever exceeds max_chars.
            words = clause.split()
            buf = ""
            for w in words:
                candidate = f"{buf} {w}".strip() if buf else w
                if len(candidate) <= max_chars:
                    buf = candidate
                else:
                    if buf:
                        chunks.append(buf)
                    buf = w
            if buf:
                chunks.append(buf)
        else:
            candidate = f"{current} {clause}".strip() if current else clause
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = clause
    if current:
        chunks.append(current)
    return chunks


def chunk_script(
    script: str,
    target_chars: int = 180,
    max_chars: int = 260,
) -> List[ScriptChunk]:
    """Segment a long-form script into paragraph-tagged, sentence-aligned synthesis chunks."""
    paragraphs = split_paragraphs(script)
    all_chunks: List[ScriptChunk] = []

    for p_idx, para in enumerate(paragraphs):
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
        expanded: List[str] = []
        for sent in sentences:
            expanded.extend(_split_long_sentence(sent, max_chars=max_chars))

        # Pack consecutive short sentences up to target_chars for smoother prosody.
        packed: List[str] = []
        buf = ""
        for piece in expanded:
            candidate = f"{buf} {piece}".strip() if buf else piece
            if buf and len(candidate) > target_chars:
                packed.append(buf)
                buf = piece
            else:
                buf = candidate
        if buf:
            packed.append(buf)

        for c_idx, text in enumerate(packed):
            all_chunks.append(
                ScriptChunk(
                    paragraph_idx=p_idx,
                    chunk_idx=c_idx,
                    text=text,
                    is_paragraph_end=(c_idx == len(packed) - 1),
                )
            )
    return all_chunks
