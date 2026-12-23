"""Semantic overlapping chunker for long unstructured documents."""

from __future__ import annotations

import re
from typing import List

from core.models import DocumentChunk

HEADING_RE = re.compile(
    r"^(?:#{1,4}\s+.+|(?:Section|SECTION|Article|ARTICLE|Clause|CLAUSE|Appendix|APPENDIX)\s+[\dA-Z].*|\d+\.\s+[A-Z][^\n]{2,80}|[A-Z][A-Z0-9 /&\-]{4,60}:?)$"
)
SPEAKER_RE = re.compile(r"^([A-Z][a-zA-Z .'-]{1,40}(?:\([^)]{1,35}\))?):\s+")


def count_words(text: str) -> int:
    return len(re.findall(r"\S+", text))


def _split_into_atomic_blocks(text: str) -> List[str]:
    """Split text along blank lines while preserving speaker turns and headings."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    raw_paragraphs = re.split(r"\n\s*\n+", normalized)
    blocks: List[str] = []
    for para in raw_paragraphs:
        lines = [line.rstrip() for line in para.split("\n") if line.strip()]
        if not lines:
            continue
        # If multiple speaker turns share a single block without blank lines, split them.
        if len(lines) > 1 and sum(1 for ln in lines if SPEAKER_RE.match(ln)) >= 2:
            current: List[str] = []
            for ln in lines:
                if SPEAKER_RE.match(ln) and current:
                    blocks.append("\n".join(current))
                    current = [ln]
                else:
                    current.append(ln)
            if current:
                blocks.append("\n".join(current))
        else:
            blocks.append("\n".join(lines))
    return blocks


def _extract_section_hint(block: str, previous_hint: str) -> str:
    first_line = block.split("\n", 1)[0].strip()
    if HEADING_RE.match(first_line) and len(first_line) <= 80:
        return first_line.lstrip("# ").rstrip(":").strip()
    return previous_hint


def _split_oversized_block(block: str, max_words: int) -> List[str]:
    """Fallback sentence-boundary split when a single paragraph exceeds max_words."""
    sentences = re.split(r"(?<=[.!?])\s+", block)
    out: List[str] = []
    buf: List[str] = []
    buf_words = 0
    for sent in sentences:
        sw = count_words(sent)
        if sw > max_words:
            # Hard word slice as last resort.
            words = sent.split()
            for i in range(0, len(words), max_words):
                if buf:
                    out.append(" ".join(buf))
                    buf, buf_words = [], 0
                out.append(" ".join(words[i : i + max_words]))
            continue
        if buf and buf_words + sw > max_words:
            out.append(" ".join(buf))
            buf = [sent]
            buf_words = sw
        else:
            buf.append(sent)
            buf_words += sw
    if buf:
        out.append(" ".join(buf))
    return out


def chunk_document(
    text: str,
    chunk_size_words: int = 350,
    overlap_words: int = 60,
) -> List[DocumentChunk]:
    """Split a document into overlapping semantic chunks preserving section context."""
    if chunk_size_words < 80:
        raise ValueError("chunk_size_words must be at least 80")
    overlap_words = max(0, min(overlap_words, chunk_size_words // 2))

    raw_blocks = _split_into_atomic_blocks(text)
    if not raw_blocks:
        return []

    blocks: List[str] = []
    for blk in raw_blocks:
        if count_words(blk) > chunk_size_words:
            blocks.extend(_split_oversized_block(blk, chunk_size_words))
        else:
            blocks.append(blk)

    chunks: List[DocumentChunk] = []
    current_blocks: List[str] = []
    current_words = 0
    current_start = 0
    cursor_word = 0
    section_hint = "Introduction"

    for blk in blocks:
        blk_words = count_words(blk)
        new_hint = _extract_section_hint(blk, section_hint)

        # Flush chunk if adding this block exceeds budget.
        if current_blocks and current_words + blk_words > chunk_size_words:
            chunk_text = "\n\n".join(current_blocks).strip()
            chunk_wc = count_words(chunk_text)
            chunks.append(
                DocumentChunk(
                    chunk_id=len(chunks) + 1,
                    start_word=current_start,
                    end_word=current_start + chunk_wc,
                    word_count=chunk_wc,
                    section_hint=section_hint,
                    text=chunk_text,
                )
            )

            # Build overlap tail from the end of current_blocks.
            overlap_blocks: List[str] = []
            ov_words = 0
            for prev_blk in reversed(current_blocks):
                pw = count_words(prev_blk)
                if ov_words + pw > overlap_words and overlap_blocks:
                    break
                if ov_words >= overlap_words:
                    break
                overlap_blocks.insert(0, prev_blk)
                ov_words += pw

            current_blocks = overlap_blocks
            current_words = ov_words
            current_start = max(0, cursor_word - ov_words)

        section_hint = new_hint
        current_blocks.append(blk)
        current_words += blk_words
        cursor_word += blk_words

    if current_blocks:
        chunk_text = "\n\n".join(current_blocks).strip()
        chunk_wc = count_words(chunk_text)
        chunks.append(
            DocumentChunk(
                chunk_id=len(chunks) + 1,
                start_word=current_start,
                end_word=current_start + chunk_wc,
                word_count=chunk_wc,
                section_hint=section_hint,
                text=chunk_text,
            )
        )

    return chunks
