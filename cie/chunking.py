"""Clause-aware chunking.

Contracts are split at section headings ("12.3 Termination", "ARTICLE IV",
"Section 5."), including headings that appear inline when the source text has
lost its line breaks (common in SEC filings and PDF exports). Long sections are
split on sentence boundaries; short ones are merged forward. Every chunk keeps
character offsets into the parsed text so citations can point at exact spans.
"""

import re
from dataclasses import dataclass

from .parsing import ParsedDocument

_NUM = r"\d{1,2}(?:\.\d{1,2}){0,3}\.?"
_WORD = r"(?:ARTICLE|Article|SECTION|Section|Clause|CLAUSE|Schedule|SCHEDULE|Exhibit|EXHIBIT)"
_ROMAN = r"[IVXLC]{1,6}"
_LINE_HEADING = re.compile(
    rf"(?m)^[ \t]*(?:{_WORD}\s+(?:{_NUM}|{_ROMAN})[.:]?|{_NUM}|\([a-z]\)|[A-Z][A-Z \-&,]{{4,60}}$)(?=\s)"
)
_INLINE_HEADING = re.compile(
    rf"(?<=[.;:!?\"\u201d)]\s)(?:{_WORD}\s+(?:{_NUM}|{_ROMAN})[.:]?|{_NUM})\s+(?=[A-Z\"\u201c])"
)
_SENTENCE_END = re.compile(r"(?<=[.;:!?])\s+(?=[A-Z(\"\u201c\d])")


@dataclass
class Chunk:
    index: int
    text: str
    start: int
    end: int
    section: str
    page_start: int
    page_end: int


def _heading_label(text: str) -> str:
    first = text.strip().split("\n", 1)[0]
    m = re.match(r"(.{3,90}?)(?:[.:](?:\s|$)|$)", first)
    label = (m.group(1) if m else first[:90]).strip()
    words = label.split()
    return " ".join(words[:10]) + ("..." if len(words) > 10 else "")


def _top_number(section_text: str) -> str | None:
    m = re.match(r"(?:(?:ARTICLE|Article|SECTION|Section)\s+)?(\d{1,2})(?=[.\s])", section_text.lstrip())
    return m.group(1) if m else None


def _boundaries(text: str) -> list[int]:
    starts = {0}
    for m in _LINE_HEADING.finditer(text):
        if not m.group(0).strip().startswith("("):  # (a) sub-clauses stay with their parent
            starts.add(m.start() + len(m.group(0)) - len(m.group(0).lstrip()))
    for m in _INLINE_HEADING.finditer(text):
        num = re.match(r"\d+", m.group(0))
        if num and int(num.group(0)) > 80:  # "...on 2019 Payment" is not a heading
            continue
        starts.add(m.start())
    return sorted(starts)


def _sentence_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    spans, pos = [], start
    for m in _SENTENCE_END.finditer(text, start, end):
        spans.append((pos, m.start()))
        pos = m.end()
    spans.append((pos, end))
    return [s for s in spans if s[1] > s[0]]


def _split_long(text: str, start: int, end: int, max_chars: int, overlap: int):
    sentences = _sentence_spans(text, start, end)
    # Hard-wrap single sentences longer than max_chars (tables, run-on recitals).
    pieces: list[tuple[int, int]] = []
    for s, e in sentences:
        while e - s > max_chars:
            cut = text.rfind(" ", s, s + max_chars)
            cut = cut if cut > s + max_chars // 2 else s + max_chars
            pieces.append((s, cut))
            s = cut
        pieces.append((s, e))
    windows, i = [], 0
    while i < len(pieces):
        j, w_start = i, pieces[i][0]
        while j < len(pieces) and pieces[j][1] - w_start <= max_chars:
            j += 1
        j = max(j, i + 1)
        windows.append((w_start, pieces[j - 1][1]))
        if j >= len(pieces):
            break
        i = max(j - overlap, i + 1)
    return windows


def chunk_document(
    doc: ParsedDocument, max_chars: int = 1200, min_chars: int = 200, overlap_sentences: int = 1
) -> list[Chunk]:
    text = doc.text
    bounds = _boundaries(text) + [len(text)]
    sections: list[tuple[int, int]] = []
    for s, e in zip(bounds, bounds[1:]):
        if text[s:e].strip():
            sections.append((s, e))

    merged: list[tuple[int, int]] = []
    for s, e in sections:
        if (
            merged
            and (merged[-1][1] - merged[-1][0]) < min_chars
            and e - merged[-1][0] <= max_chars
            and _top_number(text[s:e]) in (None, _top_number(text[merged[-1][0] : merged[-1][1]]))
        ):
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    chunks: list[Chunk] = []
    parent: tuple[str, str] | None = None  # (top-level number, label)
    for s, e in merged:
        label = _heading_label(text[s:e])
        top = _top_number(text[s:e])
        if top and re.match(rf"{top}\.?\s", text[s:e].lstrip()):
            parent = (top, label)
        elif top and parent and parent[0] == top and not label.startswith(parent[1]):
            label = f"{parent[1]} > {label}"
        spans = [(s, e)] if e - s <= max_chars else _split_long(text, s, e, max_chars, overlap_sentences)
        for cs, ce in spans:
            raw = text[cs:ce]
            lead = len(raw) - len(raw.lstrip())
            body = raw.strip()
            if not body:
                continue
            cs += lead
            ce = cs + len(body)
            chunks.append(
                Chunk(
                    index=len(chunks),
                    text=body,
                    start=cs,
                    end=ce,
                    section=label,
                    page_start=doc.page_at(cs),
                    page_end=doc.page_at(max(cs, ce - 1)),
                )
            )
    return chunks
