"""Structure-aware chunking.

- Sections (heading-delimited) are never merged across pages, so every chunk has a single page citation.
- Adjacent small sections on the same page are packed together up to `chunk_tokens`.
- Tables are kept intact; an oversized table is split by rows with the header repeated.
- Long prose sections are split on block boundaries with a token-based overlap.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from src.citations import page_citation, sheet_citation
from src.ingestion.parsers import Block

_MD_SEP = re.compile(r"\|?(\s*:?-+:?\s*\|)+\s*")


def approx_tokens(text: str) -> int:
    # ~1.3 BPE tokens per whitespace word for English prose; good enough for budget decisions on CPU
    return int(len(text.split()) * 1.3) + 1


@dataclass
class Chunk:
    text: str
    source_file: str
    allowed_roles: list[str]
    citation: str
    section_title: str
    page_number: int | None = None
    sheet_name: str | None = None
    row_range: str | None = None
    doc_title: str = ""
    chunk_index: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def embed_text(self) -> str:
        """Text sent to the embedders: contextual header + body (improves recall of short sections)."""
        head = f"{self.doc_title or self.source_file} — {self.section_title}".strip(" —")
        return f"{head}\n{self.text}"

    @property
    def content_hash(self) -> str:
        return hashlib.sha1(self.text.encode("utf-8")).hexdigest()[:16]

    def payload(self) -> dict:
        return {
            "text": self.text,
            "source_file": self.source_file,
            "allowed_roles": list(self.allowed_roles),
            "citation": self.citation,
            "section_title": self.section_title,
            "page_number": self.page_number,
            "sheet_name": self.sheet_name,
            "row_range": self.row_range,
            "doc_title": self.doc_title,
            "chunk_index": self.chunk_index,
            **self.extra,
        }


def _split_table(block: Block, max_tokens: int) -> list[str]:
    lines = block.text.splitlines()
    # keep caption + markdown header rows on every part
    sep = next((i for i, ln in enumerate(lines) if _MD_SEP.fullmatch(ln.strip())), None)
    head_n = sep + 1 if sep is not None else 1
    head, rows = lines[:head_n], lines[head_n:]
    parts, cur = [], []
    for r in rows:
        if cur and approx_tokens("\n".join(head + cur + [r])) > max_tokens:
            parts.append("\n".join(head + cur))
            cur = []
        cur.append(r)
    if cur or not parts:
        parts.append("\n".join(head + cur))
    return parts


def _units(blocks: list[Block], max_tokens: int) -> list[str]:
    out: list[str] = []
    for b in blocks:
        if b.kind == "table" and approx_tokens(b.text) > max_tokens:
            out.extend(_split_table(b, max_tokens))
        elif approx_tokens(b.text) > max_tokens:
            words = b.text.split()
            step = int(max_tokens / 1.3)
            out.extend(" ".join(words[i:i + step]) for i in range(0, len(words), step))
        else:
            out.append(b.text)
    return out


def _pack(units: list[str], max_tokens: int, overlap_tokens: int) -> list[str]:
    chunks: list[str] = []
    cur: list[str] = []
    for u in units:
        if cur and approx_tokens("\n".join(cur + [u])) > max_tokens:
            chunks.append("\n".join(cur))
            # carry trailing units as overlap (never a whole table)
            tail: list[str] = []
            for prev in reversed(cur):
                if approx_tokens("\n".join([prev] + tail)) > overlap_tokens or prev.startswith(("|", "Sheet ")):
                    break
                tail.insert(0, prev)
            cur = tail
        cur.append(u)
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def chunk_blocks(blocks: list[Block], *, source_file: str, allowed_roles: list[str], doc_title: str = "",
                 chunk_tokens: int = 450, overlap_tokens: int = 80) -> list[Chunk]:
    # 1) group into sections keyed by (page/sheet, section heading)
    sections: list[tuple[tuple, str, list[Block]]] = []
    for b in blocks:
        loc = (b.page_number, b.sheet_name, b.row_range if b.sheet_name else None)
        if b.kind == "heading" or not sections or sections[-1][0] != loc or sections[-1][1] != b.section_title:
            sections.append((loc, b.section_title, []))
        sections[-1][2].append(b)

    # 2) pack small adjacent sections on the same page (never sheets: one row-range per chunk)
    groups: list[tuple[tuple, list[str], list[Block]]] = []
    for loc, title, bl in sections:
        size = approx_tokens("\n".join(x.text for x in bl))
        if (groups and loc[1] is None and groups[-1][0] == loc
                and approx_tokens("\n".join(x.text for x in groups[-1][2])) + size <= chunk_tokens):
            if title and title not in groups[-1][1]:
                groups[-1][1].append(title)
            groups[-1][2].extend(bl)
        else:
            groups.append((loc, [title] if title else [], list(bl)))

    # 3) emit chunks
    chunks: list[Chunk] = []
    for (page, sheet, row_range), titles, bl in groups:
        if all(x.kind == "heading" for x in bl):
            continue  # dangling heading with no body on this page
        texts = _pack(_units(bl, chunk_tokens), chunk_tokens, overlap_tokens)
        citation = sheet_citation(source_file, sheet) if sheet else page_citation(source_file, page)
        for t in texts:
            chunks.append(Chunk(text=t, source_file=source_file, allowed_roles=allowed_roles, citation=citation,
                                section_title=" / ".join(titles), page_number=page, sheet_name=sheet,
                                row_range=row_range, doc_title=doc_title, chunk_index=len(chunks)))
    return chunks
