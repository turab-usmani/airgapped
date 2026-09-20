"""Structure-preserving parsers for PDF, DOCX and XLSX.

Each parser yields `Block`s: a unit of text (paragraph, heading-delimited section or table) together with
location metadata (page / sheet + row range) and the nearest section heading. Docling is used for PDF/DOCX
when USE_DOCLING=true and it is installed; otherwise we fall back to fast pure-Python parsers.
"""
from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from src.config import get_settings

log = logging.getLogger(__name__)

HEADING_RE = re.compile(r"^(\d+(\.\d+)*\.?)\s+[A-Z][^\n]{1,80}$")


@dataclass
class Block:
    text: str
    kind: str = "text"  # text | table | heading
    page_number: int | None = None
    sheet_name: str | None = None
    row_range: str | None = None
    section_title: str = ""
    extra: dict = field(default_factory=dict)


def _is_heading(line: str) -> bool:
    line = line.strip()
    return bool(HEADING_RE.match(line)) and not line.endswith(".") and len(line.split()) <= 10


# ----------------------------------------------------------------------------- PDF
def _strip_repeating_lines(pages: list[list[str]]) -> list[list[str]]:
    """Remove running headers/footers: lines that recur (digits normalised) on most pages."""
    if len(pages) < 2:
        return [[ln for ln in p if not re.fullmatch(r"(page\s*)?\d+(\s*of\s*\d+)?", ln.strip(), re.I)] for p in pages]
    norm = lambda s: re.sub(r"\d+", "#", s.strip().lower())  # noqa: E731
    counts = Counter(n for p in pages for n in {norm(ln) for ln in p if ln.strip()})
    threshold = max(2, int(len(pages) * 0.6))
    repeated = {n for n, c in counts.items() if c >= threshold}
    return [[ln for ln in p if norm(ln) not in repeated] for p in pages]


def _unwrap(lines: list[str]) -> list[str]:
    """Re-join prose lines that pypdf split at the right margin (tables/short lines are left alone)."""
    if not lines:
        return lines
    width = max(len(ln) for ln in lines)
    out: list[str] = []
    prev_raw = ""
    for ln in lines:
        if out and not _is_heading(ln) and not _is_heading(prev_raw) and len(prev_raw) >= 0.8 * width \
                and not prev_raw.rstrip().endswith((".", ":", ";", "?", "!")):
            out[-1] = out[-1].rstrip() + " " + ln.strip()
        else:
            out.append(ln)
        prev_raw = ln
    return out


def _parse_pdf_pypdf(path: Path) -> list[Block]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [(pg.extract_text() or "").splitlines() for pg in reader.pages]
    pages = [_unwrap(p) for p in _strip_repeating_lines(pages)]
    blocks: list[Block] = []
    section = ""
    for page_no, lines in enumerate(pages, start=1):
        buf: list[str] = []

        def flush():
            if buf and " ".join(buf).strip():
                blocks.append(Block(text="\n".join(buf).strip(), page_number=page_no, section_title=section))
            buf.clear()

        for ln in lines:
            if not ln.strip():
                continue
            if _is_heading(ln):
                flush()
                section = ln.strip()
                blocks.append(Block(text=section, kind="heading", page_number=page_no, section_title=section))
            else:
                buf.append(ln.rstrip())
        flush()
    return blocks


def _parse_with_docling(path: Path) -> list[Block]:
    from docling.document_converter import DocumentConverter
    from docling_core.types.doc import SectionHeaderItem, TableItem, TextItem, TitleItem

    doc = DocumentConverter().convert(str(path)).document
    blocks: list[Block] = []
    section = ""
    for item, _level in doc.iterate_items():
        page = item.prov[0].page_no if getattr(item, "prov", None) else None
        if isinstance(item, (SectionHeaderItem, TitleItem)):
            section = item.text.strip()
            blocks.append(Block(text=section, kind="heading", page_number=page, section_title=section))
        elif isinstance(item, TableItem):
            md = item.export_to_markdown(doc=doc)
            if md.strip():
                blocks.append(Block(text=md, kind="table", page_number=page, section_title=section))
        elif isinstance(item, TextItem) and item.text.strip():
            blocks.append(Block(text=item.text.strip(), page_number=page, section_title=section))
    return blocks


def parse_pdf(path: Path) -> list[Block]:
    if get_settings().use_docling:
        try:
            return _parse_with_docling(path)
        except Exception as exc:  # docling missing or failed: degrade gracefully
            log.warning("docling failed on %s (%s); falling back to pypdf", path.name, exc)
    return _parse_pdf_pypdf(path)


# ----------------------------------------------------------------------------- DOCX
def _parse_docx_native(path: Path) -> list[Block]:
    import docx
    from docx.oxml.ns import qn

    d = docx.Document(str(path))
    blocks: list[Block] = []
    section, page = "", 1
    body = d.element.body
    for child in body.iterchildren():
        tag = child.tag.split("}")[-1]
        if tag == "p":
            # explicit page breaks advance the (estimated) page counter
            page += sum(1 for br in child.iter(qn("w:br")) if br.get(qn("w:type")) == "page")
            para = docx.text.paragraph.Paragraph(child, d)
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name or "").lower() if para.style is not None else ""
            if style.startswith("heading") or style == "title":
                section = text
                blocks.append(Block(text=text, kind="heading", page_number=page, section_title=section))
            else:
                blocks.append(Block(text=text, page_number=page, section_title=section))
        elif tag == "tbl":
            table = docx.table.Table(child, d)
            rows = [[c.text.strip().replace("|", "/") for c in r.cells] for r in table.rows]
            if rows:
                md = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
                md += ["| " + " | ".join(r) + " |" for r in rows[1:]]
                blocks.append(Block(text="\n".join(md), kind="table", page_number=page, section_title=section))
    return blocks


def parse_docx(path: Path) -> list[Block]:
    if get_settings().use_docling:
        try:
            return _parse_with_docling(path)
        except Exception as exc:
            log.warning("docling failed on %s (%s); falling back to python-docx", path.name, exc)
    return _parse_docx_native(path)


# ----------------------------------------------------------------------------- XLSX
def read_xlsx_sheets(path: Path):
    """Return {sheet_name: DataFrame} using the first non-empty row as header."""
    import pandas as pd

    frames = pd.read_excel(path, sheet_name=None, engine="openpyxl")
    out = {}
    for name, df in frames.items():
        df = df.dropna(how="all").dropna(axis=1, how="all")
        if df.empty:
            continue
        df.columns = [str(c).strip() for c in df.columns]
        out[name] = df.reset_index(drop=True)
    return out


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.2f}".rstrip("0").rstrip(".") if v != int(v) else f"{int(v)}"
    return str(v)


def parse_xlsx(path: Path, rows_per_block: int = 15) -> list[Block]:
    blocks: list[Block] = []
    for sheet, df in read_xlsx_sheets(path).items():
        header = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
        for start in range(0, len(df), rows_per_block):
            part = df.iloc[start:start + rows_per_block]
            lines = ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in part.itertuples(index=False)]
            # Excel row numbers: header is row 1, data starts at row 2
            rr = f"{start + 2}-{start + 1 + len(part)}"
            text = f"Sheet {sheet} (rows {rr}, columns: {', '.join(df.columns)})\n{header}\n" + "\n".join(lines)
            blocks.append(Block(text=text, kind="table", sheet_name=sheet, row_range=rr, section_title=sheet))
    return blocks


PARSERS = {".pdf": parse_pdf, ".docx": parse_docx, ".xlsx": parse_xlsx}
SUPPORTED_EXTS = tuple(PARSERS)


def parse_file(path: Path) -> list[Block]:
    fn = PARSERS.get(path.suffix.lower())
    if fn is None:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    return fn(path)
