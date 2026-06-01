"""
Extract section-wise text and tables (as list of lists) from scientific PDFs.

Uses pdfplumber for layout-aware word grouping. Tables without vector borders
are reconstructed by clustering words into columns on pages that contain
"Table N" captions.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pdfplumber

# Main sections: "1. Introduction", "2. Materials and methods"
MAIN_SECTION_RE = re.compile(
    r"(?<!\d)(?P<num>\d+)\.\s+"
    r"(?P<title>[A-Z][A-Za-z0-9][A-Za-z0-9\s\-/&]{1,70}?)"
    r"(?=\s+[a-z(])"
)

# Subsections: "2.1. Sample preparation method"
SUBSECTION_RE = re.compile(
    r"(?<!\d)(?P<num>\d+\.\d+)\.\s+"
    r"(?P<title>[A-Z][A-Za-z0-9][A-Za-z0-9\s\-/&]{1,70}?)"
    r"(?=\s+[a-z(]|\s*$)"
)

TABLE_CAPTION_RE = re.compile(r"^Table\s+(\d+)\b", re.IGNORECASE)
TABLE_REF_INLINE_RE = re.compile(r"\bTable\s+(\d+)\b", re.IGNORECASE)

# Lines that are mostly prose, not tabular data
PROSE_LINE_RE = re.compile(r"^[A-Z][a-z].{80,}")
# Data rows often contain digits and are relatively short per column cluster
DATA_ROW_RE = re.compile(r"\d")

HEADER_FOOTER_RE = re.compile(
    r"(Journal of|ScienceDirect|www\.elsevier|123835|"
    r"F\.\s+Angulo|Non-Crystalline Solids)",
    re.IGNORECASE,
)


@dataclass
class ExtractedTable:
    """One table from the PDF."""

    table_number: int
    page_index: int
    caption: str = ""
    rows: list[list[str | None]] = field(default_factory=list)

    def as_list_of_lists(self) -> list[list[str | None]]:
        return self.rows


@dataclass
class PDFExtraction:
    """Full extraction result."""

    path: str
    sections: dict[str, str]
    subsections: dict[str, str]
    tables: list[ExtractedTable]

    def table_as_lists(self, table_number: int) -> list[list[str | None]] | None:
        for table in self.tables:
            if table.table_number == table_number:
                return table.as_list_of_lists()
        return None


def _clean_cell(text: str | None) -> str | None:
    if text is None:
        return None
    text = text.replace("\n", " ").strip()
    text = re.sub(r"\(cid:\d+\)", "", text)
    text = re.sub(r"\s+", " ", text)
    return text or None


def _page_words(page: pdfplumber.page.Page, y_tol: float = 3.0) -> list[tuple[float, list[dict]]]:
    words = page.extract_words(x_tolerance=2, y_tolerance=2, keep_blank_chars=False)
    rows: dict[float, list[dict]] = defaultdict(list)
    for word in words:
        y_key = round(word["top"] / y_tol) * y_tol
        rows[y_key].append(word)
    return [(y, sorted(ws, key=lambda w: w["x0"])) for y, ws in sorted(rows.items())]


def _row_text(words: list[dict]) -> str:
    return " ".join(w["text"] for w in words).strip()


def _is_header_footer_line(text: str) -> bool:
    return bool(HEADER_FOOTER_RE.search(text))


def _cluster_words_to_columns(
    words: list[dict],
    column_bounds: list[float] | None = None,
) -> list[str | None]:
    if not words:
        return []
    if column_bounds is None:
        # Single-row inference: split on large x-gaps
        bounds = [words[0]["x0"]]
        for prev, curr in zip(words, words[1:]):
            gap = curr["x0"] - prev["x1"]
            if gap > 25:
                bounds.append(curr["x0"])
    else:
        bounds = column_bounds

    cols: list[list[str]] = [[] for _ in bounds]
    for word in words:
        x_mid = (word["x0"] + word["x1"]) / 2
        idx = 0
        for i, bound in enumerate(bounds):
            if x_mid >= bound - 5:
                idx = i
        if idx >= len(cols):
            cols.append([])
        cols[idx].append(word["text"])

    while len(cols) < len(bounds):
        cols.append([])

    return [_clean_cell(" ".join(parts)) for parts in cols]


def _infer_column_bounds(header_word_rows: list[list[dict]], max_cols: int = 20) -> list[float]:
    """Use the widest header row to estimate column x positions."""
    if not header_word_rows:
        return []
    best = max(header_word_rows, key=len)
    return [w["x0"] for w in best[:max_cols]]


def _looks_like_data_row(text: str, words: list[dict]) -> bool:
    if not text or _is_header_footer_line(text):
        return False
    if TABLE_CAPTION_RE.match(text):
        return False
    if MAIN_SECTION_RE.search(text) or SUBSECTION_RE.search(text):
        return False
    if len(text) > 200 and text.count(" ") > 25:
        return False
    # Numeric tables (e.g. Table 3) or sample-id tables (Table 1)
    if DATA_ROW_RE.search(text):
        return True
    tokens = text.split()
    if tokens and tokens[0] in {"TZGe", "TZNb", "TZTi", "TZW"}:
        return True
    if tokens and tokens[0].startswith("80TeO") or tokens[0].startswith("90TeO"):
        return True
    if any(t in text for t in ("Geant4", "XCOM", "RD %", "RD%")):
        return True
    if len(words) >= 4 and len(text) < 120:
        return True
    return False


def _extract_tables_from_page(
    page: pdfplumber.page.Page,
    page_index: int,
) -> list[ExtractedTable]:
    word_rows = _page_words(page)
    tables: list[ExtractedTable] = []
    i = 0
    while i < len(word_rows):
        y, words = word_rows[i]
        line = _row_text(words)
        caption_match = TABLE_CAPTION_RE.match(line)
        if not caption_match:
            i += 1
            continue

        table_num = int(caption_match.group(1))
        caption_parts = [line]
        i += 1

        header_rows: list[list[dict]] = []
        data_rows: list[list[str | None]] = []
        column_bounds: list[float] | None = None
        blank_run = 0

        while i < len(word_rows):
            _, row_words = word_rows[i]
            row_line = _row_text(row_words)

            if TABLE_CAPTION_RE.match(row_line):
                break
            if _is_header_footer_line(row_line):
                i += 1
                continue
            if MAIN_SECTION_RE.search(row_line) and not _looks_like_data_row(row_line, row_words):
                break

            if not row_line.strip():
                blank_run += 1
                if blank_run > 3 and data_rows:
                    break
                i += 1
                continue
            blank_run = 0

            if _looks_like_data_row(row_line, row_words):
                if column_bounds is None and header_rows:
                    column_bounds = _infer_column_bounds(header_rows)
                row_cells = _cluster_words_to_columns(row_words, column_bounds)
                if row_cells and any(c for c in row_cells):
                    data_rows.append(row_cells)
                i += 1
                continue

            # Header / caption continuation lines before data
            if not data_rows:
                if len(row_line) < 180 and not PROSE_LINE_RE.match(row_line):
                    header_rows.append(row_words)
                    caption_parts.append(row_line)
                elif len(row_line) >= 180:
                    break
                i += 1
                continue

            # After data started: stop on long prose
            if len(row_line) > 150 and not DATA_ROW_RE.search(row_line[:40]):
                break
            if not DATA_ROW_RE.search(row_line) and len(row_words) < 3:
                break
            i += 1

        if data_rows:
            # Normalize row width
            width = max(len(r) for r in data_rows)
            normalized = [r + [None] * (width - len(r)) for r in data_rows]
            tables.append(
                ExtractedTable(
                    table_number=table_num,
                    page_index=page_index,
                    caption=" ".join(caption_parts),
                    rows=normalized,
                )
            )
    return tables


def _merge_multiline_rows(rows: list[list[str | None]]) -> list[list[str | None]]:
    """Merge consecutive rows that look like a wrapped table row (first cell empty)."""
    if not rows:
        return rows
    merged: list[list[str | None]] = []
    for row in rows:
        if merged and row and (row[0] is None or row[0] == "") and any(row[1:]):
            prev = merged[-1]
            for j, cell in enumerate(row):
                if cell and j < len(prev):
                    prev[j] = _clean_cell(f"{prev[j] or ''} {cell}".strip())
            continue
        merged.append(list(row))
    return merged


def _extract_tables(pdf: pdfplumber.PDF) -> list[ExtractedTable]:
    all_tables: list[ExtractedTable] = []
    for page_index, page in enumerate(pdf.pages):
        page_tables = _extract_tables_from_page(page, page_index)
        for table in page_tables:
            table.rows = _merge_multiline_rows(table.rows)
        all_tables.extend(page_tables)

    # Fallback: pdfplumber line-based tables when present
    seen = {t.table_number for t in all_tables}
    for page_index, page in enumerate(pdf.pages):
        try:
            found = page.find_tables(
                {
                    "vertical_strategy": "lines",
                    "horizontal_strategy": "lines",
                }
            )
        except Exception:
            found = []
        for idx, table in enumerate(found):
            data = table.extract()
            if not data or len(data) < 2:
                continue
            cleaned = [[_clean_cell(c) for c in row] for row in data]
            if sum(1 for row in cleaned for c in row if c) < 4:
                continue
            num = len(seen) + 1
            while num in seen:
                num += 1
            seen.add(num)
            all_tables.append(
                ExtractedTable(
                    table_number=num,
                    page_index=page_index,
                    caption="",
                    rows=cleaned,
                )
            )

    all_tables.sort(key=lambda t: (t.table_number, t.page_index))
    return all_tables


def _normalize_whitespace(text: str) -> str:
    text = re.sub(r"\(cid:\d+\)", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_full_text(pdf: pdfplumber.PDF) -> str:
    parts: list[str] = []
    for page in pdf.pages:
        text = page.extract_text() or ""
        lines = []
        for line in text.splitlines():
            if _is_header_footer_line(line):
                continue
            lines.append(line)
        parts.append("\n".join(lines))
    return _normalize_whitespace("\n\n".join(parts))


def _split_sections(full_text: str) -> tuple[dict[str, str], dict[str, str]]:
    """Split body text into main sections and subsections."""
    sections: dict[str, str] = {}
    subsections: dict[str, str] = {}

    markers: list[tuple[int, str, str, str]] = []
    for match in MAIN_SECTION_RE.finditer(full_text):
        key = f"{match.group('num')}. {match.group('title').strip()}"
        markers.append((match.start(), match.end(), "main", key))
    for match in SUBSECTION_RE.finditer(full_text):
        key = f"{match.group('num')}. {match.group('title').strip()}"
        markers.append((match.start(), match.end(), "sub", key))

    markers.sort(key=lambda m: m[0])
    if not markers:
        sections["document"] = full_text
        return sections, subsections

    # Deduplicate overlapping markers at same position (keep longest title)
    deduped: list[tuple[int, int, str, str]] = []
    for start, end, kind, key in markers:
        if deduped and start - deduped[-1][0] < 5:
            continue
        deduped.append((start, end, kind, key))

    for i, (start, end, kind, key) in enumerate(deduped):
        content_start = end
        content_end = deduped[i + 1][0] if i + 1 < len(deduped) else len(full_text)
        body = full_text[content_start:content_end].strip()
        if kind == "main":
            sections[key] = body
        else:
            subsections[key] = body

    return sections, subsections


def extract_pdf(pdf_path: str | Path) -> PDFExtraction:
    """
    Extract section-wise text and tables from a PDF.

    Parameters
    ----------
    pdf_path:
        Path to the PDF file.

    Returns
    -------
    PDFExtraction with:
      - sections: main sections (e.g. "1. Introduction")
      - subsections: numbered subsections (e.g. "2.1. Sample preparation method")
      - tables: list of ExtractedTable, each with rows as list of lists
    """
    path = Path(pdf_path)
    with pdfplumber.open(path) as pdf:
        full_text = _extract_full_text(pdf)
        sections, subsections = _split_sections(full_text)
        tables = _extract_tables(pdf)

    return PDFExtraction(
        path=str(path.resolve()),
        sections=sections,
        subsections=subsections,
        tables=tables,
    )


def extract_pdf_to_dict(pdf_path: str | Path) -> dict[str, Any]:
    """Same as extract_pdf but returns a plain JSON-serializable dict."""
    result = extract_pdf(pdf_path)
    return {
        "path": result.path,
        "sections": result.sections,
        "subsections": result.subsections,
        "tables": [
            {
                "table_number": t.table_number,
                "page_index": t.page_index,
                "caption": t.caption,
                "rows": t.rows,
            }
            for t in result.tables
        ],
    }


if __name__ == "__main__":
    import json
    import sys

    default_pdf = Path(__file__).parent / "files" / "1-s2.0-S002230932500451X-main.pdf"
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else default_pdf
    data = extract_pdf_to_dict(target)

    print(f"PDF: {data['path']}")
    print(f"\nMain sections ({len(data['sections'])}):")
    for name in data["sections"]:
        preview = data["sections"][name][:120].replace("\n", " ")
        print(f"  - {name}: {preview}...")

    print(f"\nSubsections ({len(data['subsections'])}):")
    for name in list(data["subsections"])[:8]:
        print(f"  - {name}")

    print(f"\nTables ({len(data['tables'])}):")
    for table in data["tables"]:
        nrows = len(table["rows"])
        ncols = max((len(r) for r in table["rows"]), default=0)
        print(f"  - Table {table['table_number']} (page {table['page_index']}): {nrows}x{ncols}")
        for row in table["rows"][:3]:
            print(f"      {row}")

    out_path = target.with_suffix(".extracted.json")
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {out_path}")
