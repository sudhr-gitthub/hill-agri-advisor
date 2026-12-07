"""Convert a student-friendly markdown notes file into a formatted .docx document.

Usage:
    python scripts/make_notes_docx.py docs/notes/day1_notes.md
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor


def _set_run_font(run, bold: bool = False, size_pt: float = 13.0) -> None:
    run.font.name = "Calibri"
    run.font.size = Pt(size_pt)
    run.bold = bold
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:eastAsia"), "Calibri")


def _add_inline_runs(paragraph, text: str, size_pt: float = 13.0) -> None:
    parts = re.split(r"(\*\*.*?\*\*)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            run = paragraph.add_run(part[2:-2])
            _set_run_font(run, bold=True, size_pt=size_pt)
        else:
            run = paragraph.add_run(part)
            _set_run_font(run, bold=False, size_pt=size_pt)


def _format_paragraph(paragraph, space_after_pt: float = 4.0) -> None:
    fmt = paragraph.paragraph_format
    fmt.line_spacing = 1.3
    fmt.space_after = Pt(space_after_pt)


def _add_keywords_box(doc: Document, lines: list[str]) -> None:
    table = doc.add_table(rows=1, cols=1)
    table.autofit = True
    cell = table.cell(0, 0)
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="EEF5FF"/>')
    cell._tc.get_or_add_tcPr().append(shading)

    tc_borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="4A7EBB"/>'
        '<w:left w:val="single" w:sz="18" w:space="0" w:color="4A7EBB"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="4A7EBB"/>'
        '<w:right w:val="single" w:sz="6" w:space="0" w:color="4A7EBB"/>'
        "</w:tcBorders>"
    )
    cell._tc.get_or_add_tcPr().append(tc_borders)

    first = True
    for raw in lines:
        p = cell.paragraphs[0] if first else cell.add_paragraph()
        first = False
        _format_paragraph(p, space_after_pt=3.0)
        _add_inline_runs(p, raw, size_pt=12.5)


def _add_markdown_table(doc: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    num_cols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=num_cols)
    table.style = "Table Grid"
    for r_idx, row in enumerate(rows):
        for c_idx in range(num_cols):
            val = row[c_idx] if c_idx < len(row) else ""
            cell = table.cell(r_idx, c_idx)
            p = cell.paragraphs[0]
            _format_paragraph(p, space_after_pt=2.0)
            _add_inline_runs(p, val, size_pt=12.0)
            if r_idx == 0:
                shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="D9E2F3"/>')
                cell._tc.get_or_add_tcPr().append(shading)
                for run in p.runs:
                    run.bold = True


def convert_markdown_to_docx(md_path: Path, docx_path: Path | None = None) -> Path:
    """Convert a markdown notes file to a formatted .docx file."""
    if docx_path is None:
        docx_path = md_path.with_suffix(".docx")

    doc = Document()
    for section in doc.sections:
        section.top_margin = Cm(2.0)
        section.bottom_margin = Cm(2.0)
        section.left_margin = Cm(2.0)
        section.right_margin = Cm(2.0)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(13)

    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    in_code = False

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("```"):
            in_code = not in_code
            i += 1
            continue

        if in_code:
            p = doc.add_paragraph()
            _format_paragraph(p, space_after_pt=2.0)
            run = p.add_run(line)
            run.font.name = "Consolas"
            run.font.size = Pt(11)
            i += 1
            continue

        if not stripped:
            i += 1
            continue

        # Shaded Key words box (> KEY WORDS ...)
        if stripped.startswith(">"):
            box_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                content = lines[i].strip()[1:].strip()
                if content:
                    box_lines.append(content)
                i += 1
            if box_lines:
                _add_keywords_box(doc, box_lines)
            continue

        # Markdown table
        if stripped.startswith("|") and "|" in stripped[1:]:
            table_rows: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row_str = lines[i].strip().strip("|")
                cells = [c.strip() for c in row_str.split("|")]
                # Skip separator rows like --- | ---
                if not all(re.fullmatch(r":?-+:?", c) for c in cells if c):
                    table_rows.append(cells)
                i += 1
            _add_markdown_table(doc, table_rows)
            continue

        # Headings
        if stripped.startswith("### "):
            h = doc.add_heading(level=3)
            run = h.add_run(stripped[4:].strip())
            _set_run_font(run, bold=True, size_pt=14.0)
            i += 1
            continue
        if stripped.startswith("## "):
            h = doc.add_heading(level=2)
            run = h.add_run(stripped[3:].strip())
            _set_run_font(run, bold=True, size_pt=15.0)
            run.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
            i += 1
            continue
        if stripped.startswith("# "):
            h = doc.add_heading(level=1)
            run = h.add_run(stripped[2:].strip())
            _set_run_font(run, bold=True, size_pt=18.0)
            run.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
            i += 1
            continue

        # Bullet list
        if stripped.startswith("- ") or stripped.startswith("* "):
            p = doc.add_paragraph(style="List Bullet")
            _format_paragraph(p, space_after_pt=3.0)
            _add_inline_runs(p, stripped[2:].strip(), size_pt=13.0)
            i += 1
            continue

        # Numbered list
        num_match = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if num_match:
            p = doc.add_paragraph(style="List Number")
            _format_paragraph(p, space_after_pt=3.0)
            _add_inline_runs(p, num_match.group(2).strip(), size_pt=13.0)
            i += 1
            continue

        # Regular paragraph
        p = doc.add_paragraph()
        _format_paragraph(p, space_after_pt=4.0)
        _add_inline_runs(p, stripped, size_pt=13.0)
        i += 1

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(docx_path)
    return docx_path


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python scripts/make_notes_docx.py <path/to/notes.md>")
        return 1
    md_path = Path(sys.argv[1])
    if not md_path.exists():
        print(f"File not found: {md_path}")
        return 1
    out = convert_markdown_to_docx(md_path)
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
