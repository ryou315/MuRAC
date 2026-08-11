"""Build the author-attributed Neurocomputing cover-letter DOCX."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

INK = RGBColor(0x00, 0x00, 0x00)
BLUE = RGBColor(0x2E, 0x74, 0xB5)
DARK_BLUE = RGBColor(0x1F, 0x4D, 0x78)
MUTED = RGBColor(0x55, 0x55, 0x55)
RISK = RGBColor(0x9B, 0x1C, 0x1C)
CALLOUT_FILL = "F4F6F9"
PLACEHOLDER_RE = re.compile(r"(\[[A-Z][A-Z0-9 /,–-]*\])")
INLINE_RE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|\[[A-Z][A-Z0-9 /,–-]*\])")


def _set_font(
    run,
    *,
    size: float = 11,
    bold: bool | None = None,
    italic: bool | None = None,
    color: RGBColor = INK,
) -> None:
    run.font.name = "Calibri"
    r_pr = run._element.get_or_add_rPr()
    r_pr.rFonts.set(qn("w:ascii"), "Calibri")
    r_pr.rFonts.set(qn("w:hAnsi"), "Calibri")
    run.font.size = Pt(size)
    run.font.color.rgb = color
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def _shade_paragraph(paragraph, fill: str) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), fill)
    p_pr.append(shading)


def _add_inline(paragraph, text: str, *, base_color: RGBColor = INK) -> None:
    cursor = 0
    for match in INLINE_RE.finditer(text):
        if match.start() > cursor:
            _set_font(paragraph.add_run(text[cursor : match.start()]), color=base_color)
        token = match.group(0)
        if token.startswith("**"):
            _set_font(paragraph.add_run(token[2:-2]), bold=True, color=base_color)
        elif token.startswith("*"):
            _set_font(paragraph.add_run(token[1:-1]), italic=True, color=base_color)
        else:
            run = paragraph.add_run(token)
            _set_font(run, bold=True, color=RISK)
            run.font.highlight_color = WD_COLOR_INDEX.YELLOW
        cursor = match.end()
    if cursor < len(text):
        _set_font(paragraph.add_run(text[cursor:]), color=base_color)


def _paragraph_blocks(lines: list[str]) -> list[str]:
    blocks: list[str] = []
    buffer: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            if buffer:
                blocks.append(" ".join(buffer))
                buffer = []
            continue
        buffer.append(line)
    if buffer:
        blocks.append(" ".join(buffer))
    return blocks


def _configure_styles(document: Document) -> None:
    normal = document.styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    normal.font.size = Pt(11)
    normal.font.color.rgb = INK
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10

    for name, size, color, before, after in (
        ("Heading 1", 16, BLUE, 16, 8),
        ("Heading 2", 13, BLUE, 12, 6),
        ("Heading 3", 12, DARK_BLUE, 8, 4),
    ):
        style = document.styles[name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
        style.font.size = Pt(size)
        style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)

    callout = document.styles.add_style("Author Action Callout", WD_STYLE_TYPE.PARAGRAPH)
    callout.base_style = normal
    callout.font.name = "Calibri"
    callout.font.size = Pt(10.5)
    callout.font.color.rgb = RISK
    callout.paragraph_format.left_indent = Inches(0.16)
    callout.paragraph_format.right_indent = Inches(0.16)
    callout.paragraph_format.space_before = Pt(4)
    callout.paragraph_format.space_after = Pt(12)
    callout.paragraph_format.line_spacing = 1.10


def _audit_output(output: Path, source_text: str) -> None:
    document = Document(output)
    section = document.sections[0]
    expected = (Inches(8.5), Inches(11), Inches(1), Inches(1), Inches(1), Inches(1))
    actual = (
        section.page_width,
        section.page_height,
        section.top_margin,
        section.right_margin,
        section.bottom_margin,
        section.left_margin,
    )
    if actual != expected:
        raise ValueError("Cover-letter geometry does not match the selected preset")
    if document.tables:
        raise ValueError("Cover letter must not use layout tables")
    if any(paragraph._p.xpath("./w:pPr/w:pBdr") for paragraph in document.paragraphs):
        raise ValueError("Cover letter must not use decorative paragraph borders")
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    placeholders = sorted(set(PLACEHOLDER_RE.findall(source_text)))
    for placeholder in placeholders:
        if text.count(placeholder) != source_text.count(placeholder):
            raise ValueError(f"Placeholder was lost or duplicated: {placeholder}")
    if "AUTHOR INPUT REQUIRED BEFORE UPLOAD" not in text:
        raise ValueError("Author-completion warning is missing")
    if any(marker in text.lower() for marker in ("turn0", "search0", "placeholder marker")):
        raise ValueError("Internal marker leaked into the cover letter")
    if document.core_properties.author != "Zhuo Chen":
        raise ValueError("Corresponding-author document metadata was not preserved")
    print(
        '{"status": "ok", '
        f'"paragraphs": {len(document.paragraphs)}, '
        f'"placeholder_types": {len(placeholders)}}}'
    )


def build(source: Path, output: Path) -> None:
    source_text = source.read_text(encoding="utf-8")
    lines = source_text.splitlines()
    if not lines or not lines[0].startswith("# "):
        raise ValueError("Cover-letter Markdown must begin with one H1")

    document = Document()
    section = document.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.right_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)
    _configure_styles(document)

    title = document.add_paragraph(style="Heading 1")
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    _set_font(title.add_run(lines[0][2:].strip().upper()), size=16, bold=True, color=BLUE)

    content_start = 1
    quote_lines: list[str] = []
    while content_start < len(lines):
        stripped = lines[content_start].strip()
        if stripped.startswith(">"):
            quote_lines.append(stripped.removeprefix(">").strip())
            content_start += 1
            continue
        if not stripped and quote_lines:
            content_start += 1
            break
        if not stripped:
            content_start += 1
            continue
        break
    if not quote_lines:
        raise ValueError("Cover-letter Markdown must retain the author-action callout")
    callout = document.add_paragraph(style="Author Action Callout")
    _shade_paragraph(callout, CALLOUT_FILL)
    _add_inline(callout, " ".join(quote_lines), base_color=RISK)

    for block in _paragraph_blocks(lines[content_start:]):
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.keep_together = False
        paragraph.paragraph_format.widow_control = True
        _add_inline(paragraph, block)

    properties = document.core_properties
    properties.title = "Draft cover letter - Neurocomputing"
    properties.subject = "Author-attributed cover letter pending final declarations"
    properties.author = "Zhuo Chen"
    properties.last_modified_by = "Zhuo Chen"
    properties.category = "Submission correspondence"
    properties.comments = "Draft only; remaining bracketed fields require author verification."

    output.parent.mkdir(parents=True, exist_ok=True)
    document.save(output)
    _audit_output(output, source_text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("paper/cover_letter.md"))
    parser.add_argument("--output", type=Path, default=Path("paper/cover_letter.docx"))
    args = parser.parse_args()
    build(args.source, args.output)


if __name__ == "__main__":
    main()
