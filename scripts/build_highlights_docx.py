"""Build the standalone Neurocomputing highlights Word document."""

from __future__ import annotations

import argparse
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

INK = RGBColor(0x00, 0x00, 0x00)
MUTED = RGBColor(0x55, 0x55, 0x55)
BLUE = RGBColor(0x2E, 0x74, 0xB5)
MANUSCRIPT_TITLE = (
    "Does Modeling Harmful Continuation Improve Reasoning-Time Control? "
    "A Controlled Study in Mathematical Reasoning Models"
)
CORE_AUTHORS = "Zhi Ling; Zhuo Chen; Shuhao Liu; Yu Yan; Ziyi Kuang"


def _set_font(run, *, size: float, bold: bool = False, color: RGBColor = INK) -> None:
    run.font.name = "Calibri"
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), "Calibri")
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), "Calibri")
    run.font.size = Pt(size)
    run.bold = bold
    run.font.color.rgb = color


def _add_bullet_numbering(document: Document) -> int:
    numbering = document.part.numbering_part.element
    abstract_ids = [
        int(node.get(qn("w:abstractNumId"))) for node in numbering.findall(qn("w:abstractNum"))
    ]
    num_ids = [int(node.get(qn("w:numId"))) for node in numbering.findall(qn("w:num"))]
    abstract_id = max(abstract_ids, default=0) + 1
    num_id = max(num_ids, default=0) + 1

    abstract_num = OxmlElement("w:abstractNum")
    abstract_num.set(qn("w:abstractNumId"), str(abstract_id))
    multi_level = OxmlElement("w:multiLevelType")
    multi_level.set(qn("w:val"), "singleLevel")
    abstract_num.append(multi_level)

    level = OxmlElement("w:lvl")
    level.set(qn("w:ilvl"), "0")
    start = OxmlElement("w:start")
    start.set(qn("w:val"), "1")
    num_fmt = OxmlElement("w:numFmt")
    num_fmt.set(qn("w:val"), "bullet")
    level_text = OxmlElement("w:lvlText")
    level_text.set(qn("w:val"), "\u2022")
    level_jc = OxmlElement("w:lvlJc")
    level_jc.set(qn("w:val"), "left")
    level.extend((start, num_fmt, level_text, level_jc))

    p_pr = OxmlElement("w:pPr")
    tabs = OxmlElement("w:tabs")
    tab = OxmlElement("w:tab")
    tab.set(qn("w:val"), "num")
    tab.set(qn("w:pos"), "540")
    tabs.append(tab)
    indent = OxmlElement("w:ind")
    indent.set(qn("w:left"), "540")
    indent.set(qn("w:hanging"), "270")
    spacing = OxmlElement("w:spacing")
    spacing.set(qn("w:after"), "80")
    spacing.set(qn("w:line"), "300")
    spacing.set(qn("w:lineRule"), "auto")
    p_pr.extend((tabs, indent, spacing))
    level.append(p_pr)

    r_pr = OxmlElement("w:rPr")
    fonts = OxmlElement("w:rFonts")
    fonts.set(qn("w:ascii"), "Calibri")
    fonts.set(qn("w:hAnsi"), "Calibri")
    r_pr.append(fonts)
    level.append(r_pr)
    abstract_num.append(level)
    numbering.append(abstract_num)

    num = OxmlElement("w:num")
    num.set(qn("w:numId"), str(num_id))
    abstract_ref = OxmlElement("w:abstractNumId")
    abstract_ref.set(qn("w:val"), str(abstract_id))
    num.append(abstract_ref)
    numbering.append(num)
    return num_id


def _apply_num(paragraph, num_id: int) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    num_pr = OxmlElement("w:numPr")
    level = OxmlElement("w:ilvl")
    level.set(qn("w:val"), "0")
    number = OxmlElement("w:numId")
    number.set(qn("w:val"), str(num_id))
    num_pr.extend((level, number))
    p_pr.append(num_pr)


def _audit_output(output: Path, highlights: list[str]) -> None:
    document = Document(output)
    section = document.sections[0]
    geometry = (
        section.page_width,
        section.page_height,
        section.top_margin,
        section.right_margin,
        section.bottom_margin,
        section.left_margin,
    )
    expected_geometry = (
        Inches(8.5),
        Inches(11),
        Inches(1),
        Inches(1),
        Inches(1),
        Inches(1),
    )
    if geometry != expected_geometry:
        raise ValueError("DOCX page geometry does not match the selected preset")

    numbered = [
        paragraph
        for paragraph in document.paragraphs
        if paragraph._p.pPr is not None and paragraph._p.pPr.numPr is not None
    ]
    if len(numbered) != len(highlights):
        raise ValueError("Highlights are not encoded as real Word list items")
    if document.tables:
        raise ValueError("Highlights document must not use layout tables")
    if any(paragraph._p.xpath("./w:pPr/w:pBdr") for paragraph in document.paragraphs):
        raise ValueError("Highlights title block must not use paragraph borders")

    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    for item in highlights:
        if text.count(item) != 1:
            raise ValueError(f"Highlight is missing or duplicated: {item}")
    if any(marker in text.lower() for marker in ("placeholder", "todo", "turn0", "search0")):
        raise ValueError("Internal marker leaked into the highlights document")
    if document.core_properties.author != CORE_AUTHORS:
        raise ValueError("Author document metadata was not synchronized")

    print(
        f'{{"status": "ok", "highlights": {len(highlights)}, '
        f'"max_characters": {max(map(len, highlights))}, "pages_expected": 1}}'
    )


def build(source: Path, output: Path) -> None:
    highlights = [
        line.removeprefix("- ").strip()
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not 3 <= len(highlights) <= 5:
        raise ValueError(f"Expected 3--5 highlights, found {len(highlights)}")
    if any(len(item) > 85 for item in highlights):
        raise ValueError("Every highlight must contain at most 85 characters")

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

    normal = document.styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    normal.font.size = Pt(11)
    normal.font.color.rgb = INK
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.25

    for name, size, color, before, after in (
        ("Heading 1", 16, BLUE, 18, 10),
        ("Heading 2", 13, BLUE, 14, 7),
        ("Heading 3", 12, RGBColor(0x1F, 0x4D, 0x78), 10, 5),
    ):
        style = document.styles[name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
        style.font.size = Pt(size)
        style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)

    # Compact reference guide preset with a minimal memo-style title block.
    title = document.add_paragraph()
    title.paragraph_format.space_after = Pt(4)
    _set_font(title.add_run("HIGHLIGHTS"), size=23, bold=True)

    subtitle = document.add_paragraph()
    subtitle.paragraph_format.space_after = Pt(18)
    _set_font(subtitle.add_run(MANUSCRIPT_TITLE), size=12.5, color=MUTED)

    num_id = _add_bullet_numbering(document)
    for item in highlights:
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.keep_together = True
        paragraph.paragraph_format.keep_with_next = False
        _apply_num(paragraph, num_id)
        _set_font(paragraph.add_run(item), size=11)

    properties = document.core_properties
    properties.title = f"Highlights - {MANUSCRIPT_TITLE}"
    properties.subject = "Neurocomputing research article highlights"
    properties.author = CORE_AUTHORS
    properties.last_modified_by = "Zhuo Chen"
    properties.category = "Research highlights"
    properties.comments = "Standalone highlights file for journal submission."

    output.parent.mkdir(parents=True, exist_ok=True)
    document.save(output)
    _audit_output(output, highlights)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("paper/highlights.txt"))
    parser.add_argument("--output", type=Path, default=Path("paper/highlights.docx"))
    args = parser.parse_args()
    build(args.source, args.output)


if __name__ == "__main__":
    main()
