"""Small helpers for building .docx files with python-docx and converting them to PDF."""
import re
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FONT = "Arial"
ACCENT = RGBColor(0x1F, 0x4E, 0x79)


def new_document(base_size=11):
    doc = Document()
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    sec.left_margin = sec.right_margin = Cm(2.2)
    sec.top_margin = sec.bottom_margin = Cm(2.0)
    for name in ("Normal", "List Bullet", "List Number", "Caption", "Title",
                 "Heading 1", "Heading 2", "Heading 3"):
        st = doc.styles[name]
        st.font.name = FONT
        st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        st.element.rPr.rFonts.set(qn("w:cs"), FONT)
        for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            st.element.rPr.rFonts.attrib.pop(qn(attr), None)   # theme fonts override Arial
    doc.styles["Normal"].font.size = Pt(base_size)
    doc.styles["Normal"].paragraph_format.space_after = Pt(6)
    doc.styles["Normal"].paragraph_format.line_spacing = 1.15
    for name, size in (("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11.5)):
        st = doc.styles[name]
        st.font.size = Pt(size)
        st.font.color.rgb = ACCENT
        st.paragraph_format.space_before = Pt(14 if name == "Heading 1" else 10)
        st.paragraph_format.space_after = Pt(6)
    doc.styles["Caption"].font.size = Pt(9.5)
    add_page_numbers(doc)
    return doc


def add_page_numbers(doc):
    p = doc.sections[0].footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)


def rich(paragraph, text):
    """Add text with **bold**, *italic* and `code` markup."""
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text):
        if part.startswith("`") and len(part) > 2:
            r = paragraph.add_run(part[1:-1])
            r.font.name = "Courier New"
        elif part.startswith("**"):
            paragraph.add_run(part[2:-2]).bold = True
        elif part.startswith("*") and len(part) > 2:
            paragraph.add_run(part[1:-1]).italic = True
        elif part:
            paragraph.add_run(part)
    return paragraph


def para(doc, text, align=None, size=None, color=None):
    p = rich(doc.add_paragraph(), text)
    if align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if size or color:
        for r in p.runs:
            if size:
                r.font.size = Pt(size)
            if color:
                r.font.color.rgb = color
    return p


def bullets(doc, items, numbered=False):
    for it in items:
        rich(doc.add_paragraph(style="List Number" if numbered else "List Bullet"), it)


def table(doc, rows, widths=None, header=True, size=9.5):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.text = ""
            p = rich(cell.paragraphs[0], str(val))
            p.paragraph_format.space_after = Pt(1)
            for r in p.runs:
                r.font.size = Pt(size)
                if header and i == 0:
                    r.bold = True
                    r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            if header and i == 0:
                shade = OxmlElement("w:shd")
                shade.set(qn("w:val"), "clear")
                shade.set(qn("w:fill"), "1F4E79")
                cell._tc.get_or_add_tcPr().append(shade)
            if widths:
                cell.width = Cm(widths[j])
    if widths:
        t.autofit = False
        grid = t._tbl.tblGrid
        for j, col in enumerate(grid.findall(qn("w:gridCol"))):
            col.set(qn("w:w"), str(int(widths[j] * 567)))
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(doc, path, width_cm=16, caption=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    p.paragraph_format.keep_with_next = True   # never split a figure from its caption
    if caption:
        c = doc.add_paragraph(caption, style="Caption")
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER


def to_pdf(path: Path):
    """Convert .docx/.pptx to PDF with LibreOffice (headless)."""
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(path.parent),
                    str(path)], check=True, capture_output=True, timeout=600)
    return path.with_suffix(".pdf")
