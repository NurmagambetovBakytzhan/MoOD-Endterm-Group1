"""Slide helpers (16:9) shared by build_slides.py. Adapted from the midterm builder."""
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

NAVY = RGBColor(0x1F, 0x4E, 0x79)
RED = RGBColor(0xB2, 0x22, 0x22)
GREEN = RGBColor(0x1E, 0x7B, 0x34)
GREY = RGBColor(0x59, 0x59, 0x59)
FONT = "Arial"
W, H = Inches(13.333), Inches(7.5)


class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = W, H
        self.count = 0

    # ---------------------------------------------------------------- basics
    def text(self, slide, x, y, w, h, lines, size=20, color=None, bold=False, align=None):
        box = slide.shapes.add_textbox(x, y, w, h)
        tf = box.text_frame
        tf.word_wrap = True
        for i, line in enumerate(lines if isinstance(lines, list) else [lines]):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(8)
            if align == "center":
                p.alignment = PP_ALIGN.CENTER
            parts = line.split("**")
            for k, part in enumerate(parts):
                if not part:
                    continue
                r = p.add_run()
                r.text = part
                r.font.name = FONT
                r.font.size = Pt(size)
                r.font.bold = bold or k % 2 == 1
                r.font.color.rgb = color or RGBColor(0x22, 0x22, 0x22)
        return box

    def slide(self, title, speaker):
        self.count += 1
        s = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        bar = s.shapes.add_shape(1, 0, 0, W, Inches(0.12))
        bar.fill.solid()
        bar.fill.fore_color.rgb = NAVY
        bar.line.fill.background()
        if title:
            self.text(s, Inches(0.6), Inches(0.3), Inches(12.1), Inches(0.9), title, 30, NAVY, True)
        self.text(s, Inches(0.6), Inches(7.0), Inches(9), Inches(0.4),
                  f"Group 1 · Endterm II · Adaptive model selection · Speaker: {speaker}", 12, GREY)
        self.text(s, Inches(11.8), Inches(7.0), Inches(0.95), Inches(0.4), str(self.count), 12, GREY,
                  align="center")
        return s

    def image(self, slide, path, x, y, w, h):
        """Fit an image into the box, keeping its aspect ratio, centred."""
        iw, ih = Image.open(path).size
        scale = min(w / iw, h / ih)
        pw, ph = int(iw * scale), int(ih * scale)
        slide.shapes.add_picture(str(path), Emu(x + (w - pw) // 2), Emu(y + (h - ph) // 2), pw, ph)

    def table(self, slide, rows, x, y, w, h, size=14, col_w=None, highlight_row=None):
        t = slide.shapes.add_table(len(rows), len(rows[0]), x, y, w, h).table
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                c = t.cell(i, j)
                c.text = str(val)
                p = c.text_frame.paragraphs[0]
                p.alignment = PP_ALIGN.CENTER if j else PP_ALIGN.LEFT
                for r in p.runs:
                    r.font.size, r.font.name = Pt(size), FONT
                    r.font.bold = i == 0 or i == highlight_row
                    if i == 0:
                        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                if i == 0:
                    c.fill.solid()
                    c.fill.fore_color.rgb = NAVY
                elif i == highlight_row:
                    c.fill.solid()
                    c.fill.fore_color.rgb = RGBColor(0xDC, 0xE8, 0xF7)
                else:
                    c.fill.solid()
                    c.fill.fore_color.rgb = RGBColor(0xF7, 0xF7, 0xF7)
        if col_w:
            for j, cw in enumerate(col_w):
                t.columns[j].width = Inches(cw)
        return t

    def big_number(self, slide, x, y, w, value, label, color=NAVY):
        self.text(slide, x, y, w, Inches(1.0), value, 44, color, True, "center")
        self.text(slide, x, y + Inches(0.95), w, Inches(0.8), label, 15, GREY, align="center")

