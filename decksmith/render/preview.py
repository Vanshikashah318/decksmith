"""Approximate .pptx → PNG preview, plus a layout lint (text overflow).

This is not a full renderer. It draws exactly what DeckSmith's builder emits
(solid backgrounds, rectangles, pictures, wrapped text boxes) using Pillow,
with no LibreOffice or PowerPoint needed. It uses DejaVu fonts, which are a
little wider than Helvetica, so the overflow warnings err on the cautious side.

Uses: a contact sheet for the README and for eyeballing output, and image
input for the critic agent.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches

_FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
_FONTS = {(False, False): "DejaVuSans.ttf", (True, False): "DejaVuSans-Bold.ttf",
          (False, True): "DejaVuSans-Oblique.ttf", (True, True): "DejaVuSans-BoldOblique.ttf"}
_INSET_X, _INSET_Y = Inches(0.1), Inches(0.05)


@dataclass
class LayoutWarning:
    slide: int
    text: str
    message: str

    def __str__(self) -> str:
        return f"[slide {self.slide}] {self.message}: “{self.text[:50]}”"


class _Fonts:
    def __init__(self) -> None:
        self._cache: dict[tuple, ImageFont.FreeTypeFont] = {}

    def get(self, px: int, bold: bool, italic: bool) -> ImageFont.FreeTypeFont:
        key = (px, bold, italic)
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(str(_FONT_DIR / _FONTS[(bold, italic)]), px)
        return self._cache[key]


def _rgb(color, default=(0, 0, 0)) -> tuple[int, int, int]:
    try:
        s = str(color.rgb)
        return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]
    except Exception:
        return default


def render_preview(pptx_path: str | Path, out_dir: str | Path, width_px: int = 1280
                   ) -> tuple[list[Path], list[LayoutWarning]]:
    prs = Presentation(str(pptx_path))
    scale = width_px / prs.slide_width
    height_px = int(prs.slide_height * scale)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fonts = _Fonts()
    paths, warnings = [], []

    for idx, slide in enumerate(prs.slides, 1):
        bg = (255, 255, 255)
        try:
            bg = _rgb(slide.background.fill.fore_color, bg)
        except Exception:
            pass
        img = Image.new("RGB", (width_px, height_px), bg)
        draw = ImageDraw.Draw(img)

        for shp in slide.shapes:
            box = [int(v * scale) for v in (shp.left, shp.top, shp.left + shp.width,
                                            shp.top + shp.height)]
            if shp.shape_type == MSO_SHAPE_TYPE.PICTURE:
                pic = Image.open(io.BytesIO(shp.image.blob)).convert("RGBA")
                pic = pic.resize((box[2] - box[0], box[3] - box[1]))
                img.paste(pic, (box[0], box[1]), pic)
            elif shp.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE:
                draw.rectangle(box, fill=_rgb(shp.fill.fore_color))
            if shp.has_text_frame and shp.text_frame.text.strip():
                w = _draw_text(draw, shp, box, scale, fonts, height_px)
                if w:
                    warnings.append(LayoutWarning(idx, shp.text_frame.text, w))

        p = out_dir / f"slide_{idx:02d}.png"
        img.save(p)
        paths.append(p)
    return paths, warnings


def _draw_text(draw: ImageDraw.ImageDraw, shp, box, scale, fonts: _Fonts, slide_h: int
               ) -> str | None:
    """Lay out and draw a text frame. Returns a warning message if the text overflows."""
    tf = shp.text_frame
    x0 = box[0] + int(_INSET_X * scale)
    max_w = (box[2] - box[0]) - 2 * int(_INSET_X * scale)
    lines: list[tuple[int, int, list, int]] = []  # (indent_px, height_px, tokens, align)

    for para in tf.paragraphs:
        pPr = para._p.pPr
        mar_l = int(Emu(int(pPr.get("marL", 0))) * scale) if pPr is not None else 0
        bu = pPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}buChar") \
            if pPr is not None else None
        spacing = para.line_spacing if isinstance(para.line_spacing, float) else 1.0
        after = int(para.space_after.pt * scale * Inches(1) / 72) if para.space_after else 0

        tokens = []  # (text, font, color)
        for run in para.runs:
            pt = run.font.size.pt if run.font.size else 18
            f = fonts.get(max(6, int(pt * scale * Inches(1) / 72)), bool(run.font.bold),
                          bool(run.font.italic))
            color = _rgb(run.font.color)
            for word in run.text.replace("\n", " ").split(" "):
                tokens.append((word, f, color))
        if not tokens:
            continue
        line_h = int(max(t[1].size for t in tokens) * 1.2 * spacing)

        cur: list = []
        cur_w = 0
        avail = max_w - mar_l
        first = True
        for word, f, color in tokens:
            space = f.getlength(" ")
            ww = f.getlength(word)
            if cur and cur_w + space + ww > avail:
                lines.append((mar_l, line_h, cur, para.alignment, bu if first else None))
                first = False
                cur, cur_w = [], 0
            if cur:
                cur_w += space
            cur.append((word, f, color, cur_w))
            cur_w += ww
        lines.append((mar_l, line_h, cur, para.alignment, bu if first else None))
        if after:
            lines.append((0, after, [], None, None))

    total_h = sum(l[1] for l in lines)
    box_h = (box[3] - box[1]) - 2 * int(_INSET_Y * scale)
    anchor = tf.vertical_anchor
    y = box[1] + int(_INSET_Y * scale)
    if anchor == MSO_ANCHOR.MIDDLE:
        y += max(0, (box_h - total_h) // 2)
    elif anchor == MSO_ANCHOR.BOTTOM:
        y += max(0, box_h - total_h)

    for indent, h, toks, align, bu in lines:
        if toks:
            line_w = toks[-1][3] + toks[-1][1].getlength(toks[-1][0])
            lx = x0 + indent
            if align == PP_ALIGN.CENTER:
                lx = x0 + (max_w - line_w) / 2
            elif align == PP_ALIGN.RIGHT:
                lx = x0 + max_w - line_w
            if bu is not None:
                f0 = toks[0][1]
                draw.text((x0, y), bu.get("char", "•"), font=f0, fill=_bullet_color(bu, toks[0][2]))
            for word, f, color, off in toks:
                draw.text((lx + off, y + (h / 1.2 - f.size) * 0.5), word, font=f, fill=color)
        y += h

    used = y - (box[1] + int(_INSET_Y * scale))
    if used > box_h * 1.05 or y > slide_h:
        return f"text overflows its box ({used / max(box_h, 1):.0%} of available height)"
    return None


def _bullet_color(bu, fallback):
    clr = bu.getprevious()
    while clr is not None and not clr.tag.endswith("buClr"):
        clr = clr.getprevious()
    if clr is not None and len(clr):
        val = clr[0].get("val")
        if val:
            return tuple(int(val[i:i + 2], 16) for i in (0, 2, 4))
    return fallback


def contact_sheet(paths: list[Path], out: str | Path, cols: int = 3, thumb_w: int = 640,
                  gap: int = 16, bg=(40, 40, 40)) -> Path:
    thumbs = []
    for p in paths:
        im = Image.open(p)
        thumbs.append(im.resize((thumb_w, int(im.height * thumb_w / im.width))))
    th = thumbs[0].height
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_w + (cols + 1) * gap, rows * th + (rows + 1) * gap), bg)
    for i, t in enumerate(thumbs):
        r, c = divmod(i, cols)
        sheet.paste(t, (gap + c * (thumb_w + gap), gap + r * (th + gap)))
    out = Path(out)
    sheet.save(out)
    return out
