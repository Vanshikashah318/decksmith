"""Outline + notes → .pptx.

Every slide is drawn on the blank layout, so the result looks the same in
PowerPoint, Keynote and Google Slides. Citations: each note maps to a numbered
source (deduplicated by URL, numbered by first appearance). Bullets carry
markers like [2], each slide has a source footer, sources slides are added at
the end, and the evidence quotes go in the speaker notes.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

from ..deck.schema import Bullet, Outline, SlideSpec, parse_ref, slide_refs
from ..models import Note
from .charts import render_chart
from .themes import Theme, get_theme

W, H = Inches(13.333), Inches(7.5)
MARGIN = Inches(0.7)
CONTENT_TOP = Inches(1.85)
CONTENT_BOTTOM = Inches(6.55)
SOURCES_PER_SLIDE = 11


@dataclass
class Source:
    number: int
    title: str
    url: str

    @property
    def domain(self) -> str:
        return urlparse(self.url).netloc.removeprefix("www.")


@dataclass
class BuildResult:
    path: Path
    n_slides: int
    sources: list[Source] = field(default_factory=list)


class Citations:
    """note ref ('n7') → source number, deduplicated by URL."""

    def __init__(self, outline: Outline, notes: dict[int, Note]) -> None:
        self.notes = notes
        self.sources: list[Source] = []
        self._by_url: dict[str, Source] = {}
        self._by_ref: dict[str, Source] = {}
        for ref in outline.all_note_refs():
            nid = parse_ref(ref)
            note = notes.get(nid) if nid is not None else None
            if note is None:
                continue
            src = self._by_url.get(note.source_url)
            if src is None:
                src = Source(len(self.sources) + 1, note.source_title, note.source_url)
                self.sources.append(src)
                self._by_url[note.source_url] = src
            self._by_ref[ref] = src

    def numbers(self, refs: list[str]) -> list[int]:
        return sorted({self._by_ref[r].number for r in refs if r in self._by_ref})

    def marker(self, refs: list[str]) -> str:
        nums = self.numbers(refs)
        return f" [{','.join(map(str, nums))}]" if nums else ""

    def note(self, ref: str) -> Note | None:
        nid = parse_ref(ref)
        return self.notes.get(nid) if nid is not None else None


class DeckBuilder:
    def __init__(self, outline: Outline, notes: dict[int, Note], theme: str | Theme = "midnight",
                 asset_dir: str | Path | None = None) -> None:
        self.outline = outline
        self.theme = get_theme(theme) if isinstance(theme, str) else theme
        self.cites = Citations(outline, notes)
        self.asset_dir = Path(asset_dir or tempfile.mkdtemp(prefix="decksmith-"))
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = W, H
        self._blank = self.prs.slide_layouts[6]
        self._n = 0

    # ── public ──────────────────────────────────────────────────────────────
    def build(self, path: str | Path) -> BuildResult:
        for spec in self.outline.slides:
            self._render(spec)
        self._sources_slides()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(str(path))
        return BuildResult(path=path, n_slides=self._n, sources=self.cites.sources)

    # ── slide dispatch ──────────────────────────────────────────────────────
    def _render(self, s: SlideSpec) -> None:
        slide = self._new_slide()
        {
            "title": self._title,
            "section": self._section,
            "bullets": self._bullets,
            "conclusion": self._bullets,
            "chart": self._chart,
            "two_column": self._two_column,
            "quote": self._quote,
        }[s.layout](slide, s)
        if s.layout not in ("title", "section"):
            self._footer(slide, slide_refs(s))
        self._speaker_notes(slide, s)

    def _title(self, slide, s: SlideSpec) -> None:
        t = self.theme
        self._rect(slide, MARGIN, Inches(2.55), Inches(1.2), Inches(0.09), t.accent)
        self._text(slide, s.title or self.outline.deck_title, MARGIN, Inches(2.8),
                   W - 2 * MARGIN, Inches(1.9), size=46, bold=True, font=t.title_font,
                   anchor=MSO_ANCHOR.TOP)
        sub = s.subtitle or self.outline.subtitle
        if sub:
            self._text(slide, sub, MARGIN, Inches(4.75), W - 2 * MARGIN, Inches(0.9),
                       size=22, color=t.muted)
        self._text(slide, self.outline.audience, MARGIN, Inches(6.6), Inches(8), Inches(0.4),
                   size=12, color=t.muted)

    def _section(self, slide, s: SlideSpec) -> None:
        t = self.theme
        self._rect(slide, 0, 0, Inches(0.25), H, t.accent)
        self._text(slide, s.title, MARGIN + Inches(0.3), Inches(2.9), W - 3 * MARGIN,
                   Inches(1.3), size=40, bold=True, font=t.title_font)
        if s.subtitle:
            self._text(slide, s.subtitle, MARGIN + Inches(0.3), Inches(4.2), W - 3 * MARGIN,
                       Inches(0.8), size=20, color=t.muted)

    def _bullets(self, slide, s: SlideSpec) -> None:
        self._heading(slide, s.title)
        char = "→" if s.layout == "conclusion" else "•"
        self._bullet_box(slide, s.bullets, MARGIN, CONTENT_TOP, W - 2 * MARGIN,
                         CONTENT_BOTTOM - CONTENT_TOP, char=char)

    def _two_column(self, slide, s: SlideSpec) -> None:
        t = self.theme
        self._heading(slide, s.title)
        gap = Inches(0.5)
        col_w = (W - 2 * MARGIN - gap) // 2
        cols = [(s.left_heading, s.bullets), (s.right_heading, s.right_bullets)]
        # Size both cards to the fuller column: ~2 lines per bullet at 18pt.
        lines = max(sum(max(1, len(b.text) // 38 + 1) for b in bl) for _, bl in cols)
        card_h = min(CONTENT_BOTTOM - CONTENT_TOP,
                     Inches(0.25 + (0.65 if any(h for h, _ in cols) else 0) + 0.42 * lines
                            + 0.2 * max(len(bl) for _, bl in cols) + 0.35))
        for i, (head, bullets) in enumerate(cols):
            x = MARGIN + i * (col_w + gap)
            self._rect(slide, x, CONTENT_TOP, col_w, card_h, t.surface)
            top = CONTENT_TOP + Inches(0.25)
            if head:
                self._text(slide, head, x + Inches(0.3), top, col_w - Inches(0.6), Inches(0.5),
                           size=20, bold=True, color=t.accent)
                top += Inches(0.65)
            self._bullet_box(slide, bullets, x + Inches(0.3), top, col_w - Inches(0.6),
                             CONTENT_TOP + card_h - top - Inches(0.1), base=18)

    def _chart(self, slide, s: SlideSpec) -> None:
        assert s.chart is not None
        self._heading(slide, s.title)
        has_side = bool(s.bullets)
        chart_w = Inches(8.1) if has_side else W - 2 * MARGIN
        size = (8.1, 4.6) if has_side else (11.9, 4.6)
        png = render_chart(s.chart, self.asset_dir / f"chart_{self._n}.png", self.theme, size=size)
        slide.shapes.add_picture(str(png), MARGIN, CONTENT_TOP, width=chart_w)
        caption = s.chart.title + self.cites.marker(s.chart.note_ids)
        self._text(slide, caption, MARGIN, CONTENT_TOP + Inches(4.65), chart_w, Inches(0.35),
                   size=12, color=self.theme.muted, align=PP_ALIGN.CENTER)
        if has_side:
            x = MARGIN + chart_w + Inches(0.4)
            self._bullet_box(slide, s.bullets, x, CONTENT_TOP + Inches(0.2), W - MARGIN - x,
                             Inches(4.3), base=17)

    def _quote(self, slide, s: SlideSpec) -> None:
        assert s.quote is not None
        t = self.theme
        self._heading(slide, s.title)
        self._rect(slide, MARGIN, CONTENT_TOP + Inches(0.3), Inches(0.12), Inches(3.2), t.accent)
        self._text(slide, f"“{s.quote.text}”", MARGIN + Inches(0.5), CONTENT_TOP + Inches(0.2),
                   W - 2 * MARGIN - Inches(0.6), Inches(3.4), size=30, italic=True,
                   anchor=MSO_ANCHOR.MIDDLE)
        src = [self.cites.note(r) for r in s.quote.note_ids]
        attribution = ", ".join(dict.fromkeys(n.source_title for n in src if n))
        if attribution:
            self._text(slide, "— " + attribution + self.cites.marker(s.quote.note_ids),
                       MARGIN + Inches(0.5), CONTENT_TOP + Inches(3.75),
                       W - 2 * MARGIN - Inches(0.6), Inches(0.5), size=16, color=t.muted)

    def _sources_slides(self) -> None:
        srcs = self.cites.sources
        if not srcs:
            return
        pages = [srcs[i:i + SOURCES_PER_SLIDE] for i in range(0, len(srcs), SOURCES_PER_SLIDE)]
        for p, page in enumerate(pages, 1):
            slide = self._new_slide()
            self._heading(slide, "Sources" + (f" ({p}/{len(pages)})" if len(pages) > 1 else ""))
            box = slide.shapes.add_textbox(MARGIN, CONTENT_TOP - Inches(0.1), W - 2 * MARGIN,
                                           CONTENT_BOTTOM - CONTENT_TOP + Inches(0.3))
            tf = box.text_frame
            tf.word_wrap = True
            for i, src in enumerate(page):
                para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                para.space_after = Pt(5)
                self._run(para, f"[{src.number}]  ", 15, bold=True, color=self.theme.accent)
                self._run(para, src.title + "  ", 15)
                shown = src.url if len(src.url) <= 95 else src.url[:94] + "…"
                r = self._run(para, shown, 12, color=self.theme.muted)   # link keeps the full URL
                r.hyperlink.address = src.url
            self._footer(slide, [])

    # ── shared pieces ───────────────────────────────────────────────────────
    def _new_slide(self):
        slide = self.prs.slides.add_slide(self._blank)
        fill = slide.background.fill
        fill.solid()
        fill.fore_color.rgb = RGBColor.from_string(self.theme.bg)
        self._n += 1
        return slide

    def _heading(self, slide, title: str) -> None:
        # Headline titles often run long; shrink rather than wrap into the accent bar.
        n = len(title)
        size = 32 if n <= 48 else 27 if n <= 64 else 23 if n <= 85 else 20
        self._text(slide, title, MARGIN, Inches(0.35), W - 2 * MARGIN, Inches(1.15), size=size,
                   bold=True, font=self.theme.title_font, anchor=MSO_ANCHOR.BOTTOM)
        self._rect(slide, MARGIN, Inches(1.55), Inches(0.8), Inches(0.06), self.theme.accent)

    def _footer(self, slide, refs: list[str]) -> None:
        t = self.theme
        nums = self.cites.numbers(refs)
        if nums:
            by_num = {s.number: s for s in self.cites.sources}
            label = "Sources: " + " · ".join(f"[{n}] {by_num[n].domain}" for n in nums)
            self._text(slide, label, MARGIN, Inches(6.85), Inches(10.5), Inches(0.4), size=10,
                       color=t.muted)
        self._text(slide, str(self._n), W - MARGIN - Inches(1), Inches(6.85), Inches(1),
                   Inches(0.4), size=10, color=t.muted, align=PP_ALIGN.RIGHT)

    def _speaker_notes(self, slide, s: SlideSpec) -> None:
        lines = [s.speaker_notes.strip()]
        evidence = []
        for ref in dict.fromkeys(slide_refs(s)):
            note = self.cites.note(ref)
            if note:
                num = self.cites.numbers([ref])
                evidence.append(f"[{num[0]}] “{note.evidence_quote}” — {note.source_title}")
        if evidence:
            lines += ["", "Evidence:", *evidence]
        slide.notes_slide.notes_text_frame.text = "\n".join(lines)

    def _bullet_box(self, slide, bullets: list[Bullet], x, y, w, h, *, base: int = 22,
                    char: str = "•") -> None:
        total = sum(len(b.text) for b in bullets)
        if total <= 180 and len(bullets) <= 4:
            size = base + 4      # few short points: go bigger rather than leave a void
        elif total <= 260:
            size = base
        else:
            size = base - 2 if total <= 420 else base - 4
        box = slide.shapes.add_textbox(x, y, w, h)
        tf = box.text_frame
        tf.word_wrap = True
        for i, b in enumerate(bullets):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.space_after = Pt(size * 0.55)
            para.line_spacing = 1.1
            self._bullet_char(para, char, size)
            self._run(para, b.text, size)
            marker = self.cites.marker(b.note_ids)
            if marker:
                self._run(para, marker, max(size - 8, 10), color=self.theme.accent)

    def _bullet_char(self, para, char: str, size: int) -> None:
        indent = Emu(Inches(0.38))
        pPr = para._p.get_or_add_pPr()
        pPr.set("marL", str(indent))
        pPr.set("indent", str(-indent))
        clr = etree.SubElement(pPr, qn("a:buClr"))
        etree.SubElement(clr, qn("a:srgbClr")).set("val", self.theme.accent)
        etree.SubElement(pPr, qn("a:buSzPct")).set("val", "100000")
        etree.SubElement(pPr, qn("a:buChar")).set("char", char)

    def _run(self, para, text: str, size: int, *, bold: bool = False, italic: bool = False,
             color: str | None = None, font: str | None = None):
        r = para.add_run()
        r.text = text
        f = r.font
        f.size = Pt(size)
        f.bold = bold
        f.italic = italic
        f.name = font or self.theme.body_font
        f.color.rgb = RGBColor.from_string(color or self.theme.text)
        return r

    def _text(self, slide, text: str, x, y, w, h, *, size: int, bold: bool = False,
              italic: bool = False, color: str | None = None, font: str | None = None,
              align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
        box = slide.shapes.add_textbox(x, y, w, h)
        tf = box.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        para = tf.paragraphs[0]
        para.alignment = align
        self._run(para, text, size, bold=bold, italic=italic, color=color, font=font)
        return box

    def _rect(self, slide, x, y, w, h, color: str) -> None:
        shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
        shp.fill.solid()
        shp.fill.fore_color.rgb = RGBColor.from_string(color)
        shp.line.fill.background()
        shp.shadow.inherit = False


def build_deck(outline: Outline, notes: list[Note], path: str | Path, theme: str = "midnight",
               asset_dir: str | Path | None = None) -> BuildResult:
    return DeckBuilder(outline, {n.id: n for n in notes}, theme, asset_dir).build(path)
