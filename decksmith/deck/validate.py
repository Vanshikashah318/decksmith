"""Deterministic outline checks: grounding, density, layout consistency.

These run before anything is rendered. The issues are fed back to the writer
model so it can fix its own outline (and, in M3, they feed the critic too).
"""

from __future__ import annotations

from dataclasses import dataclass

from .schema import Outline, SlideSpec, parse_ref

MAX_BULLETS = 6
MAX_WORDS = 28
UNCITED_OK = {"title", "section"}


@dataclass
class Issue:
    slide: int          # 1-based; 0 = deck-level
    kind: str           # uncited | unknown_note | too_dense | layout | chart | count
    message: str

    def __str__(self) -> str:
        where = f"slide {self.slide}" if self.slide else "deck"
        return f"[{where}] {self.kind}: {self.message}"


def validate_outline(outline: Outline, valid_note_ids: set[int],
                     n_slides: int | None = None) -> list[Issue]:
    issues: list[Issue] = []
    if n_slides and abs(len(outline.slides) - n_slides) > 1:
        issues.append(Issue(0, "count", f"{len(outline.slides)} slides; requested {n_slides}"))
    if outline.slides and outline.slides[0].layout != "title":
        issues.append(Issue(1, "layout", "first slide must use the 'title' layout"))
    for i, s in enumerate(outline.slides, 1):
        issues += _check_slide(i, s, valid_note_ids)
    return issues


def _check_slide(i: int, s: SlideSpec, valid: set[int]) -> list[Issue]:
    out: list[Issue] = []

    def check_refs(refs: list[str], what: str) -> None:
        if not refs and s.layout not in UNCITED_OK:
            out.append(Issue(i, "uncited", f"{what} has no note_ids"))
        for r in refs:
            n = parse_ref(r)
            if n is None or n not in valid:
                out.append(Issue(i, "unknown_note", f"{what} cites {r!r}, which is not a saved note"))

    for b in [*s.bullets, *s.right_bullets]:
        check_refs(b.note_ids, f"bullet “{_clip(b.text)}”")
        if len(b.text.split()) > MAX_WORDS:
            out.append(Issue(i, "too_dense", f"bullet “{_clip(b.text)}” is over {MAX_WORDS} words"))
    if len(s.bullets) > MAX_BULLETS or len(s.right_bullets) > MAX_BULLETS:
        out.append(Issue(i, "too_dense", f"more than {MAX_BULLETS} bullets in a column"))

    if s.layout == "chart":
        if s.chart is None:
            out.append(Issue(i, "layout", "chart layout without a chart"))
        else:
            check_refs(s.chart.note_ids, "chart")
            out += _check_chart(i, s)
        if len(s.bullets) > 3:
            out.append(Issue(i, "too_dense", "chart slides allow at most 3 bullets"))
    elif s.chart is not None:
        out.append(Issue(i, "layout", f"chart given on a '{s.layout}' slide; use layout 'chart'"))

    if s.layout == "two_column" and (not s.bullets or not s.right_bullets):
        out.append(Issue(i, "layout", "two_column needs both bullets and right_bullets"))
    if s.layout == "quote":
        if s.quote is None:
            out.append(Issue(i, "layout", "quote layout without a quote"))
        else:
            check_refs(s.quote.note_ids, "quote")
    if s.layout in ("bullets", "conclusion") and not s.bullets:
        out.append(Issue(i, "layout", f"{s.layout} slide has no bullets"))
    return out


def _check_chart(i: int, s: SlideSpec) -> list[Issue]:
    c = s.chart
    assert c is not None
    out = []
    if not c.labels or not c.series:
        out.append(Issue(i, "chart", "chart needs labels and at least one series"))
    for ser in c.series:
        if len(ser.values) != len(c.labels):
            out.append(Issue(i, "chart", f"series '{ser.name}' has {len(ser.values)} values "
                                         f"for {len(c.labels)} labels"))
    if c.kind == "pie" and len(c.series) != 1:
        out.append(Issue(i, "chart", "pie charts take exactly one series"))
    if c.kind == "pie" and any(v < 0 for ser in c.series for v in ser.values):
        out.append(Issue(i, "chart", "pie values must be non-negative"))
    return out


def _clip(t: str, n: int = 40) -> str:
    return t if len(t) <= n else t[: n - 1] + "…"
