"""Deck data model: the contract between the writer agent and the renderer.

The same Pydantic models produce (a) the structured-output schema the writer
must follow, (b) the `create_outline` tool's input schema, and (c) the typed
object the PPTX renderer consumes.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Layout = Literal["title", "section", "bullets", "chart", "two_column", "quote", "conclusion"]
ChartKind = Literal["bar", "barh", "line", "pie"]


class Bullet(BaseModel):
    text: str = Field(description="One concise point, ideally under 18 words")
    note_ids: list[str] = Field(description="Note ids that support this point, e.g. ['n3']")


class ChartSeries(BaseModel):
    name: str = Field(description="Legend label for this series")
    values: list[float] = Field(description="One value per label, same order as labels")


class ChartSpec(BaseModel):
    kind: ChartKind
    title: str
    labels: list[str] = Field(description="Category or x-axis labels")
    series: list[ChartSeries] = Field(description="1-3 series; pie charts use exactly 1")
    unit: str | None = Field(description="Unit for values, e.g. 'Wh/kg', '%', 'USD bn'")
    note_ids: list[str] = Field(description="Notes the numbers come from")


class SlideSpec(BaseModel):
    layout: Layout = Field(description=(
        "title: opening slide (title + subtitle). section: divider. bullets: 3-5 points. "
        "chart: a chart plus up to 3 supporting bullets. two_column: compare two things "
        "(bullets = left, right_bullets = right). quote: one striking cited statement in "
        "`quote`. conclusion: key takeaways."))
    title: str
    subtitle: str | None = Field(description="Only for title/section slides; otherwise null")
    bullets: list[Bullet]
    left_heading: str | None = Field(description="two_column only")
    right_heading: str | None = Field(description="two_column only")
    right_bullets: list[Bullet] = Field(description="two_column only; otherwise []")
    chart: ChartSpec | None = Field(description="chart layout only; otherwise null")
    quote: Bullet | None = Field(description="quote layout only; otherwise null")
    speaker_notes: str = Field(description="2-4 sentences the presenter would say")


class Outline(BaseModel):
    deck_title: str
    subtitle: str
    audience: str
    slides: list[SlideSpec]

    def all_note_refs(self) -> list[str]:
        """Note refs in order of first appearance (drives source numbering)."""
        seen: dict[str, None] = {}
        for s in self.slides:
            for ref in slide_refs(s):
                seen.setdefault(ref, None)
        return list(seen)


def slide_refs(s: SlideSpec) -> list[str]:
    refs: list[str] = []
    for b in [*s.bullets, *s.right_bullets, *([s.quote] if s.quote else [])]:
        refs += b.note_ids
    if s.chart:
        refs += s.chart.note_ids
    return refs


def parse_ref(ref: str) -> int | None:
    r = ref.strip().strip("[]").lstrip("nN")
    return int(r) if r.isdigit() else None
