"""Critic subagent: multimodal review of a rendered deck → structured Critique.

The critic sees:
  * the outline as text, with the evidence quote of every note each point cites,
    so it can check faithfulness claim by claim
  * a PNG of every slide (from the headless preview renderer)
  * the renderer's automated overflow warnings
and returns a schema-constrained Critique (score, verdict, issues with fixes).
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..deck.schema import Outline, SlideSpec, parse_ref, slide_refs
from ..events import EventBus
from ..models import Note, Usage
from ..providers import Provider, as_provider, image_part
from ..render.preview import LayoutWarning, render_preview
from ..store import Store
from ..tools.registry import strict_schema
from .writer import _strip_fences

SYSTEM = files("decksmith.agent").joinpath("prompts/critic.md").read_text()
AGENT = "critic"
MAX_IMAGES = 16
PASS_SCORE = 8

IssueType = Literal["unsupported_claim", "weak_evidence", "missing_coverage", "narrative",
                    "unclear", "too_dense", "off_topic", "layout", "weak_visual"]


class CritiqueIssue(BaseModel):
    slide: int = Field(description="1-based slide number; 0 for deck-level issues")
    type: IssueType
    severity: Literal["high", "medium", "low"]
    problem: str
    fix: str = Field(description="Specific, actionable change")


class Critique(BaseModel):
    score: int = Field(description="Overall quality 1-10")
    verdict: Literal["pass", "revise"]
    strengths: list[str]
    issues: list[CritiqueIssue]

    def normalized(self) -> "Critique":
        """Enforce the pass rule in code instead of trusting the model's verdict."""
        score = max(1, min(10, self.score))
        high = any(i.severity == "high" for i in self.issues)
        verdict = "pass" if score >= PASS_SCORE and not high else "revise"
        return self.model_copy(update={"score": score, "verdict": verdict})

    def as_feedback(self) -> str:
        order = {"high": 0, "medium": 1, "low": 2}
        lines = [f"Critic score {self.score}/10 ({self.verdict})."]
        for i in sorted(self.issues, key=lambda i: order[i.severity]):
            where = f"slide {i.slide}" if i.slide else "deck"
            lines.append(f"- [{i.severity}] {where} · {i.type}: {i.problem} → FIX: {i.fix}")
        return "\n".join(lines)


CRITIQUE_SCHEMA = ("Critique", strict_schema(Critique))


@dataclass
class CriticResult:
    critique: Critique
    warnings: list[LayoutWarning]
    usage: Usage


def describe_slide(i: int, s: SlideSpec) -> str:
    def fmt(b) -> str:
        return f"    - {b.text}  (cites {', '.join(b.note_ids) or 'nothing'})"

    out = [f"Slide {i} [{s.layout}] “{s.title}”" + (f" — {s.subtitle}" if s.subtitle else "")]
    if s.left_heading or s.right_heading:
        out.append(f"  left: {s.left_heading} | right: {s.right_heading}")
    out += [fmt(b) for b in s.bullets]
    if s.right_bullets:
        out.append("  right column:")
        out += [fmt(b) for b in s.right_bullets]
    if s.chart:
        c = s.chart
        series = "; ".join(f"{ser.name}: {ser.values}" for ser in c.series)
        out.append(f"  chart ({c.kind}) “{c.title}” labels={c.labels} {series} "
                   f"unit={c.unit} (cites {', '.join(c.note_ids)})")
    if s.quote:
        out.append(f"  quote: “{s.quote.text}” (cites {', '.join(s.quote.note_ids)})")
    return "\n".join(out)


def critic_content(outline: Outline, notes: dict[int, Note], images: list[Path],
                   warnings: list[LayoutWarning], focus: str | None = None
                   ) -> list[dict[str, Any]]:
    slides_txt = "\n\n".join(describe_slide(i, s) for i, s in enumerate(outline.slides, 1))
    cited = []
    for ref in dict.fromkeys(r for s in outline.slides for r in slide_refs(s)):
        n = notes.get(parse_ref(ref) or -1)
        if n:
            cited.append(f"[{n.ref}] {n.claim}\n    evidence: “{n.evidence_quote}” — {n.source_title}")
    lint = "\n".join(f"- {w}" for w in warnings) or "- none"
    header = (f"Deck: “{outline.deck_title}” — {outline.subtitle}\nAudience: {outline.audience}\n"
              + (f"Reviewer focus requested by the lead editor: {focus}\n" if focus else "")
              + f"\n## Outline\n{slides_txt}\n\n## Evidence for cited notes\n" + "\n".join(cited)
              + f"\n\n## Automated layout warnings\n{lint}\n\n## Rendered slides\n"
              "(Images follow in order. The last slide(s) are the auto-generated sources list. "
              "The renderer is approximate, so fonts may differ slightly from PowerPoint.)")
    content: list[dict[str, Any]] = [{"type": "text", "text": header}]
    for i, p in enumerate(images[:MAX_IMAGES], 1):
        content.append({"type": "text", "text": f"Slide {i}:"})
        content.append(image_part(p.read_bytes()))
    return content


async def review_deck(llm: Provider | Any, store: Store, bus: EventBus,
                      run_id: str, outline: Outline, pptx_path: str | Path, *,
                      focus: str | None = None, model: str | None = None,
                      effort: str = "high") -> CriticResult:
    llm = as_provider(llm)
    model = model or llm.models.critic
    pptx_path = Path(pptx_path)
    images, warnings = render_preview(pptx_path, pptx_path.with_name(pptx_path.stem + "-preview"),
                                      width_px=1000)
    notes = {n.id: n for n in store.query_notes(run_id, limit=10_000)}
    turn = await llm.complete(
        model=model, system=SYSTEM, effort=effort, max_tokens=16_000,
        output_schema=CRITIQUE_SCHEMA,
        messages=[llm.user(critic_content(outline, notes, images, warnings, focus))])
    usage = turn.usage
    store.log_usage(run_id, AGENT, model, usage.input_tokens, usage.output_tokens,
                    usage.cache_read_input_tokens, usage.cache_creation_input_tokens,
                    usage.cost_usd)
    if turn.stop in ("refusal", "max_tokens"):
        raise RuntimeError(f"critic stopped with {turn.stop}")
    raw = _strip_fences(turn.text)
    critique = Critique.model_validate_json(raw).normalized()
    await bus.emit(run_id, AGENT, "critique", score=critique.score, verdict=critique.verdict,
                   issues=len(critique.issues))
    return CriticResult(critique=critique, warnings=warnings, usage=usage)
