"""Outline writer: structured output, plus a validate → feedback → revise loop.

There's no tool loop here, just a multi-turn structured-output conversation.
The model returns an `Outline` as schema-constrained JSON. Deterministic
checks (grounding, density, layout) run on it, and any issues go back as
the next user turn until the outline is clean or attempts run out.

`WriterSession` keeps the conversation, so the orchestrator can ask for
revisions (for example from the critic) and the writer edits its own previous
draft instead of starting over.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib.resources import files
from typing import Any
from urllib.parse import urlparse

from pydantic import ValidationError

from ..deck.schema import Outline
from ..deck.validate import Issue, validate_outline
from ..events import EventBus
from ..models import Note, Usage
from ..providers import Provider, as_provider
from ..store import Store
from ..tools.registry import strict_schema

SYSTEM = files("decksmith.agent").joinpath("prompts/writer.md").read_text()
OUTLINE_SCHEMA = ("Outline", strict_schema(Outline))
AGENT = "writer"


class WriterError(RuntimeError):
    pass


@dataclass
class WriterResult:
    outline: Outline
    issues: list[Issue]
    attempts: int
    usage: Usage = field(default_factory=Usage)


def format_notebook(notes: list[Note]) -> str:
    lines = []
    for n in notes:
        domain = urlparse(n.source_url).netloc.removeprefix("www.")
        lines.append(f"[{n.ref}] {n.claim}\n    evidence: “{n.evidence_quote}” "
                     f"— {n.source_title} ({domain})")
    return "\n".join(lines)


def writer_prompt(topic: str, audience: str, n_slides: int, notes: list[Note],
                  guidance: str | None = None) -> str:
    g = f"\n\nGuidance from the lead editor:\n{guidance}" if guidance else ""
    return (f"Topic: {topic}\nAudience: {audience}\nTarget slide count: {n_slides} "
            f"(not counting the auto-generated sources slide){g}\n\n"
            f"Research notebook ({len(notes)} notes):\n{format_notebook(notes)}")


class WriterSession:
    def __init__(self, llm: Provider | Any, store: Store, bus: EventBus,
                 run_id: str, topic: str, audience: str, n_slides: int, *,
                 model: str | None = None, effort: str = "high",
                 max_attempts: int = 3) -> None:
        self.llm = as_provider(llm)
        self.store, self.bus = store, bus
        self.run_id, self.topic, self.audience, self.n_slides = run_id, topic, audience, n_slides
        self.model = model or self.llm.models.writer
        self.effort, self.max_attempts = effort, max_attempts
        self.messages: list[dict[str, Any]] = []
        self.outline: Outline | None = None
        self.usage = Usage()
        self._seen_note_ids: set[int] = set()

    async def draft(self, guidance: str | None = None) -> WriterResult:
        notes = self._notes()
        self._seen_note_ids = {n.id for n in notes}
        self.messages = [self.llm.user(writer_prompt(
            self.topic, self.audience, self.n_slides, notes, guidance))]
        return await self._iterate()

    async def revise(self, feedback: str) -> WriterResult:
        """Continue the same conversation with feedback. New notes added since the
        last draft (for example from a follow-up research round) are appended."""
        if self.outline is None:
            return await self.draft(feedback)
        notes = self._notes()
        new = [n for n in notes if n.id not in self._seen_note_ids]
        self._seen_note_ids |= {n.id for n in new}
        extra = (f"\n\nNew notes added to the notebook since your last draft:\n"
                 f"{format_notebook(new)}") if new else ""
        self.messages.append(self.llm.user(
            "Revise your outline based on this feedback from the lead editor. "
            "Return the complete outline (all slides).\n\n"
            f"{feedback}{extra}"))
        return await self._iterate()

    def _notes(self) -> list[Note]:
        notes = self.store.query_notes(self.run_id, limit=10_000)
        if not notes:
            raise WriterError("no research notes to write from")
        return notes

    async def _iterate(self) -> WriterResult:
        usage = Usage()
        issues: list[Issue] = []
        outline: Outline | None = None
        attempt = 0
        for attempt in range(1, self.max_attempts + 1):
            turn = await self.llm.complete(model=self.model, system=SYSTEM,
                                           messages=self.messages, effort=self.effort,
                                           max_tokens=32_000, output_schema=OUTLINE_SCHEMA)
            step = turn.usage
            usage.add(step)
            self.store.log_usage(self.run_id, AGENT, self.model, step.input_tokens,
                                 step.output_tokens, step.cache_read_input_tokens,
                                 step.cache_creation_input_tokens, step.cost_usd)

            if turn.stop == "refusal":
                raise WriterError("the model declined to write this outline")
            if turn.stop == "max_tokens":
                raise WriterError("outline was cut off at max_tokens")
            raw = _strip_fences(turn.text)
            self.messages.append(turn.assistant_message)
            try:
                outline = Outline.model_validate_json(raw)
            except ValidationError as e:
                # Rare with schema-constrained output, but recoverable the same way.
                await self.bus.emit(self.run_id, AGENT, "error", message=f"outline JSON invalid: {e}")
                self.messages.append(self.llm.user(
                    f"That JSON did not match the schema: {e}. Return the full corrected outline."))
                continue

            issues = validate_outline(outline, self._seen_note_ids, self.n_slides)
            await self.bus.emit(self.run_id, AGENT, "outline", attempt=attempt,
                                slides=len(outline.slides), issues=[str(i) for i in issues])
            if not issues:
                break
            if attempt < self.max_attempts:
                self.messages.append(self.llm.user(
                    "Automated review found these problems. Return the full corrected "
                    "outline (all slides, not just the changed ones):\n"
                    + "\n".join(f"- {i}" for i in issues)))

        if outline is None:
            raise WriterError("no valid outline produced")
        self.outline = outline
        self.usage.add(usage)
        return WriterResult(outline=outline, issues=issues, attempts=attempt, usage=usage)


async def write_outline(llm: Provider | Any, store: Store, bus: EventBus,
                        run_id: str, topic: str, audience: str, n_slides: int,
                        notes: list[Note] | None = None, *, model: str | None = None,
                        effort: str = "high", max_attempts: int = 3) -> WriterResult:
    """One-shot convenience wrapper (used by the fixed `deck` pipeline)."""
    session = WriterSession(llm, store, bus, run_id, topic, audience, n_slides,
                            model=model, effort=effort, max_attempts=max_attempts)
    return await session.draft()


def _strip_fences(text: str) -> str:
    """Some endpoints wrap JSON in ```json fences even in JSON mode."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t[3:]
        t = t.rsplit("```", 1)[0]
    return t.strip()
