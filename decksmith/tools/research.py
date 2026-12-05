"""Research tools: arXiv search, note-taking, note retrieval, and the researcher's hand-off."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field

from .registry import ToolContext, tool

ARXIV_API = "https://export.arxiv.org/api/query"
_ATOM = {"a": "http://www.w3.org/2005/Atom"}


# ── search_arxiv ─────────────────────────────────────────────────────────────
class SearchArxivInput(BaseModel):
    query: str = Field(description="Keywords, e.g. 'solid-state battery electrolyte dendrite'")
    max_results: int = Field(description="Number of papers to return, 1-10", ge=1, le=10)


@tool(description="""
Search arXiv for academic papers. Use this when the topic is scientific or technical
and you need primary research (methods, benchmarks, recent findings) rather than news.
Returns title, authors, publish date, abstract and URL for each paper. Abstracts are
citable evidence; use web_fetch on the URL if you need more than the abstract.
""")
async def search_arxiv(args: SearchArxivInput, ctx: ToolContext) -> list[dict]:
    params = {"search_query": arxiv_query(args.query), "start": 0,
              "max_results": args.max_results, "sortBy": "relevance"}
    async with httpx.AsyncClient(timeout=20) as http:
        resp = await http.get(ARXIV_API, params=params)
        resp.raise_for_status()
    return parse_arxiv(resp.text)


def arxiv_query(q: str) -> str:
    """'solid-state battery' → 'all:solid-state AND all:battery' (arXiv ORs bare terms)."""
    terms = [t.replace('"', "") for t in q.split() if t.strip('"')]
    return " AND ".join(f"all:{t}" for t in terms)


def parse_arxiv(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    out = []
    for e in root.findall("a:entry", _ATOM):
        def text(tag: str) -> str:
            el = e.find(tag, _ATOM)
            return " ".join((el.text or "").split()) if el is not None else ""
        abstract = text("a:summary")
        out.append({
            "title": text("a:title"),
            "authors": [" ".join((a.text or "").split())
                        for a in e.findall("a:author/a:name", _ATOM)][:4],
            "published": text("a:published")[:10],
            "url": text("a:id"),
            "abstract": abstract[:1200] + ("…" if len(abstract) > 1200 else ""),
        })
    return out


# ── save_note ────────────────────────────────────────────────────────────────
class SaveNoteInput(BaseModel):
    claim: str = Field(description="One self-contained factual claim, in your own words. "
                                   "Include numbers, dates and units where relevant.")
    evidence_quote: str = Field(description="Short verbatim quote from the source that supports the claim")
    source_url: str = Field(description="URL of the page or paper the quote came from")
    source_title: str = Field(description="Title of the source page or paper")


@tool(description="""
Save one fact you found, with its evidence and source, to the shared research notebook.
Call this every time you find a claim worth putting on a slide: one call per claim,
several calls in parallel is fine. Only save claims backed by a source you actually
read in a search result, fetched page, or arXiv abstract. Never save claims from memory.
Returns the note_id; later slides cite facts by these ids.
""")
async def save_note(args: SaveNoteInput, ctx: ToolContext) -> dict:
    url = urlparse(args.source_url)
    if url.scheme not in ("http", "https") or not url.netloc:
        raise ValueError(f"source_url must be an http(s) URL, got {args.source_url!r}")
    if len(args.evidence_quote.strip()) < 15:
        raise ValueError("evidence_quote is too short; quote the sentence that supports the claim")
    sub_q = ctx.extras.get("sub_question", "")
    note_id, created = ctx.store.add_note(
        ctx.run_id, ctx.agent, sub_q, args.claim.strip(), args.evidence_quote.strip(),
        args.source_url.strip(), args.source_title.strip())
    await ctx.bus.emit(ctx.run_id, ctx.agent, "note", note_id=note_id,
                       claim=args.claim, source_url=args.source_url)
    return {"note_id": f"n{note_id}", "duplicate": not created}


# ── query_notes ──────────────────────────────────────────────────────────────
class QueryNotesInput(BaseModel):
    keyword: str | None = Field(description="Substring to match in claims, quotes or titles; null for all")
    limit: int = Field(description="Max notes to return, 1-100", ge=1, le=100)


@tool(description="""
Search the research notebook for notes saved so far in this run. Use it before writing
an outline to see what evidence exists, or to find note_ids to cite for a point.
""")
async def query_notes(args: QueryNotesInput, ctx: ToolContext) -> list[dict]:
    notes = ctx.store.query_notes(ctx.run_id, keyword=args.keyword, limit=args.limit)
    return [{"note_id": n.ref, "claim": n.claim, "source": n.source_title,
             "url": n.source_url} for n in notes]


# ── submit_findings (terminal) ───────────────────────────────────────────────
class SubmitFindingsInput(BaseModel):
    summary: str = Field(description="3-6 sentence synthesis answering the sub-question, "
                                     "citing note ids inline like [n3]")
    note_ids: list[str] = Field(description="All note ids you saved, e.g. ['n1','n4']")
    gaps: list[str] = Field(description="Important things you could not find good sources for")


@tool(terminal=True, description="""
Hand your findings back to the orchestrator and finish. Call this exactly once, after
you have saved enough notes to answer the sub-question (usually 4-8 notes from at
least 3 different sources). Every id in note_ids must come from a save_note result.
""")
async def submit_findings(args: SubmitFindingsInput, ctx: ToolContext) -> dict:
    ids = [_parse_ref(r) for r in args.note_ids]
    found = {n.id for n in ctx.store.get_notes(ctx.run_id, [i for i in ids if i is not None])}
    unknown = [r for r, i in zip(args.note_ids, ids) if i not in found]
    if unknown:
        raise ValueError(f"unknown note ids {unknown}; only cite ids returned by save_note")
    return args.model_dump()


def _parse_ref(ref: str) -> int | None:
    ref = ref.strip().lstrip("nN")
    return int(ref) if ref.isdigit() else None


RESEARCH_TOOLS = [search_arxiv, save_note, submit_findings]
