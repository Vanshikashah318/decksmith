"""CLI.

    decksmith run "topic" --slides 8 --audience investors  # full multi-agent run
    decksmith research "topic" -q "sub-question"          # one researcher agent → notes
    decksmith deck "topic" -q q1 -q q2 --slides 8         # research → outline → .pptx
    decksmith build RUN_ID --slides 8                     # outline + .pptx from saved notes
    decksmith demo                                        # offline renderer demo
    decksmith preview deck.pptx                           # PNG previews + overflow lint
    decksmith doctor                                      # check API key + provider features
    decksmith serve                                       # web UI at http://127.0.0.1:8000

Provider: --provider anthropic|gemini (default: $DECKSMITH_PROVIDER, else whichever
key is set). Keys can live in a .env file in the working directory.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import textwrap
from pathlib import Path

import anthropic
import openai

from .agent.researcher import run_researcher
from .agent.writer import WriterError, write_outline
from .config import DATA_DIR
from .events import EventBus, console_renderer
from .models import Usage
from .providers import PROVIDERS, Provider, ProviderExhausted, get_provider
from .render import THEMES, build_deck
from .store import Store


def _llm(args: argparse.Namespace) -> Provider:
    return get_provider(getattr(args, "provider", None))


def _setup(args: argparse.Namespace) -> tuple[Store, EventBus]:
    store = Store(args.db)
    bus = EventBus()
    bus.subscribe(console_renderer(verbose=getattr(args, "verbose", False)))
    return store, bus


def _print_usage(label: str, u: Usage) -> None:
    print(f"{label}: tokens in={u.input_tokens} out={u.output_tokens} "
          f"cache_read={u.cache_read_input_tokens} cost=${u.cost_usd:.4f}")


async def _research(client, store, bus, run_id, topic, questions, model) -> Usage:
    total = Usage()
    for i, q in enumerate(questions, 1):
        name = f"researcher-{i}" if len(questions) > 1 else "researcher"
        print(f"\n▶ {name}: {q}")
        res = await run_researcher(client, store, bus, run_id, topic, q, name=name, model=model)
        total.add(res.usage)
        if res.status != "finished":
            print(f"  ({name} ended with status={res.status})")
    return total


async def _write_and_build(client, store, bus, run_id, topic, args) -> tuple[Path, Usage]:
    notes = store.query_notes(run_id, limit=10_000)
    print(f"\n▶ writer: outlining {args.slides} slides from {len(notes)} notes")
    wr = await write_outline(client, store, bus, run_id, topic, args.audience, args.slides,
                             notes, model=args.writer_model)
    if wr.issues:
        print(f"  outline still has {len(wr.issues)} issue(s) after {wr.attempts} attempts:")
        for i in wr.issues:
            print(f"   - {i}")
    out = Path(args.out) if args.out else DATA_DIR / run_id / "deck.pptx"
    res = build_deck(wr.outline, notes, out, args.theme, out.parent / "assets")
    store.save_deck(run_id, wr.outline.model_dump_json(), str(res.path), args.theme)
    print(f"\n✓ wrote {res.path}  ({res.n_slides} slides, {len(res.sources)} sources)")
    return res.path, wr.usage


def _guard(fn):
    async def wrapped(args):
        try:
            return await fn(args)
        except (anthropic.AuthenticationError, openai.AuthenticationError,
                openai.PermissionDeniedError) as e:
            print(f"Authentication failed ({type(e).__module__.split('.')[0]}): check your API key. "
                  "Run `decksmith doctor` for details.", file=sys.stderr)
            return 2
        except ProviderExhausted as e:
            run_id = getattr(args, "_run_id", None)
            print(f"\n⛔ Stopped: {e}.", file=sys.stderr)
            print("   Free tiers have small daily per-model limits. Your work so far is saved.",
                  file=sys.stderr)
            if run_id:
                n = Store(args.db).count_notes(run_id)
                print(f"   Run {run_id} has {n} research notes. When the quota resets, finish the "
                      f"deck without re-researching:\n     decksmith build {run_id}", file=sys.stderr)
            return 3
        except RuntimeError as e:   # e.g. missing key
            print(f"error: {e}", file=sys.stderr)
            return 2
        except (anthropic.APIError, openai.APIError, WriterError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    return wrapped


@_guard
async def cmd_research(args: argparse.Namespace) -> int:
    store, bus = _setup(args)
    run_id = store.create_run(args.topic)
    args._run_id = run_id
    questions = args.question or [f"What are the most important current facts about: {args.topic}?"]
    print(f"run {run_id}")
    usage = await _research(_llm(args), store, bus, run_id, args.topic,
                            questions, args.model)
    notes = store.query_notes(run_id, limit=500)
    print(f"\n── {len(notes)} notes ─────────────────────────────────────────")
    for n in notes:
        print(f"[{n.ref}] {n.claim}")
        print(textwrap.indent(f"“{n.evidence_quote}”\n{n.source_title} — {n.source_url}", "      "))
    _print_usage("\nresearch", usage)
    print(f"\nnext: decksmith build {run_id}")
    store.set_run_status(run_id, "researched")
    return 0 if notes else 1


@_guard
async def cmd_deck(args: argparse.Namespace) -> int:
    store, bus = _setup(args)
    client = _llm(args)
    run_id = store.create_run(args.topic)
    args._run_id = run_id
    questions = args.question or [f"What are the most important current facts about: {args.topic}?"]
    print(f"run {run_id}")
    r_usage = await _research(client, store, bus, run_id, args.topic, questions, args.model)
    _, w_usage = await _write_and_build(client, store, bus, run_id, args.topic, args)
    _print_cost_table(store, run_id)
    store.set_run_status(run_id, "done")
    return 0


@_guard
async def cmd_build(args: argparse.Namespace) -> int:
    store, bus = _setup(args)
    run = store.get_run(args.run_id)
    args._run_id = args.run_id
    if run is None:
        print(f"no run {args.run_id!r} in {args.db}", file=sys.stderr)
        return 1
    _, usage = await _write_and_build(_llm(args), store, bus, args.run_id,
                                      run["topic"], args)
    _print_usage("writer", usage)
    store.set_run_status(args.run_id, "done")
    return 0


def _print_cost_table(store: Store, run_id: str) -> None:
    rows = store.usage_by_agent(run_id)
    if not rows:
        return
    print(f"\n{'agent':<16}{'model':<20}{'calls':>6}{'in':>10}{'out':>9}{'cache_rd':>10}{'cost':>10}")
    total = 0.0
    for r in rows:
        total += r["cost_usd"] or 0
        print(f"{r['agent']:<16}{r['model']:<20}{r['calls']:>6}{r['input_tokens']:>10}"
              f"{r['output_tokens']:>9}{r['cache_read']:>10}{r['cost_usd']:>10.4f}")
    print(f"{'total':<72}{total:>10.4f}")


@_guard
async def cmd_run(args: argparse.Namespace) -> int:
    from .agent.orchestrator import run_orchestrator
    store, bus = _setup(args)
    run_id = store.create_run(args.topic)
    args._run_id = run_id
    llm = _llm(args)
    print(f"run {run_id} · provider={llm.name} · orchestrator={args.model or llm.models.orchestrator}\n")
    res = await run_orchestrator(llm, store, bus, run_id, args.topic,
                                 args.audience, args.slides, args.theme, model=args.model,
                                 budget=args.budget)
    out = res.agent.output if isinstance(res.agent.output, dict) else {}
    print(f"\n── result: {res.agent.status} after {res.agent.steps} orchestrator steps")
    if out:
        print(f"deck:    {out['deck_path'] or '(none: research produced no notes)'}")
        print(f"review:  {out['score']}/10 ({out['verdict']}) after {out['reviews']} review(s), "
              f"{out['researchers']} researchers, {store.count_notes(run_id)} notes")
        print("\n" + textwrap.fill(out["summary"], 100))
    _print_cost_table(store, run_id)
    store.set_run_status(run_id, "done" if res.agent.status == "finished" else res.agent.status)
    return 0 if res.agent.status == "finished" else 1


def cmd_demo(args: argparse.Namespace) -> int:
    from .demo import seed
    store = Store()
    run_id, outline = seed(store)
    out = Path(args.out or DATA_DIR / "demo" / f"demo-{args.theme}.pptx")
    res = build_deck(outline, store.query_notes(run_id), out, args.theme, out.parent / "assets")
    print(f"✓ wrote {res.path}  ({res.n_slides} slides, {len(res.sources)} sources)")
    return 0


def cmd_preview(args: argparse.Namespace) -> int:
    from .render.preview import contact_sheet, render_preview
    src = Path(args.pptx)
    out_dir = Path(args.out) if args.out else src.with_name(src.stem + "-preview")
    paths, warnings = render_preview(src, out_dir)
    sheet = contact_sheet(paths, out_dir / "sheet.png")
    print(f"✓ {len(paths)} slide images in {out_dir}/  ·  contact sheet: {sheet}")
    for w in warnings:
        print(f"  ⚠ {w}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="decksmith")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, *, research: bool = False, write: bool = False):
        sp.add_argument("--db", default=str(DATA_DIR / "decksmith.db"))
        sp.add_argument("-v", "--verbose", action="store_true", help="print model text")
        sp.add_argument("--provider", choices=PROVIDERS, help="LLM provider (default: auto)")
        if research:
            sp.add_argument("-q", "--question", action="append",
                            help="sub-question to research (repeatable)")
            sp.add_argument("--model", help="researcher model (default: provider's worker model)")
        if write:
            sp.add_argument("--slides", type=int, default=8)
            sp.add_argument("--audience", default="a general professional audience")
            sp.add_argument("--theme", default="midnight", choices=sorted(THEMES))
            sp.add_argument("--writer-model", help="default: provider's writer model")
            sp.add_argument("-o", "--out", help="output .pptx path")

    o = sub.add_parser("run", help="full multi-agent run: plan → parallel research → "
                                   "write → build → critique/revise")
    o.add_argument("topic")
    o.add_argument("--slides", type=int, default=8)
    o.add_argument("--audience", default="a general professional audience")
    o.add_argument("--theme", default="midnight", choices=sorted(THEMES))
    o.add_argument("--model", help="orchestrator model (default: provider's)")
    o.add_argument("--budget", choices=["full", "lite"], default=os.getenv("DECKSMITH_BUDGET", "full"),
                   help="lite: 2 researchers, 1 review, short loops (~30-45 requests; "
                        "fits free tiers like OpenRouter's 50/day)")
    common(o)

    r = sub.add_parser("research", help="run researcher agent(s) and save notes")
    r.add_argument("topic")
    common(r, research=True)

    d = sub.add_parser("deck", help="research a topic and build a deck")
    d.add_argument("topic")
    common(d, research=True, write=True)

    b = sub.add_parser("build", help="outline + render a deck from a run's saved notes")
    b.add_argument("run_id")
    common(b, write=True)

    m = sub.add_parser("demo", help="render the offline demo deck (no API key needed)")
    m.add_argument("--theme", default="midnight", choices=sorted(THEMES))
    m.add_argument("-o", "--out")

    sv = sub.add_parser("serve", help="start the web UI (http://127.0.0.1:8000)")
    sv.add_argument("--port", type=int, default=8000)

    dr = sub.add_parser("doctor", help="check the API key and provider features (cheap calls)")
    dr.add_argument("--provider", choices=PROVIDERS)

    v = sub.add_parser("preview", help="render a .pptx to PNGs + contact sheet, flag overflow")
    v.add_argument("pptx")
    v.add_argument("-o", "--out", help="output directory")

    args = p.parse_args(argv)
    if args.cmd == "demo":
        return cmd_demo(args)
    if args.cmd == "preview":
        return cmd_preview(args)
    if args.cmd == "serve":
        from .server import serve
        serve(port=args.port)
        return 0
    if args.cmd == "doctor":
        from .doctor import run_doctor
        return asyncio.run(run_doctor(args.provider))
    cmds = {"run": cmd_run, "research": cmd_research, "deck": cmd_deck, "build": cmd_build}
    return asyncio.run(cmds[args.cmd](args))


if __name__ == "__main__":
    raise SystemExit(main())
