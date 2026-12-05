# DeckSmith

A multi-agent system that researches a topic and builds an evidence-backed PowerPoint deck. It's built on a **hand-written, provider-agnostic tool-use loop** with no agent framework. It runs on Claude, or for free on the Gemini API free tier.

![demo deck](docs/demo-sheet.png)
<sub>The offline demo deck (`decksmith demo`), which uses illustrative sample data.</sub>

> Status: **M1–M3 done.** An Opus orchestrator plans the research, fans out to parallel Sonnet researchers, delegates the outline to a structured-output writer, renders the deck, and loops with a multimodal critic until the deck passes. Next: web UI with a live tool-call timeline (M4), then evals and polish (M5).

## Architecture

```
                         orchestrator  (Opus 5.5 · tool loop)
   ┌──────────────┬───────────┼──────────────┬──────────────┬─────────┐
create_research  spawn_      query_notes   draft_outline   build_deck  review_deck → finish
   _plan         researchers                   │              │            │
                    │  asyncio.gather          ▼              ▼            ▼
      ┌─────────────┼─────────────┐      writer session    renderer     critic (Sonnet 5.5)
 researcher-1  researcher-2  researcher-N  Opus 5.5          pptx +       structured Critique,
 (Sonnet 5.5 tool loops: web_search,       structured output  charts      sees evidence + slide
  web_fetch, arXiv, save_note)             + validator loop               images + overflow lint
      └──────────── notebook (SQLite: claim · quote · URL) ───────────────────┘
```

Each sub-agent has its **own context**. Research transcripts, the outline JSON and the slide images never enter the orchestrator's context; it only sees compact summaries. That is the main reason to use sub-agents, and a test checks it.

## What it shows

| Pattern | Where |
|---|---|
| Hand-written agent loop with every stop reason handled (`tool_use`, `pause_turn`, `refusal`, `max_tokens`, `end_turn`) | [`agent/loop.py`](decksmith/agent/loop.py) |
| Parallel tool calls, with **all** results returned in **one** user message | `AgentLoop.run` |
| Orchestrator → sub-agents fan-out/fan-in, with a concurrency cap and a per-run budget | [`tools/orchestration.py`](decksmith/tools/orchestration.py) |
| Three agent shapes from the same parts: tool loop (researcher, orchestrator), multi-turn structured output (writer), multimodal structured output (critic) | [`agent/`](decksmith/agent) |
| One Pydantic model → strict tool schema, output schema, validation and typed args | [`tools/registry.py`](decksmith/tools/registry.py), [`deck/schema.py`](decksmith/deck/schema.py) |
| Reflection: a deterministic validator plus an LLM critic, with the pass rule enforced in code (not trusted to the model) | [`deck/validate.py`](decksmith/deck/validate.py), [`agent/critic.py`](decksmith/agent/critic.py) |
| Grounding: every bullet, chart and quote cites a saved note; the critic checks each claim against its quote | validator + critic |
| Failures sent back to the model (`is_error`) so it can recover instead of crashing | `AgentLoop._run_tool` |
| Provider-agnostic: Claude (adaptive thinking, caching, refusal fallback, hosted web tools) or any OpenAI-compatible API (Gemini free tier) | [`providers/`](decksmith/providers) |
| Client-side web tools with SSRF protection (every redirect hop checked), optional Firecrawl | [`tools/web.py`](decksmith/tools/web.py) |
| Renderer drawn from scratch + headless preview/overflow lint (also the critic's eyes) | [`render/`](decksmith/render) |
| Observability: every tool call, note and token count is logged to SQLite, streamed on an event bus, with per-agent cost | [`store/db.py`](decksmith/store/db.py), [`events.py`](decksmith/events.py) |

## Providers

| Provider | Cost | Web research | Notes |
|---|---|---|---|
| `gemini` | **free tier** (rate-limited) | DuckDuckGo search + built-in fetcher, or Firecrawl (free plan) | Gemini 4 Hydrogen leads, Gemini 3.8 Flash for workers. On the free tier, Google may use prompts to improve its products. |
| `openrouter` | free `:free` models: 50 requests/day (1,000/day after a one-time $10 credit) | same as gemini | Nemotron 3.5 Super VL leads, Gemma 4 31B for researchers. Use `--budget lite` on the 50/day tier. |
| `anthropic` | paid API credits | Anthropic-hosted web search/fetch | Opus 5.5 leads, Sonnet 5.5 for workers; adaptive thinking, prompt caching, refusal fallback |

Everything above the [`providers/`](decksmith/providers) layer (agents, tools, validator, renderer, tests) is the same for both. The loop only sees normalized `Turn`s, and each provider owns its message format: one tool-results message on Claude, one `tool` message per call on OpenAI-compatible APIs.

## Run it

```bash
python3.13 -m venv .venv && .venv/bin/pip install -e ".[dev]"

.venv/bin/python -m decksmith demo                      # offline sample deck
.venv/bin/python -m decksmith preview runs/demo/demo-midnight.pptx

cp .env.example .env        # add a free GEMINI_API_KEY (and optionally FIRECRAWL_API_KEY)
.venv/bin/python -m decksmith doctor                     # checks key, tools, JSON, images
.venv/bin/python -m decksmith run "solid-state batteries in 2026" \
    --audience "investors" --slides 6 --theme paper      # --provider gemini|openrouter|anthropic
    # add --budget lite for tight free tiers (2 researchers, 1 review, ~30-45 requests)

# simpler fixed pipelines (no orchestrator)
.venv/bin/python -m decksmith deck "topic" -q "sub-question" -q "another"
.venv/bin/python -m decksmith research "topic" -q "..."   # notes only
.venv/bin/python -m decksmith build <run_id>               # deck from saved notes

.venv/bin/python -m pytest      # 52 offline tests with scripted fake clients
```

Each run writes `runs/<run_id>/deck-v1.pptx`, `deck-v2.pptx` and so on (one per revision), plus `deck.pptx` as the latest copy. The trace is in `runs/decksmith.db` (`notes`, `tool_calls`, `usage`, `decks`).

Budgets per run: at most 8 researchers (5 at a time), 2 critic reviews, and 3 validator attempts per draft.
