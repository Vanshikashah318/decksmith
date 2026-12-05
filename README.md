# DeckSmith

**Type a topic and get a researched, cited PowerPoint deck.** DeckSmith is a small multi-agent system. A lead agent plans the research, parallel researcher agents search and read the web, a writer drafts the slides, and a critic reviews the rendered deck and sends it back for fixes. Every fact on every slide links to the source it came from.

It's built on a **hand-written, provider-agnostic agent loop** with no agent framework, and it runs **for free** on the Gemini or OpenRouter free tiers (or on Claude).

![example deck](docs/example-deck.png)
<sub>A real deck produced by DeckSmith (“solid-state batteries”, for investors): 12 web-sourced notes, all bullets cited, plus a sources slide.</sub>

---

## Quick start

```bash
git clone https://github.com/Vanshikashah318/decksmith.git && cd decksmith
python3 -m venv .venv && source .venv/bin/activate      # Python 3.12+
pip install -e ".[dev]"

cp .env.example .env          # add a free GEMINI_API_KEY and/or OPENROUTER_API_KEY
decksmith serve               # → open http://127.0.0.1:8000
```

In the web UI, type a topic, pick an audience, slide count, theme, budget and provider, and click **Generate deck**. You can watch the agents work live, then preview the slides and download the `.pptx`.

Prefer the terminal?

```bash
decksmith run "the future of nuclear fusion energy" --audience students --slides 6 --budget lite
decksmith demo                 # offline sample deck, no API key needed
```

## How it works

```
                      orchestrator  (lead agent · tool loop)
  ┌───────────────┬───────────┼─────────────┬─────────────┬────────────┐
create_research  spawn_      query_notes  draft_outline  build_deck   review_deck → finish
   _plan         researchers                  │             │            │
                    │ asyncio.gather           ▼             ▼            ▼
      ┌─────────────┼─────────────┐      writer session   renderer     critic
 researcher-1  researcher-2  …  (N)      structured JSON   pptx +       sees the slide
 tool loops: web_search · web_fetch ·    + validator loop  charts       images + the
 arXiv · save_note · submit_findings                                    evidence quotes
      └──────────── notebook (SQLite): claim · verbatim quote · URL ─────────┘
```

1. **Plan.** The orchestrator splits the topic into focused sub-questions for the audience.
2. **Research.** One researcher agent per question runs **in parallel**. Each searches, reads pages and saves *notes*: one claim, an exact supporting quote, and the URL.
3. **Write.** The writer turns the notebook into a structured outline. A deterministic validator rejects uncited bullets, made-up note IDs, broken chart data and crowded slides, and the writer fixes them.
4. **Build.** The renderer produces the `.pptx`: themes, matplotlib charts, citation markers, per-slide source footers, a sources slide, and speaker notes with the evidence quotes.
5. **Review.** The critic looks at rendered images of every slide and checks each claim against its quote. It returns a score and fixes, and a revision loop runs until the deck passes or the budget runs out.

Each sub-agent has its **own context**. The orchestrator only sees short summaries, never the raw pages or the outline JSON, and a test enforces this.

## What it demonstrates

| Pattern | Where |
|---|---|
| Hand-written agent loop: every stop reason handled, parallel tool calls with all results returned together, errors fed back to the model so it can recover | [`agent/loop.py`](decksmith/agent/loop.py) |
| Orchestrator → sub-agent fan-out/fan-in with concurrency caps and per-run budgets | [`tools/orchestration.py`](decksmith/tools/orchestration.py) |
| Three agent shapes from the same parts: tool loop, multi-turn structured output (writer), multimodal structured output (critic) | [`agent/`](decksmith/agent) |
| One Pydantic model → tool schema, output schema, validation and typed args | [`tools/registry.py`](decksmith/tools/registry.py), [`deck/schema.py`](decksmith/deck/schema.py) |
| Grounding and reflection: a deterministic validator plus an LLM critic, with the pass rule enforced in code | [`deck/validate.py`](decksmith/deck/validate.py), [`agent/critic.py`](decksmith/agent/critic.py) |
| Provider-agnostic: Claude, or any OpenAI-compatible API (Gemini, OpenRouter) behind one interface | [`providers/`](decksmith/providers) |
| Resilience on free tiers: automatic model fallback, quota-aware stopping that keeps saved work (resume with `decksmith build <run_id>`), wrap-up warnings near step limits | [`providers/openai_compat.py`](decksmith/providers/openai_compat.py) |
| Safe web tools: SSRF protection with every redirect hop checked, optional Firecrawl for PDFs and JS-heavy pages | [`tools/web.py`](decksmith/tools/web.py) |
| Renderer written from scratch, plus a headless slide preview and overflow check (the critic's eyes) | [`render/`](decksmith/render) |
| Web UI with a live agent timeline over Server-Sent Events | [`server.py`](decksmith/server.py), [`web/index.html`](decksmith/web/index.html) |
| Observability: every tool call, note and token count is logged to SQLite, with per-agent cost | [`store/db.py`](decksmith/store/db.py) |

## Providers

| Provider | Cost | Default models | Notes |
|---|---|---|---|
| `gemini` | free tier | Gemini 4 Hydrogen (lead), 3.8 Flash (writer, critic), 3.5 Flash-Lite (researchers) | Small daily per-model limits; DeckSmith falls back between models automatically. On the free tier, Google may use prompts to improve its products. |
| `openrouter` | free `:free` models (50 requests/day; 1,000/day after a one-time $10 credit) | Nemotron 3.5 Super VL, Gemma 4 31B | Use `--budget lite` on the 50/day tier. |
| `anthropic` | paid | Claude Opus 5.5 (lead, writer), Sonnet 5.5 (researchers, critic) | Hosted web search and fetch, adaptive thinking, prompt caching. |

The provider is picked automatically from whichever key is in `.env`, or set with `--provider` or `DECKSMITH_PROVIDER`. Override models with `DECKSMITH_ORCHESTRATOR_MODEL`, `DECKSMITH_WRITER_MODEL`, `DECKSMITH_WORKER_MODEL` and `DECKSMITH_CRITIC_MODEL`.

**Budgets:** `--budget lite` uses 2 researchers and 1 review (about 30 model requests); `full` allows up to 8 researchers and 2 reviews.

**Web research:** DuckDuckGo search and a built-in page reader work without a key. Add a free `FIRECRAWL_API_KEY` for better page reading, including PDFs. arXiv is used for scientific topics.

## Commands

| Command | What it does |
|---|---|
| `decksmith serve` | Web UI at http://127.0.0.1:8000 |
| `decksmith run "topic" [--audience …] [--slides N] [--budget lite\|full] [--provider …]` | Full multi-agent run in the terminal |
| `decksmith build <run_id>` | Write and render a deck from a run's saved notes, without re-researching |
| `decksmith research "topic" -q "question"` | Researcher only, saves notes |
| `decksmith preview deck.pptx` | Slide PNGs, a contact sheet and an overflow check |
| `decksmith doctor` | Checks your key and the provider features (uses ~10 requests) |
| `decksmith demo` | Offline sample deck |

Each run writes `runs/<run_id>/deck.pptx` (plus `deck-v1.pptx`, `deck-v2.pptx`, … for each revision). The full trace (notes, tool calls, token usage) is in `runs/decksmith.db`.

## Tests

```bash
pytest          # 67 offline tests, no API keys or network needed
```

The tests drive every agent with scripted fake model clients. They cover:
- the full orchestrated run, including parallel researchers and the critic's revise loop;
- the web API end to end;
- provider translation, including Gemini's thought signatures;
- fallback and quota handling;
- SSRF protection;
- the renderer.
