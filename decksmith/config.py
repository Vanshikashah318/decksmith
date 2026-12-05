"""Central configuration: models, effort levels, pricing, beta flags."""

from __future__ import annotations

import os
from pathlib import Path



def load_dotenv(path: str | Path = ".env") -> None:
    """Minimal .env loader (KEY=value lines). Existing env vars win."""
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.removeprefix("export ").strip()
        os.environ.setdefault(k, v.strip().strip('"').strip("'"))


load_dotenv()

# Default models per provider live in decksmith/providers/.

# Server-side refusal fallback: on a policy decline the API re-runs the request
# on a default substitute model inside the same call.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# Anthropic-hosted tools (dynamic-filtering variants).
WEB_SEARCH_TOOL = {"type": "web_search_20260209", "name": "web_search", "max_uses": 8}
WEB_FETCH_TOOL = {"type": "web_fetch_20260209", "name": "web_fetch", "max_uses": 6}

DATA_DIR = Path(os.getenv("DECKSMITH_DATA_DIR", "runs"))

# USD per 1M tokens: (input, output, cache_read). Cache writes bill at 1.25x input.
PRICING: dict[str, tuple[float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    # Gemini API free tier: $0 (rate-limited; prompts may be used to improve Google products)
    "gemini-4-hydrogen": (0.0, 0.0, 0.0),
    "gemini-3.8-flash": (0.0, 0.0, 0.0),
    "gemini-3.5-flash-lite": (0.0, 0.0, 0.0),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int,
             cache_read: int = 0, cache_write: int = 0) -> float:
    if model not in PRICING:
        # unknown model: free-tier Gemini and OpenRouter ':free' models cost nothing; otherwise assume Opus rates
        if model.startswith("gemini") or model.endswith(":free"):
            return 0.0
    inp, out, cr = PRICING.get(model, PRICING["claude-opus-5-5"])
    return (
        input_tokens * inp
        + output_tokens * out
        + cache_read * cr
        + cache_write * inp * 1.25
    ) / 1_000_000
