"""LLM providers. `get_provider()` picks one from a name or the environment."""

from __future__ import annotations

import os
from typing import Any

from .base import (Content, ModelSet, Provider, ProviderExhausted, ToolCall, ToolResult, Turn,
                   image_part)

PROVIDERS = ("anthropic", "gemini", "openrouter")


def get_provider(name: str | None = None) -> Provider:
    name = (name or os.getenv("DECKSMITH_PROVIDER") or _auto()).lower()
    if name == "anthropic":
        from .anthropic_provider import AnthropicProvider
        return AnthropicProvider()
    if name == "gemini":
        from .openai_compat import gemini_provider
        return gemini_provider()
    if name == "openrouter":
        from .openai_compat import openrouter_provider
        return openrouter_provider()
    raise ValueError(f"unknown provider {name!r}; choose from {PROVIDERS}")


def _auto() -> str:
    if os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"):
        return "anthropic"
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        return "gemini"
    if os.getenv("OPENROUTER_API_KEY"):
        return "openrouter"
    return "anthropic"


def as_provider(x: Any) -> Provider:
    """Accept a Provider, or a raw Anthropic-shaped client (wrapped)."""
    if isinstance(x, Provider):
        return x
    from .anthropic_provider import AnthropicProvider
    return AnthropicProvider(x)


__all__ = ["Content", "ModelSet", "Provider", "ProviderExhausted", "ToolCall", "ToolResult", "Turn", "image_part",
           "get_provider", "as_provider", "PROVIDERS"]
