"""Deck themes. Colors are hex strings; fonts are names PowerPoint/Keynote ship with."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Theme:
    name: str
    bg: str
    surface: str        # cards / quote panel
    text: str
    muted: str
    accent: str
    series: tuple[str, ...]
    title_font: str = "Helvetica Neue"
    body_font: str = "Helvetica Neue"


THEMES: dict[str, Theme] = {
    "midnight": Theme(
        name="midnight", bg="0F172A", surface="1E293B", text="F1F5F9", muted="94A3B8",
        accent="38BDF8", series=("38BDF8", "F472B6", "A3E635", "FBBF24", "A78BFA"),
    ),
    "paper": Theme(
        name="paper", bg="FAFAF7", surface="EFEDE6", text="1C1917", muted="78716C",
        accent="C2410C", series=("C2410C", "0F766E", "1D4ED8", "A16207", "7E22CE"),
    ),
}


def get_theme(name: str) -> Theme:
    if name not in THEMES:
        raise ValueError(f"unknown theme {name!r}; choose from {sorted(THEMES)}")
    return THEMES[name]
