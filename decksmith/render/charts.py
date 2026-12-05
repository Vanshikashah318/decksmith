"""ChartSpec → transparent PNG styled to match the deck theme."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..deck.schema import ChartSpec  # noqa: E402
from .themes import Theme  # noqa: E402


def _hex(c: str) -> str:
    return "#" + c


def render_chart(spec: ChartSpec, path: str | Path, theme: Theme,
                 size: tuple[float, float] = (8.0, 4.6), dpi: int = 200) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=size, dpi=dpi)
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    colors = [_hex(c) for c in theme.series]
    fg, muted = _hex(theme.text), _hex(theme.muted)
    n = len(spec.series)

    if spec.kind == "pie":
        vals = spec.series[0].values
        _, texts, autotexts = ax.pie(
            vals, labels=spec.labels, colors=colors[: len(vals)] * 3,
            autopct="%1.0f%%", startangle=90, counterclock=False,
            wedgeprops={"linewidth": 2, "edgecolor": _hex(theme.bg)})
        for t in texts:
            t.set_color(fg)
            t.set_fontsize(15)
        for t in autotexts:
            t.set_color(_hex(theme.bg))
            t.set_fontsize(14)
            t.set_fontweight("bold")
        ax.axis("equal")
    else:
        x = range(len(spec.labels))
        if spec.kind == "line":
            for i, s in enumerate(spec.series):
                ax.plot(list(x), s.values, marker="o", linewidth=2.5, markersize=6,
                        color=colors[i % len(colors)], label=s.name)
            ax.set_xticks(list(x), spec.labels)
        else:
            width = 0.8 / n
            for i, s in enumerate(spec.series):
                offs = [xi - 0.4 + width * (i + 0.5) for xi in x]
                bar = ax.barh if spec.kind == "barh" else ax.bar
                bars = bar(offs, s.values, width * 0.9, color=colors[i % len(colors)], label=s.name)
                if n == 1 and len(spec.labels) <= 8:
                    ax.bar_label(bars, fmt="%g", color=fg, fontsize=14, padding=4)
            (ax.set_yticks if spec.kind == "barh" else ax.set_xticks)(list(x), spec.labels)
            if spec.kind == "barh":
                ax.invert_yaxis()

        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(muted)
        ax.tick_params(colors=muted, labelsize=14)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_color(fg)
        value_axis = ax.xaxis if spec.kind == "barh" else ax.yaxis
        ax.grid(axis="x" if spec.kind == "barh" else "y", color=muted, alpha=0.25, linewidth=0.8)
        ax.set_axisbelow(True)
        if spec.unit:
            value_axis.set_label_text(spec.unit, color=muted, fontsize=13)
        if len(spec.labels) > 6 and spec.kind != "barh":
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        if n > 1:
            leg = ax.legend(frameon=False, fontsize=13, loc="best")
            for t in leg.get_texts():
                t.set_color(fg)

    fig.tight_layout()
    fig.savefig(path, transparent=True)
    plt.close(fig)
    return path
