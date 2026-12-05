"""Offline demo: a fixed outline and notebook that use every layout.

ILLUSTRATIVE SAMPLE DATA. The numbers and example.org sources are made up so
the renderer can be tried without an API key. They are not real research.
"""

from __future__ import annotations

from .deck.schema import Bullet, ChartSeries, ChartSpec, Outline, SlideSpec
from .store import Store

_NOTES = [
    ("Heat pump unit sales in the sample market grew from 1.0M to 2.6M between 2020 and 2025.",
     "unit sales rose from 1.0 million in 2020 to 2.6 million in 2025", "https://example.org/market-report", "Sample Market Report 2025"),
    ("Sample sales by year: 2021 1.3M, 2022 1.7M, 2023 1.9M, 2024 2.2M.",
     "annual shipments were 1.3, 1.7, 1.9 and 2.2 million units for 2021-2024", "https://example.org/market-report", "Sample Market Report 2025"),
    ("Modern air-source units deliver about 3 units of heat per unit of electricity.",
     "a seasonal coefficient of performance of roughly 3.0 is typical", "https://example.org/efficiency-study", "Sample Efficiency Study"),
    ("Upfront installed cost remains the top barrier cited by homeowners.",
     "62% of respondents named upfront cost as the main reason not to switch", "https://example.org/homeowner-survey", "Sample Homeowner Survey"),
    ("Installer shortages lengthen wait times to 6-10 weeks in some regions.",
     "typical lead times of six to ten weeks were reported", "https://example.org/installer-brief", "Sample Installer Workforce Brief"),
    ("Running costs depend heavily on the electricity-to-gas price ratio.",
     "the price ratio between electricity and gas is the single largest driver of running cost", "https://example.org/efficiency-study", "Sample Efficiency Study"),
    ("Survey: 41% of owners chose a heat pump for lower bills, 33% for emissions, 26% for rebates.",
     "41% cited lower bills, 33% emissions and 26% available rebates", "https://example.org/homeowner-survey", "Sample Homeowner Survey"),
    ("Cold-climate models now operate efficiently down to -25°C.",
     "rated performance was maintained at outdoor temperatures as low as -25°C", "https://example.org/efficiency-study", "Sample Efficiency Study"),
    ("Gas boilers convert at most ~95% of fuel energy to heat.",
     "condensing boilers reach efficiencies of up to 95%", "https://example.org/efficiency-study", "Sample Efficiency Study"),
    ("An industry group expects installed cost to fall 20-25% by 2030 as volumes scale.",
     "we expect installed costs to fall by 20 to 25 percent by 2030", "https://example.org/industry-outlook", "Sample Industry Outlook"),
]


def seed(store: Store) -> tuple[str, Outline]:
    run_id = store.create_run("Home heat pumps (demo)")
    ids = [store.add_note(run_id, "demo", "demo", c, q, u, t)[0] for c, q, u, t in _NOTES]
    n = [f"n{i}" for i in ids]

    def B(text: str, *refs: int) -> Bullet:
        return Bullet(text=text, note_ids=[n[r] for r in refs])

    def S(layout, title, *, subtitle=None, bullets=(), right=(), lh=None, rh=None,
          chart=None, quote=None, notes="") -> SlideSpec:
        return SlideSpec(layout=layout, title=title, subtitle=subtitle, bullets=list(bullets),
                         left_heading=lh, right_heading=rh, right_bullets=list(right),
                         chart=chart, quote=quote, speaker_notes=notes)

    outline = Outline(
        deck_title="Heat pumps are going mainstream",
        subtitle="DeckSmith demo deck · illustrative sample data",
        audience="Demo audience",
        slides=[
            S("title", "Heat pumps are going mainstream",
              subtitle="DeckSmith demo deck · illustrative sample data",
              notes="This is a renderer demo built from made-up sample notes."),
            S("chart", "Sales more than doubled in five years",
              chart=ChartSpec(kind="bar", title="Unit sales, millions (sample)",
                              labels=["2020", "2021", "2022", "2023", "2024", "2025"],
                              series=[ChartSeries(name="Units (M)",
                                                  values=[1.0, 1.3, 1.7, 1.9, 2.2, 2.6])],
                              unit="million units", note_ids=[n[0], n[1]]),
              bullets=[B("2.6× growth from 2020 to 2025", 0), B("Growth every single year", 1)],
              notes="The trend is steady rather than a one-off spike."),
            S("two_column", "Three times the heat per unit of energy",
              lh="Heat pump", rh="Gas boiler",
              bullets=[B("~3 units of heat per unit of electricity", 2),
                       B("Works down to -25°C in cold-climate models", 7)],
              right=[B("At most ~95% of fuel energy becomes heat", 8),
                     B("Running cost tied to gas prices", 5)],
              notes="Efficiency is the core of the case; price ratios decide the bill."),
            S("chart", "Bills, not emissions, drive the decision",
              chart=ChartSpec(kind="pie", title="Main reason for choosing a heat pump (sample survey)",
                              labels=["Lower bills", "Emissions", "Rebates"],
                              series=[ChartSeries(name="Share", values=[41, 33, 26])],
                              unit="%", note_ids=[n[6]]),
              notes="Message the economics first."),
            S("bullets", "Cost and installers are the bottlenecks",
              bullets=[B("Upfront cost is the top reason homeowners don't switch", 3),
                       B("Installer lead times of 6–10 weeks in some regions", 4),
                       B("Running costs swing with the electricity-to-gas price ratio", 5)],
              notes="Demand isn't the constraint; supply and price are."),
            S("quote", "The industry expects costs to fall",
              quote=B("We expect installed costs to fall by 20 to 25 percent by 2030", 9),
              notes="Scale effects should ease the main barrier."),
            S("conclusion", "Key takeaways",
              bullets=[B("Adoption is accelerating year over year", 0, 1),
                       B("The efficiency advantage is large and holds in cold climates", 2, 7),
                       B("Upfront cost and installer capacity limit growth", 3, 4),
                       B("Expected cost declines could unlock the next wave", 9)],
              notes="Close on the cost outlook."),
        ],
    )
    return run_id, outline
