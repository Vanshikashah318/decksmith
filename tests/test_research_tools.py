from decksmith.store import Store
from decksmith.tools.research import parse_arxiv

ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2501.00001v1</id>
    <published>2025-01-02T00:00:00Z</published>
    <title>Sulfide   Electrolytes
      for Solid-State Batteries</title>
    <summary>We report a sulfide electrolyte with high ionic conductivity.</summary>
    <author><name>A. Author</name></author>
    <author><name>B. Author</name></author>
  </entry>
</feed>"""


def test_parse_arxiv_normalizes_whitespace():
    [p] = parse_arxiv(ARXIV_XML)
    assert p["title"] == "Sulfide Electrolytes for Solid-State Batteries"
    assert p["authors"] == ["A. Author", "B. Author"]
    assert p["published"] == "2025-01-02"
    assert p["url"].startswith("http://arxiv.org/abs/")


def test_store_dedupes_notes_and_queries_by_keyword():
    s = Store()
    run = s.create_run("t")
    a, created_a = s.add_note(run, "r", "q", "claim one", "quote one long enough", "https://x", "X")
    b, created_b = s.add_note(run, "r", "q", "claim one", "quote one long enough", "https://x", "X")
    s.add_note(run, "r", "q", "battery claim", "another quote here", "https://y", "Y")
    assert a == b and created_a and not created_b
    assert [n.claim for n in s.query_notes(run, keyword="battery")] == ["battery claim"]
    assert len(s.query_notes(run)) == 2
    other = s.create_run("t2")
    assert s.query_notes(other) == []
