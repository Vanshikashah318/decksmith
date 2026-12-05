from pydantic import BaseModel, Field

from decksmith.tools.registry import strict_schema, tool
from decksmith.tools.research import RESEARCH_TOOLS, query_notes


class Inner(BaseModel):
    title: str = Field(description="a field literally named title")
    n: int = Field(ge=1, le=5, default=2)


class Outer(BaseModel):
    items: list[Inner]
    note: str | None = None


def _objects(node):
    if isinstance(node, dict):
        if node.get("type") == "object":
            yield node
        for v in node.values():
            yield from _objects(v)
    elif isinstance(node, list):
        for v in node:
            yield from _objects(v)


def test_strict_schema_closes_every_object_and_requires_all_fields():
    s = strict_schema(Outer)
    objs = list(_objects(s))
    assert len(objs) == 2  # Outer + Inner ($defs)
    for o in objs:
        assert o["additionalProperties"] is False
        assert set(o["required"]) == set(o["properties"])


def test_strict_schema_strips_unsupported_keywords_but_keeps_property_names():
    s = strict_schema(Outer)
    inner = s["$defs"]["Inner"]
    assert "title" in inner["properties"]            # property named "title" survives
    assert "title" not in inner                      # schema-level title is stripped
    assert "minimum" not in inner["properties"]["n"]
    assert "default" not in inner["properties"]["n"]


def test_tool_definition_shape():
    d = query_notes.definition()
    assert d["name"] == "query_notes"
    assert d["strict"] is True and d["eager_input_streaming"] is True
    assert d["input_schema"]["type"] == "object"


def test_decorator_requires_pydantic_first_arg():
    try:
        @tool(description="x")
        def bad(x: int, ctx): ...
    except TypeError:
        return
    raise AssertionError("expected TypeError")


def test_exactly_one_terminal_research_tool():
    assert [t.name for t in RESEARCH_TOOLS if t.terminal] == ["submit_findings"]
