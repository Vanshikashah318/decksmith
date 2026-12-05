"""Domain models shared by tools, store, and agents."""

from __future__ import annotations

from pydantic import BaseModel


class Note(BaseModel):
    id: int
    run_id: str
    sub_question: str
    claim: str
    evidence_quote: str
    source_url: str
    source_title: str
    agent: str

    @property
    def ref(self) -> str:
        return f"n{self.id}"


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, other: "Usage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_input_tokens += other.cache_read_input_tokens
        self.cache_creation_input_tokens += other.cache_creation_input_tokens
        self.cost_usd += other.cost_usd
