from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class EvalSample:
    """Normalized benchmark sample consumed by the shared runner."""

    id: str
    query: str
    context: str
    answers: list[Any] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(
        cls,
        item: dict[str, Any],
        *,
        id_key: str = "id",
        query_key: str = "query",
        context_key: str = "context",
        answers_key: str = "answers",
    ) -> "EvalSample":
        answers = item.get(answers_key, [])
        if answers is None:
            answers = []
        elif not isinstance(answers, list):
            answers = [answers]
        sample_id = str(item.get(id_key, item.get("_id", "")))
        return cls(
            id=sample_id,
            query=str(item[query_key]),
            context=str(item[context_key]),
            answers=answers,
            metadata={k: v for k, v in item.items() if k not in {id_key, query_key, context_key, answers_key}},
        )


@dataclass
class MemoryStep:
    """One memory update step over one context chunk."""

    step: int
    start_token: int
    end_token: int
    chunk_token_count: int
    response: str
    memory: str
    prompt: str | None = None


@dataclass
class EvalResult:
    """Result returned by MemoryAgentRunner."""

    sample_id: str
    answer: str
    memory: str
    raw_response: str
    steps: list[MemoryStep] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

