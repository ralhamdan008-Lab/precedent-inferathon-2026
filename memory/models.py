from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class MemoryDocument:
    id: str
    kind: str
    component: str
    title: str
    markdown: str
    path: str
    sha256: str
    doc_date: str | None = None
    synthetic: bool = True


@dataclass(frozen=True)
class MemoryChunk:
    id: str
    doc_id: str
    text: str
    line_start: int
    line_end: int
    heading: str | None = None
    embedding: tuple[float, ...] = ()
    embedding_model: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MemoryConstraint:
    id: str
    doc_id: str
    chunk_id: str
    component: str
    rule_type: str
    rule: str
    params: dict[str, Any]
    severity: str
    testable: bool
    test_template: str
    source_quote: str
    line_start: int
    line_end: int


@dataclass(frozen=True)
class IngestReport:
    documents: int
    chunks: int
    constraints: int
    extracted_entities: int
    embedding_model: str
    embedding_dimensions: int
    extraction_model: str
