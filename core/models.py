from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Verdict(str, Enum):
    ALLOW = "allow"
    MANDATORY_WARNING = "mandatory_warning"
    BLOCK = "block"


@dataclass(frozen=True)
class ImpactSummary:
    text: str
    affected_components: tuple[str, ...] = ()
    behavioral_changes: tuple[str, ...] = ()
    uncertainty: tuple[str, ...] = ()


@dataclass(frozen=True)
class RetrievedChunk:
    id: str
    doc_id: str
    text: str
    line_start: int
    line_end: int
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TestRunResult:
    __test__ = False

    passed: bool
    exit_code: int
    duration_ms: float
    timed_out: bool = False
    output: str = ""


@dataclass(frozen=True)
class ProofResult:
    constraint_id: str
    test_code: str | None
    base: TestRunResult | None
    head: TestRunResult | None
    valid: bool
    attempts: int
    reason: str


@dataclass(frozen=True)
class FindingDecision:
    constraint_id: str
    verdict: Verdict
    similarity: float | None
    source_valid: bool
    proof_valid: bool
    reason: str


@dataclass(frozen=True)
class ReviewResult:
    verdict: Verdict
    summary: ImpactSummary
    retrieved: tuple[RetrievedChunk, ...]
    findings: tuple[FindingDecision, ...]
    reasons: tuple[str, ...]
    classifications: tuple[str, ...] = ()
