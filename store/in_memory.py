from __future__ import annotations

from collections.abc import Sequence
import hashlib

from memory.models import MemoryChunk, MemoryConstraint, MemoryDocument


class InMemoryMemoryStore:
    """Deterministic test store; never used for production persistence."""

    def __init__(self) -> None:
        self.documents: dict[str, MemoryDocument] = {}
        self.chunks: dict[str, MemoryChunk] = {}
        self.constraints: dict[str, MemoryConstraint] = {}

    def replace_corpus(self, documents: Sequence[MemoryDocument], chunks: Sequence[MemoryChunk], constraints: Sequence[MemoryConstraint]) -> None:
        # Build all replacement indexes before swapping any live reference.
        # A construction error must not leave a partially replaced test corpus.
        new_documents = {doc.id: doc for doc in documents}
        new_chunks = {chunk.id: chunk for chunk in chunks}
        new_constraints = {constraint.id: constraint for constraint in constraints}
        self.documents, self.chunks, self.constraints = new_documents, new_chunks, new_constraints

    def search_chunks(self, embedding: Sequence[float], *, limit: int = 30) -> list[dict]:
        import math
        scored = []
        for chunk in self.chunks.values():
            if not chunk.embedding or len(chunk.embedding) != len(embedding):
                continue
            dot = sum(a * b for a, b in zip(embedding, chunk.embedding, strict=True))
            norm_a = math.sqrt(sum(a * a for a in embedding))
            norm_b = math.sqrt(sum(a * a for a in chunk.embedding))
            cosine = dot / (norm_a * norm_b) if norm_a and norm_b else 0.0
            scored.append({"id": chunk.id, "doc_id": chunk.doc_id, "text": chunk.text,
                           "line_start": chunk.line_start, "line_end": chunk.line_end,
                           "heading": chunk.heading, "similarity": cosine})
        return sorted(scored, key=lambda row: row["similarity"], reverse=True)[:limit]

    def constraints_for_chunks(self, chunk_ids: Sequence[str]) -> list[dict]:
        selected = set(chunk_ids)
        output = []
        for c in self.constraints.values():
            if c.chunk_id not in selected:
                continue
            doc = self.documents.get(c.doc_id)
            source_valid = False
            if doc is not None:
                actual_hash = hashlib.sha256(doc.markdown.encode("utf-8")).hexdigest()
                source_lines = doc.markdown.splitlines()
                actual_quote = "\n".join(source_lines[c.line_start - 1:c.line_end]).strip()
                source_valid = (
                    actual_hash == doc.sha256
                    and c.line_start > 0
                    and c.line_end >= c.line_start
                    and actual_quote == c.source_quote.strip()
                )
            output.append(
                {"id": c.id, "doc_id": c.doc_id, "chunk_id": c.chunk_id, "component": c.component,
                 "rule_type": c.rule_type, "rule": c.rule, "params": c.params,
                 "severity": c.severity, "testable": c.testable, "test_template": c.test_template,
                 "source_quote": c.source_quote, "line_start": c.line_start, "line_end": c.line_end,
                 "source_valid": source_valid}
            )
        return output
