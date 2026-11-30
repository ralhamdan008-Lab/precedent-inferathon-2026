from __future__ import annotations

from typing import Protocol, Sequence

from core.models import RetrievedChunk
from core.score import normalize_relevance_scores
from store.base import MemoryStore


class RetrievalInference(Protocol):
    def encode_batch(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]: ...
    def rerank(self, query: str, items: Sequence[dict[str, str]]) -> list[dict]: ...


def retrieve_memory(query: str, *, inference: RetrievalInference, store: MemoryStore,
                    candidate_limit: int = 30, top_k: int = 5) -> list[RetrievedChunk]:
    if not query.strip():
        raise ValueError("retrieval query cannot be empty")
    if not 1 <= top_k <= 20 or candidate_limit < top_k or candidate_limit > 100:
        raise ValueError("invalid retrieval limits")
    query_vectors = inference.encode_batch([query], is_query=True)
    if len(query_vectors) != 1:
        raise RuntimeError("SIE query encoder returned an unexpected result count")
    candidates = store.search_chunks(query_vectors[0], limit=candidate_limit)
    if not candidates:
        return []
    items = [{"id": row["id"], "text": row["text"]} for row in candidates]
    scores = inference.rerank(query, items)
    candidate_map = {row["id"]: row for row in candidates}
    matched: list[tuple[dict, dict]] = []
    seen: set[str] = set()
    for entry in scores:
        chunk_id = str(entry.get("item_id", ""))
        row = candidate_map.get(chunk_id)
        if row is None or chunk_id in seen:
            continue
        if "score" not in entry:
            raise RuntimeError("SIE score response is missing a relevance score")
        matched.append((entry, row))
        seen.add(chunk_id)
    try:
        normalized_scores = normalize_relevance_scores([entry["score"] for entry, _ in matched])
    except ValueError as exc:
        raise RuntimeError(f"SIE score returned an invalid relevance score: {exc}") from exc

    output: list[RetrievedChunk] = []
    for (entry, row), score in zip(matched, normalized_scores, strict=True):
        chunk_id = str(entry["item_id"])
        output.append(RetrievedChunk(
            id=chunk_id, doc_id=row["doc_id"], text=row["text"],
            line_start=int(row["line_start"]), line_end=int(row["line_end"]),
            score=score, metadata={k: v for k, v in row.items() if k not in {"id", "doc_id", "text", "line_start", "line_end"}},
        ))
        if len(output) >= top_k:
            break
    return output
