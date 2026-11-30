from __future__ import annotations

from typing import Protocol, Sequence

from memory.models import MemoryChunk, MemoryConstraint, MemoryDocument


class MemoryStore(Protocol):
    def replace_corpus(
        self, documents: Sequence[MemoryDocument], chunks: Sequence[MemoryChunk],
        constraints: Sequence[MemoryConstraint],
    ) -> None: ...

    def search_chunks(self, embedding: Sequence[float], *, limit: int = 30) -> list[dict]: ...

    def constraints_for_chunks(self, chunk_ids: Sequence[str]) -> list[dict]: ...
