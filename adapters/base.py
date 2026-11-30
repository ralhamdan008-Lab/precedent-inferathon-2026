from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol


@dataclass(frozen=True)
class ChangeSet:
    id: str
    kind: str
    description: str
    files_changed: list[str]
    raw_diff: str
    base_ref: str
    head_ref: str
    data_classification: Literal["synthetic", "public", "confidential"] = "confidential"


class InputAdapter(Protocol):
    def load(self, source: str) -> ChangeSet: ...
    def materialize(self, ref: str) -> Path: ...
