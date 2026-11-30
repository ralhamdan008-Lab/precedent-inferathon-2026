from __future__ import annotations

import math
from collections.abc import Sequence


def normalize_relevance_scores(values: Sequence[float]) -> list[float]:
    """Preserve probabilities; otherwise map raw reranker scores through sigmoid.

    The handover requires checking the observed score range before normalization.
    Applying one transform to the whole result set preserves ordering and avoids
    mixing calibrated and uncalibrated scales within the same review.
    """
    parsed: list[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("relevance score must be numeric") from exc
        if not math.isfinite(number):
            raise ValueError("relevance score must be finite")
        parsed.append(number)

    if not parsed:
        return []
    if all(0.0 <= value <= 1.0 for value in parsed):
        return parsed

    def sigmoid(value: float) -> float:
        # Numerically stable sigmoid for both large positive and negative logits.
        if value >= 0:
            z = math.exp(-min(value, 709.0))
            return 1.0 / (1.0 + z)
        z = math.exp(max(value, -709.0))
        return z / (1.0 + z)

    return [sigmoid(value) for value in parsed]
