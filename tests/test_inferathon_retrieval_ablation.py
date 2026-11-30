from __future__ import annotations

from core.inferathon_public_agent import PUBLIC_HISTORY_DOCUMENTS
from scripts.evaluate_inferathon_sie_ablation import (
    lexical_rank,
    retrieval_metrics,
    run_lexical_ablation,
)


def test_lexical_retrieval_ranks_all_three_public_cases_for_distinct_queries():
    result = run_lexical_ablation(list(PUBLIC_HISTORY_DOCUMENTS))
    assert result["case_count"] == 3
    assert result["top1_correct"] == 3
    assert result["top1_accuracy"] == 1.0
    assert result["recall_at_3"] == 1.0


def test_metric_denominator_is_explicit_and_missing_gold_counts_as_zero():
    rows = [
        {"gold_document_id": "A", "ranked_ids": ["A", "B", "C"]},
        {"gold_document_id": "B", "ranked_ids": ["A", "C"]},
    ]
    result = retrieval_metrics(rows)
    assert result["case_count"] == 2
    assert result["top1_correct"] == 1
    assert result["top1_accuracy"] == 0.5
    assert result["recall_at_3"] == 0.5
    assert result["mean_reciprocal_rank"] == 0.5
