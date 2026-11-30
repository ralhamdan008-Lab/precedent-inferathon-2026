from __future__ import annotations

import json

import pytest

from core.inferathon_public_agent import PUBLIC_HISTORY_DOCUMENTS
from scripts.evaluate_inferathon_sie_ablation import (
    EvaluationSetError,
    load_evaluation_queries,
    retrieval_metrics,
    run_lexical_ablation,
)


def test_fixed_retrieval_query_set_has_balanced_coverage_and_public_gold_sources():
    query_set, queries = load_evaluation_queries()

    assert query_set["query_set_id"] == "public-history-retrieval-v1"
    assert len(queries) == 24
    assert len({query["query_id"] for query in queries}) == 24
    assert len({query["query_text"] for query in queries}) == 24
    assert {
        difficulty: sum(query["difficulty"] == difficulty for query in queries)
        for difficulty in ("direct", "paraphrase", "scenario", "disambiguation")
    } == {
        "direct": 6,
        "paraphrase": 6,
        "scenario": 6,
        "disambiguation": 6,
    }
    assert {
        document["id"]: sum(query["gold_document_id"] == document["id"] for query in queries)
        for document in PUBLIC_HISTORY_DOCUMENTS
    } == {document["id"]: 4 for document in PUBLIC_HISTORY_DOCUMENTS}
    assert all(
        query["gold_source_url"]
        == next(document["url"] for document in PUBLIC_HISTORY_DOCUMENTS
                 if document["id"] == query["gold_document_id"])
        for query in queries
    )


def test_expanded_lexical_baseline_has_explicit_difficulty_breakdown():
    _, queries = load_evaluation_queries()
    result = run_lexical_ablation(list(PUBLIC_HISTORY_DOCUMENTS), queries)

    assert result["query_count"] == 24
    assert result["top1_correct"] == 21
    assert result["top1_accuracy"] == pytest.approx(0.875)
    assert result["recall_at_3_hits"] == 23
    assert result["recall_at_3"] == pytest.approx(23 / 24)
    assert result["mean_reciprocal_rank"] == pytest.approx(0.9180555555555556)
    assert result["difficulty_breakdown"]["disambiguation"]["query_count"] == 6
    assert result["difficulty_breakdown"]["disambiguation"]["top1_correct"] == 3
    assert result["difficulty_breakdown"]["disambiguation"]["recall_at_3_hits"] == 5


def test_metric_denominator_is_explicit_and_missing_gold_counts_as_zero():
    rows = [
        {"gold_document_id": "A", "ranked_ids": ["A", "B", "C"]},
        {"gold_document_id": "B", "ranked_ids": ["A", "C"]},
        {"gold_document_id": "C", "ranked_ids": []},
    ]
    result = retrieval_metrics(rows)

    assert result["query_count"] == 3
    assert result["top1_correct"] == 1
    assert result["top1_accuracy"] == pytest.approx(1 / 3)
    assert result["recall_at_3_hits"] == 2
    assert result["recall_at_3"] == pytest.approx(2 / 3)
    assert result["mean_reciprocal_rank"] == pytest.approx(1 / 3)


def test_metric_rejects_duplicate_ranked_document_ids():
    rows = [{"gold_document_id": "A", "ranked_ids": ["A", "A", "B"]}]
    with pytest.raises(ValueError, match="duplicate ranked document IDs"):
        retrieval_metrics(rows)


def test_query_loader_rejects_duplicate_query_ids(tmp_path):
    query_set, _ = load_evaluation_queries()
    query_set["queries"][1]["query_id"] = query_set["queries"][0]["query_id"]
    malformed = tmp_path / "duplicate-query-ids.json"
    malformed.write_text(json.dumps(query_set), encoding="utf-8")

    with pytest.raises(EvaluationSetError, match="duplicate query ID"):
        load_evaluation_queries(malformed, documents=PUBLIC_HISTORY_DOCUMENTS)
