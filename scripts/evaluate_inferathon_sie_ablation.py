from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CASE_MANIFEST = ROOT / "bench/inferathon_public_cases/cases.json"
DEFAULT_QUERY_SET = ROOT / "bench/inferathon_public_cases/retrieval_queries_v1.json"
VALID_DIFFICULTIES = {"direct", "paraphrase", "scenario", "disambiguation"}
EXPECTED_QUERY_COUNT = 24
EXPECTED_PER_DOCUMENT = 4
EXPECTED_PER_DIFFICULTY = 6
TOP_K = 3


class EvaluationSetError(ValueError):
    """Raised when the fixed retrieval evaluation set is malformed."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_evaluation_queries(
    path: Path = DEFAULT_QUERY_SET,
    *,
    documents: Sequence[dict[str, str]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    if documents is None:
        from core.inferathon_public_agent import PUBLIC_HISTORY_DOCUMENTS
        documents = PUBLIC_HISTORY_DOCUMENTS

    try:
        query_set = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationSetError(f"Cannot load retrieval query set: {exc}") from exc

    if not isinstance(query_set, dict) or query_set.get("schema_version") != "1.0":
        raise EvaluationSetError("retrieval query set must use schema_version 1.0")
    if query_set.get("query_set_id") != "public-history-retrieval-v1":
        raise EvaluationSetError("unexpected retrieval query-set ID")

    document_map = {
        item.get("id"): item
        for item in documents
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    }
    if len(document_map) != len(documents) or len(document_map) != 6:
        raise EvaluationSetError("the public retrieval corpus must contain six unique documents")

    declared_documents = query_set.get("documents")
    if not isinstance(declared_documents, list):
        raise EvaluationSetError("query set must declare its public corpus documents")
    declared_map = {
        row.get("document_id"): row.get("source_url")
        for row in declared_documents
        if isinstance(row, dict)
    }
    expected_map = {doc_id: document.get("url") for doc_id, document in document_map.items()}
    if declared_map != expected_map or len(declared_map) != len(declared_documents):
        raise EvaluationSetError("query-set document IDs or source URLs do not match the fixed corpus")

    scope = query_set.get("scope")
    if not isinstance(scope, dict) or scope.get("corpus_document_count") != 6:
        raise EvaluationSetError("query-set scope must declare six corpus documents")
    declared_distribution = scope.get("distribution")
    expected_distribution = {
        "direct": EXPECTED_PER_DIFFICULTY,
        "paraphrase": EXPECTED_PER_DIFFICULTY,
        "scenario": EXPECTED_PER_DIFFICULTY,
        "disambiguation": EXPECTED_PER_DIFFICULTY,
    }
    if declared_distribution != expected_distribution:
        raise EvaluationSetError("query-set difficulty distribution is not the fixed 6/6/6/6 split")

    queries = query_set.get("queries")
    if not isinstance(queries, list) or len(queries) != EXPECTED_QUERY_COUNT:
        raise EvaluationSetError(f"expected exactly {EXPECTED_QUERY_COUNT} fixed retrieval queries")

    query_ids: set[str] = set()
    normalized_texts: set[str] = set()
    document_counts: Counter[str] = Counter()
    difficulty_counts: Counter[str] = Counter()

    required_fields = {
        "query_id",
        "query_text",
        "gold_document_id",
        "difficulty",
        "gold_source_url",
        "label_rationale",
    }
    for index, query in enumerate(queries, start=1):
        if not isinstance(query, dict) or required_fields - set(query):
            raise EvaluationSetError(f"query {index} is missing required fields")
        for field in ("query_id", "query_text", "gold_document_id", "difficulty", "gold_source_url", "label_rationale"):
            if not isinstance(query[field], str) or not query[field].strip():
                raise EvaluationSetError(f"query {index} has an invalid {field}")
        query_id = query["query_id"]
        if query_id in query_ids:
            raise EvaluationSetError(f"duplicate query ID: {query_id}")
        query_ids.add(query_id)

        normalized_query = " ".join(query["query_text"].lower().split())
        if normalized_query in normalized_texts:
            raise EvaluationSetError(f"duplicate query text: {query_id}")
        normalized_texts.add(normalized_query)

        gold_id = query["gold_document_id"]
        if gold_id not in document_map:
            raise EvaluationSetError(f"{query_id}: unknown gold document ID {gold_id}")
        if query["gold_source_url"] != document_map[gold_id].get("url"):
            raise EvaluationSetError(f"{query_id}: gold source URL does not match the gold document")
        if query["difficulty"] not in VALID_DIFFICULTIES:
            raise EvaluationSetError(f"{query_id}: invalid difficulty {query['difficulty']}")
        document_counts[gold_id] += 1
        difficulty_counts[query["difficulty"]] += 1

    if set(document_counts) != set(document_map) or any(
        count != EXPECTED_PER_DOCUMENT for count in document_counts.values()
    ):
        raise EvaluationSetError("each of the six public documents must have exactly four queries")
    if dict(difficulty_counts) != expected_distribution:
        raise EvaluationSetError("query difficulty counts must be exactly 6/6/6/6")

    return query_set, queries


def _tokens(value: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9_]+", value.lower())
        if len(token) > 1
    }


def lexical_rank(query: str, documents: list[dict[str, str]]) -> list[str]:
    query_tokens = _tokens(query)
    scored = []
    for index, document in enumerate(documents):
        doc_tokens = _tokens(f"{document['title']} {document['text']}")
        overlap = len(query_tokens & doc_tokens)
        precision = overlap / max(1, len(query_tokens))
        recall = overlap / max(1, len(doc_tokens))
        f1 = 2 * precision * recall / max(1e-12, precision + recall)
        scored.append((f1, overlap, -index, document["id"]))
    return [row[3] for row in sorted(scored, reverse=True)]


def retrieval_metrics(rows: list[dict[str, Any]], *, top_k: int = TOP_K) -> dict[str, Any]:
    if not rows:
        raise ValueError("evaluation set cannot be empty")
    if type(top_k) is not int or not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20")

    reciprocal_ranks: list[float] = []
    top1 = 0
    recall = 0
    for index, row in enumerate(rows, start=1):
        ranked_ids = row.get("ranked_ids")
        gold_id = row.get("gold_document_id")
        if not isinstance(gold_id, str) or not gold_id:
            raise ValueError(f"row {index} has no gold document ID")
        if not isinstance(ranked_ids, list) or any(not isinstance(item, str) for item in ranked_ids):
            raise ValueError(f"row {index} has an invalid ranked_ids list")
        if len(ranked_ids) != len(set(ranked_ids)):
            raise ValueError(f"row {index} contains duplicate ranked document IDs")

        if ranked_ids and ranked_ids[0] == gold_id:
            top1 += 1
        if gold_id in ranked_ids[:top_k]:
            recall += 1
        try:
            reciprocal_ranks.append(1.0 / (ranked_ids.index(gold_id) + 1))
        except ValueError:
            reciprocal_ranks.append(0.0)

    count = len(rows)
    return {
        "query_count": count,
        "top1_correct": top1,
        "top1_accuracy": top1 / count,
        "recall_at_3_hits": recall,
        "recall_at_3": recall / count,
        "mean_reciprocal_rank": sum(reciprocal_ranks) / count,
        "top_k": top_k,
    }


def _difficulty_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for difficulty in sorted(VALID_DIFFICULTIES):
        selected = [row for row in rows if row["difficulty"] == difficulty]
        if selected:
            result[difficulty] = retrieval_metrics(selected)
    return result


def run_lexical_ablation(
    documents: list[dict[str, str]],
    evaluation_queries: list[dict[str, str]],
) -> dict[str, Any]:
    rows = []
    for query in evaluation_queries:
        ranked_ids = lexical_rank(query["query_text"], documents)
        rows.append({
            "query_id": query["query_id"],
            "difficulty": query["difficulty"],
            "gold_document_id": query["gold_document_id"],
            "gold_source_url": query["gold_source_url"],
            "ranked_ids": ranked_ids,
        })
    return {
        "method": "lexical_token_overlap_f1",
        **retrieval_metrics(rows),
        "difficulty_breakdown": _difficulty_metrics(rows),
        "rows": rows,
    }


def run_sie_ablation(
    inference: Any,
    store: Any,
    evaluation_queries: list[dict[str, str]],
    *,
    candidate_limit: int,
) -> dict[str, Any]:
    from core.retrieve import retrieve_memory

    rows = []
    latencies = []
    for query in evaluation_queries:
        started = time.perf_counter()
        retrieved = retrieve_memory(
            query["query_text"],
            inference=inference,
            store=store,
            candidate_limit=candidate_limit,
            top_k=TOP_K,
        )
        latencies.append((time.perf_counter() - started) * 1000.0)
        rows.append({
            "query_id": query["query_id"],
            "difficulty": query["difficulty"],
            "gold_document_id": query["gold_document_id"],
            "gold_source_url": query["gold_source_url"],
            "ranked_ids": [item.doc_id for item in retrieved],
        })
    return {
        "method": "SIE encode + rerank",
        "candidate_limit": candidate_limit,
        **retrieval_metrics(rows),
        "difficulty_breakdown": _difficulty_metrics(rows),
        "per_query_client_latency_ms": [round(value, 2) for value in latencies],
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate public-history retrieval without mixing private PRECEDENT data.")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts/inferathon/retrieval_ablation.json",
    )
    parser.add_argument("--query-set", type=Path, default=DEFAULT_QUERY_SET)
    parser.add_argument("--run-sie", action="store_true")
    args = parser.parse_args()

    try:
        manifest = json.loads(CASE_MANIFEST.read_text(encoding="utf-8"))
        from core.inferathon_public_agent import PUBLIC_HISTORY_DOCUMENTS
        query_set, evaluation_queries = load_evaluation_queries(
            args.query_set,
            documents=PUBLIC_HISTORY_DOCUMENTS,
        )
        documents = list(PUBLIC_HISTORY_DOCUMENTS)
        lexical = run_lexical_ablation(documents, evaluation_queries)
    except (OSError, json.JSONDecodeError, EvaluationSetError, ValueError) as exc:
        print(f"RETRIEVAL EVALUATION VALIDATION FAILED: {exc}", file=sys.stderr)
        return 2

    report: dict[str, Any] = {
        "schema_version": "1.1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_set": query_set["query_set_id"],
        "evaluation_set_sha256": _sha256_file(args.query_set),
        "evaluation_query_count": len(evaluation_queries),
        "corpus_document_count": len(documents),
        "source_repository": manifest["source_repository"]["url"],
        "lexical_baseline": lexical,
        "sie": None,
        "interpretation": (
            "The lexical baseline is local and deterministic. No SIE score is invented; "
            "a missing or unrun SIE result remains null. This controlled 24-query set "
            "covers six public history documents and is not a broad external benchmark."
        ),
    }

    if args.run_sie:
        from sie.policy import validate_inferathon_public_runtime
        validate_inferathon_public_runtime(require_generation=False)
        from sie.client import SIEInferenceClient
        from core.inferathon_public_agent import build_public_history_store

        client = SIEInferenceClient(data_classification="public")
        try:
            store = build_public_history_store(client)
            report["sie"] = {
                "embedding_model": client.encode_model,
                "reranker_model": client.score_model,
                "deployment_mode": client.deployment_mode,
                **run_sie_ablation(
                    client,
                    store,
                    evaluation_queries,
                    candidate_limit=len(documents),
                ),
            }
        finally:
            client.close()

    comparison = None
    if report["sie"] is not None:
        comparison = {
            "top1_accuracy_delta_sie_minus_lexical": report["sie"]["top1_accuracy"] - lexical["top1_accuracy"],
            "recall_at_3_delta_sie_minus_lexical": report["sie"]["recall_at_3"] - lexical["recall_at_3"],
            "mrr_delta_sie_minus_lexical": (
                report["sie"]["mean_reciprocal_rank"] - lexical["mean_reciprocal_rank"]
            ),
            "denominator": len(evaluation_queries),
        }
    report["comparison"] = comparison
    report["artifact_sha256"] = hashlib.sha256(
        json.dumps(report, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps({
        "evaluation_set": report["evaluation_set"],
        "evaluation_set_sha256": report["evaluation_set_sha256"],
        "query_count": report["evaluation_query_count"],
        "lexical_top1": f"{lexical['top1_correct']}/{lexical['query_count']}",
        "lexical_recall_at_3": f"{lexical['recall_at_3_hits']}/{lexical['query_count']}",
        "lexical_mrr": lexical["mean_reciprocal_rank"],
        "sie_run": report["sie"] is not None,
        "sie_top1": None if report["sie"] is None else (
            f"{report['sie']['top1_correct']}/{report['sie']['query_count']}"
        ),
        "comparison": comparison,
        "artifact_sha256": report["artifact_sha256"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
