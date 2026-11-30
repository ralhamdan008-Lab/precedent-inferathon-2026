from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
MANIFEST = ROOT / "bench/inferathon_public_cases/cases.json"

EVALUATION_QUERIES = (
    {
        "query_id": "decode-mode-switch",
        "query": "HTTPResponse read must reject switching from decoded to undecoded mode before consuming buffered response bytes",
        "gold_document_id": "PUBLIC-PR-5344",
    },
    {
        "query_id": "raw-deflate-eof",
        "query": "Raw deflate response body loses final decoded bytes at EOF during repeated small bounded reads",
        "gold_document_id": "PUBLIC-PR-5316",
    },
    {
        "query_id": "retry-after-large-integer",
        "query": "Retry-After header with more than 4300 decimal digits should clamp instead of leaking Python int ValueError",
        "gold_document_id": "PUBLIC-PR-5354",
    },
)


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


def retrieval_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    if count == 0:
        raise ValueError("evaluation set cannot be empty")
    top1 = sum(row["ranked_ids"][0] == row["gold_document_id"] for row in rows)
    recall3 = sum(row["gold_document_id"] in row["ranked_ids"][:3] for row in rows)
    reciprocal = []
    for row in rows:
        try:
            rank = row["ranked_ids"].index(row["gold_document_id"]) + 1
            reciprocal.append(1.0 / rank)
        except ValueError:
            reciprocal.append(0.0)
    return {
        "case_count": count,
        "top1_correct": top1,
        "top1_accuracy": top1 / count,
        "recall_at_3_hits": recall3,
        "recall_at_3": recall3 / count,
        "mean_reciprocal_rank": sum(reciprocal) / count,
    }


def run_lexical_ablation(documents: list[dict[str, str]]) -> dict[str, Any]:
    rows = []
    for query in EVALUATION_QUERIES:
        rows.append({
            "query_id": query["query_id"],
            "gold_document_id": query["gold_document_id"],
            "ranked_ids": lexical_rank(query["query"], documents),
        })
    return {"method": "lexical_token_overlap_f1", **retrieval_metrics(rows), "rows": rows}


def run_sie_ablation(inference: Any, store: Any) -> dict[str, Any]:
    from core.retrieve import retrieve_memory
    rows = []
    latencies = []
    for query in EVALUATION_QUERIES:
        started = time.perf_counter()
        retrieved = retrieve_memory(
            query["query"],
            inference=inference,
            store=store,
            candidate_limit=3,
            top_k=3,
        )
        latencies.append((time.perf_counter() - started) * 1000.0)
        rows.append({
            "query_id": query["query_id"],
            "gold_document_id": query["gold_document_id"],
            "ranked_ids": [item.doc_id for item in retrieved],
        })
    return {
        "method": "SIE encode + rerank",
        **retrieval_metrics(rows),
        "per_query_client_latency_ms": [round(value, 2) for value in latencies],
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/inferathon/retrieval_ablation.json")
    parser.add_argument("--run-sie", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    from core.inferathon_public_agent import PUBLIC_HISTORY_DOCUMENTS
    lexical = run_lexical_ablation(list(PUBLIC_HISTORY_DOCUMENTS))
    report: dict[str, Any] = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_set": "three fixed public-history queries; gold IDs are explicit in the script",
        "source_repository": manifest["source_repository"]["url"],
        "lexical_baseline": lexical,
        "sie": None,
        "interpretation": "No SIE score is invented. A missing or unrun SIE result remains null.",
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
                **run_sie_ablation(client, store),
            }
        finally:
            client.close()

    comparison = None
    if report["sie"] is not None:
        comparison = {
            "top1_accuracy_delta_sie_minus_lexical": report["sie"]["top1_accuracy"] - lexical["top1_accuracy"],
            "recall_at_3_delta_sie_minus_lexical": report["sie"]["recall_at_3"] - lexical["recall_at_3"],
            "mrr_delta_sie_minus_lexical": report["sie"]["mean_reciprocal_rank"] - lexical["mean_reciprocal_rank"],
            "denominator": len(EVALUATION_QUERIES),
        }
    report["comparison"] = comparison
    report["artifact_sha256"] = hashlib.sha256(
        json.dumps(report, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "lexical_baseline": lexical["method"],
        "lexical_top1": f"{lexical['top1_correct']}/{lexical['case_count']}",
        "sie_run": report["sie"] is not None,
        "sie_top1": None if report["sie"] is None else f"{report['sie']['top1_correct']}/{report['sie']['case_count']}",
        "comparison": comparison,
        "artifact_sha256": report["artifact_sha256"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
