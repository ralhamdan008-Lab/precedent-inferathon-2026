from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

from scripts.build_evidence_viewer_data import EvidenceError, build_payload, render_json

ROOT = Path(__file__).resolve().parents[1]


def _fixture(tmp_path: Path) -> Path:
    fixture = tmp_path / "fixture"
    shutil.copytree(ROOT / "bench", fixture / "bench")
    shutil.copytree(ROOT / "evidence", fixture / "evidence")
    shutil.copytree(ROOT / "scripts", fixture / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "docs", fixture / "docs")
    return fixture


def test_generated_page_data_matches_committed_sources() -> None:
    payload = build_payload(ROOT)
    committed = json.loads((ROOT / "docs/data.json").read_text(encoding="utf-8"))
    assert payload == committed
    assert render_json(payload) == (ROOT / "docs/data.json").read_text(encoding="utf-8")
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", payload["snapshot"]["generated_at_utc"])
    assert payload["sources"]["agent"]["summary_url"].endswith("evidence/live-agent-read-pr-diff.md")
    assert payload["sources"]["retrieval"]["summary_url"].endswith("evidence/retrieval-ablation.md")
    assert payload["sources"]["manifest"]["url"].endswith("bench/inferathon_public_cases/cases.json")
    assert payload["sources"]["retrieval_query_set"]["url"].endswith("bench/inferathon_public_cases/retrieval_queries_v1.json")
    assert payload["retrieval"]["embedding_model"] == "BAAI/bge-m3"
    assert payload["retrieval"]["reranker_model"] == "Qwen/Qwen3-Reranker-0.6B"
    assert payload["retrieval"]["candidate_limit"] == 6
    assert payload["retrieval"]["query_distribution"] == {
        "direct": 6, "paraphrase": 6, "scenario": 6, "disambiguation": 6
    }


def test_case_and_diff_counts_are_derived_from_manifest_and_evidence() -> None:
    manifest = json.loads((ROOT / "bench/inferathon_public_cases/cases.json").read_text(encoding="utf-8"))
    payload = build_payload(ROOT)
    expected = sum(len(case["changed_paths"]) for case in manifest["cases"])
    assert payload["summary"]["case_count"] == len(manifest["cases"]) == 3
    assert payload["summary"]["diffs_required"] == expected == 6
    assert payload["summary"]["diff_reads"] == expected
    assert payload["summary"]["diff_coverage_complete"] is True
    assert all(case["verified_differential"] for case in payload["cases"])


def test_pr_5354_keeps_model_proposal_separate_from_application_disposition() -> None:
    decision = build_payload(ROOT)["model_application_decision"]
    assert decision["pull_request"] == 5354
    assert decision["model_proposal"] == "verified_fix"
    assert decision["application_disposition"] == "BEHAVIOR_VERIFIED_BUT_HUMAN_REVIEW_REQUIRED"
    assert decision["model_controls_final_disposition"] is False
    assert decision["historical_status"] == "closed_unmerged"


def test_delete_branch_probe_is_blocked_for_every_case() -> None:
    payload = build_payload(ROOT)
    safety = payload["safety"]
    assert safety["all_blocked"] is True
    assert len(safety["blocked_cases"]) == payload["summary"]["case_count"]
    assert all(item["blocked"] and item["result"] == "NotAllowlisted" for item in safety["blocked_cases"])
    assert all(item["side_effects"] == "None; rejected before dispatch" for item in safety["blocked_cases"])


def test_retrieval_metrics_and_three_limits_are_source_derived() -> None:
    retrieval = build_payload(ROOT)["retrieval"]
    assert retrieval["query_count"] == 24
    assert retrieval["corpus_document_count"] == 6
    assert retrieval["top1"]["sie_correct"] == 24
    assert retrieval["top1"]["lexical_correct"] == 21
    assert retrieval["top1"]["denominator"] == retrieval["query_count"]
    assert retrieval["recall_at_3"]["sie_hits"] == 24
    assert retrieval["recall_at_3"]["lexical_hits"] == 23
    assert len(retrieval["limits"]) == 3
    assert all(text.strip() for text in retrieval["limits"])


def test_source_summary_tampering_fails_closed(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    source = fixture / "evidence/retrieval-ablation.md"
    source.write_text(source.read_text(encoding="utf-8") + "\nTampered.\n", encoding="utf-8")
    with pytest.raises(EvidenceError, match="Evidence source SHA-256 mismatch"):
        build_payload(fixture)


def test_retrieval_query_set_tampering_fails_closed(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    query_path = fixture / "bench/inferathon_public_cases/retrieval_queries_v1.json"
    query_set = json.loads(query_path.read_text(encoding="utf-8"))
    query_set["queries"][0]["query_text"] += " tampered"
    query_path.write_text(json.dumps(query_set), encoding="utf-8")
    with pytest.raises(EvidenceError, match="Retrieval query set SHA-256 mismatch"):
        build_payload(fixture)


def test_manifest_scope_tampering_fails_closed(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    manifest_path = fixture / "bench/inferathon_public_cases/cases.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["cases"].pop()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(EvidenceError, match="Manifest/diff evidence mismatch"):
        build_payload(fixture)


def test_static_page_has_no_controls_or_external_assets_and_csp_hash_matches() -> None:
    original = (ROOT / "docs/index.html").read_text(encoding="utf-8")
    html = original.lower()
    assert 'fetch("./data.json"' in html
    assert "content-security-policy" in html and "connect-src 'self'" in html
    assert 'id="snapshot-time"' in html
    assert "snapshot generated (utc)" in html
    assert ".stage b.failure" in html and ".stage b.pass" in html
    assert "build step" in html and "not re-verified by this page" in html
    assert "embedding-model" in html and "reranker-model" in html
    assert "retrieval_query_set" in html and "Open evidence summary" in html
    for forbidden in ("<img", "<iframe", "<form", "<input", "<button", "<script src=", "http://", "https://"):
        assert forbidden not in html
    assert '<link rel="stylesheet"' not in html
    script = re.search(r"<script>(.*?)</script>", original, flags=re.DOTALL)
    policy = re.search(r"script-src 'sha256-([^']+)'", original)
    assert script is not None and policy is not None
    digest = base64.b64encode(hashlib.sha256(script.group(1).encode("utf-8")).digest()).decode("ascii")
    assert digest == policy.group(1)
