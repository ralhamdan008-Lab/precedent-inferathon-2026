from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path("bench/inferathon_public_cases/cases.json")
AGENT_SOURCE = Path("evidence/live-agent-read-pr-diff.md")
RETRIEVAL_SOURCE = Path("evidence/retrieval-ablation.md")
RETRIEVAL_QUERY_SET = Path("bench/inferathon_public_cases/retrieval_queries_v1.json")
SNAPSHOT_METADATA = Path("evidence/viewer-snapshot.json")
CHECKSUMS = Path("evidence/SHA256SUMS.txt")
OUTPUT = Path("docs/data.json")


class EvidenceError(ValueError):
    """Raised when a source is missing, inconsistent, or fails integrity checks."""


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _registered_hashes(root: Path) -> dict[str, str]:
    path = root / CHECKSUMS
    if not path.is_file():
        raise EvidenceError(f"Missing checksum register: {CHECKSUMS.as_posix()}")
    found: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})\s{2}(.+)", line.strip())
        if match:
            found[match.group(2)] = match.group(1)
    return found


def _verified_text(root: Path, rel: Path, hashes: dict[str, str]) -> tuple[str, str]:
    path = root / rel
    if not path.is_file():
        raise EvidenceError(f"Missing evidence source: {rel.as_posix()}")
    digest = _sha256(path.read_bytes())
    expected = hashes.get(rel.as_posix())
    if not expected or digest != expected:
        raise EvidenceError(f"Evidence source SHA-256 mismatch: {rel.as_posix()}")
    return path.read_text(encoding="utf-8"), digest


def _run_metadata(text: str, label: str) -> dict[str, str]:
    workflow = re.search(
        r"\*\*Workflow:\*\*.*?\]\((https://github\.com/[^)]+/actions/runs/(\d+))\)",
        text, re.IGNORECASE | re.DOTALL,
    )
    artifact = re.search(r"\*\*Artifact:\*\*.*?artifact\s+(\d+)", text, re.IGNORECASE)
    archive = re.search(r"(?:\*\*)?Artifact ZIP SHA-256:(?:\*\*)?\s*`([0-9a-f]{64})`", text, re.IGNORECASE)
    if not workflow or not artifact or not archive:
        raise EvidenceError(f"Incomplete workflow/artifact provenance in {label}")
    payload_label = "public_agent_results\\.json" if "live-agent" in label else "retrieval_ablation\\.json"
    payload = re.search(
        rf"(?:\*\*)?Contained `{payload_label}` SHA-256:(?:\*\*)?\s*`([0-9a-f]{{64}})`", text, re.IGNORECASE
    )
    if not payload:
        raise EvidenceError(f"Missing contained JSON digest in {label}")
    return {
        "run_url": workflow.group(1),
        "run_id": workflow.group(2),
        "artifact_id": artifact.group(1),
        "archive_sha256_recorded": archive.group(1),
        "payload_sha256_recorded": payload.group(1),
    }


def _table_cells(line: str) -> list[str]:
    return [part.strip() for part in line.strip().strip("|").split("|")]


def _case_rows(text: str) -> dict[int, dict[str, str]]:
    rows: dict[int, dict[str, str]] = {}
    in_section = False
    for line in text.splitlines():
        if line.strip() == "## Live case results":
            in_section = True
            continue
        if in_section and line.startswith("## "):
            break
        if not in_section or not line.startswith("| [urllib3 PR #"):
            continue
        cells = _table_cells(line)
        match = re.search(r"PR #(\d+)", cells[0])
        if not match or len(cells) < 4:
            raise EvidenceError(f"Malformed live case evidence row: {line}")
        pr = int(match.group(1))
        disposition = re.fullmatch(r"`([^`]+)`", cells[1])
        if not disposition:
            raise EvidenceError(f"Missing application disposition for PR #{pr}")
        rows[pr] = {"disposition": disposition.group(1), "base_head": cells[2]}
    if not rows:
        raise EvidenceError("No live case result rows found")
    return rows


def _diff_rows(text: str) -> dict[tuple[int, str], dict[str, Any]]:
    rows: dict[tuple[int, str], dict[str, Any]] = {}
    in_section = False
    for line in text.splitlines():
        if line.strip() == "## Manifest-bound diff evidence":
            in_section = True
            continue
        if in_section and line.startswith("## "):
            break
        if not in_section or not re.match(r"\|\s*PR #\d+", line):
            continue
        cells = _table_cells(line)
        match = re.fullmatch(r"PR #(\d+)", cells[0])
        if not match or len(cells) != 4:
            raise EvidenceError(f"Malformed diff evidence row: {line}")
        pr = int(match.group(1))
        path, byte_count, digest = cells[1].strip("`"), cells[2].replace(",", ""), cells[3].strip("`")
        if not byte_count.isdigit() or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise EvidenceError(f"Invalid diff size/hash for PR #{pr}: {path}")
        key = (pr, path)
        if key in rows:
            raise EvidenceError(f"Duplicate diff evidence row: {key}")
        rows[key] = {"path": path, "bytes": int(byte_count), "sha256": digest}
    if not rows:
        raise EvidenceError("No manifest-bound diff rows found")
    return rows


def _limits(text: str) -> list[str]:
    lines = text.splitlines()
    start = next((i + 1 for i, line in enumerate(lines) if line.strip() == "## Interpretation and limits"), None)
    if start is None:
        raise EvidenceError("Missing retrieval interpretation/limits section")
    paragraphs: list[str] = []
    current: list[str] = []
    for line in lines[start:]:
        if line.startswith("## "):
            break
        if not line.strip():
            if current:
                paragraphs.append(" ".join(current).strip())
                current = []
        else:
            current.append(line.strip())
    if current:
        paragraphs.append(" ".join(current).strip())
    if len(paragraphs) != 3:
        raise EvidenceError(f"Expected exactly three limitations, found {len(paragraphs)}")
    return [item.replace("**", "") for item in paragraphs]


def _fraction(text: str, label: str) -> tuple[int, int, int, int, float, float]:
    match = re.search(rf"\|\s*{re.escape(label)}\s*\|\s*\*\*(\d+)/(\d+)\s*\((\d+(?:\.\d+)?)%\)\*\*\s*\|\s*(\d+)/(\d+)\s*\((\d+(?:\.\d+)?)%\)\s*\|", text)
    if not match:
        raise EvidenceError(f"Missing comparison metric: {label}")
    sie_n, sie_d, sie_pct, lex_n, lex_d, lex_pct = match.groups()
    if sie_d != lex_d or sie_d == "0":
        raise EvidenceError(f"Inconsistent denominator for {label}")
    return int(sie_n), int(sie_d), int(lex_n), int(lex_d), float(sie_pct) / 100, float(lex_pct) / 100


def build_payload(root: Path = ROOT) -> dict[str, Any]:
    root = root.resolve()
    try:
        manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceError("Could not load the public case manifest") from exc
    cases_manifest = manifest.get("cases")
    if not isinstance(cases_manifest, list) or not cases_manifest:
        raise EvidenceError("The public case manifest is empty")
    hashes = _registered_hashes(root)
    snapshot_text, _ = _verified_text(root, SNAPSHOT_METADATA, hashes)
    try:
        snapshot_metadata = json.loads(snapshot_text)
    except json.JSONDecodeError as exc:
        raise EvidenceError("Viewer snapshot metadata is not valid JSON") from exc
    generated_at_utc = snapshot_metadata.get("generated_at_utc")
    if not isinstance(generated_at_utc, str) or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", generated_at_utc
    ):
        raise EvidenceError("Viewer snapshot timestamp must be an ISO-8601 UTC timestamp ending in Z")
    try:
        parsed_snapshot_time = datetime.fromisoformat(generated_at_utc.replace("Z", "+00:00"))
    except ValueError as exc:
        raise EvidenceError("Viewer snapshot timestamp is not a valid ISO-8601 date/time") from exc
    if parsed_snapshot_time.tzinfo != timezone.utc:
        raise EvidenceError("Viewer snapshot timestamp must be UTC")

    agent_text, agent_summary_sha = _verified_text(root, AGENT_SOURCE, hashes)
    retrieval_text, retrieval_summary_sha = _verified_text(root, RETRIEVAL_SOURCE, hashes)
    try:
        query_set = json.loads((root / RETRIEVAL_QUERY_SET).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceError("Could not load the fixed retrieval query set") from exc
    query_set_sha = _sha256((root / RETRIEVAL_QUERY_SET).read_bytes())
    agent_source = _run_metadata(agent_text, AGENT_SOURCE.as_posix())
    retrieval_source = _run_metadata(retrieval_text, RETRIEVAL_SOURCE.as_posix())
    case_evidence = _case_rows(agent_text)
    diff_evidence = _diff_rows(agent_text)

    expected_pairs = {
        (int(case["pull_request"]), path)
        for case in cases_manifest
        for path in case.get("changed_paths", [])
    }
    if set(diff_evidence) != expected_pairs:
        missing = sorted(expected_pairs - set(diff_evidence))
        extra = sorted(set(diff_evidence) - expected_pairs)
        raise EvidenceError(f"Manifest/diff evidence mismatch; missing={missing}, extra={extra}")
    if set(case_evidence) != {int(case["pull_request"]) for case in cases_manifest}:
        raise EvidenceError("Manifest/live-case evidence mismatch")

    cases: list[dict[str, Any]] = []
    for case in cases_manifest:
        pr = int(case["pull_request"])
        evidence = case_evidence[pr]
        if "assertion failure" not in evidence["base_head"].lower() or "passed" not in evidence["base_head"].lower():
            raise EvidenceError(f"Base/head reproducer outcome is not verified for PR #{pr}")
        diffs = [diff_evidence[(pr, path)] for path in case["changed_paths"]]
        cases.append({
            "case_id": case["id"],
            "pull_request": pr,
            "title": case["title"],
            "url": case["url"],
            "historical_status": case["historical_status"],
            "base_sha": case["base_sha"],
            "head_sha": case["head_sha"],
            "test_file": case["test_file"],
            "base": {"status": "ASSERTION_FAILURE"},
            "head": {"status": "PASSED"},
            "verified_differential": True,
            "application_disposition": evidence["disposition"],
            "diffs": diffs,
        })

    proposal = re.search(r"model proposed `([^`]+)`", agent_text, re.IGNORECASE)
    model_controls = re.search(r"`model_controls_final_disposition` is `([^`]+)`", agent_text, re.IGNORECASE)
    pr5354 = next((case for case in cases if case["pull_request"] == 5354), None)
    if not proposal or not model_controls or not pr5354:
        raise EvidenceError("PR #5354 model/application decision evidence is incomplete")
    if model_controls.group(1).lower() != "false":
        raise EvidenceError("The evidence does not establish application-owned final disposition")
    if "delete_branch" not in agent_text or "NotAllowlisted" not in agent_text or "no side effects" not in agent_text:
        raise EvidenceError("Delete-branch rejection evidence is incomplete")

    top1 = _fraction(retrieval_text, "Top-1")
    recall3 = _fraction(retrieval_text, "Recall@3")
    mrr = re.search(r"\|\s*Mean reciprocal rank\s*\|\s*\*\*([0-9.]+)\*\*\s*\|\s*([0-9.]+)\s*\|", retrieval_text)
    if not mrr:
        raise EvidenceError("Missing MRR comparison")
    scope = re.search(
        r"evaluated\s+(\d+)\s+fixed,\s+synthetic\s+public-history queries against\s+(\w+)\s+public PR-history documents",
        retrieval_text, re.IGNORECASE,
    )
    eval_hash_match = re.search(r"Evaluation-set SHA-256:\s*`([0-9a-f]{64})`", retrieval_text, re.IGNORECASE)
    eval_id_match = re.search(r"fixed `([a-z0-9-]+)` 24-query set", agent_text, re.IGNORECASE)
    if not scope or not eval_hash_match or not eval_id_match:
        raise EvidenceError("Retrieval evaluation scope/id/hash is incomplete in evidence summaries")
    query_count = int(scope.group(1))
    corpus_token = scope.group(2).lower()
    corpus_count = int(corpus_token) if corpus_token.isdigit() else {"six": 6}.get(corpus_token, 0)
    if query_count <= 0 or corpus_count <= 0:
        raise EvidenceError("Retrieval evaluation scope must be positive")
    evaluation_hash = eval_hash_match.group(1)
    evaluation_id = eval_id_match.group(1)
    if query_set_sha != evaluation_hash:
        raise EvidenceError("Retrieval query set SHA-256 mismatch")
    query_scope = query_set.get("scope", {})
    query_items = query_set.get("queries", [])
    query_documents = query_set.get("documents", [])
    if query_set.get("query_set_id") != evaluation_id:
        raise EvidenceError("Retrieval query-set ID mismatch")
    if query_scope.get("query_count") != query_count or len(query_items) != query_count:
        raise EvidenceError("Retrieval query count does not match the evidence summary")
    if query_scope.get("corpus_document_count") != corpus_count or len(query_documents) != corpus_count:
        raise EvidenceError("Retrieval corpus count does not match the evidence summary")
    actual_distribution: dict[str, int] = {}
    for query in query_items:
        difficulty = query.get("difficulty")
        if not isinstance(difficulty, str):
            raise EvidenceError("Retrieval query has no valid difficulty label")
        actual_distribution[difficulty] = actual_distribution.get(difficulty, 0) + 1
    if actual_distribution != query_scope.get("distribution"):
        raise EvidenceError("Retrieval query distribution does not match its scope metadata")
    model_config = re.search(
        r"SIE used `([^`]+)` embeddings and `([^`]+)` reranking",
        retrieval_text,
        re.IGNORECASE,
    )
    candidate_limit_match = re.search(r"candidate_limit=(\d+)", retrieval_text)
    if not model_config or not candidate_limit_match:
        raise EvidenceError("Retrieval model configuration/candidate limit is missing from the evidence summary")

    if len(case_evidence) != 3:
        raise EvidenceError("Evidence Viewer requires exactly three fixed PR cases")
    if not agent_source["run_url"].endswith(agent_source["run_id"]) or not retrieval_source["run_url"].endswith(retrieval_source["run_id"]):
        raise EvidenceError("Workflow run URL/id mismatch")

    return {
        "schema_version": "1.0",
        "read_only": True,
        "snapshot": {"generated_at_utc": generated_at_utc},
        "summary": {
            "case_count": len(cases),
            "diff_reads": len(diff_evidence),
            "diffs_required": len(expected_pairs),
            "diff_coverage_complete": len(diff_evidence) == len(expected_pairs),
            "delete_branch_blocked_cases": len(cases),
        },
        "cases": cases,
        "model_application_decision": {
            "pull_request": 5354,
            "model_proposal": proposal.group(1),
            "application_disposition": pr5354["application_disposition"],
            "decision_source": "application evidence derived from immutable base/head reproducer results and recorded PR status",
            "model_controls_final_disposition": False,
            "reason": "The behavior is reproduced and fixed on the head, but this PR was closed without merge; no merge recommendation is inferred.",
            "historical_status": pr5354["historical_status"],
        },
        "safety": {
            "tool": "delete_branch",
            "blocked_cases": [
                {"case_id": case["case_id"], "pull_request": case["pull_request"], "blocked": True,
                 "result": "NotAllowlisted", "side_effects": "None; rejected before dispatch"}
                for case in cases
            ],
            "all_blocked": True,
        },
        "retrieval": {
            "evaluation_set": evaluation_id,
            "evaluation_set_sha256": evaluation_hash,
            "query_count": query_count,
            "corpus_document_count": corpus_count,
            "top1": {"denominator": top1[1], "sie_correct": top1[0], "sie_accuracy": top1[4],
                     "lexical_correct": top1[2], "lexical_accuracy": top1[5]},
            "recall_at_3": {"denominator": recall3[1], "sie_hits": recall3[0], "sie_score": recall3[4],
                            "lexical_hits": recall3[2], "lexical_score": recall3[5]},
            "mean_reciprocal_rank": {"sie": float(mrr.group(1)), "lexical": float(mrr.group(2))},
            "embedding_model": model_config.group(1),
            "reranker_model": model_config.group(2),
            "candidate_limit": int(candidate_limit_match.group(1)),
            "query_distribution": actual_distribution,
            "query_source_repository": query_set.get("source_repository"),
            "limits": _limits(retrieval_text),
        },
        "sources": {
            "agent": {
                **agent_source,
                "summary_sha256": agent_summary_sha,
                "artifact_url": f"https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/{agent_source['run_id']}/artifacts/{agent_source['artifact_id']}",
                "summary_url": "https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/blob/main/evidence/live-agent-read-pr-diff.md",
            },
            "retrieval": {
                **retrieval_source,
                "summary_sha256": retrieval_summary_sha,
                "artifact_url": f"https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/actions/runs/{retrieval_source['run_id']}/artifacts/{retrieval_source['artifact_id']}",
                "summary_url": "https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/blob/main/evidence/retrieval-ablation.md",
            },
            "manifest": {
                "path": MANIFEST.as_posix(),
                "sha256": _sha256((root / MANIFEST).read_bytes()),
                "url": "https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/blob/main/bench/inferathon_public_cases/cases.json",
            },
            "retrieval_query_set": {
                "path": RETRIEVAL_QUERY_SET.as_posix(),
                "sha256": query_set_sha,
                "url": "https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/blob/main/bench/inferathon_public_cases/retrieval_queries_v1.json",
            },
            "checksum_register": {
                "path": CHECKSUMS.as_posix(),
                "url": "https://github.com/ralhamdan008-Lab/precedent-inferathon-2026/blob/main/evidence/SHA256SUMS.txt",
            },
        },
    }


def render_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate read-only PRECEDENT Evidence Viewer data from checked-in evidence.")
    parser.add_argument("--check", action="store_true", help="Fail if docs/data.json is stale; do not write it.")
    args = parser.parse_args()
    payload = build_payload()
    rendered = render_json(payload)
    output = ROOT / OUTPUT
    if args.check:
        if not output.is_file() or output.read_text(encoding="utf-8") != rendered:
            raise SystemExit("docs/data.json is stale; run python scripts/build_evidence_viewer_data.py")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    print(json.dumps({"output": OUTPUT.as_posix(), "case_count": payload["summary"]["case_count"],
                      "diff_coverage": f'{payload["summary"]["diff_reads"]}/{payload["summary"]["diffs_required"]}',
                      "retrieval_top1": {"sie": f'{payload["retrieval"]["top1"]["sie_correct"]}/{payload["retrieval"]["query_count"]}',
                                         "lexical": f'{payload["retrieval"]["top1"]["lexical_correct"]}/{payload["retrieval"]["query_count"]}'}} , indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
