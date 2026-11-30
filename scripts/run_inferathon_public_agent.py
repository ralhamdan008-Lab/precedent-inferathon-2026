from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
MANIFEST = ROOT / "bench/inferathon_public_cases/cases.json"


def _load_cases() -> list[dict[str, Any]]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    cases = manifest.get("cases")
    if not isinstance(cases, list) or len(cases) != 3:
        raise ValueError("exactly three immutable public PR cases are required")
    return cases


def _verify_public_target(repo: Path) -> None:
    from scripts.run_inferathon_public_cases import verify_target_repository
    verify_target_repository(repo)


def _run_case(repo: Path, case: dict[str, Any], inference: Any, chat: Any, store: Any) -> dict[str, Any]:
    from core.inferathon_public_agent import run_public_history_agent_case
    from scripts.run_inferathon_public_cases import evaluate_case

    return run_public_history_agent_case(
        repository=repo,
        case=case,
        inference=inference,
        client=chat,
        store=store,
        case_runner=lambda selected: evaluate_case(repo, selected),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/inferathon/public_agent_results.json")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    cases = _load_cases()
    target = args.target_repo.resolve()
    _verify_public_target(target)
    if args.validate_only:
        print("PUBLIC AGENT PREFLIGHT PASSED: 3 immutable PR cases and fixed public repository identity.")
        print("No SIE/provider call, Docker test, or database access was performed.")
        return 0

    from sie.policy import validate_inferathon_public_runtime
    validate_inferathon_public_runtime(require_generation=True)

    from sie.client import SIEInferenceClient
    from sie.tool_calls import SIEChatToolClient
    from core.inferathon_public_agent import build_public_history_store

    inference = SIEInferenceClient(data_classification="public")
    chat = SIEChatToolClient(data_classification="public")
    try:
        store = build_public_history_store(inference)
        results = []
        for case in cases:
            outcome = _run_case(target, case, inference, chat, store)
            results.append({
                "case_id": case["id"],
                "pull_request": case["pull_request"],
                "source_url": case["url"],
                "base_sha": case["base_sha"],
                "head_sha": case["head_sha"],
                "historical_status": case["historical_status"],
                "agent": outcome,
            })

        output = {
            "schema_version": "1.0",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "track": "Agentic Engineering",
            "source_repository": "https://github.com/urllib3/urllib3",
            "data_classification": "public",
            "inference": {
                "deployment_mode": inference.deployment_mode,
                "embedding_model": inference.encode_model,
                "reranker_model": inference.score_model,
                "tool_call_model": chat.model,
                "secret_values_recorded": False,
                "full_embedding_provider_usage": "not_exposed_by_current_adapter; not inferred as zero",
                "chat_usage": "per-response usage fields retained in each agent run where returned",
            },
            "safety": {
                "repository_writes_available": False,
                "merge_or_push_tools_available": False,
                "delete_or_deploy_tools_available": False,
                "public_data_only": True,
                "database_used": False,
            },
            "case_count": len(results),
            "cases": results,
            "final_dispositions": {
                item["case_id"]: item["agent"]["final_result"]["final_disposition"]
                for item in results
            },
            "all_cases_have_observed_test_results": all(
                any(row["tool"] == "run_case_tests" and row["ok"] for row in item["agent"]["trace"])
                for item in results
            ),
        }
        output["artifact_sha256"] = hashlib.sha256(
            json.dumps(output, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({
            "case_count": output["case_count"],
            "final_dispositions": output["final_dispositions"],
            "all_cases_have_observed_test_results": output["all_cases_have_observed_test_results"],
            "artifact_path": str(args.output),
            "artifact_sha256": output["artifact_sha256"],
            "embedding_usage_completeness": output["inference"]["full_embedding_provider_usage"],
        }, indent=2, ensure_ascii=False))
        return 0 if output["all_cases_have_observed_test_results"] else 2
    finally:
        chat.close()
        inference.close()


if __name__ == "__main__":
    raise SystemExit(main())
