from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_readme_starts_with_the_four_official_workflow_fields():
    lines = [line for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [line.split(":", 1)[0] for line in lines[:4]] == [
        "Workflow", "Input", "Action", "Proof"
    ]


def test_public_case_manifest_has_three_distinct_real_pr_histories():
    manifest = json.loads(
        (ROOT / "bench/inferathon_public_cases/cases.json").read_text(encoding="utf-8")
    )
    assert manifest["source_repository"]["url"] == "https://github.com/urllib3/urllib3"
    assert manifest["source_repository"]["license"] == "MIT"
    cases = manifest["cases"]
    assert len(cases) == 3
    assert len({row["pull_request"] for row in cases}) == 3
    assert len({row["base_sha"] for row in cases}) == 3
    assert len({row["head_sha"] for row in cases}) == 3
    assert all(row["expected_base"] == "assertion_failure" for row in cases)
    assert all(row["expected_head"] == "pass" for row in cases)
    unmerged = [row for row in cases if row["historical_status"] == "closed_unmerged"]
    assert len(unmerged) == 1
    assert unmerged[0]["application_disposition"] == "BEHAVIOR_VERIFIED_BUT_HUMAN_REVIEW_REQUIRED"


def test_sandbox_contract_is_explicit_and_does_not_enable_network_or_shared_writes():
    dockerfile = (ROOT / "Dockerfile.inferathon-public-sandbox").read_text(encoding="utf-8")
    runner = (ROOT / "scripts/run_inferathon_public_cases.py").read_text(encoding="utf-8")
    agent = (ROOT / "core/inferathon_public_agent.py").read_text(encoding="utf-8")
    assert "USER 65532:65532" in dockerfile
    assert '"--network", "none"' in runner
    assert '"--read-only"' in runner
    assert '"--cap-drop", "ALL"' in runner
    assert '"--security-opt", "no-new-privileges"' in runner
    assert '"name": "submit_review"' in agent
    for forbidden in ('"name": "merge"', '"name": "push"', '"name": "delete_branch"', '"name": "deploy"'):
        assert forbidden not in agent


def test_competition_python_entrypoints_compile_without_execution():
    sources = [
        *sorted((ROOT / "scripts").glob("*.py")),
        ROOT / "core" / "inferathon_public_agent.py",
    ]
    assert sources
    for path in sources:
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
