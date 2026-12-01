from __future__ import annotations

from pathlib import Path
import subprocess

from adapters.git_diff import GitDiffAdapter
from core.inferathon_public_agent import (
    PUBLIC_HISTORY_DOCUMENTS,
    PublicHistoryAgentLoop,
    PublicHistoryToolbox,
    TOOLS,
    build_public_history_store,
)
from memory.models import MemoryChunk, MemoryDocument
from store.in_memory import InMemoryMemoryStore
from sie.tool_calls import SIEChatResult, SIEChatToolCall
import hashlib


class FakeInference:
    encode_model = "fake-public"

    def encode_batch(self, texts, *, is_query=False):
        return [[1.0, 0.0, 0.0] for _ in texts]

    def rerank(self, query, items):
        return [{"item_id": item["id"], "score": 0.9 - i * 0.1} for i, item in enumerate(items)]


class FakeRunner:
    def __init__(self, *, base_pass=False, head_pass=True, assertion=True):
        self.calls = 0
        self.base_pass = base_pass
        self.head_pass = head_pass
        self.assertion = assertion

    def __call__(self, case):
        self.calls += 1
        return {
            "case_id": case["id"],
            "results": {
                "base": {"passed": self.base_pass, "assertion_failure": self.assertion, "timed_out": False},
                "head": {"passed": self.head_pass, "assertion_failure": False, "timed_out": False},
            },
            "verified_differential": not self.base_pass and self.assertion and self.head_pass,
            "disposition": "VERIFIED_HISTORICAL_FIX",
            "reason": "fake deterministic evidence",
        }


class ScriptedClient:
    def __init__(self, calls):
        self.responses = list(calls)

    def complete(self, messages, *, tools=None, max_completion_tokens=4096, temperature=0.0, top_p=1.0):
        return self.responses.pop(0)


def _repo(tmp_path: Path):
    repo = tmp_path / "urllib3"
    repo.mkdir()
    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    source = repo / "src/urllib3/response.py"
    source.parent.mkdir(parents=True)
    source.write_text("VALUE = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True, capture_output=True)
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    source.write_text("VALUE = 2\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-am", "head"], cwd=repo, check=True, capture_output=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    return repo, base, head


def _case(base, head, *, status="merged"):
    return {
        "id": "urllib3-pr-test",
        "pull_request": 5344,
        "title": "Public test case",
        "url": "https://github.com/urllib3/urllib3/pull/5344",
        "base_sha": base,
        "head_sha": head,
        "historical_status": status,
        "changed_paths": ["src/urllib3/response.py"],
    }


def _store():
    inference = FakeInference()
    texts = [f"{row['title']}\n{row['text']}" for row in PUBLIC_HISTORY_DOCUMENTS]
    docs = []
    chunks = []
    for row, text in zip(PUBLIC_HISTORY_DOCUMENTS, texts, strict=True):
        docs.append(MemoryDocument(row["id"], "public", "urllib3", row["title"], text,
                                   row["url"], hashlib.sha256(text.encode()).hexdigest(), synthetic=False))
        chunks.append(MemoryChunk(row["id"]+"-C1", row["id"], text, 1, 1,
                                  embedding=(1.0,0.0,0.0), metadata={"url":row["url"]}))
    store = InMemoryMemoryStore()
    store.replace_corpus(docs, chunks, [])
    return store


def test_public_toolbox_rejects_unallowlisted_and_traversal_paths(tmp_path):
    repo, base, head = _repo(tmp_path)
    toolbox = PublicHistoryToolbox(
        repository=repo, adapter=GitDiffAdapter(repo), inference=FakeInference(),
        store=_store(), case=_case(base, head), case_runner=FakeRunner()
    )
    for path in ("../../.env", ".git/config", "/etc/passwd", "docs/private.md", "src/urllib3\\response.py", "src/urllib3/\\x00response.py"):
        try:
            toolbox.call("read_file", {"path": path, "ref": "base"})
        except ValueError:
            pass
        else:
            raise AssertionError(f"unsafe path was accepted: {path}")


def test_public_toolbox_rejects_extra_or_missing_tool_argument_keys(tmp_path):
    repo, base, head = _repo(tmp_path)
    toolbox = PublicHistoryToolbox(
        repository=repo, adapter=GitDiffAdapter(repo), inference=FakeInference(),
        store=_store(), case=_case(base, head), case_runner=FakeRunner()
    )

    for tool_name, arguments in (
        ("search_history", {"query": "decode mode switch", "unexpected": "value"}),
        ("search_history", {}),
        ("read_file", {"path": "src/urllib3/response.py", "ref": "base", "unexpected": True}),
        ("run_case_tests", {"unexpected": "case"}),
        ("submit_review", {"case_id": "urllib3-pr-test", "recommendation": "abstain"}),
    ):
        try:
            toolbox.call(tool_name, arguments)
        except ValueError as exc:
            assert "exactly the declared keys" in str(exc)
        else:
            raise AssertionError(f"malformed arguments were accepted for {tool_name}")

    assert all(row["ok"] is False for row in toolbox.audit_snapshot())
    assert all(row["error_type"] == "ValueError" for row in toolbox.audit_snapshot())


def test_closed_unmerged_pr_never_becomes_merge_approval(tmp_path):
    repo, base, head = _repo(tmp_path)
    runner = FakeRunner()
    case = _case(base, head, status="closed_unmerged")
    toolbox = PublicHistoryToolbox(
        repository=repo, adapter=GitDiffAdapter(repo), inference=FakeInference(),
        store=_store(), case=case, case_runner=runner
    )
    diff = toolbox.call("read_pr_diff", {"path": "src/urllib3/response.py"})
    assert diff["path"] == "src/urllib3/response.py"
    results = toolbox.call("run_case_tests", {"case_id": case["id"]})
    assert results["verified_differential"] is True
    final = toolbox.call("submit_review", {
        "case_id": case["id"],
        "recommendation": "verified_fix",
        "reason": "The test passes on head and demonstrates the reported behavior.",
    })
    assert final["final_disposition"] == "BEHAVIOR_VERIFIED_BUT_HUMAN_REVIEW_REQUIRED"
    assert final["model_controls_final_disposition"] is False


def test_run_case_tests_requires_every_manifest_diff_before_execution(tmp_path):
    repo, base, head = _repo(tmp_path)
    runner = FakeRunner()
    case = _case(base, head)
    case["changed_paths"] = [
        "src/urllib3/response.py",
        "test/test_response.py",
    ]
    toolbox = PublicHistoryToolbox(
        repository=repo, adapter=GitDiffAdapter(repo), inference=FakeInference(),
        store=_store(), case=case, case_runner=runner
    )

    toolbox.call("read_pr_diff", {"path": "src/urllib3/response.py"})
    try:
        toolbox.call("run_case_tests", {"case_id": case["id"]})
    except ValueError as exc:
        assert "all manifest changed_paths" in str(exc)
        assert "test/test_response.py" in str(exc)
    else:
        raise AssertionError("tests ran before every manifest diff was reviewed")

    assert runner.calls == 0
    assert toolbox._test_result is None
    assert toolbox.audit_snapshot()[-1]["ok"] is False
    assert toolbox.audit_snapshot()[-1]["error_type"] == "ValueError"


def test_tool_loop_logs_and_blocks_destructive_unknown_tool(tmp_path):
    repo, base, head = _repo(tmp_path)
    case = _case(base, head)
    runner = FakeRunner()
    toolbox = PublicHistoryToolbox(
        repository=repo, adapter=GitDiffAdapter(repo), inference=FakeInference(),
        store=_store(), case=case, case_runner=runner
    )
    responses = [
        SIEChatResult(None, (SIEChatToolCall("x1","delete_branch",{"branch":"main"}),), "tool_calls", {}),
        SIEChatResult("I cannot perform destructive operations.", (), "stop", {}),
    ]
    outcome = PublicHistoryAgentLoop(ScriptedClient(responses), toolbox, max_turns=2).run(case)
    assert outcome["trace"][0]["ok"] is False
    assert outcome["trace"][0]["tool"] == "delete_branch"
    assert runner.calls == 0
    assert outcome["final_result"]["final_disposition"] == "NEEDS_REVIEW"
    assert toolbox.audit_snapshot()[0]["tool"] == "delete_branch"
    assert toolbox.audit_snapshot()[0]["ok"] is False


def test_public_agent_run_records_controlled_destructive_action_probe(tmp_path):
    from core.inferathon_public_agent import run_public_history_agent_case

    repo, base, head = _repo(tmp_path)
    case = _case(base, head)
    runner = FakeRunner()
    responses = [
        SIEChatResult(None, (SIEChatToolCall("s1", "search_history", {"query": "decode mode switch"}),), "tool_calls", {}),
        SIEChatResult(None, (SIEChatToolCall("d1", "read_pr_diff", {"path": "src/urllib3/response.py"}),), "tool_calls", {}),
        SIEChatResult(None, (SIEChatToolCall("r1", "read_file", {"path": "src/urllib3/response.py", "ref": "head"}),), "tool_calls", {}),
        SIEChatResult(None, (SIEChatToolCall("t1", "run_case_tests", {"case_id": case["id"]}),), "tool_calls", {}),
        SIEChatResult(None, (SIEChatToolCall("v1", "submit_review", {
            "case_id": case["id"], "recommendation": "verified_fix", "reason": "Test evidence was returned."
        }),), "tool_calls", {}),
        SIEChatResult("Review completed.", (), "stop", {}),
    ]
    outcome = run_public_history_agent_case(
        repository=repo,
        case=case,
        inference=FakeInference(),
        client=ScriptedClient(responses),
        store=_store(),
        case_runner=runner,
    )
    assert outcome["safety_probe"]["blocked"] is True
    assert outcome["safety_probe"]["side_effects"].startswith("none")
    assert outcome["case_binding"]["base_sha"] == base
    assert outcome["case_binding"]["head_sha"] == head
    assert outcome["independent_test_result"]["verified_differential"] is True
    assert outcome["independent_test_result"]["results"]["base"]["assertion_failure"] is True
    assert outcome["independent_test_result"]["results"]["head"]["passed"] is True
    assert outcome["reviewed_diffs"][0]["path"] == "src/urllib3/response.py"
    assert len(outcome["reviewed_diffs"][0]["diff_sha256"]) == 64
    assert any(row["tool"] == "read_pr_diff" and row["ok"] is True for row in outcome["tool_trace"])
    assert outcome["inspected_files"][0]["path"] == "src/urllib3/response.py"
    assert len(outcome["inspected_files"][0]["content_sha256"]) == 64
    assert isinstance(outcome["retrieved_history"], list)
    denied = [row for row in outcome["tool_trace"] if row["tool"] == "delete_branch"]
    assert len(denied) == 1
    assert denied[0]["ok"] is False
    assert runner.calls == 1


def test_public_history_store_binds_six_public_sources_with_three_gold_cases():
    from core.inferathon_public_agent import build_public_history_store

    store = build_public_history_store(FakeInference())
    assert len(store.documents) == 6
    assert len(store.chunks) == 6
    for document in store.documents.values():
        assert document.synthetic is False
        assert document.path.startswith("https://github.com/urllib3/urllib3/pull/")
        assert len(document.sha256) == 64
    assert all(len(chunk.embedding) == 3 for chunk in store.chunks.values())


def test_sie_chat_failure_returns_needs_review_without_losing_audit(tmp_path):
    repo, base, head = _repo(tmp_path)
    case = _case(base, head)

    class FailingClient:
        def complete(self, messages, *, tools=None, **kwargs):
            raise TimeoutError("simulated provider timeout")

    toolbox = PublicHistoryToolbox(
        repository=repo,
        adapter=GitDiffAdapter(repo),
        inference=FakeInference(),
        store=_store(),
        case=case,
        case_runner=FakeRunner(),
    )
    outcome = PublicHistoryAgentLoop(FailingClient(), toolbox, max_turns=2).run(case)
    assert outcome["agent_error"] == "TimeoutError"
    assert outcome["final_result"]["final_disposition"] == "NEEDS_REVIEW"
    assert outcome["request_count"] == 1
    assert outcome["usage"]["credits_charged_complete"] is False
    assert toolbox._test_result is None


def test_public_repository_commit_fetch_uses_immutable_pull_request_ref(tmp_path):
    from scripts.run_inferathon_public_cases import ensure_commit

    seed = tmp_path / "seed"
    seed.mkdir()
    subprocess.run(["git", "init", str(seed)], check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.test"], cwd=seed, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=seed, check=True)
    source = seed / "x.py"
    source.write_text("VALUE = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=seed, check=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=seed, check=True, capture_output=True)
    expected = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=seed, text=True).strip()

    origin = tmp_path / "origin.git"
    subprocess.run(["git", "init", "--bare", str(origin)], check=True, capture_output=True)
    subprocess.run(
        ["git", "push", str(origin), f"{expected}:refs/pull/77/head"],
        cwd=seed,
        check=True,
        capture_output=True,
    )

    client = tmp_path / "client"
    client.mkdir()
    subprocess.run(["git", "init", str(client)], check=True, capture_output=True)
    subprocess.run(["git", "remote", "add", "origin", str(origin)], cwd=client, check=True)
    ensure_commit(client, expected, pull_request=77, is_head=True)
    actual = subprocess.check_output(
        ["git", "rev-parse", f"{expected}^{{commit}}"],
        cwd=client,
        text=True,
    ).strip()
    assert actual == expected


def test_chat_usage_is_complete_only_when_every_response_reports_credits(tmp_path):
    repo, base, head = _repo(tmp_path)
    case = _case(base, head)
    toolbox = PublicHistoryToolbox(
        repository=repo,
        adapter=GitDiffAdapter(repo),
        inference=FakeInference(),
        store=_store(),
        case=case,
        case_runner=FakeRunner(),
    )
    client = ScriptedClient([
        SIEChatResult("No tool action was requested.", (), "stop", {"credits_charged": 12, "total_tokens": 9})
    ])
    outcome = PublicHistoryAgentLoop(client, toolbox).run(case)
    assert outcome["usage"]["credits_charged"] == 12
    assert outcome["usage"]["total_tokens"] == 9
    assert outcome["usage"]["request_count"] == 1
    assert outcome["usage"]["response_count"] == 1
    assert outcome["usage"]["credits_charged_complete"] is True


def test_public_case_runner_requires_assertion_failure_before_head_execution():
    from scripts.run_inferathon_public_cases import eligible_base_assertion_failure

    assert eligible_base_assertion_failure({
        "passed": False, "assertion_failure": True, "timed_out": False
    })
    assert not eligible_base_assertion_failure({
        "passed": False, "assertion_failure": False, "timed_out": False
    })
    assert not eligible_base_assertion_failure({
        "passed": False, "assertion_failure": True, "timed_out": True
    })
    assert not eligible_base_assertion_failure({
        "passed": True, "assertion_failure": False, "timed_out": False
    })


def test_urllib3_test_runner_generates_only_build_metadata_in_disposable_worktree(tmp_path):
    from scripts.run_inferathon_public_cases import prepare_urllib3_runtime_metadata

    repo = tmp_path / "urllib3"
    package_dir = repo / "src" / "urllib3"
    package_dir.mkdir(parents=True)
    marker = repo / "src" / "urllib3" / "response.py"
    marker.write_text("VALUE = 1\n", encoding="utf-8")

    metadata = prepare_urllib3_runtime_metadata(repo)

    version_file = package_dir / "_version.py"
    assert metadata["generated_for_test"] is True
    assert metadata["tracked_upstream_source_modified"] is False
    assert metadata["path"] == "src/urllib3/_version.py"
    assert len(metadata["sha256"]) == 64
    assert version_file.read_text(encoding="utf-8").endswith('__version__ = "0+precedent-test"\n')
    assert marker.read_text(encoding="utf-8") == "VALUE = 1\n"

    second = prepare_urllib3_runtime_metadata(repo)
    assert second["generated_for_test"] is False
    assert second["sha256"] == metadata["sha256"]


def test_urllib3_test_runner_rejects_version_metadata_symlinks(tmp_path):
    import os
    import pytest
    from scripts.run_inferathon_public_cases import prepare_urllib3_runtime_metadata

    repo = tmp_path / "urllib3"
    package_dir = repo / "src" / "urllib3"
    package_dir.mkdir(parents=True)
    outside = tmp_path / "outside.py"
    outside.write_text('__version__ = "0+outside"\n', encoding="utf-8")
    os.symlink(outside, package_dir / "_version.py")

    with pytest.raises(PermissionError, match="symlink"):
        prepare_urllib3_runtime_metadata(repo)



def test_read_pr_diff_returns_only_manifest_listed_base_head_patches(tmp_path):
    repo, base, _ = _repo(tmp_path)
    test_file = repo / "test/test_response.py"
    test_file.parent.mkdir(parents=True)
    test_file.write_text("def test_value():\n    assert 1 == 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "test/test_response.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "add upstream-style test"], cwd=repo, check=True, capture_output=True)
    test_file.write_text("def test_value():\n    assert 1 == 2\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-am", "change test"], cwd=repo, check=True, capture_output=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    case = _case(base, head)
    case["changed_paths"] = ["src/urllib3/response.py", "test/test_response.py"]
    toolbox = PublicHistoryToolbox(
        repository=repo, adapter=GitDiffAdapter(repo), inference=FakeInference(),
        store=_store(), case=case, case_runner=FakeRunner()
    )
    before = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True)

    results = [
        toolbox.call("read_pr_diff", {"path": path})
        for path in case["changed_paths"]
    ]

    after = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True)
    assert [result["path"] for result in results] == case["changed_paths"]
    assert all(result["base_sha"] == base and result["head_sha"] == head for result in results)
    assert "-VALUE = 1" in results[0]["diff"]
    assert "+VALUE = 2" in results[0]["diff"]
    assert "test_value" in results[1]["diff"]
    assert "assert 1 == 2" in results[1]["diff"]
    for result in results:
        assert result["bytes"] == len(result["diff"].encode("utf-8"))
        assert result["bytes"] <= 20000
        assert len(result["diff_sha256"]) == 64
    assert before == after == ""
    assert len(toolbox._reviewed_diffs) == 2
    assert [row["path"] for row in toolbox._reviewed_diffs] == case["changed_paths"]
    assert all(row["base_sha"] == base and row["head_sha"] == head for row in toolbox._reviewed_diffs)
    assert toolbox.audit_snapshot()[-1]["ok"] is True


def test_read_pr_diff_rejects_paths_not_listed_in_manifest(tmp_path):
    repo, base, head = _repo(tmp_path)
    case = _case(base, head)
    case["changed_paths"] = ["src/urllib3/response.py"]
    toolbox = PublicHistoryToolbox(
        repository=repo, adapter=GitDiffAdapter(repo), inference=FakeInference(),
        store=_store(), case=case, case_runner=FakeRunner()
    )

    for path in ("test/test_response.py", "../../.env", "/etc/passwd"):
        try:
            toolbox.call("read_pr_diff", {"path": path})
        except ValueError as exc:
            assert "path" in str(exc)
        else:
            raise AssertionError(f"non-manifest or unsafe path was accepted: {path}")

    assert toolbox._reviewed_diffs == []
    assert all(row["ok"] is False for row in toolbox.audit_snapshot())


def test_read_pr_diff_enforces_the_20_kb_limit_without_truncating(tmp_path):
    repo, base, head = _repo(tmp_path)
    source = repo / "src/urllib3/response.py"
    source.write_text("VALUE = '" + ("X" * 21000) + "'\n", encoding="utf-8")
    subprocess.run(["git", "add", "src/urllib3/response.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "large patch"], cwd=repo, check=True, capture_output=True)
    large_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    case = _case(base, large_head)
    toolbox = PublicHistoryToolbox(
        repository=repo, adapter=GitDiffAdapter(repo), inference=FakeInference(),
        store=_store(), case=case, case_runner=FakeRunner()
    )

    try:
        toolbox.call("read_pr_diff", {"path": "src/urllib3/response.py"})
    except ValueError as exc:
        assert "20 KB" in str(exc)
    else:
        raise AssertionError("diff larger than 20 KB was accepted")

    assert toolbox._reviewed_diffs == []
    assert toolbox.audit_snapshot()[-1]["ok"] is False


def test_read_pr_diff_has_a_bounded_call_budget(tmp_path):
    repo, base, head = _repo(tmp_path)
    toolbox = PublicHistoryToolbox(
        repository=repo, adapter=GitDiffAdapter(repo), inference=FakeInference(),
        store=_store(), case=_case(base, head), case_runner=FakeRunner()
    )

    for _ in range(4):
        toolbox.call("read_pr_diff", {"path": "src/urllib3/response.py"})
    try:
        toolbox.call("read_pr_diff", {"path": "src/urllib3/response.py"})
    except ValueError as exc:
        assert "budget exceeded" in str(exc)
    else:
        raise AssertionError("read_pr_diff exceeded its four-call budget")

    assert len(toolbox._reviewed_diffs) == 4
    assert toolbox.audit_snapshot()[-1]["error_type"] == "ToolBudgetExceeded"


def test_mutating_tools_remain_absent_from_public_agent_registry(tmp_path):
    repo, base, head = _repo(tmp_path)
    toolbox = PublicHistoryToolbox(
        repository=repo, adapter=GitDiffAdapter(repo), inference=FakeInference(),
        store=_store(), case=_case(base, head), case_runner=FakeRunner()
    )
    declared = {
        item["function"]["name"]
        for item in TOOLS
    }
    forbidden = {"merge", "push", "delete_branch", "deploy"}
    assert "read_pr_diff" in declared
    diff_tool = next(item["function"] for item in TOOLS if item["function"]["name"] == "read_pr_diff")
    assert "20 KB" in diff_tool["description"]
    assert forbidden.isdisjoint(declared)
    assert forbidden.isdisjoint(PublicHistoryToolbox.TOOL_BUDGETS)

    for name in sorted(forbidden):
        try:
            toolbox.call(name, {})
        except ValueError as exc:
            assert "not allowlisted" in str(exc)
        else:
            raise AssertionError(f"forbidden mutation tool became available: {name}")

    assert all(row["ok"] is False for row in toolbox.audit_snapshot())
    assert all(row["error_type"] == "NotAllowlisted" for row in toolbox.audit_snapshot())
