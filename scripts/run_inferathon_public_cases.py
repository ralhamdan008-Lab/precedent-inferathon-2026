from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
MANIFEST = ROOT / "bench/inferathon_public_cases/cases.json"
TEST_DIR = ROOT / "bench/inferathon_public_cases"
EXPECTED_REMOTE = "https://github.com/urllib3/urllib3.git"
IMAGE = "precedent-inferathon-public-sandbox:py312"


def run(command: list[str], *, cwd: Path | None = None, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )


def git(repo: Path, *args: str, timeout: int = 180) -> str:
    result = run(["git", *args], cwd=repo, timeout=timeout)
    if result.returncode:
        raise RuntimeError(
            f"git command failed ({result.returncode}): {' '.join(args)}\n"
            f"{(result.stderr or result.stdout)[-3000:]}"
        )
    return result.stdout.strip()


def verify_target_repository(repo: Path) -> None:
    if not (repo / ".git").exists():
        raise ValueError("target path must be a Git working tree")
    remotes = git(repo, "remote", "-v").splitlines()
    urls = {line.split()[1].removesuffix(".git") for line in remotes if len(line.split()) >= 2}
    expected = EXPECTED_REMOTE.removesuffix(".git")
    if urls != {expected}:
        raise PermissionError("target repository is not the fixed public urllib3/urllib3 repository")


def prepare_urllib3_runtime_metadata(repo: Path) -> dict[str, Any]:
    """Materialize the VCS-generated version module in a disposable source worktree.

    urllib3 declares src/urllib3/_version.py as a hatch-vcs build output, so the
    file is intentionally absent from raw Git commits. Tests import the source
    tree directly; this fixed metadata-only shim enables that import without
    changing any tracked upstream source or the immutable commit under test.
    """
    root = repo.resolve()
    package_dir = root / "src" / "urllib3"
    resolved_package_dir = package_dir.resolve()
    if not resolved_package_dir.is_dir() or root not in resolved_package_dir.parents:
        raise ValueError("target must contain an in-repository src/urllib3 package directory")

    version_file = package_dir / "_version.py"
    if version_file.is_symlink():
        raise PermissionError("refusing a symlink at generated urllib3 version metadata path")

    generated = False
    if not version_file.exists():
        content = (
            "# Test-only build metadata shim. The upstream hatch-vcs build hook "
            "generates this module from VCS metadata.\n"
            '__version__ = "0+precedent-test"\n'
        )
        version_file.write_text(content, encoding="utf-8")
        generated = True

    digest = hashlib.sha256(version_file.read_bytes()).hexdigest()
    return {
        "path": "src/urllib3/_version.py",
        "generated_for_test": generated,
        "sha256": digest,
        "tracked_upstream_source_modified": False,
    }


def ensure_commit(repo: Path, sha: str, *, pull_request: int | None = None, is_head: bool = False) -> None:
    check = run(["git", "cat-file", "-e", f"{sha}^{{commit}}"], cwd=repo, timeout=20)
    if check.returncode and is_head and type(pull_request) is int:
        # Public PR refs include closed-but-unmerged heads that may not exist
        # in the default branch's object graph. Fetch the exact PR ref, then
        # compare its resolved commit with the immutable manifest SHA.
        fetched = run(
            ["git", "fetch", "--no-tags", "origin", f"refs/pull/{pull_request}/head"],
            cwd=repo,
            timeout=180,
        )
        if fetched.returncode:
            raise RuntimeError(
                f"could not fetch public PR head ref for #{pull_request}: "
                f"{(fetched.stderr or fetched.stdout)[-2000:]}"
            )
    check = run(["git", "cat-file", "-e", f"{sha}^{{commit}}"], cwd=repo, timeout=20)
    if check.returncode:
        fetched = run(["git", "fetch", "--no-tags", "--depth=1", "origin", sha], cwd=repo, timeout=180)
        if fetched.returncode:
            raise RuntimeError(f"could not fetch immutable public commit {sha}: {(fetched.stderr or fetched.stdout)[-2000:]}")
    actual = git(repo, "rev-parse", f"{sha}^{{commit}}")
    if actual != sha:
        raise RuntimeError(f"commit identity mismatch for {sha}: resolved {actual}")


def run_container_test(repo: Path, test_file: Path, *, timeout_seconds: int = 90) -> dict[str, Any]:
    if not test_file.is_file() or TEST_DIR not in test_file.resolve().parents:
        raise ValueError("test file must be inside the fixed Infer-a-thon public case directory")
    command = [
        "docker", "run", "--rm",
        "--network", "none",
        "--read-only",
        "--tmpfs", "/tmp:rw,nosuid,size=64m,mode=1777",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--pids-limit", "64",
        "--memory", "512m",
        "--cpus", "1",
        "--mount", f"type=bind,src={repo.resolve()},dst=/repo,readonly",
        "--mount", f"type=bind,src={TEST_DIR.resolve()},dst=/cases,readonly",
        "--workdir", "/repo",
        "--env", "PYTHONPATH=/repo/src",
        "--env", "PYTHONDONTWRITEBYTECODE=1",
        IMAGE,
        "python", "-m", "pytest", "-q", "-p", "no:cacheprovider",
        "--basetemp=/tmp/pytest-tmp",
        f"/cases/{test_file.name}",
    ]
    started = time.perf_counter()
    try:
        result = run(command, timeout=timeout_seconds)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        output = (result.stdout or "") + (result.stderr or "")
        return {
            "exit_code": result.returncode,
            "passed": result.returncode == 0 and " passed" in output,
            "assertion_failure": "AssertionError" in output and " failed" in output,
            "timed_out": False,
            "duration_ms": round(elapsed_ms, 2),
            "output": output[-5000:],
            "output_sha256": hashlib.sha256(output.encode("utf-8", errors="replace")).hexdigest(),
        }
    except subprocess.TimeoutExpired as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        raw = (exc.stdout or b"") + (exc.stderr or b"")
        output = raw.decode("utf-8", errors="replace")[-3000:] if isinstance(raw, bytes) else str(raw)[-3000:]
        return {
            "exit_code": None,
            "passed": False,
            "assertion_failure": False,
            "timed_out": True,
            "duration_ms": round(elapsed_ms, 2),
            "output": output,
            "output_sha256": hashlib.sha256(output.encode("utf-8", errors="replace")).hexdigest(),
        }


def eligible_base_assertion_failure(result: dict[str, Any]) -> bool:
    """Only a real base-side pytest assertion failure permits a head replay."""
    return (
        isinstance(result, dict)
        and result.get("passed") is False
        and result.get("assertion_failure") is True
        and result.get("timed_out") is False
    )


def evaluate_case(repo: Path, case: dict[str, Any]) -> dict[str, Any]:
    from adapters.git_diff import GitDiffAdapter

    base_sha, head_sha = case["base_sha"], case["head_sha"]
    ensure_commit(repo, base_sha)
    ensure_commit(repo, head_sha, pull_request=int(case["pull_request"]), is_head=True)
    adapter = GitDiffAdapter(repo)
    test_file = TEST_DIR / case["test_file"]
    worktrees: list[Path] = []
    results: dict[str, Any] = {}
    try:
        base_worktree = adapter.materialize(base_sha)
        worktrees.append(base_worktree)
        base_bootstrap = prepare_urllib3_runtime_metadata(base_worktree)
        base = run_container_test(base_worktree, test_file)
        base["source_bootstrap"] = base_bootstrap
        results["base"] = base

        if eligible_base_assertion_failure(base):
            head_worktree = adapter.materialize(head_sha)
            worktrees.append(head_worktree)
            head_bootstrap = prepare_urllib3_runtime_metadata(head_worktree)
            head = run_container_test(head_worktree, test_file)
            head["source_bootstrap"] = head_bootstrap
            results["head"] = head
        else:
            head = {
                "exit_code": None,
                "passed": False,
                "assertion_failure": False,
                "timed_out": False,
                "skipped": True,
                "duration_ms": 0.0,
                "output": "Head test was not run because base did not produce a valid assertion-failure proof.",
                "output_sha256": hashlib.sha256(
                    b"skipped:base_did_not_produce_assertion_failure"
                ).hexdigest(),
            }
            results["head"] = head

        verified = (
            base["passed"] is False
            and base["assertion_failure"] is True
            and base["timed_out"] is False
            and head["passed"] is True
            and head["timed_out"] is False
        )
        if not verified:
            disposition = "NEEDS_REVIEW"
            reason = "The fixed regression did not produce the required base-assertion-failure/head-pass evidence."
        elif case["historical_status"] == "merged":
            disposition = "VERIFIED_HISTORICAL_FIX"
            reason = "The public reproducer failed on the immutable base and passed on the immutable PR head; the PR is historically merged."
        else:
            disposition = "BEHAVIOR_VERIFIED_BUT_HUMAN_REVIEW_REQUIRED"
            reason = "The public reproducer passed on the PR head, but the historical PR is closed without merge; closure is not treated as proof of acceptance or rejection."

        return {
            "case_id": case["id"],
            "pull_request": case["pull_request"],
            "source_url": case["url"],
            "base_sha": base_sha,
            "head_sha": head_sha,
            "test_file": case["test_file"],
            "results": results,
            "verified_differential": verified,
            "disposition": disposition,
            "reason": reason,
        }
    finally:
        for worktree in reversed(worktrees):
            adapter.cleanup_materialized(worktree)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/inferathon/public_cases.json")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    cases = manifest.get("cases")
    if not isinstance(cases, list) or len(cases) != 3:
        raise ValueError("exactly three immutable public-history cases are required")
    repo = args.target_repo.resolve()
    verify_target_repository(repo)
    for case in cases:
        if case.get("expected_base") != "assertion_failure" or case.get("expected_head") != "pass":
            raise ValueError(f"unexpected case contract for {case.get('id')}")

    if args.validate_only:
        print("PUBLIC CASE PREFLIGHT PASSED: 3 cases; public repo identity and immutable commit manifest validated.")
        print("No Docker test, SIE/provider call, or database access was performed.")
        return 0

    image_check = run(["docker", "image", "inspect", IMAGE], timeout=20)
    if image_check.returncode:
        raise RuntimeError(f"required sandbox image is not available: {IMAGE}")

    results = [evaluate_case(repo, case) for case in cases]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "track": "Agentic Engineering",
        "source_repository": manifest["source_repository"],
        "execution": {
            "runner": "Docker network-disabled public PR validation",
            "network_during_tests": "none",
            "sie_used": False,
            "database_used": False,
        },
        "cases": results,
        "verified_differentials": sum(item["verified_differential"] for item in results),
        "case_count": len(results),
        "all_cases_verified": all(item["verified_differential"] for item in results),
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["all_cases_verified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
