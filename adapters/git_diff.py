from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Literal

from adapters.base import ChangeSet


class GitDiffAdapter:
    def __init__(self, repository: Path) -> None:
        self.repository = repository.resolve()
        if not (self.repository / ".git").exists():
            raise ValueError("repository path is not a Git working tree")

    def _git(self, *args: str) -> str:
        result = subprocess.run(["git", *args], cwd=self.repository, check=True,
                                capture_output=True, text=True, timeout=30)
        return result.stdout

    def load(self, source: str, *, data_classification: Literal["synthetic", "public", "confidential"] = "confidential") -> ChangeSet:
        """Load a source descriptor in the form `<base-ref>...<head-ref>`."""
        if not isinstance(source, str) or source.count("...") != 1:
            raise ValueError("source must be formatted as '<base-ref>...<head-ref>'")
        base_ref, head_ref = (part.strip() for part in source.split("...", 1))
        if not base_ref or not head_ref:
            raise ValueError("both base and head refs are required")
        return self.load_pair(base_ref, head_ref, data_classification=data_classification)

    def load_pair(self, base_ref: str, head_ref: str, *, change_id: str | None = None,
                  data_classification: Literal["synthetic", "public", "confidential"] = "confidential") -> ChangeSet:
        base = self._git("rev-parse", "--verify", f"{base_ref}^{{commit}}").strip()
        head = self._git("rev-parse", "--verify", f"{head_ref}^{{commit}}").strip()
        if base == head:
            raise ValueError("base and head resolve to the same commit")
        paths = self._git("diff", "--name-only", "--no-ext-diff", f"{base}...{head}").splitlines()
        diff = self._git("diff", "--no-ext-diff", "--unified=60", f"{base}...{head}")
        if not paths or not diff.strip():
            raise ValueError("change set contains no diff")
        return ChangeSet(change_id or head[:12], "pr", f"Git change {base[:12]}..{head[:12]}",
                         paths, diff, base, head, data_classification)

    def materialize(self, ref: str) -> Path:
        """Create a detached, disposable worktree for a commit (not a raw object path)."""
        resolved = self._git("rev-parse", "--verify", f"{ref}^{{commit}}").strip()
        root = self.repository / ".precedent_worktrees"
        root.mkdir(exist_ok=True)
        target = Path(tempfile.mkdtemp(prefix=f"{resolved[:12]}-", dir=root))
        target.rmdir()
        try:
            subprocess.run(
                ["git", "worktree", "add", "--detach", str(target), resolved],
                cwd=self.repository, check=True, capture_output=True, text=True, timeout=60,
            )
        except Exception:
            target.rmdir() if target.exists() else None
            raise
        return target

    def cleanup_materialized(self, path: Path) -> None:
        resolved = path.resolve()
        root = (self.repository / ".precedent_worktrees").resolve()
        if root not in resolved.parents:
            raise ValueError("refusing to remove a worktree outside the managed directory")
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(resolved)],
            cwd=self.repository, check=True, capture_output=True, text=True, timeout=30,
        )
