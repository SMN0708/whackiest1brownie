"""Git helpers for extracting staged changes, metadata, and commit history."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from .config import IGNORED_DIFF_FILES, IGNORED_EXTENSIONS


class GitError(RuntimeError):
    """Raised when a Git command fails."""


@dataclass
class StagedFile:
    status: str  # A, M, D, R, C, T, etc.
    path: str


@dataclass
class StagedChanges:
    files: List[StagedFile]
    stat: str
    diff: str
    truncated: bool = False
    skipped_files: List[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.skipped_files is None:
            self.skipped_files = []


def run_git(args: List[str], cwd: Optional[Path] = None, check: bool = True) -> str:
    """Execute a git command and return stdout."""
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and proc.returncode != 0:
        raise GitError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def get_repo_root(cwd: Optional[Path] = None) -> Path:
    out = run_git(["rev-parse", "--show-toplevel"], cwd=cwd).strip()
    return Path(out)


def get_git_dir(cwd: Optional[Path] = None) -> Path:
    out = run_git(["rev-parse", "--git-dir"], cwd=cwd).strip()
    path = Path(out)
    if not path.is_absolute():
        base = cwd or Path.cwd()
        path = (base / path).resolve()
    return path


def get_staged_files(cwd: Optional[Path] = None) -> List[StagedFile]:
    out = run_git(["diff", "--cached", "--name-status"], cwd=cwd)
    files: List[StagedFile] = []
    for line in out.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        status = parts[0][0]
        # For renames (R100 old new), use the new path
        path = parts[-1].strip()
        files.append(StagedFile(status=status, path=path))
    return files


def _should_skip_diff(file_path: str) -> bool:
    name = Path(file_path).name
    if name in IGNORED_DIFF_FILES:
        return True
    lower = file_path.lower()
    return any(lower.endswith(ext) for ext in IGNORED_EXTENSIONS)


def get_staged_changes(
    cwd: Optional[Path] = None,
    *,
    max_total_chars: int = 16000,
    max_file_chars: int = 4000,
) -> StagedChanges:
    """Collect staged files, diffstat, and a token-budgeted filtered diff."""
    files = get_staged_files(cwd=cwd)
    stat = run_git(["diff", "--cached", "--stat"], cwd=cwd).strip()
    if not files:
        return StagedChanges(files=[], stat="", diff="")

    diff_chunks: List[str] = []
    skipped_files: List[str] = []
    total_chars = 0
    truncated = False

    for sf in files:
        if _should_skip_diff(sf.path):
            skipped_files.append(sf.path)
            continue

        file_diff = run_git(
            ["diff", "--cached", "--unified=3", "--", sf.path],
            cwd=cwd,
            check=False,
        )
        if not file_diff.strip():
            continue

        if len(file_diff) > max_file_chars:
            file_diff = file_diff[:max_file_chars] + "\n... [file diff truncated] ...\n"
            truncated = True

        if total_chars + len(file_diff) > max_total_chars:
            remaining = max_total_chars - total_chars
            if remaining > 200:
                diff_chunks.append(file_diff[:remaining] + "\n... [total diff truncated] ...\n")
            truncated = True
            break

        diff_chunks.append(file_diff)
        total_chars += len(file_diff)

    return StagedChanges(
        files=files,
        stat=stat,
        diff="\n".join(diff_chunks),
        truncated=truncated,
        skipped_files=skipped_files,
    )


def get_recent_commits(cwd: Optional[Path] = None, limit: int = 15) -> List[str]:
    """Return recent commit subject lines, or an empty list if repo has no commits yet."""
    out = run_git(
        ["log", f"-n{limit}", "--pretty=format:%s"],
        cwd=cwd,
        check=False,
    )
    return [line.strip() for line in out.splitlines() if line.strip()]
