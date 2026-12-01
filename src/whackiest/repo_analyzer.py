"""Repository scanner that gathers structured context for personalized README generation."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .config import IGNORED_DIRS, IGNORED_EXTENSIONS
from .git_utils import get_recent_commits

PROBLEM_STATEMENT_CANDIDATES = (
    "PROBLEM.md",
    "PROBLEM_STATEMENT.md",
    "CHALLENGE.md",
    "HACKATHON.md",
    "PROMPT.md",
    "problem.txt",
    "challenge.txt",
)

MANIFEST_FILES = (
    "pyproject.toml",
    "requirements.txt",
    "setup.py",
    "package.json",
    "Cargo.toml",
    "go.mod",
    "pom.xml",
    "build.gradle",
    "Gemfile",
    "composer.json",
    "Dockerfile",
    "docker-compose.yml",
    "docker-compose.yaml",
    "action.yml",
    "action.yaml",
    "Makefile",
)

ENTRYPOINT_NAMES = {
    "main.py",
    "app.py",
    "server.py",
    "cli.py",
    "train.py",
    "predict.py",
    "model.py",
    "pipeline.py",
    "index.ts",
    "index.tsx",
    "index.js",
    "app.ts",
    "app.tsx",
    "server.ts",
    "server.js",
    "main.go",
    "main.rs",
    "lib.rs",
}

SOURCE_EXTENSIONS = {
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".go",
    ".rs",
    ".java",
    ".kt",
    ".cs",
    ".rb",
    ".php",
    ".swift",
    ".c",
    ".cpp",
    ".h",
    ".sql",
    ".sh",
    ".ipynb",
}


@dataclass
class RepoContext:
    root: Path
    name: str
    tree: List[str] = field(default_factory=list)
    manifests: Dict[str, str] = field(default_factory=dict)
    key_files: Dict[str, str] = field(default_factory=dict)
    problem_statement: str = ""
    problem_statement_source: str = ""
    existing_readme: str = ""
    recent_commits: List[str] = field(default_factory=list)
    language_counts: Dict[str, int] = field(default_factory=dict)


def analyze_repository(
    repo_root: Path,
    *,
    problem_statement_path: Optional[Path] = None,
    problem_statement_text: Optional[str] = None,
    readme_path: Optional[Path] = None,
    max_tree_entries: int = 160,
    max_key_files: int = 10,
    max_file_chars: int = 3200,
) -> RepoContext:
    """Scan a repository and return a token-budgeted RepoContext."""
    root = repo_root.resolve()
    tree: List[str] = []
    language_counts: Dict[str, int] = {}
    source_candidates: List[tuple[int, Path]] = []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS and not d.startswith(".git"))
        rel_dir = Path(dirpath).relative_to(root)
        for fname in sorted(filenames):
            full = Path(dirpath) / fname
            rel = (rel_dir / fname).as_posix() if str(rel_dir) != "." else fname
            if len(tree) < max_tree_entries:
                tree.append(rel)

            ext = full.suffix.lower()
            if ext in SOURCE_EXTENSIONS:
                language_counts[ext] = language_counts.get(ext, 0) + 1
                if not _is_test_or_ignored(rel, ext):
                    priority = _score_source_file(rel, full)
                    source_candidates.append((priority, full))

    # Load manifests
    manifests: Dict[str, str] = {}
    for mname in MANIFEST_FILES:
        mpath = root / mname
        if mpath.is_file():
            manifests[mname] = _read_text_safe(mpath, max_chars=2800)

    # Load problem statement
    ps_text = (problem_statement_text or "").strip()
    ps_source = "inline" if ps_text else ""
    if not ps_text and problem_statement_path:
        p = problem_statement_path if problem_statement_path.is_absolute() else root / problem_statement_path
        if p.is_file():
            ps_text = _read_text_safe(p, max_chars=5000)
            ps_source = p.name
    if not ps_text:
        for candidate in PROBLEM_STATEMENT_CANDIDATES:
            p = root / candidate
            if p.is_file():
                ps_text = _read_text_safe(p, max_chars=5000)
                ps_source = candidate
                break

    # Load existing README
    rpath = readme_path or (root / "README.md")
    if not rpath.is_absolute():
        rpath = root / rpath
    existing_readme = _read_text_safe(rpath, max_chars=12000) if rpath.is_file() else ""

    # Load top key source files
    source_candidates.sort(key=lambda item: item[0], reverse=True)
    key_files: Dict[str, str] = {}
    for _, full_path in source_candidates[:max_key_files]:
        rel = full_path.relative_to(root).as_posix()
        key_files[rel] = _read_text_safe(full_path, max_chars=max_file_chars)

    # Recent git commits (ties Part 1 wHACKiest commits into Part 2!)
    recent_commits = get_recent_commits(cwd=root, limit=15)

    project_name = _infer_project_name(root, manifests)

    return RepoContext(
        root=root,
        name=project_name,
        tree=tree,
        manifests=manifests,
        key_files=key_files,
        problem_statement=ps_text,
        problem_statement_source=ps_source,
        existing_readme=existing_readme,
        recent_commits=recent_commits,
        language_counts=language_counts,
    )


def _is_test_or_ignored(rel_path: str, ext: str) -> bool:
    lower = rel_path.lower()
    if ext in IGNORED_EXTENSIONS:
        return True
    if "/tests/" in f"/{lower}" or "/test/" in f"/{lower}" or lower.startswith("tests/"):
        return True
    name = Path(rel_path).name.lower()
    return name.startswith("test_") or name.endswith("_test.py") or ".test." in name or ".spec." in name


def _score_source_file(rel_path: str, full_path: Path) -> int:
    score = 0
    name = full_path.name.lower()
    depth = len(Path(rel_path).parts)
    if name in ENTRYPOINT_NAMES:
        score += 100
    if depth <= 2:
        score += 20
    elif depth == 3:
        score += 10
    try:
        size = full_path.stat().st_size
        # Prefer meaty files (1KB-25KB) over tiny stubs or huge generated files
        if 500 <= size <= 25000:
            score += 30
        elif size > 25000:
            score += 5
    except OSError:
        pass
    return score


def _read_text_safe(path: Path, *, max_chars: int = 4000) -> str:
    try:
        # utf-8-sig transparently strips Windows PowerShell UTF-8 BOMs
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return ""
    if len(text) > max_chars:
        return text[:max_chars] + "\n... [truncated] ..."
    return text


def _infer_project_name(root: Path, manifests: Dict[str, str]) -> str:
    if "package.json" in manifests:
        try:
            data = json.loads(manifests["package.json"].split("\n... [truncated] ...")[0])
            if isinstance(data.get("name"), str) and data["name"].strip():
                return data["name"].strip()
        except json.JSONDecodeError:
            pass
    if "pyproject.toml" in manifests:
        for line in manifests["pyproject.toml"].splitlines():
            stripped = line.strip()
            if stripped.startswith("name") and "=" in stripped:
                val = stripped.split("=", 1)[1].strip().strip("\"'")
                if val:
                    return val
    return root.name
