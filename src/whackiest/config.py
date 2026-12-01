"""Configuration and wHACKiest commit convention definitions."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class CommitCategory:
    prefix: str
    purpose: str
    example: str
    description: str


CATEGORIES: List[CommitCategory] = [
    CommitCategory(
        prefix="whack",
        purpose="New features",
        example="whack: add google login",
        description="Brand new functionality, user-facing features, endpoints, or capabilities.",
    ),
    CommitCategory(
        prefix="unbreak",
        purpose="Bug fixes",
        example="unbreak: resolve API timeout issue",
        description="Fixing bugs, crashes, regressions, error handling, or broken logic.",
    ),
    CommitCategory(
        prefix="polish",
        purpose="UI/UX improvements",
        example="polish: improve dashboard layout",
        description="Visual design, styling, layout, responsiveness, animations, copy, or UX flow.",
    ),
    CommitCategory(
        prefix="brainwave",
        purpose="AI/ML implementations",
        example="brainwave: implement prediction pipeline",
        description="Models, prompts, embeddings, training/inference pipelines, LLM integrations, or data science.",
    ),
    CommitCategory(
        prefix="experiment",
        purpose="Experiments and prototypes",
        example="experiment: test websocket streaming prototype",
        description="Proofs of concept, spikes, notebooks, exploratory code, or temporary prototypes.",
    ),
    CommitCategory(
        prefix="blueprint",
        purpose="Architecture and refactoring",
        example="blueprint: decouple storage service from controllers",
        description="Code restructuring, folder layout, design patterns, config/build/CI setup, or tech-debt cleanup.",
    ),
    CommitCategory(
        prefix="scribble",
        purpose="Documentation",
        example="scribble: update installation guide",
        description="READMEs, comments, docstrings, architecture notes, guides, or changelogs.",
    ),
    CommitCategory(
        prefix="tune",
        purpose="Performance improvements",
        example="tune: cache database queries for user feed",
        description="Speedups, memory reductions, caching, query optimization, or bundle size improvements.",
    ),
    CommitCategory(
        prefix="checkpoint",
        purpose="Testing and validation",
        example="checkpoint: add unit tests for payment validator",
        description="Unit/integration/e2e tests, test fixtures, mocks, linters, or validation checks.",
    ),
]

CATEGORY_MAP: Dict[str, CommitCategory] = {c.prefix: c for c in CATEGORIES}
VALID_PREFIXES: List[str] = [c.prefix for c in CATEGORIES]

COMMIT_PATTERN = re.compile(
    r"^(?P<prefix>" + "|".join(re.escape(p) for p in VALID_PREFIXES) + r"):\s+(?P<description>.+)$"
)

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

# Files/directories skipped when summarizing diffs or scanning repositories
IGNORED_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "env",
    "dist",
    "build",
    "out",
    ".next",
    ".nuxt",
    "target",
    "vendor",
    ".idea",
    ".vscode",
    "coverage",
    ".eggs",
}

IGNORED_DIFF_FILES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "Pipfile.lock",
    "Cargo.lock",
    "composer.lock",
    "go.sum",
}

IGNORED_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".svg",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".woff",
    ".woff2",
    ".ttf",
    ".eot",
    ".mp4",
    ".mp3",
    ".wav",
    ".pyc",
    ".pyo",
    ".so",
    ".dll",
    ".exe",
    ".bin",
    ".pkl",
    ".pt",
    ".pth",
    ".onnx",
    ".h5",
    ".min.js",
    ".min.css",
}


def get_gemini_api_key() -> str | None:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def get_gemini_model() -> str:
    return os.environ.get("WHACKIEST_GEMINI_MODEL") or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL


def is_valid_commit_message(message: str) -> bool:
    """Return True if the first non-empty, non-comment line matches `<prefix>: <meaningful description>`."""
    for line in message.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = COMMIT_PATTERN.match(stripped)
        if not match:
            return False
        desc = match.group("description").strip()
        # Require at least 3 alphanumeric characters so messages like `whack: .` are rejected
        return sum(ch.isalnum() for ch in desc) >= 3
    return False
