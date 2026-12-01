"""Intelligent commit classifier supporting Gemini API with offline heuristic fallback."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import CATEGORIES, CATEGORY_MAP, VALID_PREFIXES
from .git_utils import StagedChanges, StagedFile
from .llm import GeminiClient, GeminiError


@dataclass
class ClassificationCandidate:
    prefix: str
    description: str
    confidence: float
    reason: str

    @property
    def message(self) -> str:
        return f"{self.prefix}: {self.description}"


@dataclass
class ClassificationResult:
    primary: ClassificationCandidate
    alternatives: List[ClassificationCandidate] = field(default_factory=list)
    is_ambiguous: bool = False
    mixed_categories: List[str] = field(default_factory=list)
    warning: str = ""
    source: str = "gemini"  # "gemini" or "heuristic"


CLASSIFIER_SYSTEM_PROMPT = """You are an expert software engineer classifying Git commits using the wHACKiest commit convention.

Available categories (choose ONLY from these exact prefixes):
- whack: New features (new functionality, endpoints, user-facing capabilities)
- unbreak: Bug fixes (fixing crashes, bugs, regressions, edge cases, timeouts, error handling)
- polish: UI/UX improvements (styling, CSS, layout, copy, responsiveness, accessibility, visual tweaks)
- brainwave: AI/ML implementations (models, prompts, LLM integrations, embeddings, training/inference pipelines)
- experiment: Experiments and prototypes (PoCs, spikes, notebooks, scratchpads, temporary prototypes)
- blueprint: Architecture and refactoring (restructuring, refactoring, build/CI/tooling config, design patterns)
- scribble: Documentation (README, docs, guides, comments, docstrings, changelogs)
- tune: Performance improvements (caching, query/algorithm optimization, memory/latency/bundle reductions)
- checkpoint: Testing and validation (unit/integration/e2e tests, test fixtures, linters, validation checks)

Rules:
1. Analyze the ACTUAL code diff, not just file names.
2. Write a concise, imperative, specific description (lowercase start, no trailing period, <= 65 chars).
   Good: "resolve API timeout issue", "implement prediction pipeline", "improve dashboard layout"
   Bad: "update files", "fix stuff", "changes to app.py"
3. If the staged diff spans multiple distinct categories (e.g., both UI polish and a bug fix) or is genuinely ambiguous, set "is_ambiguous": true, list the involved prefixes in "mixed_categories", provide a short helpful "warning" (e.g., suggesting splitting commits or explaining the trade-off), and include 1-2 strong alternatives.
4. Return ONLY valid JSON matching this schema:
{
  "primary": {
    "prefix": "<valid prefix>",
    "description": "<concise description>",
    "confidence": 0.0,
    "reason": "<brief 1-sentence justification>"
  },
  "alternatives": [
    {
      "prefix": "<valid prefix>",
      "description": "<concise description>",
      "confidence": 0.0,
      "reason": "<brief 1-sentence justification>"
    }
  ],
  "is_ambiguous": false,
  "mixed_categories": [],
  "warning": ""
}
"""


def clean_description(desc: str, prefix: str) -> str:
    """Normalize a commit description to match `<prefix>: <description>` style."""
    text = desc.strip()
    # Strip accidental repeated prefix
    prefix_re = re.compile(rf"^{re.escape(prefix)}\s*:\s*", re.IGNORECASE)
    text = prefix_re.sub("", text).strip()
    # Remove surrounding quotes and trailing period
    text = text.strip("\"'`").rstrip(".")
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text)
    if not text:
        text = "update project files"
    if len(text) > 72:
        text = text[:69].rstrip() + "..."
    return text


def classify_staged_changes(
    changes: StagedChanges,
    *,
    client: Optional[GeminiClient] = None,
    use_llm: bool = True,
    temperature: float = 0.15,
) -> ClassificationResult:
    """Classify staged Git changes using Gemini, falling back to heuristics offline."""
    heuristic_result = classify_heuristic(changes)
    if not use_llm:
        return heuristic_result

    gemini = client or GeminiClient()
    if not gemini.is_configured:
        return heuristic_result

    try:
        return _classify_with_gemini(changes, gemini, heuristic_result, temperature=temperature)
    except GeminiError as exc:
        note = f"Gemini unavailable ({exc}); fell back to offline heuristics."
        heuristic_result.warning = f"{heuristic_result.warning} {note}".strip()
        return heuristic_result


def _classify_with_gemini(
    changes: StagedChanges,
    client: GeminiClient,
    heuristic_hint: ClassificationResult,
    *,
    temperature: float = 0.15,
) -> ClassificationResult:
    files_summary = "\n".join(f"- [{sf.status}] {sf.path}" for sf in changes.files)
    skipped_note = (
        f"\nSkipped large/binary/lock files from diff: {', '.join(changes.skipped_files)}"
        if changes.skipped_files
        else ""
    )
    prompt = (
        f"Staged files:\n{files_summary}\n\n"
        f"Diffstat:\n{changes.stat or '(none)'}\n"
        f"{skipped_note}\n"
        f"Heuristic pre-check hint (use as weak signal only): {heuristic_hint.primary.prefix} "
        f"(alternatives: {[a.prefix for a in heuristic_hint.alternatives]})\n\n"
        f"Staged diff:\n```diff\n{changes.diff or '(diff omitted or binary only)'}\n```"
    )

    data = client.generate_json(
        prompt,
        system_instruction=CLASSIFIER_SYSTEM_PROMPT,
        temperature=temperature,
    )

    primary_raw = data.get("primary") or {}
    primary = _parse_candidate(primary_raw, fallback=heuristic_hint.primary)

    alternatives: List[ClassificationCandidate] = []
    seen = {primary.prefix}
    for alt_raw in data.get("alternatives") or []:
        if not isinstance(alt_raw, dict):
            continue
        cand = _parse_candidate(alt_raw, fallback=None)
        if cand and cand.prefix not in seen:
            alternatives.append(cand)
            seen.add(cand.prefix)

    mixed = [p for p in (data.get("mixed_categories") or []) if p in CATEGORY_MAP]
    is_ambiguous = bool(data.get("is_ambiguous")) or len(mixed) > 1 or primary.confidence < 0.65
    warning = str(data.get("warning") or "").strip()
    if is_ambiguous and not warning:
        cats = ", ".join(mixed) if mixed else ", ".join([primary.prefix] + [a.prefix for a in alternatives[:2]])
        warning = f"Changes span multiple or ambiguous categories ({cats}). Consider reviewing alternatives or splitting commits."

    return ClassificationResult(
        primary=primary,
        alternatives=alternatives[:3],
        is_ambiguous=is_ambiguous,
        mixed_categories=mixed,
        warning=warning,
        source="gemini",
    )


def _parse_candidate(
    raw: Dict[str, object],
    fallback: Optional[ClassificationCandidate],
) -> Optional[ClassificationCandidate]:
    prefix = str(raw.get("prefix") or "").strip().lower()
    if prefix not in CATEGORY_MAP:
        return fallback
    desc = clean_description(str(raw.get("description") or ""), prefix)
    try:
        confidence = float(raw.get("confidence", 0.75))
    except (TypeError, ValueError):
        confidence = 0.75
    confidence = max(0.0, min(1.0, confidence))
    reason = str(raw.get("reason") or CATEGORY_MAP[prefix].purpose).strip()
    return ClassificationCandidate(prefix=prefix, description=desc, confidence=confidence, reason=reason)


# ---------------------------------------------------------------------------
# Offline Heuristic Classifier
# ---------------------------------------------------------------------------

_DOC_EXTS = {".md", ".rst", ".txt", ".adoc"}
_UI_EXTS = {".css", ".scss", ".sass", ".less", ".html", ".htm", ".vue", ".svelte"}
_CONFIG_NAMES = {
    "pyproject.toml",
    "package.json",
    "tsconfig.json",
    "dockerfile",
    "docker-compose.yml",
    "docker-compose.yaml",
    "makefile",
    "action.yml",
    "action.yaml",
    ".eslintrc",
    ".prettierrc",
}

_DIFF_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "brainwave": (
        "gemini",
        "openai",
        "anthropic",
        "langchain",
        "embedding",
        "prompt",
        "predict",
        "inference",
        "torch",
        "tensorflow",
        "sklearn",
        "transformers",
        "vector",
        "llm",
        "rag",
        "neural",
    ),
    "unbreak": (
        "fix",
        "bug",
        "timeout",
        "exception",
        "traceback",
        "crash",
        "error",
        "fallback",
        "retry",
        "null",
        "undefined",
        "hotfix",
        "patch",
        "guard",
    ),
    "tune": (
        "cache",
        "lru_cache",
        "memoize",
        "optimize",
        "latency",
        "benchmark",
        "throttle",
        "debounce",
        "batch",
        "pool",
        "index",
        "perf",
    ),
    "polish": (
        "padding",
        "margin",
        "color",
        "font",
        "layout",
        "responsive",
        "animation",
        "hover",
        "theme",
        "dark mode",
        "tailwind",
        "aria-",
        "tooltip",
    ),
    "checkpoint": (
        "assert",
        "pytest",
        "unittest",
        "describe(",
        "expect(",
        "mock",
        "fixture",
        "test_",
    ),
    "experiment": (
        "prototype",
        "experiment",
        "poc",
        "spike",
        "scratch",
        "sandbox",
    ),
    "blueprint": (
        "refactor",
        "interface",
        "abstract",
        "architecture",
        "migrate",
        "schema",
        "workflow",
        "pipeline",
    ),
}


def classify_heuristic(changes: StagedChanges) -> ClassificationResult:
    """Rule-based offline classifier that scores staged file paths and diff hunks."""
    scores: Dict[str, float] = defaultdict(float)
    reasons: Dict[str, List[str]] = defaultdict(list)

    added_files = [sf for sf in changes.files if sf.status == "A"]
    diff_lower = changes.diff.lower()

    # 1. File path signals
    for sf in changes.files:
        p = sf.path.replace("\\", "/")
        lower = p.lower()
        name = Path(p).name.lower()
        ext = Path(p).suffix.lower()

        if ext in _DOC_EXTS or "/docs/" in f"/{lower}" or name.startswith("readme") or name.startswith("changelog"):
            scores["scribble"] += 3.0
            reasons["scribble"].append(f"docs file `{p}`")
        elif (
            "/tests/" in f"/{lower}"
            or "/test/" in f"/{lower}"
            or name.startswith("test_")
            or name.endswith("_test.py")
            or ".test." in name
            or ".spec." in name
        ):
            scores["checkpoint"] += 3.0
            reasons["checkpoint"].append(f"test file `{p}`")
        elif ext == ".ipynb" or any(k in lower for k in ("experiment", "prototype", "poc", "spike", "scratch")):
            scores["experiment"] += 3.0
            reasons["experiment"].append(f"experimental path `{p}`")
        elif ext in _UI_EXTS or any(k in lower for k in ("/components/", "/styles/", "/ui/", "dashboard", "theme")):
            scores["polish"] += 2.2
            reasons["polish"].append(f"UI/style file `{p}`")
        elif name in _CONFIG_NAMES or ".github/workflows/" in lower:
            scores["blueprint"] += 2.2
            reasons["blueprint"].append(f"config/architecture file `{p}`")
        elif any(k in lower for k in ("model", "train", "predict", "llm", "prompt", "embed", "ml", "ai")):
            scores["brainwave"] += 2.5
            reasons["brainwave"].append(f"AI/ML file `{p}`")
        elif sf.status == "A":
            scores["whack"] += 2.0
            reasons["whack"].append(f"new file `{p}`")
        elif sf.status == "R":
            scores["blueprint"] += 2.0
            reasons["blueprint"].append(f"renamed `{p}`")
        else:
            scores["whack"] += 0.6

    # 2. Diff content keyword signals (only inspect added/modified lines)
    added_lines = "\n".join(
        line[1:] for line in diff_lower.splitlines() if line.startswith("+") and not line.startswith("+++")
    )
    for cat, keywords in _DIFF_KEYWORDS.items():
        hits = [kw for kw in keywords if kw in added_lines]
        if hits:
            scores[cat] += min(3.0, 0.8 * len(hits))
            reasons[cat].append(f"matched keywords: {', '.join(hits[:3])}")

    # Default fallback if nothing scored
    if not scores:
        scores["whack"] = 1.0
        reasons["whack"].append("general code changes")

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    total_score = sum(s for _, s in ranked) or 1.0

    top_prefix, top_score = ranked[0]
    primary_conf = round(min(0.92, max(0.35, top_score / total_score)), 2)
    primary = ClassificationCandidate(
        prefix=top_prefix,
        description=_synthesize_description(top_prefix, changes.files, added_files),
        confidence=primary_conf,
        reason="; ".join(reasons[top_prefix][:2]) or CATEGORY_MAP[top_prefix].purpose,
    )

    alternatives: List[ClassificationCandidate] = []
    mixed_categories: List[str] = [top_prefix]
    for prefix, score in ranked[1:4]:
        if score <= 0:
            continue
        conf = round(min(0.85, score / total_score), 2)
        alternatives.append(
            ClassificationCandidate(
                prefix=prefix,
                description=_synthesize_description(prefix, changes.files, added_files),
                confidence=conf,
                reason="; ".join(reasons[prefix][:2]) or CATEGORY_MAP[prefix].purpose,
            )
        )
        if score >= top_score * 0.55:
            mixed_categories.append(prefix)

    is_ambiguous = len(mixed_categories) > 1 or primary_conf < 0.55
    warning = ""
    if len(mixed_categories) > 1:
        warning = (
            f"Staged changes touch multiple categories ({', '.join(mixed_categories)}). "
            "Consider picking the dominant category or splitting into separate commits."
        )
    elif is_ambiguous:
        warning = "Low confidence classification; please review or edit the suggested message."

    return ClassificationResult(
        primary=primary,
        alternatives=alternatives,
        is_ambiguous=is_ambiguous,
        mixed_categories=mixed_categories if len(mixed_categories) > 1 else [],
        warning=warning,
        source="heuristic",
    )


def _synthesize_description(
    prefix: str,
    files: List[StagedFile],
    added_files: List[StagedFile],
) -> str:
    verb_map = {
        "whack": "add" if added_files else "implement",
        "unbreak": "fix issue in",
        "polish": "improve UI in",
        "brainwave": "implement AI/ML logic in",
        "experiment": "prototype",
        "blueprint": "refactor",
        "scribble": "update documentation for",
        "tune": "optimize",
        "checkpoint": "add tests for",
    }
    verb = verb_map.get(prefix, "update")
    if not files:
        return f"{verb} project changes"

    stems = []
    for sf in files[:3]:
        stem = Path(sf.path).stem.replace("_", " ").replace("-", " ")
        if stem and stem not in stems:
            stems.append(stem)

    target = ", ".join(stems) if stems else Path(files[0].path).name
    if len(files) > 3:
        target += f" and {len(files) - 3} more files"
    return clean_description(f"{verb} {target}", prefix)
