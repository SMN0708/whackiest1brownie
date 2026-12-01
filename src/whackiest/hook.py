"""Git hook installation, interactive commit review, and commit-msg validation."""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path
from typing import Optional, TextIO

from .classifier import ClassificationResult, classify_staged_changes, clean_description
from .config import CATEGORIES, CATEGORY_MAP, VALID_PREFIXES, is_valid_commit_message
from .git_utils import get_git_dir, get_repo_root, get_staged_changes

HOOK_MARKER = "# whackiest-managed-hook"


def _build_hook_script(hook_name: str, python_exe: str, extra_args: str) -> str:
    # Normalize Windows paths to forward slashes so Git Bash executes cleanly
    py_posix = python_exe.replace("\\", "/")
    return (
        "#!/bin/sh\n"
        f"{HOOK_MARKER}\n"
        f"# Installed by whackiest for `{hook_name}`\n"
        f'PY_BIN="{py_posix}"\n'
        'if [ ! -x "$PY_BIN" ]; then\n'
        '  PY_BIN="$(command -v python3 || command -v python)"\n'
        "fi\n"
        f'exec "$PY_BIN" -m whackiest.cli hook {hook_name} {extra_args}\n'
    )


def install_hooks(repo_path: Optional[Path] = None, *, force: bool = False) -> dict[str, Path]:
    """Install prepare-commit-msg and commit-msg hooks into the target Git repo."""
    git_dir = get_git_dir(cwd=repo_path)
    hooks_dir = git_dir / "hooks"
    hooks_dir.mkdir(parents=True, exist_ok=True)

    python_exe = sys.executable
    hook_specs = {
        "prepare-commit-msg": '"$1" "$2" "$3"',
        "commit-msg": '"$1"',
    }

    installed: dict[str, Path] = {}
    for hook_name, extra_args in hook_specs.items():
        hook_file = hooks_dir / hook_name
        if hook_file.exists():
            existing = hook_file.read_text(encoding="utf-8", errors="replace")
            if HOOK_MARKER not in existing:
                if not force:
                    backup = hooks_dir / f"{hook_name}.pre-whackiest.bak"
                    backup.write_text(existing, encoding="utf-8")
        content = _build_hook_script(hook_name, python_exe, extra_args)
        hook_file.write_text(content, encoding="utf-8", newline="\n")
        try:
            mode = hook_file.stat().st_mode
            hook_file.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        except OSError:
            pass
        installed[hook_name] = hook_file

    return installed


def uninstall_hooks(repo_path: Optional[Path] = None) -> list[str]:
    """Remove whackiest-managed hooks and restore backups if present."""
    git_dir = get_git_dir(cwd=repo_path)
    hooks_dir = git_dir / "hooks"
    removed: list[str] = []

    for hook_name in ("prepare-commit-msg", "commit-msg"):
        hook_file = hooks_dir / hook_name
        if not hook_file.exists():
            continue
        content = hook_file.read_text(encoding="utf-8", errors="replace")
        if HOOK_MARKER in content:
            hook_file.unlink()
            removed.append(hook_name)
            backup = hooks_dir / f"{hook_name}.pre-whackiest.bak"
            if backup.exists():
                backup.rename(hook_file)

    return removed


def run_prepare_commit_msg(
    commit_msg_file: Path,
    commit_source: str = "",
    commit_sha: str = "",
    *,
    use_llm: bool = True,
) -> int:
    """Git `prepare-commit-msg` handler: analyze staged diff and let dev review/edit/approve."""
    # Do not interfere with merge, squash, amend, or explicit `-m` commits
    # (explicit `-m` messages are validated by the strict `commit-msg` gatekeeper)
    if commit_source in {"merge", "squash", "commit", "message"}:
        return 0

    existing_text = commit_msg_file.read_text(encoding="utf-8", errors="replace") if commit_msg_file.exists() else ""

    repo_root = get_repo_root()
    changes = get_staged_changes(cwd=repo_root)
    if not changes.files:
        return 0

    result = classify_staged_changes(changes, use_llm=use_llm)

    non_interactive = os.environ.get("WHACKIEST_NON_INTERACTIVE", "").lower() in {"1", "true", "yes"}
    tty_in, tty_out = (None, None) if non_interactive else _open_tty()

    try:
        if tty_in is not None and tty_out is not None:
            approved = _interactive_review(result, changes, tty_in, tty_out, use_llm=use_llm)
            if approved is None:
                tty_out.write("\n[whackiest] Commit aborted by developer.\n")
                tty_out.flush()
                return 1
            _write_commit_message(commit_msg_file, approved, existing_text, result)
        else:
            # Non-interactive fallback: pre-populate COMMIT_EDITMSG with suggestion + comments
            _write_commit_message(commit_msg_file, result.primary.message, existing_text, result)
    finally:
        if tty_in is not None:
            tty_in.close()
        if tty_out is not None and tty_out is not sys.stderr:
            tty_out.close()

    return 0


def run_interactive_commit(repo_path: Optional[Path] = None, *, use_llm: bool = True) -> int:
    """Classify staged changes, run interactive review, and commit directly without opening an external editor."""
    from .git_utils import run_git

    repo_root = get_repo_root(cwd=repo_path)
    changes = get_staged_changes(cwd=repo_root)
    if not changes.files:
        sys.stderr.write("[whackiest] No staged changes found. Stage files with `git add` first.\n")
        return 1

    result = classify_staged_changes(changes, use_llm=use_llm)
    try:
        approved = _interactive_review(result, changes, sys.stdin, sys.stdout, use_llm=use_llm)
    except KeyboardInterrupt:
        approved = None
    if approved is None:
        sys.stdout.write("\n[whackiest] Commit aborted by developer.\n")
        return 1

    out = run_git(["commit", "-m", approved], cwd=repo_root)
    if out.strip():
        sys.stdout.write(out)
    return 0


def run_commit_msg_validation(commit_msg_file: Path) -> int:
    """Git `commit-msg` handler: enforce `<prefix>: <description>` convention."""
    if not commit_msg_file.exists():
        return 0
    content = commit_msg_file.read_text(encoding="utf-8", errors="replace")
    # Allow empty (Git itself aborts empty commit messages) or Merge/Revert commits
    first_line = _first_non_comment_line(content)
    if not first_line or first_line.startswith(("Merge ", "Revert ")):
        return 0

    if is_valid_commit_message(content):
        return 0

    sys.stderr.write(
        "\n[whackiest] Commit message does not follow the wHACKiest convention!\n"
        f"  Got:      {first_line}\n"
        "  Expected: <prefix>: <description>\n"
        f"  Prefixes: {', '.join(VALID_PREFIXES)}\n"
        "  Example:  whack: add google login\n\n"
    )
    return 1


def _first_non_comment_line(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            return stripped
    return ""


def _write_commit_message(
    commit_msg_file: Path,
    chosen_message: str,
    existing_text: str,
    result: ClassificationResult,
) -> None:
    comment_lines = [line for line in existing_text.splitlines() if line.startswith("#")]
    extra_comments = [
        f"# [whackiest] Classified via {result.source} (confidence: {int(result.primary.confidence * 100)}%)",
    ]
    if result.warning:
        extra_comments.append(f"# [whackiest] Note: {result.warning}")
    for alt in result.alternatives[:2]:
        extra_comments.append(f"# [whackiest] Alternative: {alt.message} ({alt.reason})")

    body = "\n".join([chosen_message, "", *extra_comments, *comment_lines]).rstrip() + "\n"
    commit_msg_file.write_text(body, encoding="utf-8")


def _open_tty() -> tuple[Optional[TextIO], Optional[TextIO]]:
    tty_path = "CON" if os.name == "nt" else "/dev/tty"
    try:
        tty_in = open(tty_path, "r", encoding="utf-8", errors="replace")
        tty_out = open(tty_path, "w", encoding="utf-8", errors="replace")
        return tty_in, tty_out
    except OSError:
        return None, None


def _interactive_review(
    result: ClassificationResult,
    changes,
    tty_in: TextIO,
    tty_out: TextIO,
    *,
    use_llm: bool,
) -> Optional[str]:
    current = result
    chosen_prefix = current.primary.prefix
    chosen_desc = current.primary.description

    while True:
        tty_out.write("\n" + "=" * 64 + "\n")
        tty_out.write(f" wHACKiest Commit Assistant ({current.source})\n")
        tty_out.write("=" * 64 + "\n")
        tty_out.write(f" Suggested:  {chosen_prefix}: {chosen_desc}\n")
        tty_out.write(f" Category:   {chosen_prefix} — {CATEGORY_MAP[chosen_prefix].purpose}\n")
        tty_out.write(f" Confidence: {int(current.primary.confidence * 100)}% ({current.primary.reason})\n")

        if current.warning:
            tty_out.write(f"\n [!] {current.warning}\n")

        if current.alternatives:
            tty_out.write("\n Alternatives:\n")
            for idx, alt in enumerate(current.alternatives, start=1):
                tty_out.write(
                    f"   [{idx}] {alt.message}  ({int(alt.confidence * 100)}% — {alt.reason})\n"
                )

        quit_label = "[Q]uit (split commit)" if current.is_ambiguous else "[Q]uit"
        tty_out.write(
            f"\n Actions: [A]ccept (Enter) | [E]dit | [C]hange prefix | [1-3] Pick alt | [R]egenerate | {quit_label}\n"
            " Choice: "
        )
        tty_out.flush()

        choice = tty_in.readline()
        if not choice:
            return f"{chosen_prefix}: {chosen_desc}"
        cmd = choice.strip().lower()

        if cmd in {"", "a", "accept", "y", "yes"}:
            return f"{chosen_prefix}: {chosen_desc}"

        if cmd in {"q", "quit", "abort"}:
            return None

        if cmd.isdigit():
            idx = int(cmd) - 1
            if 0 <= idx < len(current.alternatives):
                alt = current.alternatives[idx]
                chosen_prefix = alt.prefix
                chosen_desc = alt.description
                continue

        if cmd in {"e", "edit"}:
            tty_out.write(f" Enter new description (or full `<prefix>: <desc>`) [{chosen_desc}]: ")
            tty_out.flush()
            edited = tty_in.readline().strip()
            if edited:
                if ":" in edited:
                    maybe_prefix, maybe_desc = edited.split(":", 1)
                    if maybe_prefix.strip().lower() in CATEGORY_MAP:
                        chosen_prefix = maybe_prefix.strip().lower()
                        chosen_desc = clean_description(maybe_desc, chosen_prefix)
                        continue
                chosen_desc = clean_description(edited, chosen_prefix)
            continue

        if cmd in {"c", "change"}:
            tty_out.write("\n Choose a wHACKiest prefix:\n")
            for i, cat in enumerate(CATEGORIES, start=1):
                tty_out.write(f"   [{i}] {cat.prefix:<11} — {cat.purpose}\n")
            tty_out.write(" Prefix name or number: ")
            tty_out.flush()
            pick = tty_in.readline().strip().lower()
            if pick.isdigit() and 1 <= int(pick) <= len(CATEGORIES):
                chosen_prefix = CATEGORIES[int(pick) - 1].prefix
            elif pick in CATEGORY_MAP:
                chosen_prefix = pick
            else:
                tty_out.write(" Invalid prefix selection.\n")
            continue

        if cmd in {"r", "regen", "regenerate"}:
            tty_out.write(" Regenerating suggestion...\n")
            tty_out.flush()
            current = classify_staged_changes(changes, use_llm=use_llm, temperature=0.5)
            chosen_prefix = current.primary.prefix
            chosen_desc = current.primary.description
            continue

        tty_out.write(" Unrecognized option. Press Enter to accept or Q to quit.\n")
