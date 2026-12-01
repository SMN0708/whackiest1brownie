"""Command-line interface for wHACKiest commit hooks and personalized README generation."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

from . import __version__
from .classifier import classify_staged_changes
from .config import CATEGORIES, VALID_PREFIXES, is_valid_commit_message
from .git_utils import GitError, get_repo_root, get_staged_changes
from .hook import (
    install_hooks,
    run_commit_msg_validation,
    run_interactive_commit,
    run_prepare_commit_msg,
    uninstall_hooks,
)
from .readme_gen import generate_readme
from .repo_analyzer import analyze_repository


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="whackiest",
        description="wHACKiest — Intelligent Commit Classification & Personalized README Generation",
    )
    parser.add_argument("--version", action="version", version=f"whackiest {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    # install
    p_install = sub.add_parser("install", help="Install wHACKiest Git hooks into a repository")
    p_install.add_argument("--repo", type=Path, default=None, help="Target Git repository path (default: current dir)")
    p_install.add_argument("--force", action="store_true", help="Overwrite existing hooks without backup")

    # uninstall
    p_uninstall = sub.add_parser("uninstall", help="Remove wHACKiest Git hooks from a repository")
    p_uninstall.add_argument("--repo", type=Path, default=None, help="Target Git repository path")

    # classify
    p_classify = sub.add_parser("classify", help="Classify currently staged Git changes")
    p_classify.add_argument("--repo", type=Path, default=None, help="Target Git repository path")
    p_classify.add_argument("--offline", action="store_true", help="Force offline heuristic classification (no API call)")
    p_classify.add_argument("--json", action="store_true", dest="as_json", help="Print structured JSON output")

    # commit (interactive helper without extra editor popup)
    p_commit = sub.add_parser("commit", help="Classify staged changes, review interactively, and commit directly")
    p_commit.add_argument("--repo", type=Path, default=None, help="Target Git repository path")
    p_commit.add_argument("--offline", action="store_true", help="Force offline heuristic classification")

    # validate
    p_validate = sub.add_parser("validate", help="Validate a commit message against the wHACKiest convention")
    p_validate.add_argument("message", help="Commit message to validate")

    # categories
    sub.add_parser("categories", help="List all wHACKiest commit prefixes and examples")

    # generate-readme
    p_readme = sub.add_parser("generate-readme", help="Generate or update a personalized README.md")
    p_readme.add_argument("--repo", type=Path, default=Path("."), help="Target repository directory")
    p_readme.add_argument("--problem-statement-path", type=Path, default=None, help="Path to hackathon problem statement")
    p_readme.add_argument("--problem-statement", type=str, default=None, help="Inline problem statement text")
    p_readme.add_argument("--output", type=Path, default=Path("README.md"), help="Output README path (relative to repo or absolute)")
    p_readme.add_argument("--write", action="store_true", help="Write the generated README to --output instead of stdout")
    p_readme.add_argument("--offline", action="store_true", help="Force offline heuristic README generation")
    p_readme.add_argument("--json-meta", action="store_true", help="Print detected project identity JSON to stdout (best with --write)")

    # hook (internal entry point called by .git/hooks/*)
    p_hook = sub.add_parser("hook", help="Internal Git hook entry points")
    hook_sub = p_hook.add_subparsers(dest="hook_name", required=True)

    p_pcm = hook_sub.add_parser("prepare-commit-msg")
    p_pcm.add_argument("commit_msg_file", type=Path)
    p_pcm.add_argument("commit_source", nargs="?", default="")
    p_pcm.add_argument("commit_sha", nargs="?", default="")
    p_pcm.add_argument("--offline", action="store_true")

    p_cm = hook_sub.add_parser("commit-msg")
    p_cm.add_argument("commit_msg_file", type=Path)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "install":
            installed = install_hooks(repo_path=args.repo, force=args.force)
            for name, path in installed.items():
                print(f"[whackiest] Installed {name} -> {path}")
            return 0

        if args.command == "uninstall":
            removed = uninstall_hooks(repo_path=args.repo)
            if removed:
                print(f"[whackiest] Removed hooks: {', '.join(removed)}")
            else:
                print("[whackiest] No whackiest-managed hooks found.")
            return 0

        if args.command == "categories":
            print(f"{'Prefix':<12} {'Purpose':<30} Example")
            print("-" * 78)
            for c in CATEGORIES:
                print(f"{c.prefix:<12} {c.purpose:<30} {c.example}")
            return 0

        if args.command == "validate":
            if is_valid_commit_message(args.message):
                print(f"[whackiest] Valid: {args.message}")
                return 0
            print(
                f"[whackiest] Invalid commit message: {args.message}\n"
                f"Expected `<prefix>: <description>` with prefix in: {', '.join(VALID_PREFIXES)}",
                file=sys.stderr,
            )
            return 1

        if args.command == "commit":
            return run_interactive_commit(repo_path=args.repo, use_llm=not args.offline)

        if args.command == "classify":
            repo_root = get_repo_root(cwd=args.repo)
            changes = get_staged_changes(cwd=repo_root)
            if not changes.files:
                print("[whackiest] No staged changes found. Stage files with `git add` first.", file=sys.stderr)
                return 1
            result = classify_staged_changes(changes, use_llm=not args.offline)
            if args.as_json:
                print(json.dumps(asdict(result), indent=2))
            else:
                print(f"Suggested:  {result.primary.message}")
                print(f"Source:     {result.source} (confidence: {int(result.primary.confidence * 100)}%)")
                print(f"Reason:     {result.primary.reason}")
                if result.warning:
                    print(f"Warning:    {result.warning}")
                if result.alternatives:
                    print("Alternatives:")
                    for alt in result.alternatives:
                        print(f"  - {alt.message} ({int(alt.confidence * 100)}% — {alt.reason})")
            return 0

        if args.command == "generate-readme":
            repo_root = args.repo.resolve()
            out_path = args.output if args.output.is_absolute() else repo_root / args.output
            ctx = analyze_repository(
                repo_root,
                problem_statement_path=args.problem_statement_path,
                problem_statement_text=args.problem_statement,
                readme_path=out_path,
            )
            markdown, identity = generate_readme(ctx, use_llm=not args.offline)
            if args.write:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(markdown, encoding="utf-8")
                if args.json_meta:
                    print(json.dumps(asdict(identity)))
                else:
                    print(
                        f"[whackiest] Updated {out_path} "
                        f"(category: {identity.category}, source: {identity.source})"
                    )
            else:
                if args.json_meta:
                    print(json.dumps(asdict(identity), indent=2))
                else:
                    print(markdown)
            return 0

        if args.command == "hook":
            if args.hook_name == "prepare-commit-msg":
                return run_prepare_commit_msg(
                    args.commit_msg_file,
                    args.commit_source,
                    args.commit_sha,
                    use_llm=not args.offline,
                )
            if args.hook_name == "commit-msg":
                return run_commit_msg_validation(args.commit_msg_file)

    except GitError as exc:
        print(f"[whackiest] Git error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
