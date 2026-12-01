"""End-to-end tests for Git hook installation, backup/restore, and commit-msg validation."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from whackiest.hook import (
    HOOK_MARKER,
    install_hooks,
    run_commit_msg_validation,
    uninstall_hooks,
)


class TestGitHooks(unittest.TestCase):
    def _init_repo(self, path: Path) -> None:
        subprocess.run(["git", "init"], cwd=str(path), check=True, capture_output=True)

    def test_install_backup_and_uninstall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            self._init_repo(repo)

            # Create a pre-existing custom hook to verify backup/restore
            existing_hook = repo / ".git" / "hooks" / "commit-msg"
            existing_hook.write_text("#!/bin/sh\necho custom-hook\n", encoding="utf-8")

            installed = install_hooks(repo_path=repo)
            self.assertIn("prepare-commit-msg", installed)
            self.assertIn("commit-msg", installed)
            self.assertIn(HOOK_MARKER, existing_hook.read_text(encoding="utf-8"))

            backup = repo / ".git" / "hooks" / "commit-msg.pre-whackiest.bak"
            self.assertTrue(backup.is_file())

            removed = uninstall_hooks(repo_path=repo)
            self.assertEqual(set(removed), {"prepare-commit-msg", "commit-msg"})
            self.assertFalse(backup.exists())
            self.assertIn("custom-hook", existing_hook.read_text(encoding="utf-8"))

    def test_commit_msg_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            msg_file = Path(tmp) / "COMMIT_EDITMSG"

            msg_file.write_text("whack: add oauth flow\n", encoding="utf-8")
            self.assertEqual(run_commit_msg_validation(msg_file), 0)

            msg_file.write_text("Merge branch 'main' into feature\n", encoding="utf-8")
            self.assertEqual(run_commit_msg_validation(msg_file), 0)

            msg_file.write_text("bad commit without prefix\n", encoding="utf-8")
            self.assertEqual(run_commit_msg_validation(msg_file), 1)


if __name__ == "__main__":
    unittest.main()
