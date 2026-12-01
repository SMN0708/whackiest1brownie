"""Unit tests for wHACKiest commit classification and validation."""

from __future__ import annotations

import unittest

from whackiest.classifier import classify_heuristic, clean_description
from whackiest.config import is_valid_commit_message
from whackiest.git_utils import StagedChanges, StagedFile


class TestCommitValidation(unittest.TestCase):
    def test_valid_messages(self) -> None:
        self.assertTrue(is_valid_commit_message("whack: add google login"))
        self.assertTrue(is_valid_commit_message("unbreak: resolve API timeout issue"))
        self.assertTrue(is_valid_commit_message("brainwave: implement prediction pipeline"))
        self.assertTrue(is_valid_commit_message("# comment\npolish: improve dashboard layout\n"))

    def test_invalid_messages(self) -> None:
        self.assertFalse(is_valid_commit_message("feat: add google login"))
        self.assertFalse(is_valid_commit_message("fixed a bug"))
        self.assertFalse(is_valid_commit_message("whack:"))
        self.assertFalse(is_valid_commit_message("whack: ."))
        self.assertFalse(is_valid_commit_message("whack: ok"))
        self.assertFalse(is_valid_commit_message(""))

    def test_clean_description(self) -> None:
        self.assertEqual(clean_description("whack: Add Google login.", "whack"), "Add Google login")
        self.assertEqual(clean_description("  fix   timeout  ", "unbreak"), "fix timeout")


class TestHeuristicClassifier(unittest.TestCase):
    def test_docs_classified_as_scribble(self) -> None:
        changes = StagedChanges(
            files=[StagedFile(status="M", path="docs/installation.md")],
            stat="docs/installation.md | 12 ++++++",
            diff="+++ b/docs/installation.md\n+## Installation\n+Run pip install whackiest\n",
        )
        res = classify_heuristic(changes)
        self.assertEqual(res.primary.prefix, "scribble")
        self.assertEqual(res.source, "heuristic")

    def test_tests_classified_as_checkpoint(self) -> None:
        changes = StagedChanges(
            files=[StagedFile(status="A", path="tests/test_auth.py")],
            stat="tests/test_auth.py | 40 ++++++++",
            diff="+++ b/tests/test_auth.py\n+import pytest\n+def test_login():\n+    assert True\n",
        )
        res = classify_heuristic(changes)
        self.assertEqual(res.primary.prefix, "checkpoint")

    def test_ml_classified_as_brainwave(self) -> None:
        changes = StagedChanges(
            files=[StagedFile(status="A", path="src/model_pipeline.py")],
            stat="src/model_pipeline.py | 85 ++++++++",
            diff="+++ b/src/model_pipeline.py\n+import torch\n+def predict_risk(embedding):\n+    return inference(embedding)\n",
        )
        res = classify_heuristic(changes)
        self.assertEqual(res.primary.prefix, "brainwave")
        self.assertIn("predict risk", res.primary.description)

    def test_mixed_changes_flagged_as_ambiguous(self) -> None:
        changes = StagedChanges(
            files=[
                StagedFile(status="M", path="src/styles/dashboard.css"),
                StagedFile(status="M", path="tests/test_dashboard.py"),
            ],
            stat="2 files changed",
            diff=(
                "+++ b/src/styles/dashboard.css\n+.card { padding: 16px; margin: 8px; }\n"
                "+++ b/tests/test_dashboard.py\n+assert dashboard_loaded()\n"
            ),
        )
        res = classify_heuristic(changes)
        self.assertTrue(res.is_ambiguous)
        self.assertGreaterEqual(len(res.mixed_categories), 2)
        self.assertTrue(bool(res.warning))


if __name__ == "__main__":
    unittest.main()
