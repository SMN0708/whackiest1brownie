"""Unit tests for repository analysis and personalized README generation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from whackiest.readme_gen import (
    ensure_preserved_blocks,
    extract_preserved_blocks,
    generate_readme,
)
from whackiest.repo_analyzer import analyze_repository


class TestReadmeGenerator(unittest.TestCase):
    def test_preserve_blocks_roundtrip(self) -> None:
        existing = (
            "# Demo\n\n"
            "<!-- whackiest:preserve:start -->\n"
            "## Team\nBuilt by Team Alpha.\n"
            "<!-- whackiest:preserve:end -->\n"
        )
        blocks = extract_preserved_blocks(existing)
        self.assertEqual(len(blocks), 1)
        merged = ensure_preserved_blocks("# Regenerated\n\nNew content.", blocks)
        self.assertIn("Built by Team Alpha.", merged)

    def test_adapts_to_ai_ml_project(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "PROBLEM.md").write_text(
                "Build a real-time fraud prediction ML pipeline with PyTorch and evaluation metrics.",
                encoding="utf-8",
            )
            (root / "requirements.txt").write_text("torch>=2.0\nscikit-learn\n", encoding="utf-8")
            (root / "train.py").write_text(
                "import torch\n# dataset training and inference accuracy f1\n",
                encoding="utf-8",
            )
            (root / "README.md").write_text(
                "<!-- whackiest:preserve:start -->\nCustom Badge Here\n<!-- whackiest:preserve:end -->\n",
                encoding="utf-8",
            )

            ctx = analyze_repository(root)
            md, identity = generate_readme(ctx, use_llm=False)

            self.assertEqual(identity.category, "ai-ml")
            self.assertIn("Models, Datasets & Evaluation", md)
            self.assertIn("Custom Badge Here", md)

    def test_adapts_to_fintech_project(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "PROBLEM.md").write_text(
                "Create a secure fintech payment ledger with KYC compliance and invoice workflows.",
                encoding="utf-8",
            )
            (root / "ledger.py").write_text(
                "def process_transaction(wallet, payment, currency):\n    pass\n",
                encoding="utf-8",
            )

            ctx = analyze_repository(root)
            md, identity = generate_readme(ctx, use_llm=False)

            self.assertEqual(identity.category, "fintech")
            self.assertIn("Financial Workflows & Security Considerations", md)


if __name__ == "__main__":
    unittest.main()
