# whackiest

> An AI/ML project built with Python, Google Gemini API, GitHub Actions.

**Category:** `ai-ml` (devtool, web-app)

## Key Functionalities

- add centralized workflow to generate README for any public repo
- initial wHACKiest commit hooks and README generator

## Models, Datasets & Evaluation

- **Pipeline & model modules:** `src/whackiest/cli.py`, `src/whackiest/classifier.py`, `src/whackiest/config.py`, `src/whackiest/git_utils.py`, `src/whackiest/hook.py`

## Installation & Setup

```bash
pip install -e .
```

## Tech Stack

- Python
- Google Gemini API
- GitHub Actions

## Project Structure

```text
.gitignore
README.md
action.yml
pyproject.toml
src/whackiest/__init__.py
src/whackiest/classifier.py
src/whackiest/cli.py
src/whackiest/config.py
src/whackiest/git_utils.py
src/whackiest/hook.py
src/whackiest/llm.py
src/whackiest/readme_gen.py
src/whackiest/repo_analyzer.py
tests/test_classifier.py
tests/test_hooks.py
tests/test_readme_gen.py
```

## Recent Activity

- `blueprint: tighten commit prompts, symbol-aware heuristics, hook flow, and README grounding`
- `unbreak: fix relative output path and public repo cloning in centralized workflow`
- `whack: add centralized workflow to generate README for any public repo`
- `blueprint: harden GitHub Action, add interactive commit CLI, and expand tests`
- `unbreak: fix stale ref rejection when updating PR branch`
- `whack: initial wHACKiest commit hooks and README generator`

<!-- whackiest:preserve:start -->
## Team Credits
Built with coffee at wHACKiest!
<!-- whackiest:preserve:end -->
