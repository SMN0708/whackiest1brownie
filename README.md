# wHACKiest — Intelligent Commit Classification & Personalized README Generation

> Make every commit count. Make every repository unique. Make it wHACKiest.

**wHACKiest** is a zero-dependency Python developer toolkit + reusable GitHub Action that brings two automated superpowers to any Git repository:

1. **Intelligent Commit Classification (Git Hooks):** Inspects staged code diffs, classifies them into the 9 wHACKiest categories using **Google Gemini** (with an automatic offline heuristic fallback), flags ambiguous/multi-category diffs, and lets developers interactively review, edit, or approve the message before committing.
2. **Personalized README Generation (GitHub Actions):** Analyzes a project's hackathon problem statement, codebase, manifests, existing `README.md`, and recent wHACKiest commit history to generate a tailored, non-generic README adapted to the project's actual category (AI/ML, Fintech, Web App, DevTool, API, Mobile, Library).

---

## wHACKiest Commit Convention

Format: `<prefix>: <description>`

| Prefix | Purpose | Example |
| :--- | :--- | :--- |
| `whack` | New features | `whack: add google login` |
| `unbreak` | Bug fixes | `unbreak: resolve API timeout issue` |
| `polish` | UI/UX improvements | `polish: improve dashboard layout` |
| `brainwave` | AI/ML implementations | `brainwave: implement prediction pipeline` |
| `experiment` | Experiments and prototypes | `experiment: test websocket streaming prototype` |
| `blueprint` | Architecture and refactoring | `blueprint: decouple storage service from controllers` |
| `scribble` | Documentation | `scribble: update installation guide` |
| `tune` | Performance improvements | `tune: cache database queries for user feed` |
| `checkpoint` | Testing and validation | `checkpoint: add unit tests for payment validator` |

---

## Installation

Requires **Python 3.9+** (zero third-party runtime dependencies!).

```bash
pip install -e ./whackiest
```

Set your Gemini API key (optional — works offline via heuristics if unset):

```bash
# macOS / Linux
export GEMINI_API_KEY="your-api-key"

# PowerShell (Windows)
$env:GEMINI_API_KEY="your-api-key"
```

---

## Part 1: Intelligent Commit Classification (Git Hooks)

Install the hooks into any Git repository with one command:

```bash
whackiest install
```

### How It Works Under the Hood
* **`prepare-commit-msg` hook:** Runs when you execute `git commit`. It extracts a filtered, token-budgeted `git diff --cached` (skipping lockfiles, binaries, and minified assets), classifies the change via Gemini (or offline heuristics), and opens an interactive terminal review:
  * `[A]ccept` (Enter) — use the suggested message
  * `[E]dit` — customize the description or full message
  * `[C]hange prefix` — pick from all 9 wHACKiest prefixes
  * `[1-3]` — switch to an alternative suggestion when changes are ambiguous/multi-category
  * `[R]egenerate` — ask for a fresh suggestion
  * `[Q]uit` — abort the commit
* **`commit-msg` hook:** Validates that the final commit message conforms to `<prefix>: <description>`.

### Useful CLI Commands

```bash
whackiest commit                # Interactive classify + commit without opening an external editor
whackiest classify              # Preview classification for staged changes
whackiest classify --offline    # Classify using offline heuristics only
whackiest validate "whack: add oauth flow"
whackiest categories            # Print all 9 prefixes and examples
whackiest uninstall             # Cleanly remove hooks & restore backups
```

---

## Part 2: Personalized README Generator (GitHub Action)

Drop the reusable action into `.github/workflows/update-readme.yml` in **any** repository:

```yaml
name: Update Personalized README

on:
  push:
    branches: [main]
    paths-ignore:
      - "README.md"

permissions:
  contents: write
  pull-requests: write

jobs:
  update-readme:
    if: "!contains(github.event.head_commit.message, '[skip ci]')"
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 20

      - name: Generate Personalized README
        uses: SMN0708/whackiest1brownie@main
        with:
          gemini-api-key: ${{ secrets.GEMINI_API_KEY }}
          problem-statement-path: PROBLEM.md   # optional; auto-discovers PROBLEM.md / CHALLENGE.md
          mode: pr                             # 'pr' (recommended) or 'commit'
```

### Preserving Existing Documentation
* Existing `README.md` content (badges, screenshots, demo links, team credits) is passed to the generator so valuable manual documentation is retained.
* To lock any custom block verbatim, wrap it in preserve markers:

```markdown
<!-- whackiest:preserve:start -->
## Team Credits
Built with coffee at wHACKiest!
<!-- whackiest:preserve:end -->
```

### Running Locally

```bash
whackiest generate-readme --repo . --write
whackiest generate-readme --repo ./sample-ml-app --problem-statement-path PROBLEM.md
```

---

## Architecture

```text
whackiest/
├── action.yml                          # Reusable GitHub Composite Action
├── .github/workflows/update-readme.yml # Example workflow
├── pyproject.toml                      # Installable package & `whackiest` CLI
├── src/whackiest/
│   ├── config.py                       # 9 wHACKiest categories & validation rules
│   ├── llm.py                          # Zero-dependency Gemini REST API client
│   ├── git_utils.py                    # Staged diff filtering & git history helpers
│   ├── classifier.py                   # Hybrid Gemini + offline heuristic classifier
│   ├── hook.py                         # Interactive TTY review & hook installer
│   ├── repo_analyzer.py                # Multi-signal repository & problem scanner
│   ├── readme_gen.py                   # 2-stage adaptive README generator
│   └── cli.py                          # Unified CLI
└── tests/
    ├── test_classifier.py
    └── test_readme_gen.py
```
