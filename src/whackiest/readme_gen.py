"""Two-stage personalized README generator that adapts to project category and preserves existing docs."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .llm import GeminiClient, GeminiError
from .repo_analyzer import RepoContext

CATEGORY_DISPLAY_NAMES: Dict[str, str] = {
    "ai-ml": "AI/ML",
    "fintech": "Fintech",
    "web-app": "Web Application",
    "devtool": "Developer Tool",
    "api-service": "API Service",
    "mobile": "Mobile App",
    "library": "Library",
}

PRESERVE_BLOCK_RE = re.compile(
    r"(<!--\s*whackiest:preserve:start(?:\s+id=([a-zA-Z0-9_-]+))?\s*-->.*?<!--\s*whackiest:preserve:end\s*-->)",
    re.DOTALL | re.IGNORECASE,
)

CATEGORY_SECTION_GUIDES: Dict[str, List[str]] = {
    "ai-ml": [
        "Overview & Problem Statement",
        "Key Capabilities",
        "Model Architecture & Pipeline",
        "Datasets & Data Processing",
        "Evaluation Metrics & Results",
        "Tech Stack",
        "Setup & Usage",
    ],
    "fintech": [
        "Overview & Financial Use Case",
        "Key Capabilities",
        "Transaction & Data Workflows",
        "Security, Privacy & Compliance Considerations",
        "Architecture & Tech Stack",
        "Installation & Running Locally",
    ],
    "web-app": [
        "Overview",
        "Key Features",
        "Architecture",
        "Tech Stack",
        "Installation & Local Development",
        "Usage & Configuration",
    ],
    "devtool": [
        "Overview",
        "Why This Tool",
        "Installation",
        "CLI Commands & Usage",
        "Integrations & Workflows",
        "Architecture & Extending",
    ],
    "api-service": [
        "Overview",
        "Key Features",
        "API Endpoints & Contracts",
        "Architecture & Data Model",
        "Configuration & Environment Variables",
        "Local Setup & Deployment",
    ],
    "mobile": [
        "Overview",
        "Key Features",
        "App Screens & User Flow",
        "Architecture & Tech Stack",
        "Running on iOS / Android",
    ],
    "library": [
        "Overview",
        "Installation",
        "Quickstart",
        "API Reference",
        "Design Principles & Contributing",
    ],
}


@dataclass
class ProjectIdentity:
    project_name: str
    tagline: str
    category: str
    secondary_categories: List[str] = field(default_factory=list)
    technologies: List[str] = field(default_factory=list)
    key_functionalities: List[str] = field(default_factory=list)
    recommended_sections: List[str] = field(default_factory=list)
    source: str = "gemini"


IDENTITY_SYSTEM_PROMPT = """You are a senior staff engineer analyzing a software repository to understand what it actually does.

Classify the project into a primary category from:
- ai-ml (AI, ML, LLM, data science, computer vision, NLP, prediction pipelines)
- fintech (payments, banking, trading, ledger, fraud detection, personal finance, crypto/DeFi)
- web-app (full-stack or frontend web applications, dashboards, SaaS)
- devtool (CLIs, Git hooks, GitHub Actions, linters, compilers, SDKs, developer productivity tools)
- api-service (backend REST/GraphQL/gRPC microservices)
- mobile (iOS, Android, React Native, Flutter apps)
- library (reusable packages/modules imported by other code)

Return ONLY valid JSON:
{
  "project_name": "<actual name>",
  "tagline": "<crisp 1-sentence value proposition>",
  "category": "<one of the categories above>",
  "secondary_categories": ["<optional secondary categories>"],
  "technologies": ["<real languages, frameworks, libraries found in the repo>"],
  "key_functionalities": ["<3-6 concrete features actually implemented in the code>"],
  "recommended_sections": ["<6-8 README section headings tailored specifically to this project>"]
}
"""

README_SYSTEM_PROMPT = """You are an expert technical writer generating a personalized, high-signal README.md for a real software repository.

Strict Guidelines:
1. Tailor the document structure and tone to the project's actual category and purpose — NEVER use a generic boilerplate template or filler phrases ("Welcome to...", "This project aims to...", empty TODO sections).
   - AI/ML projects: emphasize models, prompts/pipelines, datasets, and evaluation metrics.
   - Fintech projects: emphasize financial use case, transaction workflows, and security/compliance considerations.
   - Web apps: emphasize features, architecture, setup, and user experience.
   - Developer tools: emphasize installation, commands/flags, configuration, and workflow integrations.
2. Ground every single claim, command, file path, and technology in the provided repository contents. Never invent endpoints, CLI flags, or metrics that aren't supported by the repo.
3. Preserve valuable existing human-written documentation from the current README.md (custom badges, screenshots, demo links, team credits, deployment URLs, custom sections) unless directly contradicted by newer code.
4. Keep any `<!-- whackiest:preserve:start --> ... <!-- whackiest:preserve:end -->` blocks completely intact and verbatim.
5. Make it crisp, scannable, and developer-friendly using clean GitHub-Flavored Markdown (tables, code blocks, concise bullets).
6. Return ONLY the final Markdown content for README.md (no outer triple-backtick wrapper around the whole file).
"""


def extract_preserved_blocks(readme_text: str) -> List[str]:
    """Extract all `<!-- whackiest:preserve:start --> ... <!-- whackiest:preserve:end -->` blocks."""
    return [m.group(1) for m in PRESERVE_BLOCK_RE.finditer(readme_text)]


def ensure_preserved_blocks(generated: str, preserved_blocks: List[str]) -> str:
    """Guarantee that every explicitly preserved block appears verbatim in the final README."""
    missing = [blk for blk in preserved_blocks if blk not in generated]
    if not missing:
        return generated
    suffix = "\n\n" + "\n\n".join(missing) + "\n"
    return generated.rstrip() + suffix


def analyze_project_identity(
    ctx: RepoContext,
    *,
    client: Optional[GeminiClient] = None,
    use_llm: bool = True,
) -> ProjectIdentity:
    """Identify project category, tech stack, functionalities, and ideal README sections."""
    fallback = _analyze_identity_heuristic(ctx)
    if not use_llm:
        return fallback

    gemini = client or GeminiClient()
    if not gemini.is_configured:
        return fallback

    prompt = _build_context_prompt(ctx, include_existing_readme=False)
    try:
        data = gemini.generate_json(
            prompt,
            system_instruction=IDENTITY_SYSTEM_PROMPT,
            temperature=0.15,
        )
    except GeminiError as exc:
        print(f"[whackiest] Gemini identity analysis failed ({exc}); using heuristic fallback.", file=sys.stderr)
        return fallback

    category = str(data.get("category") or fallback.category).strip().lower()
    if category not in CATEGORY_SECTION_GUIDES:
        category = fallback.category

    sections = [str(s).strip() for s in (data.get("recommended_sections") or []) if str(s).strip()]
    if not sections:
        sections = CATEGORY_SECTION_GUIDES[category]

    return ProjectIdentity(
        project_name=str(data.get("project_name") or ctx.name).strip(),
        tagline=str(data.get("tagline") or fallback.tagline).strip(),
        category=category,
        secondary_categories=[str(c).strip() for c in (data.get("secondary_categories") or []) if str(c).strip()],
        technologies=[str(t).strip() for t in (data.get("technologies") or fallback.technologies) if str(t).strip()],
        key_functionalities=[
            str(f).strip() for f in (data.get("key_functionalities") or fallback.key_functionalities) if str(f).strip()
        ],
        recommended_sections=sections,
        source="gemini",
    )


def generate_readme(
    ctx: RepoContext,
    *,
    client: Optional[GeminiClient] = None,
    use_llm: bool = True,
) -> tuple[str, ProjectIdentity]:
    """Generate a personalized README.md adapted to the project's identity and existing docs."""
    preserved_blocks = extract_preserved_blocks(ctx.existing_readme)
    identity = analyze_project_identity(ctx, client=client, use_llm=use_llm)

    gemini = client or GeminiClient()
    if not use_llm or not gemini.is_configured:
        md = _render_heuristic_readme(ctx, identity)
        return ensure_preserved_blocks(md, preserved_blocks), identity

    prompt = (
        f"Project Identity Analysis:\n"
        f"- Name: {identity.project_name}\n"
        f"- Tagline: {identity.tagline}\n"
        f"- Primary Category: {identity.category}\n"
        f"- Secondary Categories: {', '.join(identity.secondary_categories) or 'none'}\n"
        f"- Technologies: {', '.join(identity.technologies) or 'unknown'}\n"
        f"- Key Functionalities: {identity.key_functionalities}\n"
        f"- Recommended Tailored Sections: {identity.recommended_sections}\n\n"
        + _build_context_prompt(ctx, include_existing_readme=True)
    )

    try:
        generated = gemini.generate(
            prompt,
            system_instruction=README_SYSTEM_PROMPT,
            temperature=0.3,
        )
        generated = _strip_outer_markdown_fence(generated).rstrip() + "\n"
        return ensure_preserved_blocks(generated, preserved_blocks), identity
    except GeminiError as exc:
        print(f"[whackiest] Gemini README generation failed ({exc}); using heuristic fallback.", file=sys.stderr)
        md = _render_heuristic_readme(ctx, identity)
        return ensure_preserved_blocks(md, preserved_blocks), identity


def _build_context_prompt(ctx: RepoContext, *, include_existing_readme: bool) -> str:
    parts: List[str] = [f"Repository Name: {ctx.name}"]

    if ctx.problem_statement:
        parts.append(
            f"## Hackathon / Project Problem Statement ({ctx.problem_statement_source})\n{ctx.problem_statement}"
        )

    if ctx.tree:
        parts.append("## File Tree\n" + "\n".join(ctx.tree))

    if ctx.manifests:
        manifest_str = "\n\n".join(f"### {name}\n```\n{body}\n```" for name, body in ctx.manifests.items())
        parts.append("## Manifests & Configs\n" + manifest_str)

    if ctx.recent_commits:
        parts.append("## Recent Commit History\n" + "\n".join(f"- {c}" for c in ctx.recent_commits))

    if ctx.key_files:
        files_str = "\n\n".join(f"### {path}\n```\n{body}\n```" for path, body in ctx.key_files.items())
        parts.append("## Key Source Files\n" + files_str)

    if include_existing_readme and ctx.existing_readme:
        parts.append(
            "## Existing README.md (preserve relevant custom documentation, badges, credits, and preserve blocks)\n"
            f"```markdown\n{ctx.existing_readme}\n```"
        )

    return "\n\n".join(parts)


def _strip_outer_markdown_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```markdown") or stripped.startswith("```md"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


# ---------------------------------------------------------------------------
# Offline Heuristic Fallback (Category-Adaptive, Never Generic)
# ---------------------------------------------------------------------------

def _analyze_identity_heuristic(ctx: RepoContext) -> ProjectIdentity:
    corpus = " ".join(
        [
            ctx.name,
            ctx.problem_statement,
            " ".join(ctx.tree),
            " ".join(ctx.manifests.values()),
            " ".join(ctx.key_files.values())[:6000],
        ]
    ).lower()

    category_signals = {
        "ai-ml": ("torch", "tensorflow", "sklearn", "scikit-learn", "transformers", "dataset", "train", "model", "embedding", "llm", "gemini", "openai", "inference", "accuracy", "f1"),
        "fintech": ("payment", "stripe", "transaction", "ledger", "invoice", "wallet", "kyc", "fraud", "fintech", "banking", "currency", "compliance"),
        "devtool": ("cli", "argparse", "click", "typer", "action.yml", "pre-commit", "git hook", "linter", "formatter", "console_scripts", "project.scripts"),
        "web-app": ("react", "next", "vue", "svelte", "tailwind", "vite", "dashboard", "frontend", "html", "css", "flask", "django"),
        "api-service": ("fastapi", "express", "graphql", "grpc", "endpoint", "router", "openapi", "swagger", "microservice"),
        "mobile": ("flutter", "react-native", "expo", "swiftui", "android", "ios", "apk"),
    }

    scores = {cat: sum(1 for kw in kws if kw in corpus) for cat, kws in category_signals.items()}
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    primary_cat = ranked[0][0] if ranked and ranked[0][1] > 0 else "library"
    secondary = [cat for cat, sc in ranked[1:3] if sc >= 2]

    techs = _detect_technologies(ctx, corpus)
    funcs = _extract_functionalities_from_commits_or_files(ctx)

    display_cat = CATEGORY_DISPLAY_NAMES.get(primary_cat, primary_cat)
    article = "An" if display_cat[0].lower() in "aeiou" else "A"

    return ProjectIdentity(
        project_name=ctx.name,
        tagline=f"{article} {display_cat} project built with {', '.join(techs[:3]) or 'modern tools'}.",
        category=primary_cat,
        secondary_categories=secondary,
        technologies=techs,
        key_functionalities=funcs,
        recommended_sections=CATEGORY_SECTION_GUIDES.get(primary_cat, CATEGORY_SECTION_GUIDES["library"]),
        source="heuristic",
    )


def _detect_technologies(ctx: RepoContext, corpus: str) -> List[str]:
    ext_map = {
        ".py": "Python",
        ".ts": "TypeScript",
        ".tsx": "TypeScript / React",
        ".js": "JavaScript",
        ".jsx": "JavaScript / React",
        ".go": "Go",
        ".rs": "Rust",
        ".java": "Java",
        ".ipynb": "Jupyter Notebook",
    }
    techs: List[str] = []
    for ext, _ in sorted(ctx.language_counts.items(), key=lambda kv: kv[1], reverse=True):
        label = ext_map.get(ext)
        if label and label not in techs:
            techs.append(label)

    framework_hints = [
        ("fastapi", "FastAPI"),
        ("flask", "Flask"),
        ("django", "Django"),
        ("react", "React"),
        ("next", "Next.js"),
        ("tailwind", "Tailwind CSS"),
        ("torch", "PyTorch"),
        ("tensorflow", "TensorFlow"),
        ("scikit-learn", "scikit-learn"),
        ("gemini", "Google Gemini API"),
        ("docker", "Docker"),
        ("github", "GitHub Actions"),
    ]
    for kw, label in framework_hints:
        if kw in corpus and label not in techs:
            techs.append(label)
    return techs


def _extract_functionalities_from_commits_or_files(ctx: RepoContext) -> List[str]:
    funcs: List[str] = []
    for commit in ctx.recent_commits:
        if commit.startswith(("whack:", "brainwave:", "polish:", "tune:")):
            funcs.append(commit.split(":", 1)[1].strip())
        if len(funcs) >= 5:
            break
    if not funcs:
        for path in list(ctx.key_files.keys())[:5]:
            funcs.append(f"Core module `{path}`")
    return funcs


def _render_heuristic_readme(ctx: RepoContext, identity: ProjectIdentity) -> str:
    lines: List[str] = [
        f"# {identity.project_name}",
        "",
        f"> {identity.tagline}",
        "",
        f"**Category:** `{identity.category}`"
        + (f" ({', '.join(identity.secondary_categories)})" if identity.secondary_categories else ""),
        "",
    ]

    if ctx.problem_statement:
        summary = "\n".join(ctx.problem_statement.splitlines()[:8]).strip()
        lines += ["## Problem Statement", "", summary, ""]

    if identity.key_functionalities:
        lines += ["## Key Functionalities", ""]
        lines += [f"- {f}" for f in identity.key_functionalities]
        lines.append("")

    # Category-tailored section grounded in actual repository modules
    core_modules = ", ".join(f"`{k}`" for k in list(ctx.key_files.keys())[:5]) or "See project structure"
    if identity.category == "ai-ml":
        lines += [
            "## Models, Datasets & Evaluation",
            "",
            f"- **Pipeline & model modules:** {core_modules}",
            "",
        ]
    elif identity.category == "fintech":
        lines += [
            "## Financial Workflows & Security Considerations",
            "",
            f"- **Core transaction modules:** {core_modules}",
            "",
        ]
    elif identity.category == "web-app":
        lines += [
            "## Architecture & Application Modules",
            "",
            f"- **Key source files:** {core_modules}",
            "",
        ]
    elif identity.category == "devtool":
        lines += [
            "## Commands & Integrations",
            "",
            f"- **Entrypoints & modules:** {core_modules}",
            "",
        ]

    setup_cmds = _infer_setup_commands(ctx)
    if setup_cmds:
        lines += ["## Installation & Setup", "", "```bash", *setup_cmds, "```", ""]

    if identity.technologies:
        lines += ["## Tech Stack", ""]
        lines += [f"- {t}" for t in identity.technologies]
        lines.append("")

    if ctx.tree:
        lines += ["## Project Structure", "", "```text", *ctx.tree[:30], "```", ""]

    if ctx.recent_commits:
        lines += ["## Recent Activity", ""]
        lines += [f"- `{c}`" for c in ctx.recent_commits[:6]]
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _infer_setup_commands(ctx: RepoContext) -> List[str]:
    """Derive concrete setup commands strictly from manifests present in the repository."""
    cmds: List[str] = []
    if "pyproject.toml" in ctx.manifests:
        cmds.append("pip install -e .")
    elif "requirements.txt" in ctx.manifests:
        cmds.append("pip install -r requirements.txt")
    if "package.json" in ctx.manifests:
        cmds.append("npm install")
    if "Cargo.toml" in ctx.manifests:
        cmds.append("cargo build")
    if "go.mod" in ctx.manifests:
        cmds.append("go mod tidy")
    return cmds
