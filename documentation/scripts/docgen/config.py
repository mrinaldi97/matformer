"""Constants, paths, and core data models for the documentation builder."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
DOC_ROOT = REPO_ROOT / "documentation"
SRC = DOC_ROOT / "src"
SITE = DOC_ROOT / "site"
TEMPLATES = DOC_ROOT / "templates"
CACHE_DIR = DOC_ROOT / ".cache"
NAV_FILE = DOC_ROOT / "nav.yaml"
LINKS_FILE = DOC_ROOT / "links.yaml"
REPO_FILE = DOC_ROOT / "repo.yaml"

IGNORED_DIRS = {"gui", "server", "remote", "__pycache__", ".git", ".venv"}
HIDDEN_DIRS = {
    "assets", "experiments", "checkpoints_NEW", "interfacciaclaude",
    "matformer.egg-info", "wandb", ".aid", ".crush", ".ipynb_checkpoints",
    ".matformer_server", ".pytest_cache", ".git", ".venv", "__pycache__",
    ".cache", "temp_grid_configs", "agents", "agents_refactor", ".agents",
}

TEXT_SUFFIXES = {
    ".py", ".yaml", ".yml", ".md", ".txt", ".toml", ".json", ".cfg", ".ini",
    ".sh", ".html", ".css", ".js", ".jinja", ".j2",
}

MD_EXTENSIONS = [
    "markdown.extensions.toc",
    "markdown.extensions.tables",
    "markdown.extensions.fenced_code",
    "markdown.extensions.codehilite",
    "markdown.extensions.sane_lists",
    "markdown.extensions.attr_list",
    "markdown.extensions.def_list",
    "markdown.extensions.md_in_html",
]

MD_EXTENSION_CONFIGS = {
    "markdown.extensions.toc": {"permalink": ""},
    "markdown.extensions.codehilite": {"guess_lang": False, "css_class": "highlight"},
}


@dataclass
class SourcePage:
    source: Path
    out: Path
    key: str
    meta: dict[str, Any]
    body: str
    title: str


@dataclass
class RenderedPage:
    out: Path
    title: str
    body: str
    sources: list[str] = field(default_factory=list)
    section: Optional[str] = None
    sidebar: Optional[str] = None
    breadcrumbs: Optional[str] = None
    body_class: str = ""
    tutorial_html: str = ""
    sync_warning_html: str = ""
    top_nav_key: Optional[str] = None
    show_toc: bool = True
    page_title: Optional[str] = None  # Custom <title> override when different from title
