"""Page specs: TOML in, plain data out. No frontend here.

A page is a file under ``gui/toml/pages``. ``[page.include]`` pulls another file in first so a
family of pages shares one body and overrides only what differs.
"""
import copy
import os
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGES_DIR = ROOT / "toml" / "pages"
APP_FILE = ROOT / "toml" / "app.toml"

_CACHE = {}
_APP = None


def app_cfg():
    """The shell declaration: menus, toolbar, themes, file kinds. Read here so the runtime and
    every frontend share one copy; no toolkit involved."""
    global _APP
    if _APP is None:
        _APP = tomllib.loads(APP_FILE.read_text("utf-8"))
    return _APP


def _read(path):
    spec = tomllib.loads(Path(path).read_text("utf-8"))
    spec.setdefault("page", {})["file"] = str(path)
    spec.setdefault("source", {})
    spec.setdefault("view", [])
    spec.setdefault("on", {})
    spec.setdefault("dialog", {})
    spec.setdefault("action", {})
    return spec


def load_specs(directory=None):
    """Every pages/*.toml, keyed by page id."""
    specs = {}
    for path in sorted((directory or PAGES_DIR).glob("*.toml")):
        spec = _read(path)
        for other in spec["page"].pop("include", []):
            merged = _read(path.parent / other)
            merged.update({k: v for k, v in spec.items() if k != "page"})
            merged["page"].update(spec["page"])
            spec = merged
        specs[spec["page"]["id"]] = spec
    return specs


def with_nav(spec, nav):
    """The navigator entry (title, task type) grafted onto a shared page spec."""
    filled = copy.deepcopy(spec)
    extra = {k: v for k, v in nav.items() if k not in ("kind", "title") and k not in filled["page"]}
    if nav.get("title") and filled["page"].get("id") != nav.get("id"):
        extra["title"] = nav["title"]
    filled["page"] = {**filled["page"], **extra}
    return filled


def normalize_panel_spec(raw: dict, panel_id: str, title: str = "") -> dict:
    """Normalize a plugin panel TOML dict (``[panel]`` or ``[page]``) into a DeclarativePage spec.

    Keeps plugin panels pure declarative TOML (zero toolkit concepts) while letting any renderer
    instantiate them through the exact same ``DeclarativePage`` engine as built-in pages.
    """
    spec = copy.deepcopy(raw or {})
    meta = dict(spec.pop("panel", None) or spec.get("page") or {})
    meta.setdefault("id", f"panel:{panel_id}")
    meta.setdefault("title", title or panel_id.replace("_", " ").title())
    meta["embedded"] = True
    spec["page"] = meta
    spec.setdefault("source", {})
    spec.setdefault("view", [])
    spec.setdefault("on", {})
    spec.setdefault("dialog", {})
    spec.setdefault("action", {})
    return spec


def spec_for(page_id, directory=None):
    """MATFORMER_GUI_PY=1 forces the hand-written page, for a before/after structural diff."""
    if os.environ.get("MATFORMER_GUI_PY"):
        return None
    global _CACHE
    if not _CACHE or (directory and directory != _CACHE.get("_dir")):
        _CACHE = load_specs(directory)
        _CACHE["_dir"] = directory
    return _CACHE.get(page_id)
