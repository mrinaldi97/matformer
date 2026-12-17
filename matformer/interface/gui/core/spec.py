"""Page specs: TOML in, plain data out. No frontend here.

A page is a file under ``gui/toml/pages``. ``[page.include]`` pulls another file in first so a
family of pages shares one body and overrides only what differs.
"""
import copy
import os
import tomllib
from pathlib import Path

from . import i18n

ROOT = Path(__file__).resolve().parent.parent
PAGES_DIR = ROOT / "toml" / "pages"
FRAGMENTS_DIR = ROOT / "toml" / "_fragments"
APP_FILE = ROOT / "toml" / "app.toml"
TOKENS_FILE = ROOT / "toml" / "ui_tokens.toml"

_CACHE = {}
_APP = None
_TOKENS = None


def ui_tokens() -> dict:
    global _TOKENS
    if _TOKENS is None:
        _TOKENS = tomllib.loads(TOKENS_FILE.read_text("utf-8")) if TOKENS_FILE.exists() else {}
    return _TOKENS


def app_cfg():
    global _APP
    if _APP is None:
        cfg = tomllib.loads(APP_FILE.read_text("utf-8"))
        tok = ui_tokens()
        merged_themes = {**(tok.get("themes") or {}), **(cfg.get("themes") or {})}
        cfg["themes"] = merged_themes
        cfg["ui"] = {k: v for k, v in tok.items() if k != "themes"}
        _APP = i18n.resolve_strings(cfg)
    return _APP


def _substitute_params(obj, params: dict):
    if not params:
        return obj
    if isinstance(obj, str):
        for k, v in params.items():
            token = f"${{{k}}}"
            if obj == token:
                return v
            if token in obj:
                obj = obj.replace(token, str(v))
        return obj
    if isinstance(obj, list):
        return [_substitute_params(item, params) for item in obj]
    if isinstance(obj, dict):
        return {k: _substitute_params(v, params) for k, v in obj.items()}
    return obj


def _expand_view_includes(nodes, base_dir: Path):
    if not isinstance(nodes, list):
        return nodes
    out = []
    for item in nodes:
        if isinstance(item, dict) and "include" in item:
            frag_name = item["include"]
            frag_path = FRAGMENTS_DIR / (frag_name if frag_name.endswith(".toml") else f"{frag_name}.toml")
            if not frag_path.exists():
                frag_path = base_dir / frag_name
            frag = tomllib.loads(frag_path.read_text("utf-8"))
            params = item.get("params") or {}
            frag_views = _substitute_params(copy.deepcopy(frag.get("view") or []), params)
            out.extend(_expand_view_includes(frag_views, frag_path.parent))
        elif isinstance(item, dict):
            cloned = dict(item)
            if isinstance(cloned.get("children"), list):
                cloned["children"] = _expand_view_includes(cloned["children"], base_dir)
            out.append(cloned)
        else:
            out.append(item)
    return out


def _merge_spec(base: dict, overlay: dict) -> dict:
    """Deep-merge page spec dictionaries (dialog, source, action, on) while letting overlay win."""
    merged = copy.deepcopy(base)
    for key, val in overlay.items():
        if key == "page":
            merged["page"] = {**merged.get("page", {}), **val}
        elif key in ("source", "dialog", "action", "on") and isinstance(val, dict):
            merged.setdefault(key, {}).update(val)
        elif key == "view" and not val and merged.get("view"):
            continue
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _read(path):
    p = Path(path)
    spec = tomllib.loads(p.read_text("utf-8"))
    spec.setdefault("page", {})["file"] = str(p)
    spec.setdefault("source", {})
    spec.setdefault("view", [])
    spec.setdefault("on", {})
    spec.setdefault("dialog", {})
    spec.setdefault("action", {})
    return spec


def load_spec_file(path: Path) -> dict:
    """Load one page spec file, expanding [page.include] fragments, view includes, and @t: strings."""
    spec = _read(path)
    includes = list(spec["page"].pop("include", []) or [])
    for other in includes:
        inc_path = FRAGMENTS_DIR / (other if other.endswith(".toml") else f"{other}.toml")
        if not inc_path.exists():
            inc_path = path.parent / other
        spec = _merge_spec(_read(inc_path), spec)
    spec["view"] = _expand_view_includes(spec.get("view") or [], path.parent)
    return i18n.resolve_strings(spec)


def load_specs(directory=None):
    """Every pages/*.toml, keyed by page id."""
    specs = {}
    for path in sorted((directory or PAGES_DIR).glob("*.toml")):
        spec = load_spec_file(path)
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
