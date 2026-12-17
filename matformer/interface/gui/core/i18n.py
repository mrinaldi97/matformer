"""YAML-backed internationalization catalog for Matformer GUI (Layer 1 strings -> Layer 2/3)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

I18N_DIR = Path(__file__).resolve().parent.parent / "i18n"

_CATALOG: dict[str, Any] = {}
_FALLBACK: dict[str, Any] = {}
_LANG: str = "en"


def _load_dir(lang: str) -> dict[str, Any]:
    root = I18N_DIR / lang
    merged: dict[str, Any] = {}
    if not root.is_dir():
        return merged
    for path in sorted(root.glob("*.yaml")):
        raw = yaml.safe_load(path.read_text("utf-8")) or {}
        if isinstance(raw, dict) and raw:
            stem = path.stem
            if (stem in raw and isinstance(raw[stem], dict) and len(raw) == 1) or all(
                isinstance(v, dict) for v in raw.values()
            ):
                _deep_merge(merged, raw)
            else:
                _deep_merge(merged, {stem: raw})
    return merged


def _deep_merge(dst: dict, src: dict) -> None:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_merge(dst[k], v)
        else:
            dst[k] = v


def set_language(lang: str | None = None) -> str:
    global _CATALOG, _FALLBACK, _LANG
    chosen = (lang or os.environ.get("MATFORMER_GUI_LANG") or "en").strip() or "en"
    _LANG = chosen
    _FALLBACK = _load_dir("en")
    _CATALOG = _FALLBACK if chosen == "en" else _load_dir(chosen)
    return _LANG


def available_languages() -> list[str]:
    if not I18N_DIR.is_dir():
        return ["en"]
    return sorted(p.name for p in I18N_DIR.iterdir() if p.is_dir() and any(p.glob("*.yaml"))) or ["en"]


def _lookup(tree: dict, key: str) -> Any:
    cur: Any = tree
    for part in key.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def t(key: str, default: str | None = None, **kwargs: Any) -> str:
    """Resolve dotted string key (e.g. 'common.close') with English fallback and format kwargs."""
    if not _FALLBACK:
        set_language(_LANG)
    val = _lookup(_CATALOG, key)
    if val is None:
        val = _lookup(_FALLBACK, key)
    if val is None:
        text = key if default is None else default
    else:
        text = str(val)
    if kwargs:
        try:
            return text.format(**kwargs)
        except Exception:
            return text
    return text


def resolve_strings(obj: Any) -> Any:
    """Recursively expand '@t:some.key' markers inside loaded TOML specs."""
    if isinstance(obj, str):
        if obj.startswith("@t:"):
            return t(obj[3:].strip())
        return obj
    if isinstance(obj, list):
        return [resolve_strings(item) for item in obj]
    if isinstance(obj, dict):
        return {k: resolve_strings(v) for k, v in obj.items()}
    return obj
