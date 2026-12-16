"""Tk-free core logic for registry-driven declarative plugin GUI panels.

Plugins (built-in or user-shipped in ``MATFORMER_ASSETS/extra_plugins``) declare lightweight
declarative TOML panels with ``@registry.register_gui_panel(...)``. The server collects and
parses those specs here and ships plain JSON dicts over RPC (``plugin.gui_panels``), so the
client renders any remote plugin's UI tab without importing plugin Python code.
"""
from __future__ import annotations

import fnmatch
import tomllib
from pathlib import Path
from typing import Iterable, Optional

from matformer.interface.gui.core.spec import normalize_panel_spec


def match_plugin_kind(pattern, mounted_kinds: Iterable[str]) -> bool:
    """True when any mounted plugin kind matches ``pattern`` (exact string, glob, or list)."""
    if not pattern:
        return False
    kinds = [str(k) for k in (mounted_kinds or ()) if k]
    if not kinds:
        return False
    patterns = [pattern] if isinstance(pattern, str) else list(pattern)
    for pat in patterns:
        pat_s = str(pat).strip()
        if not pat_s:
            continue
        for kind in kinds:
            if fnmatch.fnmatchcase(kind, pat_s) or kind == pat_s:
                return True
    return False


def load_panel_spec(entry) -> dict:
    """Load and normalize a ``RegisteredGuiPanel``'s TOML into a ``DeclarativePage`` spec dict."""
    raw_text = getattr(entry, "toml_str", None)
    path = getattr(entry, "toml_path", None)
    if raw_text:
        raw = tomllib.loads(str(raw_text))
    elif path is not None:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"GUI panel TOML not found for '{entry.panel_id}': {p}")
        raw = tomllib.loads(p.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"GUI panel '{entry.panel_id}' must provide 'toml' path or 'toml_str'")
    spec = normalize_panel_spec(raw, entry.panel_id, title=entry.title)
    if path is not None:
        spec["page"]["file"] = str(path)
    return spec


def collect_slot_panels(reg, slot: Optional[str] = "task_inspector",
                        mounted_kinds: Iterable[str] = ()) -> list[dict]:
    """Build the RPC-serializable list of declarative GUI panels for a given UI slot (or all slots when slot is 'all'/'*'/None)."""
    mounted = sorted({str(k) for k in (mounted_kinds or ()) if k})
    query_slot = None if slot in (None, "", "*", "all") else slot
    out: list[dict] = []
    for entry in reg.list_gui_panels(slot=query_slot):
        try:
            spec = load_panel_spec(entry)
        except Exception as exc:
            out.append({
                "id": entry.panel_id,
                "title": entry.title,
                "slot": entry.slot,
                "plugin_kind": entry.plugin_kind,
                "when": entry.when,
                "order": entry.order,
                "description": entry.description,
                "mounted": match_plugin_kind(entry.plugin_kind, mounted),
                "refresh_on_feed": False,
                "error": str(exc),
                "spec": None,
            })
            continue
        page_meta = spec.get("page") or {}
        out.append({
            "id": entry.panel_id,
            "title": str(page_meta.get("title") or entry.title),
            "slot": entry.slot,
            "plugin_kind": entry.plugin_kind,
            "when": str(page_meta.get("when") or entry.when),
            "order": int(page_meta.get("order", entry.order)),
            "description": str(page_meta.get("description") or entry.description),
            "mounted": match_plugin_kind(entry.plugin_kind, mounted),
            "refresh_on_feed": bool(page_meta.get("refresh_on_feed", False)),
            "spec": spec,
        })
    out.sort(key=lambda item: (item["order"], item["title"].lower(), item["id"]))
    return out


def visible_slot_panels(panels: list[dict], *, pinned: Iterable[str] = (),
                        hidden: Iterable[str] = ()) -> list[dict]:
    """Decide which registered panels should be mounted as active tabs in a slot right now."""
    pinned_set = set(pinned or ())
    hidden_set = set(hidden or ())
    shown = []
    for panel in panels or []:
        if not panel.get("spec"):
            continue
        pid = panel["id"]
        if pid in hidden_set and pid not in pinned_set:
            continue
        when = panel.get("when", "mounted")
        if pid in pinned_set or when == "always" or (when == "mounted" and panel.get("mounted")):
            shown.append(panel)
    return shown
