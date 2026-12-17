"""Declarative panel docking, visibility, and cross-page detachment (Layer 2 — toolkit-agnostic).

Reads ``closable``, ``detachable``, ``panel_id``, ``panel_title``, ``panel_size`` from page TOML
view nodes plus ``[[page.views]]`` floating action views, tracks live docked/hidden/detached state,
and produces a pure-data hierarchical ``View`` menu specification for any frontend renderer.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass

from . import i18n, nav as navmod

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(text: str) -> str:
    return _SLUG_RE.sub("_", str(text or "").strip().lower()).strip("_") or "panel"


def panel_title_for(node: dict) -> str:
    return str(
        node.get("panel_title")
        or node.get("tab")
        or node.get("title")
        or (node.get("id") or "panel").replace("_", " ").title()
    )


def panel_id_for(node: dict) -> str:
    raw = node.get("panel_id") or node.get("id")
    if raw:
        return str(raw)
    return slugify(panel_title_for(node))


def _collect_node_sources(node, all_sources: dict) -> list[str]:
    """Return source names referenced inside a panel subtree (including ``after`` dependencies)."""
    found: list[str] = []

    def _add(name):
        if isinstance(name, str) and name in all_sources and name not in found:
            dep = all_sources[name].get("after")
            if dep:
                _add(dep)
            found.append(name)

    def _walk(obj):
        if isinstance(obj, dict):
            for k in ("source", "values_source", "fields_source"):
                _add(obj.get(k))
            for s in obj.get("fetch") or ():
                _add(s)
            for v in obj.values():
                if isinstance(v, (dict, list)):
                    _walk(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(node)
    return found


def _find_nodes_by_id(nodes, wanted_ids: list[str]) -> list[dict]:
    found: dict[str, dict] = {}
    want = set(wanted_ids or ())

    def _walk(items):
        for n in items or ():
            if not isinstance(n, dict):
                continue
            nid = n.get("id")
            if nid in want and nid not in found:
                found[nid] = copy.deepcopy(n)
            if isinstance(n.get("children"), list):
                _walk(n["children"])

    _walk(nodes)
    return [found[i] for i in wanted_ids if i in found]


def build_detached_spec(parent_spec: dict, desc: PanelDescriptor, *, mode: str = "detach") -> dict:
    """Build a standalone DeclarativePage spec containing ``desc.node`` plus any declared ``detach_controls``."""
    node = copy.deepcopy(desc.node or {})
    ctrl_ids = list(node.pop("detach_controls", None) or ())
    node.pop("tab", None)
    node.pop("weight", None)
    node.pop("closable", None)
    node.pop("detachable", None)
    node.pop("panel_bar", None)
    node["layout"] = {"stretch": "both", "grow": True}

    view_nodes: list[dict] = []
    if ctrl_ids:
        for ctrl in _find_nodes_by_id(parent_spec.get("view") or [], ctrl_ids):
            ctrl.pop("closable", None)
            ctrl.pop("detachable", None)
            ctrl.setdefault("layout", {"stretch": "x", "pad": [0, [0, 4]]})
            view_nodes.append(ctrl)
    view_nodes.append(node)

    sources = copy.deepcopy(parent_spec.get("source") or {})
    needed = _collect_node_sources(view_nodes, sources)
    parent_page = parent_spec.get("page") or {}
    on_spec = {}
    if isinstance(parent_spec.get("on"), dict) and parent_spec["on"].get("event"):
        on_spec["event"] = copy.deepcopy(parent_spec["on"]["event"])

    page_meta = {
        "id": f"{desc.page_id}::{desc.panel_id}",
        "title": desc.title,
        "embedded": True,
        "on_open": needed,
        "detach_mode": mode,
    }
    if parent_page.get("task_type"):
        page_meta["task_type"] = parent_page["task_type"]
    if parent_page.get("var"):
        page_meta["var"] = copy.deepcopy(parent_page["var"])

    return {
        "page": page_meta,
        "source": sources,
        "view": view_nodes,
        "on": on_spec,
        "dialog": copy.deepcopy(parent_spec.get("dialog") or {}),
        "action": copy.deepcopy(parent_spec.get("action") or {}),
    }


@dataclass
class PanelDescriptor:
    page_id: str
    page_title: str
    group: str
    panel_id: str
    title: str
    closable: bool = False
    detachable: bool = False
    kind: str = "node"  # "node" | "action"
    node: dict | None = None
    action_steps: list | None = None
    size: tuple[int, int] | None = None
    visible: bool = True
    detached: bool = False

    @property
    def key(self) -> tuple[str, str]:
        return (self.page_id, self.panel_id)


class PanelManager:
    """Discovers declarative panels across all pages and coordinates visibility & detachment."""

    def __init__(self, app):
        self.app = app
        self._panels: dict[tuple[str, str], PanelDescriptor] = {}
        self._by_page: dict[str, list[PanelDescriptor]] = {}
        self._page_meta: dict[str, dict] = {}
        self._groups_order: list[str] = []
        self._detached_handles: dict[tuple[str, str], object] = {}
        self._duplicate_handles: dict[str, tuple[PanelDescriptor, str, object]] = {}
        self._dup_counter: dict[tuple[str, str], int] = {}
        self._hidden_by_detach: set[tuple[str, str]] = set()

    def discover(self, page_specs: list[dict], pages: dict, sections_cfg: dict | None = None):
        """Scan every declared page spec in sidebar order and register closable/detachable panels."""
        self._panels.clear()
        self._by_page.clear()
        self._page_meta.clear()
        self._groups_order.clear()

        for nav_entry in page_specs or ():
            pid = nav_entry.get("id")
            page = pages.get(pid) if pid else None
            spec = getattr(page, "spec", None)
            if not pid or not isinstance(spec, dict):
                continue
            segs = navmod.parse_path_segments(nav_entry.get("group"))
            group = segs[0] if segs else ""
            if group and group not in self._groups_order:
                self._groups_order.append(group)
            page_title = str(nav_entry.get("title") or spec.get("page", {}).get("title") or pid)
            self._page_meta[pid] = {"id": pid, "title": page_title, "group": group}
            seen_ids: set[str] = set()
            page_list: list[PanelDescriptor] = []

            # 1. Standalone floating action views declared via [[page.views]]
            for view_entry in (spec.get("page", {}).get("views") or ()):
                if not isinstance(view_entry, dict):
                    continue
                vid = str(view_entry.get("id") or slugify(view_entry.get("title", "view")))
                vid = self._unique_id(vid, seen_ids)
                title = str(view_entry.get("title") or vid.replace("_", " ").title())
                desc = PanelDescriptor(
                    page_id=pid,
                    page_title=page_title,
                    group=group,
                    panel_id=vid,
                    title=title,
                    closable=False,
                    detachable=True,
                    kind="action",
                    action_steps=list(view_entry.get("do") or []),
                )
                self._panels[desc.key] = desc
                page_list.append(desc)

            # 2. View-tree nodes declaring closable = true and/or detachable = true
            def _walk(nodes):
                for node in nodes or ():
                    if not isinstance(node, dict):
                        continue
                    closable = bool(node.get("closable"))
                    detachable = bool(node.get("detachable"))
                    if closable or detachable:
                        raw_id = panel_id_for(node)
                        panel_id = self._unique_id(raw_id, seen_ids)
                        node["_panel_id"] = panel_id
                        sz = node.get("panel_size")
                        size = (int(sz[0]), int(sz[1])) if isinstance(sz, (list, tuple)) and len(sz) == 2 else None
                        desc = PanelDescriptor(
                            page_id=pid,
                            page_title=page_title,
                            group=group,
                            panel_id=panel_id,
                            title=panel_title_for(node),
                            closable=closable,
                            detachable=detachable,
                            kind="node",
                            node=node,
                            size=size,
                        )
                        self._panels[desc.key] = desc
                        page_list.append(desc)
                    if isinstance(node.get("children"), list):
                        _walk(node["children"])

            _walk(spec.get("view") or [])
            if page_list:
                self._by_page[pid] = page_list

    @staticmethod
    def _unique_id(base: str, seen: set[str]) -> str:
        candidate = base
        idx = 2
        while candidate in seen:
            candidate = f"{base}_{idx}"
            idx += 1
        seen.add(candidate)
        return candidate

    # ── queries ───────────────────────────────────────────────────────────────
    def get(self, page_id: str, panel_id: str) -> PanelDescriptor | None:
        return self._panels.get((page_id, panel_id))

    def panels_for_page(self, page_id: str) -> list[PanelDescriptor]:
        return list(self._by_page.get(page_id) or ())

    def closable_for_page(self, page_id: str) -> list[PanelDescriptor]:
        return [d for d in self._by_page.get(page_id) or () if d.closable]

    def detachable_for_page(self, page_id: str) -> list[PanelDescriptor]:
        return [d for d in self._by_page.get(page_id) or () if d.detachable]

    def detached_list(self) -> list[PanelDescriptor]:
        return [d for d in self._panels.values() if d.detached]

    def detached_pages(self) -> list:
        pages = []
        for handle in list(self._detached_handles.values()):
            page = getattr(handle, "page", None)
            if page is not None:
                pages.append(page)
        for _desc, _label, handle in list(self._duplicate_handles.values()):
            page = getattr(handle, "page", None)
            if page is not None:
                pages.append(page)
        return pages

    def grouped_detachable(self, exclude_page_id: str | None = None) -> list[tuple[str, list[tuple[str, str, list[PanelDescriptor]]]]]:
        """Return ``[(group_name, [(page_id, page_title, [PanelDescriptor, ...]), ...]), ...]``."""
        by_group: dict[str, list[tuple[str, str, list[PanelDescriptor]]]] = {}
        for pid, meta in self._page_meta.items():
            if exclude_page_id and pid == exclude_page_id:
                continue
            items = self.detachable_for_page(pid)
            if not items:
                continue
            grp = meta["group"] or i18n.t("shell.view_menu.other_section")
            by_group.setdefault(grp, []).append((pid, meta["title"], items))

        ordered_groups = [g for g in self._groups_order if g in by_group]
        for g in by_group:
            if g not in ordered_groups:
                ordered_groups.append(g)
        return [(g, by_group[g]) for g in ordered_groups]

    def has_modified_layout(self, page_id: str) -> bool:
        return any((not d.visible) or d.detached for d in self._by_page.get(page_id) or ())

    # ── mutations ─────────────────────────────────────────────────────────────
    def set_visible(self, page_id: str, panel_id: str, visible: bool) -> bool:
        desc = self.get(page_id, panel_id)
        if desc is None or not desc.closable:
            return False
        page = getattr(self.app, "pages", {}).get(page_id)
        if page is None:
            return False
        ok = self.app.renderer.set_panel_visible(page, panel_id, bool(visible))
        if ok:
            desc.visible = bool(visible)
        return ok

    def toggle_visible(self, page_id: str, panel_id: str) -> bool:
        desc = self.get(page_id, panel_id)
        if desc is None:
            return False
        return self.set_visible(page_id, panel_id, not desc.visible)

    def open_detached(self, page_id: str, panel_id: str, *, hide_docked: bool = True):
        desc = self.get(page_id, panel_id)
        if desc is None or not desc.detachable:
            return None
        page = getattr(self.app, "pages", {}).get(page_id)
        if page is None:
            return None
        if desc.kind == "action":
            page.run(desc.action_steps or [], {})
            return None

        existing = self._detached_handles.get(desc.key)
        if existing is not None:
            if self.app.renderer.focus_detached_panel(existing):
                return existing
            self._detached_handles.pop(desc.key, None)
            desc.detached = False

        detached_spec = build_detached_spec(page.spec, desc)
        title = f"{desc.page_title} — {desc.title}"
        if getattr(self.app, "server_name", ""):
            title = f"{title} ({self.app.server_name})"

        def _on_close():
            self._on_detached_closed(desc.key)

        handle = self.app.renderer.open_detached_panel(
            self.app,
            page,
            detached_spec,
            title=title,
            size=desc.size,
            mode="detach",
            on_redock=lambda k=desc.key: self.redock(*k),
            on_close=_on_close,
        )
        if handle is None:
            return None
        self._detached_handles[desc.key] = handle
        desc.detached = True
        if hide_docked and desc.visible:
            if self.app.renderer.set_panel_visible(page, panel_id, False):
                self._hidden_by_detach.add(desc.key)
        return handle

    def duplicate_panel(self, page_id: str, panel_id: str):
        """Open an independent duplicate floating window of a panel (without hiding the original)."""
        desc = self.get(page_id, panel_id)
        if desc is None or not desc.detachable:
            return None
        page = getattr(self.app, "pages", {}).get(page_id)
        if page is None:
            return None
        if desc.kind == "action":
            page.run(desc.action_steps or [], {})
            return None

        num = self._dup_counter.get(desc.key, 1) + 1
        self._dup_counter[desc.key] = num
        dup_id = f"{desc.page_id}::{desc.panel_id}#{num}"
        label = f"{desc.page_title} — {desc.title} #{num}"
        title = f"{label} ({self.app.server_name})" if getattr(self.app, "server_name", "") else label
        dup_spec = build_detached_spec(page.spec, desc, mode="duplicate")

        def _on_close(did=dup_id):
            self._duplicate_handles.pop(did, None)

        handle = self.app.renderer.open_detached_panel(
            self.app,
            page,
            dup_spec,
            title=title,
            size=desc.size,
            mode="duplicate",
            on_redock=None,
            on_close=_on_close,
        )
        if handle is None:
            return None
        self._duplicate_handles[dup_id] = (desc, label, handle)
        return handle

    def focus_duplicate(self, dup_id: str) -> bool:
        entry = self._duplicate_handles.get(dup_id)
        if entry is None:
            return False
        return bool(self.app.renderer.focus_detached_panel(entry[2]))

    def close_duplicate(self, dup_id: str):
        entry = self._duplicate_handles.pop(dup_id, None)
        if entry is not None:
            self.app.renderer.close_detached_panel(entry[2])

    def focus_detached(self, page_id: str, panel_id: str) -> bool:
        handle = self._detached_handles.get((page_id, panel_id))
        if handle is None:
            return False
        return bool(self.app.renderer.focus_detached_panel(handle))

    def _on_detached_closed(self, key: tuple[str, str]):
        self._detached_handles.pop(key, None)
        desc = self._panels.get(key)
        if desc is not None:
            desc.detached = False
        if key in self._hidden_by_detach:
            self._hidden_by_detach.discard(key)
            page = getattr(self.app, "pages", {}).get(key[0])
            if page is not None and desc is not None and desc.visible:
                self.app.renderer.set_panel_visible(page, key[1], True)
                page.paint()

    def redock(self, page_id: str, panel_id: str) -> bool:
        key = (page_id, panel_id)
        handle = self._detached_handles.get(key)
        if handle is not None:
            self.app.renderer.close_detached_panel(handle)
        self._on_detached_closed(key)
        return True

    def redock_all(self):
        for key in list(self._detached_handles):
            self.redock(*key)
        for did in list(self._duplicate_handles):
            self.close_duplicate(did)

    def reset_page_layout(self, page_id: str):
        for desc in self.panels_for_page(page_id):
            if desc.detached:
                self.redock(page_id, desc.panel_id)
            if desc.closable and not desc.visible:
                self.set_visible(page_id, desc.panel_id, True)

    # ── pure-data hierarchical View menu spec ─────────────────────────────────
    def build_view_menu_spec(
        self,
        current_page_id: str | None,
        *,
        sidebar_open: bool,
        model_bar_open: bool,
        dock_open: bool,
    ) -> list[dict]:
        """Build a compact, hierarchical View menu specification independent of any GUI toolkit."""
        t = i18n.t
        items: list[dict] = [
            {"kind": "check", "label": t("shell.view_menu.sidebar"), "checked": bool(sidebar_open),
             "shortcut": "Ctrl+b", "action": ("toggle_sidebar",)},
            {"kind": "check", "label": t("shell.view_menu.model_bar"), "checked": bool(model_bar_open),
             "action": ("toggle_model_bar",)},
            {"kind": "check", "label": t("shell.view_menu.dock"), "checked": bool(dock_open),
             "shortcut": "Ctrl+j", "action": ("toggle_dock",)},
        ]

        # Current page closable/detachable controls (always concise: only this page)
        if current_page_id and current_page_id in self._page_meta:
            closable = self.closable_for_page(current_page_id)
            detachable = self.detachable_for_page(current_page_id)
            if closable or detachable:
                page_title = self._page_meta[current_page_id]["title"]
                items.append({"kind": "sep"})
                items.append({"kind": "header", "label": t("shell.view_menu.current_page_header", page=page_title)})
                for desc in closable:
                    items.append({
                        "kind": "check",
                        "label": desc.title,
                        "checked": bool(desc.visible),
                        "action": ("toggle_panel", desc.page_id, desc.panel_id),
                    })
                if detachable:
                    sub: list[dict] = []
                    for desc in detachable:
                        if desc.detached:
                            sub.append({
                                "kind": "command",
                                "label": t("shell.view_menu.redock_item", title=desc.title),
                                "action": ("redock_panel", desc.page_id, desc.panel_id),
                            })
                        else:
                            sub.append({
                                "kind": "command",
                                "label": t("shell.view_menu.detach_item", title=desc.title),
                                "action": ("detach_panel", desc.page_id, desc.panel_id),
                            })
                    items.append({"kind": "cascade", "label": t("shell.view_menu.detach_panel"), "items": sub})
                    dup_sub = [
                        {
                            "kind": "command",
                            "label": t("shell.view_menu.duplicate_item", title=desc.title),
                            "action": ("duplicate_panel", desc.page_id, desc.panel_id),
                        }
                        for desc in detachable
                        if desc.kind == "node"
                    ]
                    if dup_sub:
                        items.append({"kind": "cascade", "label": t("shell.view_menu.duplicate_panel"), "items": dup_sub})
                if self.has_modified_layout(current_page_id):
                    items.append({
                        "kind": "command",
                        "label": t("shell.view_menu.reset_layout"),
                        "action": ("reset_page_layout", current_page_id),
                    })

        # Cross-page panels in a strict 2-level hierarchy: Section ▸ Page ▸ Panel
        grouped = self.grouped_detachable(exclude_page_id=current_page_id)
        if grouped:
            items.append({"kind": "sep"})
            sec_menus: list[dict] = []
            for group_name, page_entries in grouped:
                page_menus: list[dict] = []
                for pid, ptitle, pdescs in page_entries:
                    panel_entries: list[dict] = []
                    for desc in pdescs:
                        lbl = (
                            t("shell.view_menu.focus_item", title=desc.title)
                            if desc.detached
                            else desc.title
                        )
                        panel_entries.append({
                            "kind": "command",
                            "label": lbl,
                            "action": ("open_detached", desc.page_id, desc.panel_id),
                        })
                    page_menus.append({"kind": "cascade", "label": ptitle, "items": panel_entries})
                sec_menus.append({"kind": "cascade", "label": group_name, "items": page_menus})
            items.append({"kind": "cascade", "label": t("shell.view_menu.open_in_window"), "items": sec_menus})

        # Active detached & duplicated windows manager (shown only when >=1 floating panel is open)
        open_detached = self.detached_list()
        open_dups = list(self._duplicate_handles.items())
        total_open = len(open_detached) + len(open_dups)
        if total_open:
            win_items: list[dict] = []
            for desc in open_detached:
                win_items.append({
                    "kind": "cascade",
                    "label": f"{desc.page_title} — {desc.title}",
                    "items": [
                        {"kind": "command", "label": t("shell.view_menu.bring_to_front"),
                         "action": ("focus_detached", desc.page_id, desc.panel_id)},
                        {"kind": "command", "label": t("shell.view_menu.redock_window"),
                         "action": ("redock_panel", desc.page_id, desc.panel_id)},
                    ],
                })
            for dup_id, (_desc, label, _handle) in open_dups:
                win_items.append({
                    "kind": "cascade",
                    "label": label,
                    "items": [
                        {"kind": "command", "label": t("shell.view_menu.bring_to_front"),
                         "action": ("focus_duplicate", dup_id)},
                        {"kind": "command", "label": t("shell.view_menu.close_window"),
                         "action": ("close_duplicate", dup_id)},
                    ],
                })
            win_items.append({"kind": "sep"})
            win_items.append({
                "kind": "command",
                "label": t("shell.view_menu.redock_all"),
                "action": ("redock_all",),
            })
            items.append({
                "kind": "cascade",
                "label": t("shell.view_menu.detached_windows", count=total_open),
                "items": win_items,
            })

        # Page & workspace utilities
        items.extend([
            {"kind": "sep"},
            {"kind": "command", "label": t("shell.view_menu.refresh_page"), "shortcut": "F5", "action": ("refresh_page",)},
            {"kind": "command", "label": t("shell.view_menu.console"), "shortcut": "Ctrl+Shift+c", "action": ("console",)},
            {"kind": "command", "label": t("shell.view_menu.server_failures"), "action": ("server_failures",)},
            {"kind": "sep"},
            {"kind": "command", "label": t("shell.view_menu.toggle_theme"), "shortcut": "Ctrl+t", "action": ("toggle_theme",)},
        ])
        return items
