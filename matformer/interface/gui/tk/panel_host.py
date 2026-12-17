"""Domain-agnostic Layer-3 panel hosts, live sectioned forms, and dynamic menu buttons.

Zero Matformer concepts: any desktop application can compose `LiveFormPanel`, `TabbedPanelHost`,
and `DynamicMenuButton` directly from declarative specs.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from matformer.interface.gui.core import i18n
from matformer.interface.gui.core.page import DeclarativePage, HANDLERS
from matformer.interface.gui.core.plugin_panels import visible_slot_panels
from matformer.interface.gui.tk import theme
from matformer.interface.gui.tk.widgets import CollapsibleSection, Form, ScrollBox, WrapFrame


class LiveFormPanel(ttk.Frame):
    """Generic scrollable sectioned Form with optional Auto-apply, Advanced toggle, Apply & Reload."""

    def __init__(self, app, parent, node, page):
        super().__init__(parent)
        self.app, self.page, self.node = app, page, node
        self.form = None
        self._forms = []
        self._sections = {}
        self._all_fields = []
        self._pending_jobs = {}
        self._fields_source = node.get("fields_source", "fields")
        self._apply_handler = node.get("apply_handler", "apply_params")
        self._change_rpc = node.get("change_rpc", "")
        self._refresh_on = set(node.get("refresh_on") or ())
        self._section_aliases = {k.lower(): v for k, v in (node.get("section_aliases") or {}).items()}
        self._group_fields = set(node.get("group_fields") or ())
        self._group_title = node.get("group_title", "")
        self._empty_text = node.get("empty", i18n.t("common.no_data"))
        self.auto_apply = tk.BooleanVar(value=bool(node.get("auto_apply_default", True)))
        self.show_all = tk.BooleanVar(value=False)

        hdr = WrapFrame(self, padx=4, pady=2)
        hdr.pack(fill="x", pady=(0, 3))
        if node.get("show_auto_apply", True):
            ttk.Checkbutton(hdr, text=node.get("auto_apply_label", i18n.t("task.auto_apply")),
                            variable=self.auto_apply)
        if node.get("show_advanced", True):
            ttk.Checkbutton(hdr, text=node.get("advanced_label", i18n.t("task.advanced")),
                            variable=self.show_all, command=self._rebuild)
        ttk.Button(hdr, text=node.get("apply_label", i18n.t("common.apply")),
                   command=lambda: page.run([{"handler": self._apply_handler}], {}))
        ttk.Button(hdr, text=node.get("reload_label", i18n.t("common.reload")),
                   style="Ghost.TButton",
                   command=lambda: page.fetch([self._fields_source]))
        hdr.relayout()

        self.scroll = ScrollBox(app, self, width=int(node.get("width", 260)))
        self.scroll.pack(fill="both", expand=True, pady=(0, 3))
        vid = node.get("id") or f"live_form_{id(self)}"
        page.refs[vid] = self
        page.getters[vid] = self.values

    def refresh(self):
        payload = self.page.data.get(self._fields_source)
        if payload is None or isinstance(payload, tuple):
            return
        fields = payload.get("fields") if isinstance(payload, dict) else payload
        self._all_fields = list(fields or [])
        sync_target = self.node.get("sync_target")
        if sync_target:
            target = self.page.refs.get(sync_target)
            if target is not None and hasattr(target, "sync_fields"):
                target.sync_fields(self._all_fields)
        self._rebuild()

    def _clean_section(self, raw: str) -> str:
        key = str(raw or "").strip().lower()
        if not key:
            return ""
        return self._section_aliases.get(key, str(raw).strip())

    def _grouped_fields(self):
        if not self._all_fields:
            return [], []
        basic_live, adv_live, non_live = [], [], []
        for f in self._all_fields:
            item = dict(f)
            if not item.get("live", True):
                non_live.append(item)
            elif item.get("advanced", False):
                adv_live.append(item)
            else:
                basic_live.append(item)
        if not self.show_all.get():
            active_basic = basic_live if basic_live else [dict(f) for f in self._all_fields if f.get("live", True)]
            adv_live, non_live = [], []
        else:
            active_basic = basic_live

        core, named_sections, expanded_map = [], {}, {}
        for item in active_basic:
            sec = self._clean_section(item.pop("section", ""))
            if self._group_title and (item.get("name") in self._group_fields or sec == self._group_title):
                named_sections.setdefault(self._group_title, []).append(item)
                expanded_map.setdefault(self._group_title, True)
            elif sec:
                named_sections.setdefault(sec, []).append(item)
                expanded_map.setdefault(sec, True)
            else:
                core.append(item)

        adv_rest = []
        for item in adv_live:
            sec = self._clean_section(item.pop("section", ""))
            if sec:
                named_sections.setdefault(sec, []).append(item)
                expanded_map.setdefault(sec, False)
            else:
                adv_rest.append(item)
        if adv_rest:
            named_sections["Advanced"] = adv_rest
            expanded_map["Advanced"] = False
        if non_live:
            for item in non_live:
                item.pop("section", None)
            named_sections[self.node.get("non_live_title", "Batch only")] = non_live
            expanded_map[self.node.get("non_live_title", "Batch only")] = False

        sections = [(t, items, expanded_map.get(t, False)) for t, items in named_sections.items() if items]
        return core, sections

    def _visible_fields(self):
        core, sections = self._grouped_fields()
        out = [dict(f) for f in core]
        for title, items, _ in sections:
            for idx, item in enumerate(items):
                c = dict(item)
                if idx == 0:
                    c["section"] = title
                out.append(c)
        return out

    def _rebuild(self):
        for child in self.scroll.inner.winfo_children():
            child.destroy()
        self._forms, self._sections = [], {}
        core, sections = self._grouped_fields()
        if not core and not sections:
            ttk.Label(self.scroll.inner, text=self._empty_text, style="Muted.TLabel").pack(
                anchor="w", padx=4, pady=6)
            self.form = None
            return
        if core:
            f_core = Form(self.app, self.scroll.inner, core,
                          on_field_change=self._on_field_change, label_minsize=118)
            f_core.pack(fill="x", anchor="n", padx=2, pady=(2, 2))
            self._forms.append(f_core)
        for title, items, expanded in sections:
            sec = CollapsibleSection(self.app, self.scroll.inner, title, expanded=expanded)
            sec.pack(fill="x", anchor="n", padx=2, pady=(2, 0))
            f_sec = Form(self.app, sec.body, items,
                         on_field_change=self._on_field_change, label_minsize=118)
            f_sec.pack(fill="x", anchor="n")
            self._forms.append(f_sec)
            self._sections[title] = sec
        self.form = self._forms[0] if self._forms else None
        try:
            self.scroll.update_idletasks()
            self.scroll._region()
        except tk.TclError:
            pass

    def _on_field_change(self, name, value):
        if not self.auto_apply.get() or not self._change_rpc:
            return
        old = self._pending_jobs.pop(name, None)
        if old is not None:
            try:
                self.after_cancel(old)
            except tk.TclError:
                pass
        self._pending_jobs[name] = self.after(120, lambda n=name, v=value: self._send_one(n, v))

    on_field_change = _on_field_change

    def _send_one(self, name, value):
        self._pending_jobs.pop(name, None)

        def _done(res):
            if isinstance(res, tuple):
                self.app.toast(str(res[1]), error=True)
                return
            self.app.toast(f"{name} = {value}")
            if name in self._refresh_on:
                self.page.fetch([self._fields_source])

        self.app.server.call(self._change_rpc, {"path": name, "value": value}, _done)

    def values(self):
        out = {}
        for form in self._forms:
            out.update(form.values())
        return out


class TabbedPanelHost(ttk.Frame):
    """Generic tabbed container hosting optional declarative static tabs plus RPC-supplied panels."""

    def __init__(self, app, parent, node, page):
        super().__init__(parent)
        self.app, self.page, self.node = app, page, node
        self.slot = node.get("slot", "all")
        self.rpc = node.get("rpc", "")
        self.show_all = bool(node.get("show_all", False))
        self._menu_label = str(node.get("menu_label") or i18n.t("task.panels"))
        self._empty_label = str(node.get("empty_label") or "No panels available")
        self._refresh_label = str(node.get("refresh_label") or i18n.t("common.refresh"))
        self._show_refresh_btn = bool(node.get("show_refresh_btn", not bool(node.get("static_tabs"))))
        self._panels_meta = []
        self._pinned = set()
        self._hidden = set()
        self._dynamic_tabs = {}
        self._static_tabs = []
        self._sync_in_flight = False
        self._sync_queued = False

        strip = ttk.Frame(self)
        strip.pack(side="top", fill="x", pady=(0, 3))
        self._status_lbl = ttk.Label(strip, text="", style="Muted.TLabel")
        self._status_lbl.pack(side="left", padx=(4, 0))
        if self._show_refresh_btn:
            ttk.Button(strip, text=self._refresh_label, style="Ghost.TButton",
                       command=self.sync_panels).pack(side="right", padx=(4, 0))
        self._panels_btn = ttk.Menubutton(strip, text=self._menu_label, style="Ghost.TButton")
        self._panels_menu = tk.Menu(self._panels_btn, tearoff=0, **theme.menu_colors(app.palette()))
        self._panels_btn["menu"] = self._panels_menu
        self._panels_btn.pack(side="right")
        self._panels_btn.bind("<Button-1>", lambda _e: self._rebuild_menu(), add="+")

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True)

        for tab_spec in node.get("static_tabs") or []:
            frame = ttk.Frame(self.notebook)
            page.build(frame, tab_spec.get("children") or [])
            self.notebook.add(frame, text=tab_spec.get("tab", ""))
            self._static_tabs.append({"frame": frame, "spec": tab_spec})

        self._empty_frame = ttk.Frame(self.notebook)
        ttk.Label(self._empty_frame, text=self._empty_label, style="Muted.TLabel").pack(
            padx=16, pady=24, anchor="center")
        self._empty_shown = False

        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)
        if not self._static_tabs:
            self._show_empty(True)
        self._rebuild_menu()
        app.register_paintable(self)

        vid = node.get("id") or f"panel_slot_{id(self)}"
        page.refs[vid] = self
        if not self._static_tabs:
            self.after(20, self.sync_panels)

    def _show_empty(self, show: bool):
        if self._static_tabs:
            return
        if show and not self._empty_shown:
            try:
                self.notebook.add(self._empty_frame, text="—")
                self._empty_shown = True
            except tk.TclError:
                pass
        elif not show and self._empty_shown:
            try:
                self.notebook.forget(self._empty_frame)
                self._empty_shown = False
            except tk.TclError:
                pass

    def repaint(self, p):
        try:
            if self._panels_menu.winfo_exists():
                self._panels_menu.configure(**theme.menu_colors(p))
        except tk.TclError:
            pass

    def _rebuild_menu(self):
        try:
            if not self._panels_menu.winfo_exists():
                return
        except tk.TclError:
            return
        self._panels_menu.delete(0, "end")
        if not self._panels_meta:
            self._panels_menu.add_command(label=self._empty_label, state="disabled")
        else:
            for panel in self._panels_meta:
                pid = panel["id"]
                title = panel.get("title") or pid
                is_open = pid in self._dynamic_tabs
                mounted = bool(panel.get("mounted"))
                if panel.get("error") or not panel.get("spec"):
                    self._panels_menu.add_command(label=f"   {title} (error)", state="disabled")
                    continue
                mark = "✓ " if is_open else "   "
                suffix = " (active)" if mounted else ""
                self._panels_menu.add_command(
                    label=f"{mark}{title}{suffix}",
                    command=lambda p=pid: self.toggle_panel(p),
                )
        self._panels_menu.add_separator()
        self._panels_menu.add_command(label=self._refresh_label, command=self.sync_panels)

    def toggle_panel(self, panel_id: str):
        if panel_id in self._dynamic_tabs:
            self._pinned.discard(panel_id)
            self._hidden.add(panel_id)
            opening = False
        else:
            self._hidden.discard(panel_id)
            self._pinned.add(panel_id)
            opening = True
        self._apply_panels(self._panels_meta)
        if opening and panel_id in self._dynamic_tabs:
            try:
                self.notebook.select(self._dynamic_tabs[panel_id]["frame"])
            except tk.TclError:
                pass

    def open_panel(self, panel_id: str):
        self._hidden.discard(panel_id)
        self._pinned.add(panel_id)
        if panel_id in self._dynamic_tabs:
            try:
                self.notebook.select(self._dynamic_tabs[panel_id]["frame"])
                self._refresh_panel_page(self._dynamic_tabs[panel_id]["page"])
            except tk.TclError:
                pass
            return
        if self._panels_meta:
            self._apply_panels(self._panels_meta)
            if panel_id in self._dynamic_tabs:
                try:
                    self.notebook.select(self._dynamic_tabs[panel_id]["frame"])
                except tk.TclError:
                    pass
                return
        self.sync_panels(select_id=panel_id)

    def sync_panels(self, select_id: str = None):
        if not self.rpc:
            return
        try:
            if not self.winfo_exists():
                return
        except tk.TclError:
            return
        if self._sync_in_flight:
            self._sync_queued = True
            return
        self._sync_in_flight = True

        def _got(payload):
            self._sync_in_flight = False
            if self._sync_queued:
                self._sync_queued = False
                try:
                    if self.winfo_exists():
                        self.after(50, self.sync_panels)
                except tk.TclError:
                    pass
            try:
                if not self.winfo_exists():
                    return
            except tk.TclError:
                return
            if isinstance(payload, tuple) or not isinstance(payload, dict):
                return
            self._apply_panels(payload.get("panels") or [])
            if select_id and select_id in self._dynamic_tabs:
                try:
                    self.notebook.select(self._dynamic_tabs[select_id]["frame"])
                except tk.TclError:
                    pass

        try:
            self.app.server.call(self.rpc, {"slot": self.slot}, _got)
        except Exception:
            self._sync_in_flight = False

    def _apply_panels(self, panels):
        self._panels_meta = list(panels or [])
        if self.show_all:
            visible = [p for p in self._panels_meta if p.get("spec") and p["id"] not in self._hidden]
        else:
            visible = visible_slot_panels(self._panels_meta, pinned=self._pinned, hidden=self._hidden)
        wanted_by_id = {panel["id"]: panel for panel in visible}

        for pid in list(self._dynamic_tabs):
            if pid not in wanted_by_id:
                entry = self._dynamic_tabs.pop(pid)
                for op in (lambda: self.notebook.forget(entry["frame"]), entry["frame"].destroy):
                    try:
                        op()
                    except tk.TclError:
                        pass

        for panel in visible:
            pid = panel["id"]
            if pid in self._dynamic_tabs:
                self._dynamic_tabs[pid]["meta"] = panel
                try:
                    self.notebook.tab(self._dynamic_tabs[pid]["frame"], text=panel["title"])
                except tk.TclError:
                    pass
                continue
            tab_frame = ttk.Frame(self.notebook)
            try:
                panel_page = DeclarativePage(self.app, self.app.renderer, tab_frame, panel["spec"])
                panel_page.view.pack(fill="both", expand=True)
                self.notebook.add(tab_frame, text=panel["title"])
                self._dynamic_tabs[pid] = {"frame": tab_frame, "page": panel_page, "meta": panel}
                panel_page.activated()
            except Exception as exc:
                try:
                    tab_frame.destroy()
                except tk.TclError:
                    pass
                if hasattr(self.app, "log"):
                    self.app.log("GUI", f"panel '{pid}' failed: {exc}")

        self._show_empty(not self._dynamic_tabs)
        n_dyn = len(self._dynamic_tabs)
        n_avail = len([p for p in self._panels_meta if p.get("spec")])
        try:
            if self._static_tabs:
                self._status_lbl.configure(
                    text=f"{n_dyn} panel{'s' if n_dyn != 1 else ''}" if n_dyn else "")
            else:
                self._status_lbl.configure(
                    text=f"{n_dyn} open / {n_avail} registered" if n_avail else "")
        except tk.TclError:
            pass
        self._rebuild_menu()

    def _on_tab_changed(self, _event=None):
        try:
            selected = str(self.notebook.select())
        except tk.TclError:
            return
        for entry in self._static_tabs:
            if str(entry["frame"]) == selected:
                on_sel = entry["spec"].get("on_select")
                if on_sel:
                    self.page.run(on_sel, {})
                return
        for entry in self._dynamic_tabs.values():
            if str(entry["frame"]) == selected:
                self._refresh_panel_page(entry["page"])
                break

    @staticmethod
    def _refresh_panel_page(panel_page):
        on_open = (panel_page.spec.get("page") or {}).get("on_open")
        panel_page.fetch(on_open or None)

    def on_feed_done(self):
        if not self._dynamic_tabs:
            return
        try:
            selected = str(self.notebook.select())
        except tk.TclError:
            selected = ""
        for entry in list(self._dynamic_tabs.values()):
            if str(entry["frame"]) == selected or bool(entry["meta"].get("refresh_on_feed")):
                self._refresh_panel_page(entry["page"])

    def refresh(self):
        self.sync_panels()

    def activated(self):
        self.sync_panels()

    def server_changed(self):
        self.sync_panels()
        for entry in list(self._dynamic_tabs.values()):
            entry["page"].server_changed()

    def on_event(self, server, name, data):
        for entry in list(self._dynamic_tabs.values()):
            entry["page"].on_event(server, name, data)


def build_dynamic_menu(app, parent, node, page):
    """Generic Menubutton populated lazily by a Layer-2 provider handler returning item dicts."""
    button = ttk.Menubutton(parent, text=node.get("text", "Menu"),
                            style=node.get("style", "Ghost.TButton"))
    menu = tk.Menu(button, tearoff=0, **theme.menu_colors(app.palette()))
    button["menu"] = menu
    provider_name = node.get("provider") or node.get("handler")

    def _populate(spec: dict):
        try:
            if not menu.winfo_exists():
                return
        except tk.TclError:
            return
        menu.delete(0, "end")
        if "enabled" in spec:
            button.configure(state="normal" if spec["enabled"] else "disabled")
        for item in spec.get("items") or []:
            if item.get("sep"):
                menu.add_separator()
            elif item.get("kind") == "check":
                var_name = item.get("var")
                if var_name:
                    var = page.vars.setdefault(var_name, tk.BooleanVar(value=bool(item.get("checked", False))))
                    if not isinstance(var, tk.Variable):
                        tk_var = tk.BooleanVar(value=bool(var.get()))
                        tk_var.trace_add("write", lambda *_, v=var, tv=tk_var: v.set(bool(tv.get())))
                        var = tk_var
                else:
                    var = tk.BooleanVar(value=bool(item.get("checked", False)))
                cb = item.get("command")
                menu.add_checkbutton(
                    label=item.get("label", ""),
                    variable=var,
                    command=(lambda f=cb, v=var: f(bool(v.get()))) if callable(cb) else None,
                )
            else:
                cb = item.get("command")
                menu.add_command(
                    label=item.get("label", ""),
                    state="disabled" if item.get("disabled") else "normal",
                    command=cb if callable(cb) else None,
                )

    def _open(_event=None):
        fn = HANDLERS.get(provider_name)
        if fn is not None:
            fn(app, page, {"node": node, "populate": _populate})

    button.bind("<Button-1>", _open)
    if node.get("id"):
        page.refs[node["id"]] = button
    return button
