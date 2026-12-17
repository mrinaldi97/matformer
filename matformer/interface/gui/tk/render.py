"""The Tk backend: every widget the page language can name, and nothing about dataflow.

The runtime (``matformer.interface.gui.core``) calls ``create`` for each node and ``place`` for each result.
A web or curses backend would implement the same two methods and reuse the same TOML.
"""
import copy
import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from matformer.interface.gui.core import expr, i18n
from matformer.interface.gui.core.page import DeclarativePage, PageHost
from matformer.interface.gui.core.panel_manager import panel_id_for, panel_title_for
from matformer.interface.gui.core.render import Renderer, Var
from matformer.interface.gui.core.wizard import WizardSession, split as wizard_split
from matformer.interface.gui.tk import components, panels, theme, widgets
from matformer.interface.gui.tk.explorer import pick
from matformer.interface.gui.tk.widgets import Form
from matformer.interface.gui.tk.widgets import (Console, DualList, Page, ScrollBox, SearchableCombobox,
                                      TableList, fit_dialog, popup, show_payload, tip)


class TkRenderer(Renderer):
    def __init__(self, app):
        self.app = app

    # ── construction ───────────────────────────────────────────────────────────
    def create(self, node, page, parent, siblings=None):
        if node.get("when") and not expr.test(node["when"], page.context()):
            return None
        kind = node.get("type")
        build = BUILDERS.get(kind)
        if build is None:
            page.app.toast(f"{page.page_id}: no component named '{kind}'", error=True)
            page.app.log("DSL", f"unknown component '{kind}' on page {page.page_id}")
            return None
        return build(self, page, parent, node, siblings or [])

    def place(self, widget, node):
        _place(widget, node)

    # ── page shell ─────────────────────────────────────────────────────────────
    def make_page(self, page, parent, spec):
        if spec.get("embedded"):
            frame = ttk.Frame(parent, padding=(6, 4))
            frame.actions = ttk.Frame(frame)
            if spec.get("actions"):
                frame.actions.pack(side="top", fill="x", pady=(0, 4))
            frame.body = frame
            frame.set_subtitle = lambda *_args: None
            frame.set_server = lambda *_args: None
            return frame
        view = Page(self.app, parent, spec.get("title", ""), spec.get("subtitle", ""))
        if spec.get("chrome") is False:
            view.hide_header()
        return view

    def show_page(self, page):
        page.view.place(relx=0, rely=0, relwidth=1, relheight=1)

    def hide_page(self, page):
        page.view.place_forget()

    def set_page_server(self, page, name):
        page.set_server(name)

    # ── panel docking & detachment ─────────────────────────────────────────────
    def set_panel_visible(self, page, panel_id: str, visible: bool) -> bool:
        slots = getattr(page, "_panel_slots", None) or {}
        slot = slots.get(panel_id)
        if not slot:
            return False
        kind = slot["kind"]
        widget = slot["widget"]
        container = slot["container"]
        try:
            if kind == "paned":
                panes = list(container.panes())
                wname = str(widget)
                if not visible:
                    if wname in panes:
                        if len(panes) <= 1:
                            return False
                        container.forget(widget)
                    return True
                if wname not in panes:
                    siblings = slot.get("siblings") or []
                    pos = sum(1 for s in siblings[:slot["index"]] if str(s) in panes)
                    weight = slot.get("weight", 1)
                    if pos < len(panes):
                        container.insert(pos, widget, weight=weight)
                    else:
                        container.add(widget, weight=weight)
                return True
            if kind == "tabs":
                if not visible:
                    vis = [t for t in container.tabs() if container.tab(t, "state") == "normal"]
                    if str(widget) in vis:
                        if len(vis) <= 1:
                            return False
                        container.hide(widget)
                    return True
                container.add(widget, text=slot.get("text", ""))
                return True
            if kind == "pack":
                if not visible:
                    widget.pack_forget()
                else:
                    _place(widget, slot["node"])
                return True
        except tk.TclError:
            return False
        return False

    def open_detached_panel(self, app, parent_page, spec, *, title: str, size=None,
                            mode: str = "detach", on_redock=None, on_close=None):
        return DetachedPanelWindow(
            app, parent_page, spec, title=title, size=size,
            mode=mode, on_redock=on_redock, on_close=on_close,
        )

    def focus_detached_panel(self, handle) -> bool:
        return bool(handle and handle.focus())

    def close_detached_panel(self, handle):
        if handle is not None:
            handle.close()

    # ── scheduling ─────────────────────────────────────────────────────────────
    def schedule(self, widget, ms, fn):
        return widget.after(ms, fn)

    def cancel(self, widget, handle):
        try:
            widget.after_cancel(handle)
        except tk.TclError:
            pass

    def alive(self, widget):
        try:
            return bool(widget.winfo_exists() and widget.winfo_ismapped())
        except tk.TclError:
            return False

    # ── widget interaction ─────────────────────────────────────────────────────
    def set_enabled(self, widget, enabled):
        try:
            widget.configure(state="normal" if enabled else "disabled")
        except (tk.TclError, TypeError):
            pass

    def set_text(self, widget, text):
        try:
            widget.configure(text=text)
        except (tk.TclError, AttributeError):
            pass

    def insert_text(self, widget, text: str, focus: bool = True):
        text = str(text or "")
        inner = getattr(widget, "text", None) or getattr(widget, "entry", None) or widget
        if isinstance(inner, tk.Text):
            inner.insert("insert", text)
        elif hasattr(inner, "insert"):
            inner.insert("insert", text)
        if focus and hasattr(inner, "focus_set"):
            inner.focus_set()

    def set_value(self, widget, text):
        target = getattr(widget, "widget", widget)
        if isinstance(target, tk.Text):
            target.delete("1.0", "end")
            target.insert("1.0", str(text))
            return
        if isinstance(target, ttk.Combobox):
            target.set(str(text))
            return
        entry = target if isinstance(target, ttk.Entry) else None
        if entry is None:
            for child in getattr(target, "winfo_children", lambda: [])():
                if isinstance(child, ttk.Entry):
                    entry = child
                    break
        if entry is not None:
            entry.delete(0, "end")
            entry.insert(0, str(text))

    def loading(self, view, text):
        if isinstance(view, Bound) and isinstance(view.widget, TableList):
            view.rows = []
            view.widget.fill([], text)

    def console_put(self, view, line, tag=None):
        widget = getattr(view, "widget", view)
        if isinstance(widget, Console):
            widget.put(line, tag)

    def console_clear(self, view):
        widget = getattr(view, "widget", view)
        if isinstance(widget, Console):
            widget.clear()

    def console_set(self, view, text, tag=None):
        widget = getattr(view, "widget", view)
        if isinstance(widget, Console):
            widget.set_text(text, tag)

    def console_text(self, view):
        widget = getattr(view, "widget", view)
        if isinstance(widget, Console):
            widget.flush()
            return widget.text.get("1.0", "end")
        if isinstance(widget, tk.Text):
            return widget.get("1.0", "end-1c")
        return str(widget)

    def select_row(self, view, column, value):
        tree = getattr(view, "tree", None)
        if tree is None:
            return False
        for index, row in enumerate(getattr(view, "rows", [])):
            if row.get(column) == value:
                tree.selection_set(str(index))
                tree.see(str(index))
                return True
        return False

    def select_tab(self, view, index):
        if not isinstance(view, ttk.Notebook):
            return
        try:
            view.select(view.index("end") if index == "end" else int(index))
        except (tk.TclError, ValueError):
            pass

    def set_rows(self, view, rows, empty="Nothing to show."):
        if isinstance(view, Bound) and isinstance(view.widget, TableList):
            view.rows = list(rows or [])
            view.widget.fill(view.rows, empty)
        elif isinstance(view, TableList):
            view.fill(list(rows or []), empty)

    def selected_rows(self, view) -> list:
        target = getattr(view, "widget", view)
        if isinstance(target, TableList):
            return target.selected_rows()
        return []

    def set_options(self, view, values, auto=False):
        target = getattr(view, "widget", view)
        if isinstance(target, DualList):
            target.set_available(list(values or []))
        elif isinstance(target, ttk.Combobox):
            vals = list(values or [])
            target.configure(values=vals)
            if auto and vals and target.get() not in vals:
                target.set(vals[0])
        elif hasattr(target, "configure"):
            try:
                target.configure(values=list(values or []))
            except tk.TclError:
                pass

    def plot_bars(self, view, edges, counts, title=""):
        fn = getattr(view, "set_bars", None) or getattr(view, "bars", None)
        if callable(fn):
            fn(edges, counts, title)

    def plot_points(self, view, points, title=""):
        fn = getattr(view, "scatter", None)
        if callable(fn):
            fn(points, title)

    def plot_object(self, view, payload):
        fn = getattr(view, "set_plot", None)
        if callable(fn):
            fn(payload)

    def plot_overlay(self, view, name, points, color="#111111", append=False):
        fn = getattr(view, "add_overlay_points", None)
        if callable(fn):
            fn(name, points, color=color, append=append)

    def plot_trajectory(self, view, steps):
        fn = getattr(view, "set_trajectory", None)
        if callable(fn):
            fn(steps)

    def clear_value(self, widget):
        target = getattr(widget, "widget", widget)
        if isinstance(target, tk.Text):
            target.delete("1.0", "end")
        elif isinstance(target, (ttk.Entry, ttk.Combobox)):
            target.delete(0, "end")

    # ── dialogs, pickers, menus ────────────────────────────────────────────────
    def open_dialog(self, app, spec, ctx=None, on_done=None):
        return open_dialog(app, spec, ctx, on_done)

    def open_wizard(self, app, wizard_id, initial=None):
        return open_wizard(app, wizard_id, initial)

    def result_window(self, app, title, payload, *, exportable=True, copyable=True, columns=None, width=0.55, height=0.62):
        return _result_window(app, title, payload, exportable=exportable, copyable=copyable,
                              columns=columns, width=width, height=height)

    def properties_window(self, app, title, rows):
        data = list(rows or [])
        return _result_window(
            app, title or "Properties",
            {"__table__": True, "columns": ["property", "value"], "rows": data},
            exportable=False, copyable=False,
            width=560, height=min(480, max(240, 120 + len(data) * 26)),
        )

    def tree_table_window(self, app, title, nodes, columns=("Key", "Value"),
                          actions=None, subtitle="", empty="(empty)"):
        _tree_table_window(app, title, nodes, columns=columns, actions=actions,
                           subtitle=subtitle, empty=empty)

    def open_window(self, app, page, spec, ctx):
        return _window_view(app, page, spec, ctx)

    def confirm(self, app, message, parent):
        from tkinter import messagebox
        return messagebox.askyesno("Confirm", message, parent=parent)

    def confirm_save(self, app, message, parent):
        from tkinter import messagebox
        return messagebox.askyesnocancel("Unsaved changes", message, parent=parent)

    def show_error(self, app, title, message, detail=None):
        _error_dialog(app, title, message, detail)

    def show_warning(self, app, title, message):
        from tkinter import messagebox
        messagebox.showwarning(title, message, parent=app)

    def pick(self, app, parent, root, exts, server, title):
        return pick(app, parent, root, tuple(exts), server, title)

    def ask(self, app, title, question, parent):
        return simpledialog.askstring(title, question, parent=parent)

    def menu(self, app, page, items, event, context):
        _post_menu(app, page, items, event, context)

    def tip(self, widget, text):
        tip(widget, text)

    def export_ask(self, title, filename, formats):
        return filedialog.asksaveasfilename(
            title=title, initialfile=filename, filetypes=[*formats, ("All files", "*.*")])

    def import_ask(self, title, formats):
        return filedialog.askopenfilename(
            title=title, filetypes=[*formats, ("All files", "*.*")])

    def open_item_picker(self, app, parent=None, **kwargs):
        return widgets.ItemPickerDialog(app, parent=parent, **kwargs)

    def run_remote_commands(self, app, title, steps, on_finish=None):
        from matformer.interface.gui.core.app import run_command_steps
        return widgets.StreamingCommandDialog(
            app, app, title,
            runner=lambda on_step, on_line, cancel: run_command_steps(steps, on_step=on_step, on_line=on_line, cancel=cancel),
            on_finish=on_finish,
        )

    def action_dialog(self, app, title, body_text, actions=None):
        dlg = tk.Toplevel(app)
        dlg.title(title)
        dlg.transient(app)
        dlg.configure(bg=app.palette()["bg"])
        body = ttk.Frame(dlg, padding=12)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text=title, style="Head.TLabel").pack(anchor="w", pady=(0, 6))
        txt = tk.Text(body, height=8, width=64, wrap="word", font=("TkFixedFont", 9))
        theme.text_colors(txt, app.palette())
        txt.insert("1.0", str(body_text or ""))
        txt.configure(state="disabled")
        txt.pack(fill="both", expand=True, pady=(0, 8))
        btns = ttk.Frame(body)
        btns.pack(fill="x")
        for act in (actions or []):
            style = BUTTON_STYLES.get(act.get("variant"), "TButton")
            fn = act.get("command")
            side = "right" if act.get("right") else "left"
            ttk.Button(
                btns, text=str(act.get("label", "")), style=style,
                command=(lambda f=fn, d=dlg: f(d)) if callable(fn) else dlg.destroy,
            ).pack(side=side, padx=(0, 4) if side == "left" else (4, 0))
        ttk.Button(btns, text="Close", style="Ghost.TButton", command=dlg.destroy).pack(side="right")
        widgets.fit_dialog(dlg, 520, 260)

    def open_cluster_map(self, app, spec):
        from matformer.interface.gui.tk.cell_grid import BlockMapDialog
        return BlockMapDialog(app, spec)

    def open_paged_editor(self, app, spec):
        from matformer.interface.gui.tk.cell_grid import PagedTableMapEditor
        return PagedTableMapEditor(app, spec)

    def open_pattern_overrides(self, app, spec):
        from matformer.interface.gui.tk.workbook import PatternOverridesDialog
        return PatternOverridesDialog(app, spec)

    def open_spec_dialog(self, parent, title, fields, spec, on_save):
        return widgets.SpecDialog(parent, title, fields, spec, on_save)

    def open_columns_dialog(self, parent, available, current, on_save):
        return widgets.ColumnsDialog(parent, available, current, on_save)

    def open_view_menu(self, app, page, keys):
        from tkinter.simpledialog import askstring
        from matformer.interface.gui.core import services as svc
        menu = tk.Menu(page.view, tearoff=0, **theme.menu_colors(app.palette()))

        def _save():
            name = askstring("Save view", "Name:", parent=page.view)
            if name:
                svc.save_view_state(page, keys, name)

        def _load():
            options = svc.list_saved_views()
            if not options:
                return app.toast("no saved views yet")
            choice = askstring("Load view", f"saved views: {', '.join(options)}", parent=page.view)
            if choice:
                svc.load_view_state(page, keys, choice)

        menu.add_command(label="Save view…", command=_save)
        menu.add_command(label="Load view…", command=_load)
        menu.add_command(label="Reset view", command=lambda: svc.reset_view_state(page, keys))
        widgets.popup(menu, page.view.winfo_pointerx(), page.view.winfo_pointery())

    def detach_table(self, app, title, rows, on_select=None, on_reload=None):
        win = tk.Toplevel(app)
        win.title(title)
        win.configure(bg=app.palette()["bg"])
        top = ttk.Frame(win, padding=(8, 6))
        top.pack(fill="x")
        ttk.Label(top, text="Filter:").pack(side="left")
        fvar = tk.StringVar()
        ttk.Entry(top, textvariable=fvar).pack(side="left", fill="x", expand=True, padx=6)
        data = list(rows or [])
        tbl = widgets.TableList(app, win, on_select=on_select, height=18)
        tbl.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        def _apply(*_):
            needle = fvar.get().strip().lower()
            shown = data if not needle else [
                r for r in data if needle in " ".join(str(v).lower() for v in r.values())
            ]
            tbl.fill(shown, "no matching items")

        if callable(on_reload):
            def _do_reload():
                def _got(new_rows):
                    if win.winfo_exists():
                        data[:] = list(new_rows or [])
                        _apply()
                on_reload(_got)
            ttk.Button(top, text="Reload", style="Ghost.TButton", command=_do_reload).pack(side="right")
        fvar.trace_add("write", _apply)
        _apply()
        widgets.fit_dialog(win, 640, 440)

    def detach_plot(self, app, title, plot_widget, controls=None):
        if plot_widget is not None and hasattr(plot_widget, "open_detached"):
            return plot_widget.open_detached(title=title, controls=controls)
        return None


# ── generic style vocabulary -> the Tk theme ────────────────────────────────────────────────
BUTTON_STYLES = {"primary": "Accent.TButton", "ghost": "Ghost.TButton", "danger": "Danger.TButton"}
LABEL_STYLES = {"heading": "Head.TLabel", "title": "Title.TLabel", "subtitle": "Subtitle.TLabel",
                "muted": "Muted.TLabel", "faint": "Faint.TLabel", "warn": "Warn.TLabel"}


def _button_style(node):
    return BUTTON_STYLES.get(node.get("variant"), "")


def _label_style(node):
    if node["type"] == "head":
        return LABEL_STYLES["heading"]
    return LABEL_STYLES.get(node.get("tone") or node.get("role"), "")


# ── layout ───────────────────────────────────────────────────────────────────────────────────
def _place(widget, node):
    """The generic layout model -> Tk's pack. `layout` says side/stretch/grow/pad/align; no other
    backend has to use pack, it just has to honour the same intent."""
    p = node.get("layout")
    if p is None:
        return
    side = "right" if node.get("right") else p.get("side", "top")
    pad = p.get("pad", [0, 0])
    padx, pady = (pad[0], pad[1]) if isinstance(pad, (list, tuple)) else (pad, pad)
    anchor = {"start": "w", "end": "e", "center": "center"}.get(p.get("align"), p.get("align"))
    widget.pack(fill=p.get("stretch"), expand=bool(p.get("grow")), side=side,
                padx=padx, pady=pady, anchor=anchor)


# ── builders ─────────────────────────────────────────────────────────────────────────────────
def _resolve_slot_id(page, node):
    pid = node.get("_panel_id") or panel_id_for(node)
    slots = getattr(page, "_panel_slots", None) or {}
    if pid in slots:
        base, idx = pid, 2
        while f"{base}_{idx}" in slots:
            idx += 1
        pid = f"{base}_{idx}"
    return pid


def _register_panel_slot(page, node, slot, pid=None):
    if not (node.get("closable") or node.get("detachable")):
        return None
    if not hasattr(page, "_panel_slots"):
        page._panel_slots = {}
    pid = pid or _resolve_slot_id(page, node)
    page._panel_slots[pid] = slot
    return pid


def _build_panel_bar(parent, page, node, panel_id: str, *, show_title: bool = True):
    """Render an ultra-compact micro-bar with tiny close/detach/duplicate icons for a panel."""
    closable = bool(node.get("closable"))
    detachable = bool(node.get("detachable"))
    if not (closable or detachable) or node.get("panel_bar") is False:
        return None
    bar = ttk.Frame(parent)
    bar.pack(side="top", fill="x", padx=2, pady=(1, 0))
    if show_title:
        ttk.Label(bar, text=panel_title_for(node), style="Faint.TLabel").pack(side="left", padx=(2, 4))

    def _micro_btn(glyph: str, tooltip_text: str, cmd):
        lbl = tk.Label(
            bar, text=glyph, cursor="hand2", padx=4, pady=0,
            font=("TkDefaultFont", 8),
            bg=page.app.palette()["bg"], fg=page.app.palette()["muted"],
        )
        lbl.pack(side="right", padx=(1, 0))

        def _enter(_e, w=lbl):
            p = page.app.palette()
            w.configure(fg=p["accent"], bg=p["surface"])

        def _leave(_e, w=lbl):
            p = page.app.palette()
            w.configure(fg=p["muted"], bg=p["bg"])

        def _repaint(p, w=lbl):
            w.configure(bg=p["bg"], fg=p["muted"])

        lbl.bind("<Enter>", _enter)
        lbl.bind("<Leave>", _leave)
        lbl.bind("<Button-1>", lambda _e: cmd())
        lbl.repaint = _repaint
        page.app.register_paintable(lbl)
        tip(lbl, tooltip_text)

    if closable:
        _micro_btn(
            "✕", i18n.t("shell.view_menu.panel_tip_close"),
            lambda pid=panel_id: getattr(page.app, "panel_manager", None)
            and page.app.panel_manager.set_visible(page.page_id, pid, False),
        )
    if detachable:
        _micro_btn(
            "↗", i18n.t("shell.view_menu.panel_tip_detach"),
            lambda pid=panel_id: getattr(page.app, "panel_manager", None)
            and page.app.panel_manager.open_detached(page.page_id, pid, hide_docked=True),
        )
        _micro_btn(
            "⧉", i18n.t("shell.view_menu.panel_tip_duplicate"),
            lambda pid=panel_id: getattr(page.app, "panel_manager", None)
            and page.app.panel_manager.duplicate_panel(page.page_id, pid),
        )
    return bar


def _box(self, page, parent, node, _siblings):
    frame = ttk.Frame(parent)
    for child in node.get("children", []):
        holder = child
        if node["type"] == "row":
            holder = dict(child)
            layout = dict(holder.get("layout") or {})
            layout.setdefault("side", "right" if holder.get("right") else "left")
            holder["layout"] = layout
        made = page.build(frame, [holder])
        if made:
            _register_panel_slot(page, child, {
                "kind": "pack", "container": frame, "widget": made[0], "node": holder,
            })
    return frame


def _paned(self, page, parent, node, _siblings):
    orient = node.get("orient", "horizontal")
    pan = ttk.PanedWindow(parent, orient=orient)
    weights = []
    pane_widgets = []
    for child in node.get("children", []):
        has_panel_ctrl = bool(child.get("closable") or child.get("detachable"))
        if has_panel_ctrl and child.get("panel_bar") is not False:
            pid = _resolve_slot_id(page, child)
            wrapper = ttk.Frame(pan)
            _build_panel_bar(wrapper, page, child, pid, show_title=True)
            page.build(wrapper, [{**child, "layout": {"stretch": "both", "grow": True}}])
            widget = wrapper
        else:
            pid = None
            made = page.build(pan, [{**child, "layout": None}])
            if not made:
                continue
            widget = made[0]
        w = child.get("weight", 1)
        weights.append(max(1, int(w or 1)))
        idx = len(pane_widgets)
        pane_widgets.append(widget)
        pan.add(widget, weight=w)
        _register_panel_slot(page, child, {
            "kind": "paned", "container": pan, "widget": widget,
            "index": idx, "weight": w, "siblings": pane_widgets,
        }, pid=pid)
    ratio = node.get("sash_ratio")
    if ratio is not None and len(weights) >= 2:
        state = {"applied": False}

        def _apply_sash(_event=None):
            if state["applied"]:
                return
            try:
                size = pan.winfo_height() if orient == "vertical" else pan.winfo_width()
                if size < 120:
                    return
                pos = max(80, min(size - 120, int(size * float(ratio))))
                pan.sashpos(0, pos)
                state["applied"] = True
            except tk.TclError:
                pass

        pan.bind("<Configure>", _apply_sash, add="+")
        pan.bind("<Map>", lambda _e: pan.after(30, _apply_sash), add="+")
    return pan


def _tabs(self, page, parent, node, _siblings):
    nb = ttk.Notebook(parent)
    nb.dsl_nodes = []

    def changed(_event=None):
        try:
            index = nb.index(nb.select())
        except (ValueError, tk.TclError):
            return
        child = nb.dsl_nodes[index]
        page.active_tab = child
        page.run(child.get("shown"), {"tab": child.get("tab", "")})
        if child.get("fetch"):
            page.fetch(child["fetch"])

    nb.bind("<<NotebookTabChanged>>", changed)
    for child in node.get("children", []):
        holder = ttk.Frame(nb)
        pid = _resolve_slot_id(page, child) if (child.get("closable") or child.get("detachable")) else None
        if pid:
            _build_panel_bar(holder, page, child, pid, show_title=False)
        page.build(holder, [{**child, "layout": child.get("layout", {"stretch": "both", "grow": True})}])
        idx = len(nb.dsl_nodes)
        nb.add(holder, text=child.get("tab", ""))
        nb.dsl_nodes.append(child)
        _register_panel_slot(page, child, {
            "kind": "tabs", "container": nb, "widget": holder,
            "index": idx, "text": child.get("tab", ""),
        }, pid=pid)
    page.active_tab = node.get("children", [{}])[0]
    return nb


class DetachedPanelWindow:
    """Toolkit-pure floating window hosting one declarative panel slice from any page."""

    def __init__(self, app, parent_page, spec, *, title: str, size=None,
                 mode: str = "detach", on_redock=None, on_close=None):
        self.app = app
        self.parent_page = parent_page
        self.mode = mode
        self._on_close = on_close
        self._closed = False

        win = tk.Toplevel(app)
        self.win = win
        win.title(title)
        sw, sh = app.winfo_screenwidth(), app.winfo_screenheight()
        dw = int(size[0]) if size else min(960, int(sw * 0.72))
        dh = int(size[1]) if size else min(640, int(sh * 0.72))
        win.geometry(f"{dw}x{dh}")
        win.minsize(min(480, dw), min(320, dh))
        win.configure(bg=app.palette()["bg"])

        hdr = ttk.Frame(win, padding=(8, 4))
        hdr.pack(side="top", fill="x")
        ttk.Label(hdr, text=title, style="Head.TLabel").pack(side="left")
        if callable(on_redock):
            ttk.Button(
                hdr, text=i18n.t("shell.view_menu.redock_btn"), style="Ghost.TButton",
                command=on_redock,
            ).pack(side="right", padx=(4, 0))
        ttk.Button(
            hdr, text=i18n.t("common.refresh"), style="Ghost.TButton",
            command=self.refresh,
        ).pack(side="right")
        ttk.Separator(win, orient="horizontal").pack(side="top", fill="x")

        body = ttk.Frame(win)
        body.pack(side="top", fill="both", expand=True)
        self.page = DeclarativePage(app, app.renderer, body, spec, fallback_page=parent_page)
        if mode == "duplicate":
            # Independent data copy so changing address/method/filters here never overwrites the original,
            # while keeping fallback_page for read-only parent fields not cloned into this window.
            cloned_data = {}
            for k, v in (parent_page.data or {}).items():
                try:
                    cloned_data[k] = copy.deepcopy(v)
                except Exception:
                    cloned_data[k] = v.copy() if hasattr(v, "copy") else v
            self.page.data = cloned_data
        self.page.view.pack(fill="both", expand=True)
        self._sync_initial_controls()
        self._sync_initial_widgets(mirror=(mode == "detach"))
        self.page.paint()
        if getattr(app, "server", None) and app.server.up:
            on_open = list(spec.get("page", {}).get("on_open") or ())
            missing = [s for s in on_open if s not in self.page.data]
            if missing:
                self.page.fetch(missing)
            self.page._forward("activated")

        win.protocol("WM_DELETE_WINDOW", self._handle_close)
        win.bind("<Destroy>", self._handle_destroy, add="+")

    def _sync_initial_controls(self):
        """Copy current control values and dropdown options from parent_page into cloned controls."""
        src_refs = getattr(self.parent_page, "refs", None) or {}
        src_getters = getattr(self.parent_page, "getters", None) or {}
        for ref_id, dst in self.page.refs.items():
            src = src_refs.get(ref_id)
            if src is None:
                continue
            src_w = getattr(src, "widget", src)
            dst_w = getattr(dst, "widget", dst)
            if isinstance(src_w, ttk.Combobox) and isinstance(dst_w, ttk.Combobox):
                try:
                    vals = src_w.cget("values")
                    if vals:
                        dst_w.configure(values=vals)
                except tk.TclError:
                    pass
        for name, getter in src_getters.items():
            if name in self.page.getters or name in self.page.refs or name in self.page.vars:
                try:
                    val = getter()
                except Exception:
                    continue
                if val is not None:
                    if name in self.page.vars:
                        self.page.vars[name].set(val)
                    elif name in self.page.refs:
                        self.page.set_value(name, val)

    def _sync_initial_widgets(self, *, mirror: bool = True):
        src_refs = getattr(self.parent_page, "refs", None) or {}
        for ref_id, dst in self.page.refs.items():
            src = src_refs.get(ref_id)
            if src is None:
                continue
            dst_w = getattr(dst, "widget", dst)
            src_w = getattr(src, "widget", src)
            if hasattr(dst_w, "sync_from"):
                try:
                    dst_w.sync_from(src_w, mirror=mirror)
                except TypeError:
                    dst_w.sync_from(src_w)
                except Exception:
                    pass
                if isinstance(dst, Bound) and isinstance(src, Bound) and getattr(src, "rows", None):
                    dst.rows = list(src.rows)
            elif isinstance(dst, Bound) and isinstance(dst.widget, TableList) \
                    and isinstance(src, Bound) and getattr(src, "rows", None):
                dst.rows = list(src.rows)
                dst.widget.fill(dst.rows)

    def refresh(self):
        on_open = list(self.page.spec.get("page", {}).get("on_open") or ())
        if on_open:
            self.page.fetch(on_open)
        self.page.paint()

    def focus(self) -> bool:
        try:
            if not self.win.winfo_exists():
                return False
            self.win.deiconify()
            self.win.lift()
            self.win.focus_force()
            return True
        except tk.TclError:
            return False

    def _notify_closed(self):
        if self._closed:
            return
        self._closed = True
        if callable(self._on_close):
            cb = self._on_close
            self._on_close = None
            cb()

    def _handle_close(self):
        self._notify_closed()
        try:
            if self.win.winfo_exists():
                self.win.destroy()
        except tk.TclError:
            pass

    def _handle_destroy(self, event=None):
        if event is not None and event.widget is not self.win:
            return
        self._notify_closed()

    def close(self):
        self._handle_close()


def _label(self, page, parent, node, _siblings):
    style = _label_style(node)
    clickable = bool(node.get("do"))
    label = ttk.Label(parent, text=expr.resolve(node.get("text", ""), page.context()),
                      **({"style": style} if style else {}),
                      **({"wraplength": node["wraplength"]} if node.get("wraplength") else {}),
                      **({"cursor": "hand2"} if clickable else {}))
    if clickable:
        def _clicked(_event, steps=node["do"], n=node, lbl=label):
            try:
                if not str(lbl.cget("text") or "").strip():
                    return
            except tk.TclError:
                return
            page.run(steps, page.click_context(n))
        label.bind("<Button-1>", _clicked)
    if node.get("source"):
        page.refs[node.get("id") or f"label{id(label)}"] = LabelBound(page, node, label)
    elif node.get("text_var"):
        page.getters[node["id"]] = lambda: label.cget("text")
    return label


class LabelBound:
    def __init__(self, page, node, widget):
        self.page, self.node, self.widget = page, node, widget

    def refresh(self):
        self.widget.configure(text=expr.resolve(self.node.get("text", ""), self.page.context()))

    def selected(self):
        return None


def _button(self, page, parent, node, _siblings):
    steps = node.get("do", [])
    button = ttk.Button(parent, text=expr.resolve(node.get("text", ""), page.context()),
                        command=lambda: page.run(steps, page.click_context(node)),
                        **({"style": _button_style(node)} if _button_style(node) else {}),
                        **({"width": node["width"]} if node.get("width") else {}))
    if node.get("enable_if"):
        page.enablers.append((button, node["enable_if"], node.get("from_table")))
    return button


def _populate_menu(menu, app, page, items, ctx_fn, check_when: bool = False):
    """Recursively populate a Tk menu with commands, separators, and nested submenus (`items`)."""
    colors = theme.menu_colors(app.palette())
    pending_sep = False
    added_any = False
    for item in items or ():
        if item.get("sep"):
            if added_any:
                pending_sep = True
            continue
        ctx = ctx_fn() if callable(ctx_fn) else (ctx_fn or {})
        if check_when and not expr.test(item.get("when"), {**(ctx.get("row") or {}), **page.context()}):
            continue
        label = expr.resolve(item.get("label", ""), page.context(ctx) if check_when else page.context())
        sub_items = item.get("items")
        if sub_items:
            sub = tk.Menu(menu, tearoff=0, **colors)
            _populate_menu(sub, app, page, sub_items, ctx_fn, check_when=check_when)
            if sub.index("end") is not None:
                if pending_sep:
                    menu.add_separator()
                    pending_sep = False
                menu.add_cascade(label=label, menu=sub)
                added_any = True
            continue
        if pending_sep:
            menu.add_separator()
            pending_sep = False
        menu.add_command(
            label=label,
            command=lambda s=item.get("do", []), cf=ctx_fn: page.run(s, cf() if callable(cf) else (cf or {})),
        )
        added_any = True


def _menubutton(self, page, parent, node, _siblings):
    button = ttk.Menubutton(parent, text=expr.resolve(node.get("text", ""), page.context()),
                            **({"style": _button_style(node)} if _button_style(node) else {}))
    menu = tk.Menu(button, tearoff=0, **theme.menu_colors(page.app.palette()))
    _populate_menu(menu, page.app, page, node.get("items", []), lambda: page.click_context(node), check_when=False)
    button["menu"] = menu
    if node.get("enable_if"):
        page.enablers.append((button, node["enable_if"], node.get("from_table")))
    if node.get("refresh"):
        button.bind("<Button-1>", lambda e: page.run(node["refresh"], {}), add="+")
    return button


def _check(self, page, parent, node, _siblings):
    name = node.get("var", node.get("id", f"ck{id(node)}"))
    var = page.vars.setdefault(name, Var(bool(node.get("default", False))))
    tkvar = tk.BooleanVar(value=bool(var.get()))
    var.watch(lambda value: tkvar.set(bool(value)))
    box = ttk.Checkbutton(parent, text=expr.resolve(node.get("text", ""), page.context()),
                          variable=tkvar, command=lambda: var.set(tkvar.get()))
    page.getters[node.get("id", node.get("var"))] = var.get
    return box


def _entry(self, page, parent, node, _siblings):
    entry = ttk.Entry(parent, **({"width": node["width"]} if node.get("width") else {}))
    if node.get("default"):
        entry.insert(0, expr.resolve(node["default"], page.context()))
    name = node.get("id") or node.get("var")
    page.getters[name] = entry.get
    if node.get("keys") == "return":
        entry.bind("<Return>", lambda e: page.run(node.get("do", []), {}))
    if node.get("filter_on"):
        entry.bind("<KeyRelease>", lambda e: _repaint(page, node["filter_on"]))
    return entry


def _repaint(page, target):
    for name in ([target] if isinstance(target, str) else target):
        view = page.refs.get(name)
        if view is not None:
            view.refresh()


def _textarea(self, page, parent, node, _siblings):
    box = tk.Text(parent, width=node.get("width", 20), height=node.get("height", 3),
                  wrap=node.get("wrap", "word"), font=("TkFixedFont", 9), padx=8, pady=6)
    def _paint(p, w=box):
        try:
            if w.winfo_exists():
                w.configure(bg=p["surface"], fg=p["text"], insertbackground=p["text"],
                            selectbackground=p["accent_soft"], selectforeground=p["text"],
                            highlightthickness=1, highlightbackground=p["border"], bd=0)
        except tk.TclError:
            pass
    box.repaint = _paint
    page.app.register_paintable(box)
    _paint(page.app.palette())
    name = node.get("id") or node.get("var")
    page.getters[name] = lambda: box.get("1.0", "end-1c")
    page.refs[name] = box

    def clear(_event=None):
        box.delete("1.0", "end")
    page.clearers = getattr(page, "clearers", {})
    page.clearers[name] = clear
    for binding in node.get("keys") or []:
        box.bind(f"<{binding['key']}>",
                 lambda e, s=binding.get("do", []): page.run(s, {}) or "break")
    if node.get("escape"):
        box.bind("<Escape>", lambda e: page.run(node["escape"], {}))
    return box


def _pathentry(self, page, parent, node, _siblings):
    holder = ttk.Frame(parent)
    entry = ttk.Entry(holder, **({"width": node["width"]} if node.get("width") else {}))
    entry.pack(side="left", fill="x", expand=True)
    if node.get("default"):
        entry.insert(0, expr.resolve(node["default"], page.context()))
    page.getters[node.get("id") or node.get("var")] = entry.get

    def choose():
        chosen = pick(self.app, holder, node.get("root", ""), tuple(node.get("exts") or ()), None,
                      expr.resolve(node.get("title", "Choose a path"), page.context()))
        if chosen:
            entry.delete(0, "end")
            entry.insert(0, chosen)
            page.run(node.get("do", []), {"path": chosen})
    ttk.Button(holder, text="...", width=3, command=choose).pack(side="left", padx=(3, 0))
    return holder


def _combo(self, page, parent, node, _siblings):
    values = expr.resolve(node.get("values", []), page.context())
    widget = (SearchableCombobox if node.get("searchable") else ttk.Combobox)(
        parent, values=values,
        **({"width": node["width"]} if node.get("width") else {}),
        state="readonly" if node.get("readonly", True) else "normal")
    name = node.get("id") or node.get("var")
    if node.get("default") is not None:
        widget.set(expr.resolve(node["default"], page.context()))
    page.getters[name] = widget.get
    if node.get("values_source"):
        page.refs[name] = Bound(page, {"source": node["values_source"],
                                       "column": node.get("value_column", "name"),
                                       "auto": node.get("auto")}, widget)

    def chosen(_event=None):
        page.run(node.get("do", []), {"picked": widget.get()})
        if node.get("filter_on"):
            _repaint(page, node["filter_on"])
    widget.bind("<<ComboboxSelected>>", chosen)
    return widget


def _table(self, page, parent, node, _siblings):
    view_id = node.get("id") or f"table{id(node)}"
    table = TableList(self.app, parent, status_col=node.get("status_col"),
                      height=node.get("height", 12), multi=bool(node.get("multi")))
    columns = expr.resolve(node.get("columns"), page.context()) if node.get("columns") else None
    if columns:
        table.headings(columns)
    if node.get("rows") is not None:
        table.fill(expr.resolve(node["rows"], page.context()), node.get("empty", ""))
        return table
    table.fill([], expr.resolve(node.get("pending", node.get("empty", "")), page.context())
               or "Nothing to show.")
    bound = Bound(page, node, table)
    page.refs[view_id] = bound
    page.table_of = getattr(page, "table_of", None) or view_id

    def row_extra():
        return bound.row_context()
    if node.get("on_double"):
        table.tree.bind("<Double-1>", lambda e: page.run(node["on_double"], row_extra()))

    def chosen(_event):
        page.remember(view_id, bound.selected(), bound.selected_rows())
        if node.get("on_select"):
            page.run(node["on_select"], bound.row_context())
    if node.get("on_select") or node.get("tracks") or node.get("menu"):
        table.tree.bind("<<TreeviewSelect>>", chosen)
    if node.get("menu"):
        table.tree.bind("<Button-3>", lambda e: _row_menu(self.app, page, node, bound, e))
    if node.get("on_click"):
        click = node["on_click"]
        column = int(click.get("column", 0))

        def clicked(event, spec=click):
            if table.tree.identify_column(event.x) != f"#{column + 1}":
                return
            iid = table.tree.identify_row(event.y)
            if iid:
                table.tree.selection_set(iid)
                page.run(spec.get("do", []), bound.row_context())
        table.tree.bind("<Button-1>", clicked)
    return table


def _tree(self, page, parent, node, _siblings):
    holder = ttk.Frame(parent)
    tree = ttk.Treeview(holder, show="tree headings" if node.get("columns") else "tree",
                        selectmode="browse", height=node.get("height", 16),
                        columns=node.get("columns") or ())
    tree.heading("#0", text=node.get("key_heading", ""))
    for column in node.get("columns") or ():
        right = column in ("steps", "count", "variants")
        tree.heading(column, text=column.replace("_", " ").capitalize(),
                     anchor="e" if right else "w")
        tree.column(column, width=72 if right else 360, minwidth=50,
                    anchor="e" if right else "w", stretch=not right)
    tree.column("#0", width=node.get("width", 260), minwidth=140, anchor="w", stretch=False)
    bar = ttk.Scrollbar(holder, orient="vertical", command=tree.yview)
    xbar = ttk.Scrollbar(holder, orient="horizontal", command=tree.xview)
    tree.configure(yscrollcommand=bar.set, xscrollcommand=xbar.set)
    bar.pack(side="right", fill="y")
    xbar.pack(side="bottom", fill="x")
    tree.pack(side="left", fill="both", expand=True)
    bound = TreeBound(page, node, tree)
    page.refs[node.get("id") or f"tree{id(tree)}"] = bound

    def extra():
        return bound.row_context()
    if node.get("on_double"):
        def _dbl(_event):
            if not bound.selected():
                return
            page.run(node["on_double"], extra())
        tree.bind("<Double-1>", _dbl)
    if node.get("on_select"):
        def chosen(_event):
            page.remember(node.get("id", ""), bound.selected())
            page.run(node["on_select"], extra())
        tree.bind("<<TreeviewSelect>>", chosen)
    if node.get("menu"):
        tree.bind("<Button-3>", lambda e: _tree_menu(self.app, page, node, bound, e))
    return holder


def _console(self, page, parent, node, _siblings):
    box = Console(self.app, parent, editable=node.get("editable", False),
                  height=node.get("height", 0))
    if node.get("font") == "serif":
        box.text.configure(font=("Georgia", 11), spacing1=2, spacing2=3, spacing3=6)
    if node.get("rows"):
        box.text.configure(height=node["rows"])
    bound = Bound(page, node, box)
    page.refs[node.get("id") or f"console{id(box)}"] = bound
    if node.get("value"):
        box.put(expr.resolve(node["value"], page.context()), node.get("value_tag"))
    return box


def _fields(self, page, parent, node, _siblings):
    holder = ttk.Frame(parent)
    page.getters[node["id"]] = lambda: _form_values(page, node)
    page.refs[node["id"]] = FieldsWidget(page, node, holder)
    return holder


class FieldsWidget:
    def __init__(self, page, node, widget):
        self.page, self.node, self.widget = page, node, widget
        self.form = None

    def refresh(self):
        node = self.node
        if node.get("fields_source"):
            payload = self.page.data.get(node["fields_source"])
            if payload is None or isinstance(payload, tuple):
                return
            fields = payload.get("fields") if isinstance(payload, dict) else payload
        else:
            fields = node.get("fields", [])
        for child in self.widget.winfo_children():
            child.destroy()
        on_change = (lambda: self.page.run(node["do"], {})) if node.get("do") else None
        self.form = Form(self.page.app, self.widget, fields, on_change=on_change,
                         label_minsize=node.get("label_minsize", 150))
        self.form.pack(fill="x", expand=True)
        if node.get("load"):
            self.form.load(expr.resolve(node["load"], self.page.context()) or {})
        self.widget.update_idletasks()
        cur = getattr(self.widget, "master", None)
        while cur is not None:
            if isinstance(cur, ScrollBox):
                cur._region()
                break
            cur = getattr(cur, "master", None)

    def values(self):
        return self.form.values() if self.form else {}


def _form_values(page, node):
    widget = page.refs.get(node["id"] if isinstance(node, dict) else node)
    return widget.values() if isinstance(widget, FieldsWidget) else {}


def _scrollbox(self, page, parent, node, _siblings):
    box = ScrollBox(self.app, parent, width=node.get("width", 300))
    children = []
    for child in node.get("children", []):
        holder = dict(child)
        if holder.get("layout") is None:
            holder["layout"] = {"stretch": "x"}
        children.append(holder)
    page.build(box.inner, children)
    return box


def _labelframe(self, page, parent, node, _siblings):
    frame = ttk.LabelFrame(parent, text=expr.resolve(node.get("text", ""), page.context()))
    page.build(frame, node.get("children", []))
    return frame


def _separator(self, page, parent, _node, _siblings):
    return ttk.Separator(parent, orient="horizontal")


def _spacer(self, page, parent, _node, _siblings):
    return ttk.Frame(parent, height=1)


def _list(self, page, parent, node, _siblings):
    box = tk.Listbox(parent, height=node.get("height", 6), font=("TkFixedFont", 9),
                     selectmode=tk.EXTENDED if node.get("multi", False) else tk.BROWSE,
                     activestyle="none")
    bound = ListBound(page, node, box)
    page.refs[node.get("id") or f"list{id(box)}"] = bound
    if node.get("on_double"):
        box.bind("<Double-1>", lambda e: page.run(node["on_double"], bound.row_context()))
    if node.get("on_select"):
        box.bind("<<ListboxSelect>>", lambda e: page.run(node["on_select"], bound.row_context()))
    if node.get("menu"):
        box.bind("<Button-3>", lambda e: _list_menu(self.app, page, node, bound, e))
    return box


def _slider(self, page, parent, node, _siblings):
    scale = ttk.Scale(parent, from_=node.get("from", 0), to=node.get("to", 1),
                      length=node.get("length", 110))
    name = node.get("id") or node.get("var")
    scale.set(node.get("default", 0))
    page.getters[name] = lambda: float(scale.get())
    if node.get("do"):
        scale.bind("<ButtonRelease-1>", lambda e: page.run(node["do"], {}))
    return scale


def _spin(self, page, parent, node, _siblings):
    spin = ttk.Spinbox(parent, from_=node.get("from", 1), to=node.get("to", 4),
                       width=node.get("width", 3))
    name = node.get("id") or node.get("var")
    spin.set(node.get("default", 1))
    page.getters[name] = spin.get
    if node.get("do"):
        spin.configure(command=lambda: page.run(node["do"], {}))
    return spin


def _dual_list(self, page, parent, node, _siblings):
    box = DualList(self.app, parent, height=node.get("height", 8),
                   left_title=node.get("left_title", "Available"),
                   right_title=node.get("right_title", "Selected"),
                   on_change=(lambda: page.run(node["do"], {})) if node.get("do") else None)
    bound = Bound(page, node, box)
    view_id = node.get("id") or f"duallist{id(box)}"
    page.refs[view_id] = bound
    if node.get("id"):
        page.getters[node["id"]] = box.get_selected
    return box


def _tree_table(self, page, parent, node, _siblings):
    cols = tuple(node.get("columns") or ("Key", "Value"))
    widget = widgets.CollapsibleTreeTable(
        self.app, parent, columns=cols, height=node.get("height", 18),
        empty=node.get("empty", "(empty)"),
    )
    view_id = node.get("id") or f"treetable{id(widget)}"
    if node.get("source"):
        page.refs[view_id] = Bound(page, node, widget)
    else:
        page.refs[view_id] = widget
    return widget


def _action_hub(self, page, parent, node, _siblings):
    hub = widgets.ActionHub(self.app, parent, spec=node, on_action=lambda steps, ctx: page.run(steps, ctx))
    view_id = node.get("id") or f"hub{id(hub)}"
    if node.get("source"):
        page.refs[view_id] = Bound(page, node, hub)
    else:
        page.refs[view_id] = hub
    return hub


BUILDERS = {
    "box": _box, "row": _box, "paned": _paned, "tabs": _tabs,
    "head": _label, "label": _label, "button": _button, "menubutton": _menubutton,
    "check": _check, "entry": _entry, "textarea": _textarea, "pathentry": _pathentry,
    "combo": _combo, "table": _table, "tree": _tree, "tree_table": _tree_table,
    "console": _console, "fields": _fields,
    "scrollbox": _scrollbox, "labelframe": _labelframe, "separator": _separator,
    "spacer": _spacer, "slider": _slider, "spin": _spin, "list": _list, "dual_list": _dual_list,
    "action_hub": _action_hub,
}
def _component_builder(fn):
    def build(self, page, parent, node, _siblings):
        return fn(self.app, parent, node, page)
    return build


BUILDERS.update({name: _component_builder(fn) for name, fn in components.COMPONENTS.items()})


# ── bound views ────────────────────────────────────────────────────────────────
class ListBound:
    """A plain list bound to a source; one row per dict, one line per row."""

    def __init__(self, page, node, widget):
        self.page, self.node, self.widget = page, node, widget
        self.rows = []

    def payload_rows(self):
        payload = self.page.data.get(self.node.get("source"))
        return payload

    def refresh(self):
        rows = self.payload_rows()
        if rows is None:
            return
        self.rows = [row for row in (rows or []) if isinstance(row, dict)]
        column = self.node.get("column", "")
        self.widget.delete(0, "end")
        for row in self.rows:
            self.widget.insert("end", str(row.get(column, "")))

    def selected(self):
        selection = self.widget.curselection()
        return self.rows[selection[0]] if selection else None

    def row_context(self):
        row = self.selected() or {}
        index = self.rows.index(row) if row in self.rows else 0
        return {"row": row, "index": index, "server": row.get("server")}


class Bound:
    """A view wired to a source: one `show(rows)` per repaint, plus selection memory."""

    def __init__(self, page, node, widget, view_id=""):
        self.page, self.node, self.widget = page, node, widget
        self.view_id = view_id or node.get("id") or ""
        self.tree = getattr(widget, "tree", None)
        self.rows, self.key = [], node.get("key")

    def payload_rows(self):
        node = self.node
        payload = self.page.data.get(node.get("source"))
        if payload is None:
            return None
        if node.get("at") and isinstance(payload, dict):
            payload = payload.get(node["at"])
        if node.get("transform"):
            return expr.TRANSFORMS[node["transform"]](payload, node)
        return payload

    def refresh(self):
        node = dict(self.node)
        payload = self.payload_rows()
        if payload is None:
            return
        if node.get("filter_by") and isinstance(payload, list):
            needle = str(expr.resolve(node["filter_by"], self.page.context()) or "").lower()
            if needle:
                payload = [one for one in payload
                           if needle in " ".join(str(v).lower() for v in one.values())]
                if not payload:
                    node = {**node, "empty": node.get("empty_filtered", node.get("empty", ""))}
        if isinstance(payload, dict) and payload.get("__table__"):
            table = self.widget
            self.rows = payload.get("rows") or []
            if isinstance(table, ttk.Combobox):
                column = node.get("column") or node.get("value_column") or "name"
                values = [str(r.get(column, "")) for r in self.rows if isinstance(r, dict)]
                table.configure(values=values)
                if node.get("auto") and values and table.get() not in values:
                    table.set(values[0])
                return
            if isinstance(table, DualList):
                column = node.get("column") or node.get("value_column") or "name"
                values = [str(r.get(column, "")) for r in self.rows if isinstance(r, dict) and r.get(column) not in (None, "")]
                table.set_available(values)
                return
            columns = expr.resolve(node.get("columns"), self.page.context()) \
                or payload.get("columns") or list((self.rows[0] if self.rows else {}))
            if isinstance(table, TableList):
                table.headings(columns)
                table.fill(self.rows, node.get("empty", "Nothing to show."))
            else:
                show_payload(self.page.app, self.widget, payload)
            return
        rows = payload
        if isinstance(rows, (str, int, float)):
            text = expr.resolve(node.get("text", ""), self.page.context({"raw": rows})) or str(rows)
            if isinstance(self.widget, Console):
                shown = text or node.get("empty_line", "")
                self.widget.set_text(
                    shown.rstrip("\n") + "\n",
                    node.get("tag") if text else node.get("empty_tag", node.get("tag")))
            elif callable(getattr(self.widget, "show", None)):
                self.widget.show(text)
            else:
                self.widget.configure(text=text)
            return
        if isinstance(rows, list) and rows and not isinstance(rows[0], dict):
            rows = [{node.get("column", "item"): one} for one in rows]
        self.rows = [r for r in (rows or []) if isinstance(r, dict)]
        node = self.node
        if isinstance(self.widget, Console):
            rendered = "".join(
                expr.resolve(node.get("line", "{_}"), self.page.context({"row": row}))
                .replace("{_}", json.dumps(row, default=str)) + "\n"
                for row in self.rows
            )
            self.widget.set_text(rendered, node.get("tag"))
            return
        if isinstance(self.widget, DualList):
            column = node.get("column") or node.get("value_column") or "name"
            values = [str(r.get(column, "")) for r in self.rows if r.get(column) not in (None, "")]
            self.widget.set_available(values)
            return
        if isinstance(self.widget, ttk.Combobox):
            column = node.get("column", "name")
            values = [str(r.get(column, "")) for r in self.rows]
            self.widget.configure(values=values)
            if node.get("auto") and values and self.widget.get() not in values:
                self.widget.set(values[0])
            return
        if node.get("cells") and self.rows:
            self.rows = [dict(r, **{column: expr.resolve(template, self.page.context({"row": r}))
                                    for column, template in node["cells"].items()})
                         for r in self.rows]
        show = getattr(self.widget, "show", None)
        if callable(show) and not isinstance(self.widget, (TableList, Console)):
            show(payload)
            return
        if isinstance(self.widget, TableList):
            columns = expr.resolve(node.get("columns"), self.page.context()) \
                or (list(self.rows[0]) if self.rows else [])
            if columns and columns != self.widget.columns:
                self.widget.headings(columns)
            self.widget.fill(self.rows, node.get("empty", "Nothing to show."))
            self._restore()

    def _restore(self):
        for index, row in enumerate(self.rows):
            if self.key and row.get(self.key) == self.page._want_row:
                self.tree.selection_set(str(index))
                return

    def row_context(self):
        row = self.selected() or {}
        rows = self.selected_rows()
        self.page.rows_by_table[self.view_id] = row
        index = self.rows.index(row) if row in self.rows else 0
        return {"row": row, "rows": rows, "index": index, "server": row.get("server")}

    def selected(self):
        if isinstance(self.widget, TableList):
            return self.widget.selected()
        return None

    def selected_rows(self):
        if isinstance(self.widget, TableList):
            return self.widget.selected_rows()
        row = self.selected()
        return [row] if row else []

    def select_row(self, column, value):
        return self.page.renderer.select_row(self, column, value)

    def upsert(self, data, rule, server):
        row = dict(data)
        if rule.get("server_col"):
            row[rule["server_col"]] = server
        if not self.rows and not rule.get("allow_new"):
            return
        key = rule.get("key") or self.key
        for index, old in enumerate(self.rows):
            if key and old.get(key) == row.get(key):
                self.rows[index] = row
                self.widget.tree.item(str(index), values=self.widget._values(row),
                                      tags=self.widget._tags_of(row, index))
                return
        if rule.get("only") is not False:
            self.rows.append(row)
            self.widget.tree.insert("", "end", iid=str(len(self.rows) - 1),
                                    values=self.widget._values(row),
                                    tags=self.widget._tags_of(row, len(self.rows) - 1))


class TreeBound(Bound):
    def __init__(self, page, node, tree):
        super().__init__(page, node, tree)
        self.tree = tree
        self.by_iid = {}

    def refresh(self):
        node = self.node
        payload = self.payload_rows()
        if payload is None:
            return
        rows = [r for r in expr.rows_of(payload) if isinstance(r, dict)]
        if node.get("filter_by"):
            needle = str(expr.resolve(node["filter_by"], self.page.context()) or "").lower()
            if needle:
                rows = [r for r in rows
                        if needle in " ".join(str(v).lower() for v in r.values())]
        self.rows = rows
        self.by_iid = {}
        self.tree.delete(*self.tree.get_children())
        groups = {}
        group_by = node.get("group_by")
        group_open = bool(node.get("open_groups", True))
        from matformer.interface.gui.core.nav import parse_path_segments
        for row in rows:
            parent = ""
            if group_by:
                raw_group = row.get(group_by)
                segs = parse_path_segments(raw_group)
                prefix = []
                for seg in segs:
                    prefix.append(seg)
                    gkey = "/".join(prefix)
                    if gkey not in groups:
                        groups[gkey] = self.tree.insert(parent, "end", text=seg, open=group_open)
                    parent = groups[gkey]
            iid = self.tree.insert(
                parent, "end",
                text=expr.resolve(node.get("label", "{row.title ?? row.name ?? row.category}"),
                                  self.page.context({"row": row})),
                values=[row.get(c, "") for c in (node.get("columns") or ())])
            self.by_iid[iid] = row
            if node.get("child_label"):
                kid = self.tree.insert(iid, "end", open=True,
                                       text=expr.resolve(node["child_label"],
                                                         self.page.context({"row": row})))
                self.by_iid[kid] = row
        if not rows:
            empty = expr.resolve(node.get("empty", ""), self.page.context())
            if empty:
                self.by_iid[self.tree.insert("", "end", text=empty)] = {}

    def selected(self):
        selection = self.tree.selection()
        return self.by_iid.get(selection[0]) if selection else None

    def row_context(self):
        row = self.selected() or {}
        return {"row": row, "server": row.get("server")}


# ── context menus ──────────────────────────────────────────────────────────────
def _list_menu(app, page, node, bound, event):
    index = bound.widget.nearest(event.y)
    if index < 0 or index >= len(bound.rows):
        return
    bound.widget.selection_clear(0, "end")
    bound.widget.selection_set(index)
    _post_menu(app, page, node["menu"], event, {"row": bound.rows[index], "index": index})


def _tree_menu(app, page, node, bound, event):
    iid = bound.tree.identify_row(event.y)
    if iid:
        bound.tree.selection_set(iid)
    row = bound.selected()
    if row:
        _post_menu(app, page, node["menu"], event, {"row": row})


def _row_menu(app, page, node, bound, event):
    iid = bound.tree.identify_row(event.y)
    if iid and iid not in bound.tree.selection():
        bound.tree.selection_set(iid)
    row = bound.selected()
    rows = bound.selected_rows() if hasattr(bound, "selected_rows") else ([row] if row else [])
    if not row and rows:
        row = rows[0]
    if not row:
        return
    _post_menu(app, page, node["menu"], event, {"row": row, "rows": rows})


def _post_menu(app, page, items, event, context):
    menu = tk.Menu(app, tearoff=0, **theme.menu_colors(app.palette()))
    _populate_menu(menu, app, page, items, context, check_when=True)
    if menu.index("end") is not None:
        popup(menu, event.x_root, event.y_root)


# ── dialogs ────────────────────────────────────────────────────────────────────
def _window_view(app, page, spec, ctx):
    """A component tree in a window: the same build path as a page, so a dialog is declared in
    TOML and a backend only has to make a window."""
    top = tk.Toplevel(app)
    top.title(expr.resolve(spec.get("title", ""), page.context(ctx)))
    top.transient(app)
    frame = ttk.Frame(top)
    frame.pack(fill="both", expand=True, padx=8, pady=8)
    page.build(frame, spec.get("view", []))
    if spec.get("fetch"):
        page.fetch(spec["fetch"], ctx)
    ttk.Button(top, text=spec.get("close", "Close"), command=top.destroy).pack(
        anchor="e", padx=8, pady=6)
    top.bind("<Escape>", lambda e: top.destroy())
    fit_dialog(top, spec.get("min_width", 720), spec.get("min_height", 520))
    return top


def _payload_to_text(payload) -> str:
    if isinstance(payload, str):
        return payload
    if isinstance(payload, dict) and payload.get("__table__"):
        cols = payload.get("columns") or []
        lines = ["\t".join(str(c) for c in cols)]
        for r in payload.get("rows") or []:
            lines.append("\t".join(str(r.get(c, "")) for c in cols))
        return "\n".join(lines)
    return json.dumps(payload, indent=2, ensure_ascii=False, default=str)


def _result_window(app, title, payload, *, exportable=True, copyable=True, columns=None, width=0.55, height=0.62):
    top = tk.Toplevel(app)
    top.title(title or "Result")
    top.transient(app)
    top.configure(bg=app.palette()["bg"])
    foot = ttk.Frame(top)
    foot.pack(side="bottom", fill="x", padx=8, pady=6)
    body = ttk.Frame(top)
    body.pack(fill="both", expand=True, padx=6, pady=(6, 0))
    if columns and isinstance(payload, list):
        payload = {"__table__": True, "columns": list(columns), "rows": payload}
    show_payload(app, body, payload)

    if copyable:
        def _copy():
            try:
                top.clipboard_clear()
                top.clipboard_append(_payload_to_text(payload))
                app.toast("copied to clipboard")
            except tk.TclError:
                pass
        ttk.Button(foot, text="Copy", style="Ghost.TButton", command=_copy).pack(side="left")

    if exportable:
        def _export():
            from matformer.interface.gui.core import exports
            is_tbl = isinstance(payload, dict) and payload.get("__table__")
            is_rows = isinstance(payload, list) and payload and isinstance(payload[0], dict)
            base = exports.safe_filename(title or "export")
            if is_tbl or is_rows:
                rows = payload["rows"] if is_tbl else payload
                cols = payload["columns"] if is_tbl else list(rows[0].keys())
                dest = app.renderer.export_ask(f"Export {title}", f"{base}.csv", exports.TABLE_FORMATS)
                if dest:
                    exports.write_rows(dest, rows, cols, title=title or "Matformer export")
                    app.toast(f"saved {dest}")
            else:
                ext = ".json" if isinstance(payload, (dict, list)) else ".txt"
                dest = app.renderer.export_ask(f"Export {title}", f"{base}{ext}", exports.TEXT_FORMATS)
                if dest:
                    exports.write_text(dest, _payload_to_text(payload), title=title or "Matformer export")
                    app.toast(f"saved {dest}")

        def _export_remote():
            from matformer.interface.gui.core import exports
            if not getattr(app, "server", None) or not app.server.up:
                return app.toast("not connected to server", error=True)
            base = exports.safe_filename(title or "export")
            ext = ".json" if isinstance(payload, (dict, list)) else ".txt"
            remote_path = simpledialog.askstring(
                "Save on server", f"Remote path on {app.server_name}:",
                initialvalue=f"{base}{ext}", parent=top,
            )
            if not remote_path:
                return
            from matformer.interface.gui.core.app import write_remote_text
            write_remote_text(app, remote_path, _payload_to_text(payload))

        ttk.Button(foot, text="Export local…", style="Ghost.TButton", command=_export).pack(side="left", padx=(6, 0))
        ttk.Button(foot, text="Save on server…", style="Ghost.TButton", command=_export_remote).pack(side="left", padx=(6, 0))

    ttk.Button(foot, text="Close", command=top.destroy).pack(side="right")
    fit_dialog(top, width, height)
    top.bind("<Escape>", lambda e: top.destroy())
    return top


def _tree_table_window(app, title, nodes, columns=("Key", "Value"), actions=None, subtitle="", empty="(empty)"):
    top = tk.Toplevel(app)
    top.title(title or "Viewer")
    top.transient(app)
    top.configure(bg=app.palette()["bg"])
    foot = ttk.Frame(top)
    foot.pack(side="bottom", fill="x", padx=10, pady=(4, 10))
    body = ttk.Frame(top)
    body.pack(fill="both", expand=True, padx=10, pady=(10, 4))
    if subtitle:
        ttk.Label(body, text=subtitle, style="Muted.TLabel").pack(anchor="w", pady=(0, 6))
    viewer = widgets.CollapsibleTreeTable(app, body, columns=columns, height=20, empty=empty)
    viewer.set_nodes(nodes, open_depth=1, empty=empty)
    viewer.pack(fill="both", expand=True)
    for act in (actions or []):
        style = BUTTON_STYLES.get(act.get("variant"), "TButton")
        fn = act.get("command")
        side = "right" if act.get("right") else "left"
        ttk.Button(
            foot,
            text=str(act.get("label", "")),
            style=style,
            command=(lambda f=fn, d=top: f(d)) if callable(fn) else top.destroy,
        ).pack(side=side, padx=(0, 6) if side == "left" else (6, 0))
    ttk.Button(foot, text="Close", command=top.destroy).pack(side="right")
    fit_dialog(top, 680, 520)
    top.bind("<Escape>", lambda e: top.destroy())
    return top


def _error_dialog(app, title, message, detail=None):
    """Non-stacking error dialog with summary, optional scrollable traceback, Copy and Open Log."""
    sig = (str(title or ""), str(message or ""))
    prev = getattr(app, "_open_error_dialog", None)
    if prev and prev[0] == sig:
        try:
            if prev[1].winfo_exists():
                prev[1].lift()
                return prev[1]
        except tk.TclError:
            pass
    top = tk.Toplevel(app)
    top.title(title or "Error")
    top.transient(app)
    app._open_error_dialog = (sig, top)
    bottom = ttk.Frame(top)
    bottom.pack(side="bottom", fill="x", padx=14, pady=(0, 12))
    body = ttk.Frame(top)
    body.pack(fill="both", expand=True, padx=14, pady=(12, 8))
    head = ttk.Label(body, text=title or "Operation failed", style="Head.TLabel")
    try:
        head.configure(foreground=app.palette().get("danger", "#c0392b"))
    except (tk.TclError, AttributeError):
        pass
    head.pack(anchor="w")
    ttk.Label(body, text=str(message or "Unknown error"), wraplength=640,
              justify="left").pack(anchor="w", pady=(6, 8))
    detail_text = str(detail).strip() if detail else ""
    if detail_text:
        ttk.Label(body, text="Details", style="Muted.TLabel").pack(anchor="w")
        console = Console(app, body)
        console.pack(fill="both", expand=True, pady=(2, 0))
        console.text.configure(height=12)
        console.put(detail_text, "err")
        console.flush()

    def copy_all():
        text = f"{title or 'Error'}: {message}"
        if detail_text:
            text += f"\n\n{detail_text}"
        try:
            top.clipboard_clear()
            top.clipboard_append(text)
            app.toast("error details copied")
        except tk.TclError:
            pass

    def open_log():
        try:
            app.toggle_dock(force=True)
            app.dock.select(app.log_console)
        except (tk.TclError, AttributeError):
            pass
        top.destroy()

    ttk.Button(bottom, text="Copy", style="Ghost.TButton", command=copy_all).pack(side="left")
    ttk.Button(bottom, text="Open Log", style="Ghost.TButton",
               command=open_log).pack(side="left", padx=(6, 0))
    ttk.Button(bottom, text="Close", style="Accent.TButton",
               command=top.destroy).pack(side="right")
    top.bind("<Escape>", lambda e: top.destroy())
    fit_dialog(top, 560, 340 if detail_text else 0)
    return top


def open_dialog(app, spec, ctx=None, on_done=None):
    """A form in a window, built from the same field language as forms.py, that runs a list of
    steps on accept. `fetch` fills the choices of a field from the server; `check` adds the one
    question every long operation asks: run it now, or queue it."""
    ctx = dict(ctx or {})
    page = ctx.pop("_page", None)
    top = tk.Toplevel(app)
    base = {**ctx, "row": ctx.get("row") or {}, "answers": {}}
    base.setdefault("value", {})
    top.title(expr.resolve(spec.get("title", ""), base))
    top.transient(app)
    if spec.get("size"):
        top.geometry(spec["size"])
    bottom = ttk.Frame(top)
    bottom.pack(side="bottom", fill="x", padx=14, pady=(0, 12))
    body = ttk.Frame(top)
    body.pack(fill="both", expand=True, padx=14, pady=12)
    scroll = ScrollBox(app, body, width=10, fit_height=640)
    scroll.pack(fill="both", expand=True)
    seeded = dict(ctx.get("row") or {})
    defaults = spec.get("defaults")
    if isinstance(defaults, (str, dict)):
        extra = expr.resolve(defaults, base)
        if isinstance(extra, dict):
            seeded.update(extra)
    fields = expr.resolve(copy.deepcopy(spec.get("fields", [])), base)
    for field in fields:
        if field.get("name") in seeded and field.get("default") is None:
            field["default"] = seeded[field["name"]]
    state = {"form": None}
    static_names = {f.get("name") for f in fields}
    dynamic_by_src: dict[int, list[dict]] = {}

    def _current_fields():
        merged = list(fields)
        for idx in sorted(dynamic_by_src):
            merged.extend(dynamic_by_src[idx])
        return merged

    def _on_field_change(fname, val):
        for idx, source in enumerate(spec.get("fields_from", [])):
            if source.get("on_change") == fname and val not in (None, ""):
                _fetch_dynamic_fields(idx, source, {fname: val})

    def build():
        raw_keep = state["form"].values() if state["form"] is not None else {}
        keep = {k: v for k, v in raw_keep.items() if v not in (None, "", [])}
        if state["form"] is not None:
            state["form"].destroy()
        all_fields = _current_fields()
        state["form"] = Form(app, scroll.inner, all_fields, on_field_change=_on_field_change, context=base)
        state["form"].pack(fill="x", anchor="n")
        if keep:
            state["form"].load(keep)

    def _fetch_dynamic_fields(idx, source, extra_answers=None):
        cur_vals = state["form"].values() if state["form"] is not None else {}
        if extra_answers:
            cur_vals.update(extra_answers)
        params = expr.resolve(source.get("params") or {}, {**base, "answers": cur_vals})

        def grown(payload, src=source, sidx=idx):
            if not top.winfo_exists():
                return
            extra = payload.get("fields") if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
            if isinstance(payload, tuple):
                extra = []
            extra = copy.deepcopy(extra or [])
            if src.get("group"):
                for field in extra:
                    field.setdefault("group", src["group"])
            if src.get("remember") and page is not None:
                page.data[src["remember"]] = {field.get("name") for field in extra}
            fresh = [field for field in extra if field.get("name") not in static_names]
            for field in fresh:
                if field.get("name") in seeded and field.get("default") is None:
                    field["default"] = seeded[field["name"]]
            dynamic_by_src[sidx] = fresh
            build()
            top.update_idletasks()
            fit_dialog(top, spec.get("min_width", 420), spec.get("min_height", 0))

        app.server.call(source["rpc"], params, grown)

    build()
    for source in spec.get("fetch", []):
        def filled(payload, into=source.get("into_field"),
                   name=source.get("value_key") or source.get("as"), at=source.get("at")):
            if not top.winfo_exists():
                return
            if at and isinstance(payload, dict) and at in payload:
                payload = payload.get(at)
            rows = expr.rows_of(payload) if payload and not isinstance(payload, tuple) else []
            values = [r.get(name, r) if isinstance(r, dict) else r for r in rows] or \
                     [r.get("value", r) for r in rows if isinstance(r, dict)]
            chosen_default = None
            for field in fields:
                if field.get("name") == into:
                    field["options"] = values
                    if field.get("kind") != "dual_list" and field.get("default") in (None, ""):
                        field["default"] = values[0] if values else None
                    chosen_default = field.get("default")
            build()
            if chosen_default not in (None, ""):
                _on_field_change(into, chosen_default)
            top.update_idletasks()
            fit_dialog(top, spec.get("min_width", 420), spec.get("min_height", 0))
        app.server.call(source["rpc"], source.get("params"), filled)

    for idx, source in enumerate(spec.get("fields_from", [])):
        if not source.get("on_change"):
            _fetch_dynamic_fields(idx, source)

    check_var = None
    if spec.get("check"):
        check_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(bottom, text=spec["check"], variable=check_var).pack(side="left")

    def _collect_answers(check_require: bool = True):
        answers = dict(state["form"].values())
        for key, value in list(answers.items()):
            if isinstance(value, str) and not value.strip() and key not in (spec.get("keep") or []):
                answers.pop(key)
        if check_require:
            missing = [k for k in (spec.get("require") or []) if not answers.get(k)]
            if missing:
                app.toast("required: " + ", ".join(missing), error=True)
                return None
        if check_var is not None:
            answers[spec.get("check_key", "as_job")] = bool(check_var.get())
        groups = {}
        for field in _current_fields():
            group = field.get("group")
            if group and field["name"] in answers:
                groups.setdefault(group, {})[field["name"]] = answers[field["name"]]
        for group, values in groups.items():
            for key in values:
                answers.pop(key, None)
        answers.update(groups)
        return answers

    def accept(action_name=None, keep_open: bool = False, check_require: bool = True):
        answers = _collect_answers(check_require=check_require)
        if answers is None:
            return
        if action_name is not None:
            answers["__action__"] = action_name
        on_action = ctx.get("_on_action")
        if callable(on_action):
            res = on_action(action_name or "accept", answers, top)
            if res is False:
                return
        if spec.get("do"):
            steps = []
            for step in spec["do"]:
                if isinstance(step, dict) and step.get("rpc") and not (
                        step.get("explicit") or spec.get("explicit")):
                    merged = {k: v for k, v in answers.items()
                              if k not in (step.get("params") or {})}
                    step = {**step, "params": {**(step.get("params") or {}), **merged}}
                steps.append(step)
            PageHost(app, spec, top, page).run_steps(
                steps, {"answers": answers, "row": ctx.get("row") or answers})
        if on_done and not keep_open:
            on_done(answers)
        if not keep_open and top.winfo_exists():
            top.destroy()

    ttk.Button(bottom, text=spec.get("accept", "OK"), style="Accent.TButton",
               command=lambda: accept(spec.get("accept_action", "accept"))).pack(side="right", padx=4)
    for btn in (spec.get("extra_buttons") or ()):
        side = "left" if btn.get("left") else "right"
        ttk.Button(
            bottom,
            text=btn.get("text", ""),
            style=BUTTON_STYLES.get(btn.get("variant"), "TButton"),
            command=lambda b=btn: accept(
                b.get("action"),
                keep_open=bool(b.get("keep_open", False)),
                check_require=bool(b.get("validate", not b.get("keep_open", False))),
            ),
        ).pack(side=side, padx=4)
    ttk.Button(bottom, text=spec.get("cancel", "Cancel"), style="Ghost.TButton",
               command=top.destroy).pack(side="right")
    top.bind("<Escape>", lambda e: top.destroy())
    fit_dialog(top, spec.get("min_width", 420), spec.get("min_height", 0))
    return top


class WizardDialog(tk.Toplevel):
    """A renderer for the wizard definitions the server owns. The steps, the conditions, the
    validation and the plan all live in ``core.wizard``; this class only draws them."""

    def __init__(self, app, wizard_id, initial=None):
        super().__init__(app)
        self.app = app
        self.session = WizardSession(app, wizard_id, initial, on_update=self.paint)
        self.title("Wizard")
        self.geometry("920x680")
        self.minsize(760, 520)
        self.transient(app)
        self._advanced = False
        self._last_step_key = None
        self._last_visible_sig = None
        self.forms = []
        self._build()
        self.session.open()
        fit_dialog(self, 920, 0)

    def _build(self):
        head = ttk.Frame(self)
        head.pack(side="top", fill="x", padx=14, pady=(12, 4))
        self.title_lbl = ttk.Label(head, text="Loading wizard…", style="Title.TLabel")
        self.title_lbl.pack(anchor="w")
        self.description = ttk.Label(head, style="Subtitle.TLabel", wraplength=840, justify="left")
        self.description.pack(anchor="w")
        # Pack footer FIRST with side="bottom" so Next/Back/Cancel are never clipped offscreen
        bottom = ttk.Frame(self)
        bottom.pack(side="bottom", fill="x", padx=14, pady=10)
        self.back_btn = ttk.Button(bottom, text="< Back", command=self.back)
        self.back_btn.pack(side="left")
        self.next_btn = ttk.Button(bottom, text="Next >", style="Accent.TButton",
                                   command=self.next)
        self.next_btn.pack(side="right", padx=4)
        ttk.Button(bottom, text="Cancel", style="Ghost.TButton",
                   command=self.destroy).pack(side="right")
        body = ttk.PanedWindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=12, pady=6)
        left = ttk.Frame(body)
        body.add(left, weight=0)
        palette = self.app.palette()
        self.step_list = tk.Listbox(left, width=32, font=("TkDefaultFont", 9), activestyle="none",
                                    exportselection=False, bg=palette["surface"],
                                    fg=palette["text"], selectbackground=palette["accent_soft"],
                                    selectforeground=palette["text"], highlightthickness=0, bd=0)
        self.step_list.pack(fill="both", expand=True)
        self.step_list.bind("<<ListboxSelect>>", self._jump)
        right = ttk.Frame(body)
        body.add(right, weight=1)
        self.step_title = ttk.Label(right, text="", style="Head.TLabel")
        self.step_title.pack(anchor="w", padx=4)
        self.step_doc = ttk.Label(right, text="", style="Muted.TLabel", wraplength=610,
                                  justify="left")
        self.step_doc.pack(anchor="w", padx=4, pady=(2, 6))
        self.scroll = widgets.ScrollBox(self.app, right, width=10)
        self.scroll.pack(fill="both", expand=True)
        self.body = ttk.Frame(self.scroll.inner)
        self.body.pack(fill="both", expand=True, padx=8, pady=4)
        self.bind("<Escape>", lambda e: self.destroy())

    def _collect(self):
        for form in self.forms:
            for name, (get, _put, _toggle) in form.entries.items():
                try:
                    value = get()
                except (ValueError, tk.TclError):
                    continue
                if isinstance(value, str) and not value.strip():
                    value = None
                self.session.answers[name] = value

    def _refresh_scroll(self, reset_top: bool = True):
        if not self.winfo_exists() or not hasattr(self, "scroll"):
            return

        def _apply():
            if not self.winfo_exists():
                return
            try:
                canvas = self.scroll.canvas
                win = getattr(self.scroll, "_win", getattr(self.scroll, "win", None))
                self.body.update_idletasks()
                self.scroll.inner.update_idletasks()
                canvas.update_idletasks()
                width = max(400, canvas.winfo_width() or canvas.winfo_reqwidth())
                if win is not None:
                    canvas.itemconfigure(win, width=width)
                bbox = canvas.bbox("all")
                if bbox:
                    canvas.configure(scrollregion=(0, 0, max(bbox[2], width), max(bbox[3], 1)))
                else:
                    canvas.configure(scrollregion=(0, 0, width, 1))
                if reset_top:
                    canvas.yview_moveto(0.0)
            except tk.TclError:
                pass

        _apply()
        self.after_idle(_apply)

    def paint(self, session):
        if not self.winfo_exists():
            return
        if getattr(session, "submitted", False):
            self.destroy()
            return
        self.title_lbl.configure(text=session.title)
        self.description.configure(text=session.description)
        self.title(f"{session.title} - wizard")
        if session.error:
            self.app.toast(session.error, error=True)
        self.step_list.delete(0, "end")
        for index, step in enumerate(session.steps, start=1):
            self.step_list.insert("end", f"{index}.  {step['title']}")
        if session.steps and not session.summary:
            self.step_list.selection_clear(0, "end")
            self.step_list.selection_set(session.index)
            self.step_list.see(session.index)
        for child in self.body.winfo_children():
            child.destroy()
        self.forms = []
        if session.busy and not session.steps:
            ttk.Label(self.body, text="Loading wizard from server…", style="Muted.TLabel").pack(anchor="w", pady=8)
            self.next_btn.configure(text="Next >", command=self.next, state="disabled")
            self.back_btn.configure(state="disabled")
            self._refresh_scroll(reset_top=True)
            return
        if session.error and not session.steps:
            ttk.Label(self.body, text=session.error, style="Warn.TLabel", wraplength=560, justify="left").pack(anchor="w", pady=6)
            ttk.Button(self.body, text="Retry", style="Accent.TButton", command=session.open).pack(anchor="w", pady=4)
            self.next_btn.configure(text="Next >", command=self.next, state="disabled")
            self.back_btn.configure(state="disabled")
            self._refresh_scroll(reset_top=True)
            return
        if session.summary:
            self._summary(session)
            return
        step = session.step
        if step is None:
            ttk.Label(self.body, text="No steps available for the current answers.",
                      style="Muted.TLabel").pack(anchor="w")
            self.next_btn.configure(text="Next >", command=self.next, state="disabled")
            self.back_btn.configure(state="disabled")
            self._refresh_scroll(reset_top=True)
            return
        step_key = (session.index, step.get("id"))
        same_step = (step_key == self._last_step_key)
        prev_y = self.scroll.canvas.yview()[0] if same_step and hasattr(self, "scroll") else 0.0
        self._last_step_key = step_key
        self.step_title.configure(text=step["title"])
        self.step_doc.configure(text=step.get("description", ""))
        self.back_btn.configure(state="normal" if session.index else "disabled", command=self.back)
        self.next_btn.configure(text="Next >" if session.index < len(session.steps) - 1
                                else "Summary >", command=self.next,
                                state="disabled" if session.busy else "normal")
        if session.error:
            ttk.Label(self.body, text=session.error, style="Warn.TLabel",
                      wraplength=560, justify="left").pack(anchor="w", pady=(0, 6))
        if getattr(session, "missing_fields", None):
            from tkinter import messagebox
            messagebox.showwarning(
                "Missing required fields",
                "Please fill in the required fields before continuing:\n\n• "
                + "\n• ".join(session.missing_fields),
                parent=self,
            )
            session.missing_fields = []
        focused, advanced = wizard_split(step, session.answers)
        self._last_visible_sig = (
            tuple(f["name"] for f in focused),
            tuple(f["name"] for f in advanced),
        )
        self.forms = [Form(self.app, self.body, focused, on_change=self._changed,
                           on_lookup=self._run_lookup)]
        self.forms[0].load(session.answers)
        self.forms[0].pack(fill="x")
        if advanced:
            self._advanced_button = ttk.Button(
                self.body, text=f"Advanced options ({len(advanced)})",
                style="Ghost.TButton", command=self._toggle_advanced)
            self._advanced_button.pack(anchor="w", pady=(6, 2))
            self._advanced_holder = ttk.Frame(self.body)
            advanced_form = Form(self.app, self._advanced_holder, advanced,
                                 on_change=self._changed, on_lookup=self._run_lookup)
            advanced_form.load(session.answers)
            advanced_form.pack(fill="x")
            self.forms.append(advanced_form)
            self._advanced_count = len(advanced)
            if self._advanced:
                self._advanced_holder.pack(fill="x", anchor="n")
        if not focused and not advanced:
            ttk.Label(self.body, text="no option in this step for the current answers",
                      style="Muted.TLabel").pack(anchor="w")
        self._refresh_scroll(reset_top=not same_step)
        if same_step and prev_y > 0.0:
            self.after_idle(lambda y=prev_y: self.winfo_exists() and self.scroll.canvas.yview_moveto(y))

    def _summary(self, session):
        self.step_title.configure(text="Summary")
        self.step_doc.configure(text="Review the work. Nothing has been queued yet.")
        plan = session.plan or {}
        lines = plan.get("lines") or []
        if lines:
            head = ttk.Frame(self.body)
            head.pack(fill="x", pady=(0, 6))
            for line in lines:
                ttk.Label(head, text=line).pack(anchor="w")
        if plan.get("yaml"):
            yaml_bar = ttk.Frame(self.body)
            yaml_bar.pack(fill="x", pady=(0, 6))
            ttk.Button(yaml_bar, text="Save YAML…", style="Ghost.TButton",
                       command=self._save_yaml_dialog).pack(side="left", padx=(0, 6))
            ttk.Button(yaml_bar, text="Open in Config Editor", style="Ghost.TButton",
                       command=self._open_in_config_editor).pack(side="left")
        text = session.summary_text()
        if text:
            console = widgets.Console(self.app, self.body)
            console.pack(fill="both", expand=True)
            console.text.configure(height=18)
            console.put(text)
        self.next_btn.configure(text="Queue job", style="Accent.TButton",
                                command=session.submit,
                                state="disabled" if session.busy else "normal")
        self.back_btn.configure(state="normal", text="< Back", command=self.back)
        self._refresh_scroll(reset_top=True)

    def _save_yaml_dialog(self):
        yaml_text = (self.session.plan or {}).get("yaml") or ""
        if not yaml_text:
            return self.app.toast("no YAML produced by this wizard", error=True)
        chosen = filedialog.asksaveasfilename(
            parent=self,
            title="Save wizard YAML",
            initialfile=self.session.default_yaml_filename(),
            defaultextension=".yaml",
            filetypes=[("YAML", "*.yaml *.yml"), ("All files", "*.*")],
        )
        if not chosen:
            return
        try:
            Path(chosen).write_text(yaml_text, "utf-8")
            self.app.toast(f"saved {chosen}")
        except OSError as problem:
            self.app.toast(f"save failed: {problem}", error=True)

    def _open_in_config_editor(self):
        self.session.save_yaml(
            open_editor=True,
            on_done=lambda _p: self.destroy() if self.winfo_exists() else None,
        )

    def _changed(self):
        prev_answers = dict(self.session.answers)
        self._collect()
        step = self.session.step
        if step is None:
            return
        for f in step.get("fields", []):
            if f.get("refresh_on_change") and prev_answers.get(f["name"]) != self.session.answers.get(f["name"]):
                self.session.fetch(keep=step.get("id"))
                return
        focused, advanced = wizard_split(step, self.session.answers)
        new_sig = (
            tuple(f["name"] for f in focused),
            tuple(f["name"] for f in advanced),
        )
        # Only repaint the form when conditional visibility actually changes;
        # avoids destroying focused widgets, blinking dropdowns, and resetting scroll!
        if new_sig != self._last_visible_sig:
            self.paint(self.session)

    def _run_lookup(self, field_name, lookup_spec, form):
        self._collect()
        if not self.app.server.up:
            self.app.toast("connect to a server first", error=True)
            return
        rpc = lookup_spec.get("rpc")
        if not rpc:
            return
        params = {}
        defaults = (self.session.schema or {}).get("values") or {}
        for k, ref in (lookup_spec.get("args") or {}).items():
            if isinstance(ref, str) and ref in self.session.answers and self.session.answers.get(ref) not in (None, ""):
                params[k] = self.session.answers.get(ref)
            elif isinstance(ref, str) and ref in defaults and defaults.get(ref) not in (None, ""):
                params[k] = defaults.get(ref)
            else:
                params[k] = ref
        self.app.begin_request(self.app.server_name, rpc)

        def _done(res):
            err = res[1] if isinstance(res, tuple) else None
            self.app.end_request(self.app.server_name, rpc, error=err)
            if not self.winfo_exists():
                return
            if err:
                self.app.toast(f"lookup failed: {err}", error=True)
                return
            if isinstance(res, dict) and isinstance(res.get("values"), dict):
                self.session.answers.update(res["values"])
                for f in self.forms:
                    f.load(res["values"])
                if res.get("refresh_schema"):
                    step_id = self.session.step.get("id") if self.session.step else None
                    self.session.fetch(keep=step_id)
                self.app.toast(res.get("msg") or f"updated {len(res['values'])} field(s)")
                return
            opts = res.get("options") if isinstance(res, dict) else (res if isinstance(res, list) else [])
            if not opts:
                self.app.toast(f"no options found for {field_name}")
                return
            form.set_field_options(field_name, opts)
            self.app.toast(f"loaded {len(opts)} option(s) for {field_name}")

        self.app.server.call(rpc, params, _done)

    def _toggle_advanced(self):
        self._advanced = not self._advanced
        if self._advanced:
            self._advanced_holder.pack(fill="x", anchor="n")
            self._advanced_button.configure(
                text=f"Hide advanced options ({self._advanced_count})")
        else:
            self._advanced_holder.pack_forget()
            self._advanced_button.configure(
                text=f"Advanced options ({self._advanced_count})")
        self._refresh_scroll(reset_top=False)

    def _jump(self, _event=None):
        if self.session.summary:
            return
        selection = self.step_list.curselection()
        if not selection:
            return
        self._collect()
        self.session.jump(selection[0])

    def back(self):
        self._collect()
        self.session.back()

    def next(self):
        self._collect()
        self.session.next()
        if self.session.missing_fields and self.winfo_exists():
            bullet_list = "\n".join(f"- {name}" for name in self.session.missing_fields)
            messagebox.showwarning(
                "Missing required fields",
                f"Fill in the required fields before continuing:\n\n{bullet_list}",
                parent=self,
            )


def open_wizard(app, wizard_id, initial=None):
    """One entry point for every '…' that opens a wizard; the definition is the server's."""
    return WizardDialog(app, wizard_id, initial)
