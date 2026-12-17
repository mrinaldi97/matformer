"""Generic streaming transcript view with interactive colored cells and progress bar.

Domain-agnostic Layer-3 primitive: knows nothing about models, tasks, or plugins.
All domain behavior is wired declaratively through the node spec and Layer-2 controllers.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from matformer.interface.gui.core import expr
from matformer.interface.gui.core.plot_math import rgb_blend as _blend
from matformer.interface.gui.tk import theme
from matformer.interface.gui.tk.widgets import Console, WrapFrame, dismiss, popup, show_payload, tooltip


def plain_label(text) -> str:
    return (str(text).replace("\u0120", " ").replace("Ġ", " ").replace("▁", " ")
            .replace("Ċ", "\n").replace("ĉ", "\t"))


def prob_bar(probability, width: int = 18) -> str:
    try:
        filled = max(0, min(width, int(round(float(probability) * width))))
    except (TypeError, ValueError):
        return ""
    return "▰" * filled + "▱" * (width - filled)


class RichStreamView(ttk.Frame):
    """Streaming console + clickable colored spans + collapsible progress bar."""

    def __init__(self, app, parent, node, page):
        super().__init__(parent)
        self.app, self.page, self.node = app, page, node
        self.cells: list[dict] = []
        self.stream_mark = None
        self._last_spans_fn = None
        self._last_answer_start = None
        self._last_answer_end = None
        self.busy = False
        self.live = None
        self._release_job = None
        self._toggle_vars: dict[str, tk.BooleanVar] = {}
        self._mirrors: list[RichStreamView] = []
        self.show_boundaries = tk.BooleanVar(value=False)

        self._build_toolbar()
        self._build_progress()

        self.view = Console(app, self)
        self.view.pack(fill="both", expand=True)
        self.view.text.bind("<Button-3>", self._transcript_menu)
        app.register_paintable(self)
        self.repaint(app.palette())
        page.refs[node.get("console_id", "transcript")] = self.view
        page.refs[node.get("id") or "stream"] = self

    def _build_toolbar(self):
        bar = WrapFrame(self, padx=6, pady=2)
        bar.pack(fill="x", pady=(0, 3))
        if self.node.get("boundaries_toggle", True):
            ttk.Checkbutton(
                bar,
                text=self.node.get("boundaries_label", "Boundaries"),
                variable=self.show_boundaries,
                command=self.rerender_last,
            )
        ctx = self.page.context()
        for tog in (self.node.get("toggles") or ()):
            if tog.get("when") and not expr.test(tog["when"], ctx):
                continue
            tid = str(tog.get("id") or "")
            var = tk.BooleanVar(value=bool(tog.get("default", False)))
            self._toggle_vars[tid] = var
            steps = tog.get("on_change") or []
            ttk.Checkbutton(
                bar,
                text=str(tog.get("text", tid)),
                variable=var,
                command=(lambda v=var, s=steps: self.page.run(s, {"value": bool(v.get())})) if steps else None,
            )
        if self.node.get("export_do") or self.node.get("export_label", True):
            ttk.Button(
                bar,
                text=self.node.get("export_label", "Export…"),
                style="Ghost.TButton",
                command=self._run_export,
            )
        bar.relayout()

    def _build_progress(self):
        self._prog_frame = ttk.Frame(self)
        self._prog_bar = ttk.Progressbar(self._prog_frame, mode="indeterminate", length=180)
        self._prog_bar.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self._prog_lbl = ttk.Label(self._prog_frame, text="", style="Muted.TLabel")
        self._prog_lbl.pack(side="left", padx=(0, 6))
        ttk.Button(
            self._prog_frame,
            text=self.node.get("stop_label", "Stop"),
            style="Danger.TButton",
            command=self._trigger_stop,
        ).pack(side="right")

    def toggle_value(self, toggle_id: str, default: bool = False) -> bool:
        var = self._toggle_vars.get(toggle_id)
        return bool(var.get()) if var is not None else default

    def sync_fields(self, fields):
        """Sync any toolbar toggle whose id matches a field spec name."""
        for f in (fields or ()):
            name = f.get("name")
            if name in self._toggle_vars:
                self._toggle_vars[name].set(bool(f.get("default", False)))

    def activated(self):
        steps = self.node.get("on_activate")
        if steps:
            self.page.run(steps, {})

    def repaint(self, p):
        try:
            if not self.view.text.winfo_exists():
                return
            t = self.view.text
            t.tag_configure("you_hdr", foreground=p["accent"], font=("TkDefaultFont", 8, "bold"),
                            spacing1=8, spacing3=1)
            t.tag_configure("you", foreground=p["text"], font=("TkFixedFont", 9),
                            lmargin1=10, lmargin2=10, spacing3=4)
            t.tag_configure("asst_hdr", foreground=p["muted"], font=("TkDefaultFont", 8, "bold"),
                            spacing1=4, spacing3=1)
            t.tag_configure("sep", foreground=p["faint"], font=("TkFixedFont", 8))
            t.tag_configure("meta", foreground=p["muted"], lmargin1=6, lmargin2=6, spacing3=2)
            t.tag_configure("status", foreground=p["ok"], spacing1=2, spacing3=6)
        except tk.TclError:
            pass

    # ── linked sibling views ──────────────────────────────────────────────────
    def _table(self):
        view = self.page.refs.get(self.node.get("table", "result_table"))
        return view if hasattr(view, "widget") else None

    def set_banner(self, text: str):
        banner = self.page.refs.get(self.node.get("banner", "banner"))
        if banner is not None:
            try:
                banner.configure(text=text)
            except tk.TclError:
                pass

    def select_tab(self, index: int):
        self.page.run([{"select_tab": {"view": self.node.get("tabs", "center_tabs"), "index": index}}])

    def fill_table(self, rows: list[dict], columns: list[str] | None = None, empty: str = "no result yet"):
        table = self._table()
        if table is None:
            return
        if columns:
            table.widget.headings(columns)
        table.rows = rows
        table.widget.fill(rows, empty)

    def show_summary(self, summary: dict, title: str = ""):
        if not isinstance(summary, dict) or not summary:
            return
        self.fill_table([{"key": k, "value": v} for k, v in summary.items()],
                        columns=["key", "value"], empty="empty summary")
        analysis = self.page.refs.get(self.node.get("analysis", "analysis"))
        if analysis is not None and hasattr(analysis, "show_summary"):
            analysis.show_summary(summary, title=title)
        if "analysis_index" in self.node:
            self.select_tab(int(self.node["analysis_index"]))

    # ── live mirroring & state cloning ────────────────────────────────────────
    def _sync_mirrors(self, method_name: str, *args, **kwargs):
        if not self._mirrors:
            return
        alive = []
        for m in self._mirrors:
            try:
                if m.winfo_exists():
                    getattr(m, method_name)(*args, **kwargs)
                    alive.append(m)
            except tk.TclError:
                pass
        self._mirrors = alive

    def sync_from(self, other, *, mirror: bool = True):
        """Clone current transcript text + interactive spans from another RichStreamView."""
        if other is None or other is self:
            return
        self.view.sync_from(other.view, mirror=False)
        self.cells = list(getattr(other, "cells", ()) or ())
        self._on_cell_click = getattr(other, "_on_cell_click", None)
        self._on_cell_menu = getattr(other, "_on_cell_menu", None)
        self._last_spans_fn = getattr(other, "_last_spans_fn", None)
        self.show_boundaries.set(bool(other.show_boundaries.get()))
        if self._last_spans_fn is not None and getattr(other, "_last_answer_start", None):
            try:
                t = self.view.text
                start = other._last_answer_start
                end = other._last_answer_end or t.index("end-1c")
                st = str(t.cget("state"))
                t.configure(state="normal")
                t.delete(start, end)
                t.configure(state=st)
                self._render_from_fn(self._last_spans_fn, replace_at=start)
            except tk.TclError:
                pass
        if mirror and hasattr(other, "_mirrors") and self not in other._mirrors:
            other._mirrors.append(self)

    # ── progress bar ──────────────────────────────────────────────────────────
    def start_progress(self, label: str = "Running…"):
        self._sync_mirrors("start_progress", label)
        if not self._prog_frame.winfo_ismapped():
            self._prog_frame.pack(fill="x", pady=(0, 4), before=self.view)
        self._prog_lbl.configure(text=label)
        self._prog_bar.configure(mode="indeterminate", maximum=100, value=0)
        self._prog_bar.start(16)
        self.busy = True
        self.set_busy(True)

    def update_progress(self, *, done=0, total=None, rows=0, percent=None, finished=False):
        self._sync_mirrors("update_progress", done=done, total=total, rows=rows, percent=percent, finished=finished)
        if finished:
            self.hide_progress()
            return
        if not self._prog_frame.winfo_ismapped():
            self._prog_frame.pack(fill="x", pady=(0, 4), before=self.view)
        if percent is not None and total:
            self._prog_bar.stop()
            self._prog_bar.configure(mode="determinate", maximum=100, value=min(100.0, float(percent)))
            self._prog_lbl.configure(text=f"batch {done}/{total} ({rows} rows, {percent:.0f}%)")
        else:
            self._prog_lbl.configure(text=f"batch {done} ({rows} rows)")

    def hide_progress(self):
        self._sync_mirrors("hide_progress")
        try:
            self._prog_bar.stop()
            if self._prog_frame.winfo_ismapped():
                self._prog_frame.pack_forget()
        except tk.TclError:
            pass
        if self.busy:
            self.release()

    # ── streaming lifecycle ───────────────────────────────────────────────────
    def put(self, text: str, tag: str | None = None):
        self.view.put(text, tag)
        self._sync_mirrors("put", text, tag)

    def clear_view(self):
        self.view.clear()
        self.cells = []
        self._last_spans_fn = None
        self._last_answer_start = None
        self._last_answer_end = None
        self.stream_mark = None
        self.fill_table([], empty="no result yet")
        self._sync_mirrors("clear_view")

    def begin(self, prompt_text: str, run_tag=None):
        self.put("You\n", "you_hdr")
        self.put(f"{prompt_text}\n", "you")
        self.view.flush()
        self.stream_mark = self.view.text.index("end-1c")
        self.busy, self.live = True, run_tag
        self.set_busy(True)
        for m in list(self._mirrors):
            try:
                if m.winfo_exists():
                    m.view.flush()
                    m.stream_mark = m.view.text.index("end-1c")
            except tk.TclError:
                pass

    def begin_resume(self, run_tag=None):
        self.live = run_tag
        self.busy = True
        self.set_busy(True)

    def set_busy(self, busy: bool):
        button = self.page.refs.get(self.node.get("send", "send_btn"))
        if button is None:
            return
        send_steps = self.node.get("on_send") or [{"handler": "send"}]
        try:
            button.configure(
                state="normal",
                text=self.node.get("stop_label", "Stop") if busy else self.node.get("send_label", "Send"),
                style="Danger.TButton" if busy else "Accent.TButton",
                command=self._trigger_stop if busy else (lambda: self.page.run(send_steps, {})),
            )
        except tk.TclError:
            pass

    def arm_release_timeout(self, ms: int = 4000, note: str = "stopped"):
        if self._release_job:
            self.view.after_cancel(self._release_job)
        self._release_job = self.view.after(ms, lambda: self.release(note))

    def release(self, note: str | None = None):
        if not self.busy:
            return
        self.busy = False
        if self._release_job:
            self.view.after_cancel(self._release_job)
            self._release_job = None
        self.set_busy(False)
        if note:
            self.put(f"  ({note})\n", "meta")

    def replace_stream(self):
        if self.stream_mark:
            self.view.flush()
            state = str(self.view.text.cget("state"))
            try:
                self.view.text.configure(state="normal")
                self.view.text.delete(self.stream_mark, "end-1c")
            except tk.TclError:
                pass
            finally:
                self.view.text.configure(state=state)
        self.stream_mark = None

    # ── interactive spans ─────────────────────────────────────────────────────
    def rerender_last(self):
        if self._last_spans_fn is None or not self._last_answer_start or not self._last_answer_end:
            return
        self.view.flush()
        t = self.view.text
        state = str(t.cget("state"))
        try:
            t.configure(state="normal")
            t.delete(self._last_answer_start, self._last_answer_end)
            self.stream_mark = self._last_answer_start
        except tk.TclError:
            return
        finally:
            t.configure(state=state)
        self._render_from_fn(self._last_spans_fn, replace_at=self._last_answer_start)

    def render_spans(self, cells: list[dict], spans_fn, *, on_click=None, on_menu=None):
        """Render spans produced by `spans_fn(show_boundaries: bool)` with interactive cells."""
        self.cells = list(cells or ())
        self._on_cell_click = on_click
        self._on_cell_menu = on_menu
        self._last_spans_fn = spans_fn
        self._render_from_fn(spans_fn, replace_at=None)
        self._sync_mirrors("render_spans", cells, spans_fn, on_click=on_click, on_menu=on_menu)

    def _render_from_fn(self, spans_fn, replace_at=None):
        if replace_at is None:
            self.replace_stream()
        self.view.flush()
        t = self.view.text
        insert_mark = replace_at or t.index("end-1c")
        self._last_answer_start = insert_mark
        if replace_at is not None:
            self._last_answer_end = insert_mark
        palette = self.app.palette()

        def emit(text, tag=None):
            if replace_at is None:
                self.put(text, tag)
            else:
                st = str(t.cget("state"))
                t.configure(state="normal")
                t.insert(self._last_answer_end or insert_mark, text, tag or "")
                self._last_answer_end = t.index(f"{self._last_answer_end or insert_mark} + {len(text)}c")
                t.configure(state=st)

        spans = spans_fn(bool(self.show_boundaries.get()))
        for seq_idx, span in enumerate(spans):
            cell = span.get("cell")
            if cell is not None:
                tag = f"cell_{span.get('index', seq_idx)}_{seq_idx}"
                self._bind_cell(
                    tag, cell, int(span.get("index", seq_idx)), palette,
                    chip=bool(span.get("chip", True)), subtle=bool(span.get("subtle", False)),
                )
                emit(span.get("text", ""), tag)
            else:
                emit(span.get("text", ""), span.get("tag"))
        if replace_at is None:
            self.view.flush()
            self._last_answer_end = t.index("end-1c")

    def _bind_cell(self, tag, cell, index, palette, chip=True, subtle=False):
        if chip:
            shade = _blend(palette["surface"], palette["err_soft"],
                           min(1.0, (1 - float(cell.get("p", 1.0))) * 2.2))
            self.view.text.tag_configure(tag, background=shade, foreground=palette["text"],
                                         borderwidth=1, relief="solid")
        elif subtle:
            self.view.text.tag_configure(tag, background=palette["surface"],
                                         foreground=palette["text"], underline=False)
        else:
            self.view.text.tag_configure(tag, background=palette["surface"],
                                         foreground=palette["text"])
        token = plain_label(cell.get("tok", ""))
        top_lines = "\n".join(f"{plain_label(n)} {q:.0%}" for n, q in (cell.get("top") or [])[1:])

        def _enter(e, c=cell, t=token, tl=top_lines, tg=tag, sub=subtle):
            if sub:
                try:
                    self.view.text.tag_configure(tg, background=palette["accent_soft"])
                except tk.TclError:
                    pass
            tooltip(f"{t}  ->  {plain_label(c.get('label', ''))} {float(c.get('p', 0.0)):.0%}"
                    + (f"\n{tl}" if tl else ""), e.x_root, e.y_root)

        def _leave(_e, tg=tag, sub=subtle):
            if sub:
                try:
                    self.view.text.tag_configure(tg, background=palette["surface"])
                except tk.TclError:
                    pass
            dismiss()

        self.view.text.tag_bind(tag, "<Enter>", _enter)
        self.view.text.tag_bind(tag, "<Leave>", _leave)
        if callable(getattr(self, "_on_cell_click", None)):
            self.view.text.tag_bind(tag, "<Button-1>", lambda _e, i=index: self._on_cell_click(i))
        if callable(getattr(self, "_on_cell_menu", None)):
            self.view.text.tag_bind(tag, "<Button-3>", lambda e, i=index: self._on_cell_menu(e, i))

    # ── generic popups & menus ────────────────────────────────────────────────
    def open_detail_dialog(self, title: str, header: str, *, extra_actions=None):
        """Open a reusable detail window and return `(set_body_fn, top)` for async population."""
        top = tk.Toplevel(self.app)
        top.title(title)
        top.geometry("460x520")
        top.transient(self.app)
        head = ttk.Frame(top)
        head.pack(fill="x", padx=10, pady=(10, 4))
        ttk.Label(head, text=header, style="Head.TLabel").pack(side="left")
        stats = ttk.Label(head, style="Muted.TLabel")
        stats.pack(side="left", padx=10)
        holder = ttk.Frame(top)
        holder.pack(fill="both", expand=True, padx=10)
        bottom = ttk.Frame(top)
        bottom.pack(fill="x", padx=10, pady=8)
        detail_state = {"text": ""}
        ttk.Button(bottom, text="Close", command=top.destroy).pack(side="right")
        ttk.Button(bottom, text="Copy", style="Ghost.TButton",
                   command=lambda: self.app.copy(detail_state["text"])).pack(side="right", padx=4)
        for label, cb in (extra_actions or ()):
            ttk.Button(bottom, text=label, style="Ghost.TButton", command=cb).pack(side="left", padx=(0, 4))
        top.bind("<Escape>", lambda _e: top.destroy())

        def set_body(stats_text: str, payload):
            if not top.winfo_exists():
                return
            detail_state["text"] = stats_text
            stats.configure(text=stats_text)
            show_payload(self.app, holder, payload)

        return set_body, top

    def open_popup_menu(self, items: list[dict], x_root: int | None = None, y_root: int | None = None):
        menu = tk.Menu(self.view, tearoff=0, **theme.menu_colors(self.app.palette()))
        for item in items:
            if item.get("sep"):
                menu.add_separator()
            else:
                menu.add_command(label=item["label"], command=item["command"])
        popup(menu,
              self.view.winfo_pointerx() if x_root is None else x_root,
              self.view.winfo_pointery() if y_root is None else y_root)

    def _trigger_stop(self):
        steps = self.node.get("on_stop") or [{"handler": "stop"}]
        self.page.run(steps, {})

    def _run_export(self):
        steps = self.node.get("export_do")
        if steps:
            self.page.run(steps, {})
            return
        self.page.run([{"export_text": True, "from": self.node.get("console_id", "transcript"),
                        "title": "Export transcript", "filename": "transcript.txt",
                        "heading": "Transcript"}])

    def _transcript_menu(self, event):
        self.open_popup_menu([
            {"label": "Copy all", "command": lambda: self.app.copy(self.view.text.get("1.0", "end-1c"))},
            {"label": "Export…", "command": self._run_export},
            {"label": "Clear", "command": self.clear_view},
        ], event.x_root, event.y_root)
