# matformer/interface/gui/tk/components.py
"""The composed components a backend has to provide.

These are the widgets whose behaviour is not data: the file manager streams a tree and paints
icons; the analysis view switches between table, histogram, scatter and outliers; the task
transcript draws one coloured cell per token with hover and streaming; the config editor builds a
tab per section. The plot grid itself lives in panels.py. The spec *calls* them by a generic
name, so a web or curses backend implements the same names with its own widgets:

    { type = "file_manager", id = "explorer", root = "" }
    { type = "plot_grid", id = "grid", source = "plot_state" }

A component receives (app, parent, node, page), returns one widget, and publishes what it can do
through the page's own verbs. It never reaches into another component.
"""
import tkinter as tk
from tkinter import ttk

import json

from matformer.interface.gui.core.analysis import (histogram, metrics_rows as analysis_rows, outliers,
                                         parse_flat, scatter_points)
from matformer.interface.gui.core.page import DeclarativePage, handler
from matformer.interface.gui.core.plugin_panels import visible_slot_panels
from matformer.interface.gui.tk import theme
from matformer.interface.gui.tk.explorer import Explorer
from matformer.interface.gui.tk.widgets import (CollapsibleSection, ColumnsDialog, Console, DualList, Form,
                                      ScrollBox, SpecDialog, TableList, WrapFrame, dismiss,
                                      fit_dialog, popup, show_payload, tooltip)

COMPONENTS = {}


def component(name):
    def register(fn):
        COMPONENTS[name] = fn
        return fn
    return register




@component("file_manager")
def file_manager(app, parent, node, page):
    """The file manager. Its start, its double-click and its two context menus are the node's:
    the widget renders, the spec decides what each action means."""
    return Explorer(app, parent, root=node.get("root", ""), exts=tuple(node.get("exts") or ()),
                    server=None, win=node.get("win", True), page=page,
                    on_double=node.get("on_double"), menu=node.get("menu"),
                    blank_menu=node.get("blank_menu"))


@component("plot")
def plot(app, parent, node, page):
    """A single panel drawn by the panels abstraction: the spec is a panel dict, the renderer is
    the one Runs already uses, so a new kind of picture needs no page change."""
    from matformer.interface.gui.tk.panels import MiniPlot
    canvas = MiniPlot(app, parent, height=node.get("height", 260))
    return canvas


def _plain(text):
    """Token or label -> what a human reads: byte-level spaces/newlines become spaces/newlines."""
    return (str(text).replace("\u0120", " ").replace("Ġ", " ").replace("▁", " ")
            .replace("Ċ", "\n").replace("ĉ", "\t"))


def _bars(probability):
    """A text bar beside a probability: the table becomes readable at a glance."""
    try:
        filled = int(round(float(probability) * 18))
    except (TypeError, ValueError):
        return ""
    return "▰" * filled + "▱" * (18 - filled)


def _blend(one, two, amount):
    a, b = _rgb(one), _rgb(two)
    return "#%02x%02x%02x" % tuple(int(x + (y - x) * amount) for x, y in zip(a, b))


def _rgb(color):
    color = color.lstrip("#")
    return tuple(int(color[i:i + 2], 16) for i in (0, 2, 4))


@component("wrap_row")
def wrap_row(app, parent, node, page):
    frame = WrapFrame(parent, padx=node.get("padx", 4), pady=node.get("pady", 3),
                      align=node.get("align", "left"))
    children = [{**child, "layout": None} for child in node.get("children", [])]
    page.build(frame, children)
    frame.relayout()
    return frame


@component("task_stream")
def task_stream(app, parent, node, page):
    return TaskStream(app, parent, node, page)


_ANALYSIS_TASKS = frozenset({"static_model_analysis", "activation_analysis"})


def _refresh_task_states(app):
    """Push fresh task.state (edited_params, plugins) to every open TaskStream page."""
    def _got(state):
        if not isinstance(state, dict):
            return
        for p in getattr(app, "pages", {}).values():
            stream = getattr(p, "refs", {}).get("stream")
            if stream is not None and hasattr(stream, "task_state"):
                stream.task_state(state)
    try:
        app.server.call("task.state", None, _got)
    except Exception:
        pass


class TaskStream(ttk.Frame):
    """Interactive transcript + token cells + progress bar for task pages."""

    def __init__(self, app, parent, node, page):
        super().__init__(parent)
        self.app, self.page, self.node = app, page, node
        self.cells, self.stream_mark = [], None
        self._last_cells, self._last_payload = None, None
        self._last_answer_start, self._last_answer_end = None, None
        self._altering_plugins, self._edited_params = [], []
        self._analysis_defaulted = False
        self.busy, self.live, self.detail_text = False, None, ""
        self.has_model, self.info_done, self.release_job = False, False, None
        self._switching_to = None
        self._last_backend_task = None

        task = self.page.spec["page"].get("task_type")
        self.show_boundaries = tk.BooleanVar(value=False)
        self.all_token_probs = tk.BooleanVar(value=False)

        bar = WrapFrame(self, padx=6, pady=2)
        bar.pack(fill="x", pady=(0, 3))
        ttk.Checkbutton(bar, text="Boundaries", variable=self.show_boundaries,
                        command=self._rerender_last)
        if task == "masking":
            ttk.Checkbutton(bar, text="All-token probs", variable=self.all_token_probs,
                            command=self._toggle_all_token_probs)
        ttk.Button(bar, text="Export…", style="Ghost.TButton", command=self._export_transcript)
        bar.relayout()

        self._prog_frame = ttk.Frame(self)
        self._prog_bar = ttk.Progressbar(self._prog_frame, mode="indeterminate", length=180)
        self._prog_bar.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self._prog_lbl = ttk.Label(self._prog_frame, text="", style="Muted.TLabel")
        self._prog_lbl.pack(side="left", padx=(0, 6))
        ttk.Button(self._prog_frame, text="Stop", style="Danger.TButton",
                   command=self.stop).pack(side="right")

        self.view = Console(app, self)
        self.view.pack(fill="both", expand=True)
        self.view.text.bind("<Button-3>", self._transcript_menu)
        app.register_paintable(self)
        self.repaint(app.palette())
        page.refs[node.get("console_id", "transcript")] = self.view
        page.refs[node.get("id") or "stream"] = self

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

    def activated(self):
        task = self.page.spec["page"].get("task_type")
        self._switching_to = None
        if task in _ANALYSIS_TASKS and not self._analysis_defaulted:
            self._analysis_defaulted = True
            self._select_analysis_tab()
        if self.has_model and self._last_backend_task and self._last_backend_task != task:
            self.assume_task({"loaded": True, "task": self._last_backend_task})

    def _select_analysis_tab(self):
        self.page.run([{"select_tab": {"view": self.node.get("tabs", "center_tabs"),
                                       "index": self.node.get("analysis_index", 2)}}])

    def _export_transcript(self):
        task = self.page.spec["page"].get("task_type", "task")
        title = self.page.spec["page"].get("title", "Task")
        self.page.run([{"export_text": True, "from": "transcript",
                        "title": "Export transcript",
                        "filename": f"{task}-transcript.txt",
                        "heading": f"{title} transcript"}])

    def _toggle_all_token_probs(self):
        val = bool(self.all_token_probs.get())
        self.app.server.call("task.set", {"path": "all_token_probs", "value": val},
                             lambda r: (not isinstance(r, tuple)) and self.page.fetch(["fields"]))

    def sync_fields(self, fields):
        for f in (fields or []):
            if f.get("name") == "all_token_probs":
                self.all_token_probs.set(bool(f.get("default", False)))

    # ── progress bar ──────────────────────────────────────────────────────────
    def start_progress(self, label="Running dataset…"):
        if not self._prog_frame.winfo_ismapped():
            self._prog_frame.pack(fill="x", pady=(0, 4), before=self.view)
        self._prog_lbl.configure(text=label)
        self._prog_bar.configure(mode="indeterminate", maximum=100, value=0)
        self._prog_bar.start(16)
        self.busy = True
        self.busy_state(True)

    def on_progress(self, event):
        if not isinstance(event, dict):
            return
        task = self.page.spec["page"].get("task_type")
        if event.get("task") and task and event["task"] != task:
            return
        if event.get("finished"):
            self._hide_progress()
            return
        if not self._prog_frame.winfo_ismapped():
            self._prog_frame.pack(fill="x", pady=(0, 4), before=self.view)
        done = event.get("done", 0)
        total = event.get("total")
        rows = event.get("rows", 0)
        pct = event.get("percent")
        if pct is not None and total:
            self._prog_bar.stop()
            self._prog_bar.configure(mode="determinate", maximum=100, value=min(100.0, float(pct)))
            self._prog_lbl.configure(text=f"batch {done}/{total} ({rows} rows, {pct:.0f}%)")
        else:
            self._prog_lbl.configure(text=f"batch {done} ({rows} rows)")

    def _hide_progress(self):
        try:
            self._prog_bar.stop()
            if self._prog_frame.winfo_ismapped():
                self._prog_frame.pack_forget()
        except tk.TclError:
            pass
        if self.busy:
            self.release()

    # ── the neighbours this widget writes to ──────────────────────────────────
    def _table(self):
        """The Table tab's bound view: the strip and the table are two renderings of one answer."""
        view = self.page.refs.get(self.node.get("table", "result_table"))
        return view if hasattr(view, "widget") else None

    def _put(self, text, tag=None):
        self.view.put(text, tag)

    def clear_view(self):
        self.view.clear()
        self.cells = []
        self._last_cells = None
        self._last_payload = None
        self._last_answer_start = None
        self._last_answer_end = None
        self.stream_mark = None
        table = self._table()
        if table is not None:
            table.rows = []
            table.widget.fill([], "no result yet")

    # ── a run: send, stream, finish ───────────────────────────────────────────
    def begin(self, text):
        self._put("You\n", "you_hdr")
        self._put(f"{text}\n", "you")
        self.view.flush()
        self.stream_mark = self.view.text.index("end-1c")
        self.busy, self.live = True, self.app.server_var.get()
        self.busy_state(True)

    def busy_state(self, busy):
        button = self.page.refs.get(self.node.get("send", "send_btn"))
        if button is not None:
            try:
                button.configure(state="normal", text="Stop" if busy else "Send",
                                 style="Danger.TButton" if busy else "Accent.TButton",
                                 command=self.stop if busy else lambda: self.page.run(
                                     [{"handler": "send"}], {}))
            except tk.TclError:
                pass

    def begin_resume(self):
        self.live = self.app.server_var.get()
        self.busy = True
        self.busy_state(True)

    def stop(self):
        """Ask the server to interrupt, and never wait on it forever: if nothing comes back the
        page releases itself, so a dead request cannot lock the UI."""
        if not self.busy:
            return
        self.app.server.call("task.stop", None, lambda r: None)
        if self.release_job:
            self.view.after_cancel(self.release_job)
        self.release_job = self.view.after(4000, lambda: self.release("stopped"))

    def release(self, note=None):
        if not self.busy:
            return
        self.busy = False
        if self.release_job:
            self.view.after_cancel(self.release_job)
            self.release_job = None
        self.busy_state(False)
        if note:
            self._put(f"  ({note})\n", "meta")

    def token(self, data):
        if self.live == self.app.server_var.get() and self.busy \
                and data.get("task", self.page.spec["page"].get("task_type")) == \
                self.page.spec["page"].get("task_type"):
            self._put(data.get("t", ""))

    def show_analysis_summary(self, summary, title=""):
        if not isinstance(summary, dict) or not summary:
            return
        table = self._table()
        if table is not None:
            table.widget.headings(["key", "value"])
            table.rows = [{"key": key, "value": value} for key, value in summary.items()]
            table.widget.fill(table.rows, "empty summary")
        analysis = self.page.refs.get(self.node.get("analysis", "analysis"))
        if analysis is not None and hasattr(analysis, "show_summary"):
            analysis.show_summary(summary, title=title)
        self._select_analysis_tab()

    def answer(self, payload):
        """What `task.feed` came back with, presented the way the task and the presentation
        parameter say it should be read."""
        self.release()
        task = self.page.spec["page"].get("task_type")
        if not payload or isinstance(payload, tuple):
            self.stream_mark = None
            return
        summary = payload.get("summary")
        if isinstance(summary, dict) and summary:
            self._replace_stream()
            if payload.get("rendered"):
                self._put(payload["rendered"] + "\n", "meta")
            if payload.get("status"):
                self._put(f"  {payload['status']}\n\n", "status")
            self.show_analysis_summary(summary, title=f"{task} (live)")
            self._notify_inspector_feed_done()
            return
        cells = payload.get("cells")
        if payload.get("presentation") == "table":
            self._replace_stream()
            if cells:
                self.fill_table(cells)
                self._put(f"  {len(cells)} row(s) in the Table tab\n", "meta")
            elif payload.get("rendered"):
                self._put(payload["rendered"] + "\n")
            if payload.get("status"):
                self._put(f"  {payload['status']}\n\n", "status")
            self._notify_inspector_feed_done()
            return
        whole = (task == "evaluation" and payload.get("token_level") is False)
        clean = ((task == "generation" and payload.get("presentation") == "argmax") or whole) \
            and payload.get("rendered")
        if cells and not clean:
            self.fill_table(cells)
            self.render_cells(cells, payload)
        elif clean:
            self._replace_stream()
            self._put(payload["rendered"] + "\n")
            if cells:
                self.fill_table(cells)
        elif payload.get("rendered"):
            self._replace_stream()
            self._put(payload["rendered"] + "\n")
        if payload.get("reason") == "paused":
            self.stream_mark = None
            if payload.get("status"):
                self._put(f"\n  {payload['status']}\n", "meta")
            self._notify_inspector_feed_done()
            return
        if payload.get("reason") == "stopped":
            self.stream_mark = None
        if payload.get("used_chat_template") and self.page.vars.get("show_prompt") \
                and self.page.vars["show_prompt"].get() and payload.get("chat_prompt"):
            self._put("  [chat template] "
                      + payload["chat_prompt"].replace("\n", "⏎") + "\n", "meta")
        if payload.get("status"):
            self._put(f"  {payload['status']}\n\n", "status")
        if payload.get("reason") == "stopped":
            self._put("  (stopped)\n", "meta")
        self._notify_inspector_feed_done()

    def _inspector(self):
        return self.page.refs.get(self.node.get("inspector", "inspector"))

    def _notify_inspector_feed_done(self):
        inspector = self._inspector()
        if inspector is not None and hasattr(inspector, "on_feed_done"):
            inspector.on_feed_done()

    def fill_table(self, cells):
        table = self._table()
        if table is None:
            return
        rows = [{"index": cell.get("index", index),
                 "token": cell.get("tok", ""), "prediction": cell.get("label", ""),
                 "probability": cell.get("p", 0.0),
                 "candidates": "  ".join(f"{name} {q:.0%}"
                                         for name, q in (cell.get("top") or [])[1:5])}
                for index, cell in enumerate(cells)]
        table.rows = rows
        table.widget.fill(rows, "no result yet")

    # ── the strip ─────────────────────────────────────────────────────────────
    def _rerender_last(self):
        if not self._last_cells or self._last_payload is None:
            return
        if not self._last_answer_start or not self._last_answer_end:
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
        self.render_cells(self._last_cells, self._last_payload, replace_at=self._last_answer_start)

    def render_cells(self, cells, payload, replace_at=None):
        if replace_at is None:
            self._replace_stream()
        self.view.flush()
        t = self.view.text
        insert_mark = replace_at or t.index("end-1c")
        self._last_answer_start = insert_mark
        self._last_cells, self._last_payload = cells, payload
        palette = self.app.palette()
        self.cells = cells

        def emit(text, tag=None):
            if replace_at is None:
                self._put(text, tag)
            else:
                st = str(t.cget("state"))
                t.configure(state="normal")
                t.insert(self._last_answer_end or insert_mark, text, tag or "")
                self._last_answer_end = t.index(f"{self._last_answer_end or insert_mark} + {len(text)}c")
                t.configure(state=st)

        if replace_at is not None:
            self._last_answer_end = insert_mark

        from matformer.interface.gui.core.task import build_transcript_segments
        task = self.page.spec["page"].get("task_type") or ""
        spans = build_transcript_segments(
            cells, payload or {}, task_type=task, show_boundaries=bool(self.show_boundaries.get()),
        )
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
                           min(1.0, (1 - cell["p"]) * 2.2))
            self.view.text.tag_configure(tag, background=shade, foreground=palette["text"],
                                         borderwidth=1, relief="solid")
        elif subtle:
            self.view.text.tag_configure(tag, background=palette["surface"],
                                         foreground=palette["text"], underline=False)
        else:
            self.view.text.tag_configure(tag, background=palette["surface"],
                                         foreground=palette["text"])
        token = _plain(cell["tok"])
        top_lines = "\n".join(f"{_plain(n)} {q:.0%}" for n, q in (cell.get("top") or [])[1:])
        def _enter(e, c=cell, t=token, tl=top_lines, tg=tag, sub=subtle):
            if sub:
                try:
                    self.view.text.tag_configure(tg, background=palette["accent_soft"])
                except tk.TclError:
                    pass
            tooltip(f"{t}  ->  {_plain(c['label'])} {c['p']:.0%}"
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
        self.view.text.tag_bind(tag, "<Button-1>", lambda e, i=index: self.cell_detail(i))
        self.view.text.tag_bind(tag, "<Button-3>", lambda e, i=index: self._cell_menu(e, i))

    def _replace_stream(self):
        """Forget the tokens watched arriving, so the finished answer is drawn once, not twice."""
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

    # ── detail: the whole distribution behind one token ───────────────────────
    def cell_detail(self, index):
        cell = self.cells[index]
        top = tk.Toplevel(self.app)
        top.title(f"{cell['tok']}   ->   {cell['label']}")
        top.geometry("460x520")
        top.transient(self.app)
        head = ttk.Frame(top)
        head.pack(fill="x", padx=10, pady=(10, 4))
        ttk.Label(head, text=f"«{cell['tok']}»", style="Head.TLabel").pack(side="left")
        stats = ttk.Label(head, style="Muted.TLabel")
        stats.pack(side="left", padx=10)
        holder = ttk.Frame(top)
        holder.pack(fill="both", expand=True, padx=10)
        bottom = ttk.Frame(top)
        bottom.pack(fill="x", padx=10, pady=8)
        ttk.Button(bottom, text="Close", command=top.destroy).pack(side="right")

        def copy():
            self.app.copy(self.detail_text)
        ttk.Button(bottom, text="Copy", style="Ghost.TButton", command=copy).pack(side="right",
                                                                                 padx=4)
        ttk.Button(bottom, text="Top-k of every token", style="Ghost.TButton",
                   command=self.show_details).pack(side="left")

        def got(payload):
            if not payload or isinstance(payload, tuple):
                show_payload(self.app, holder, payload or "no distribution stored")
                return
            data = payload.get("stats") or {}
            self.detail_text = "  ".join(f"{k}: {v}" for k, v in data.items())
            stats.configure(text=self.detail_text)
            table = payload.get("distribution")
            if table and table.get("__table__"):
                table = dict(table, columns=list(table["columns"]) + [""],
                             rows=[dict(row, **{"": _bars(row.get("prob"))})
                                   for row in table["rows"]])
            show_payload(self.app, holder, table)
        self.app.server.call("task.probs", {"index": cell.get("index", index), "top": 50}, got)
        top.bind("<Escape>", lambda e: top.destroy())

    def show_details(self):
        def got(payload):
            if not payload:
                return
            if isinstance(payload, tuple):
                return self.app.toast(payload[1], error=True)
            top = tk.Toplevel(self.app)
            top.title(f"{self.page.spec['page'].get('title', '')} - token detail")
            top.geometry("900x520")
            top.transient(self.app)
            show_payload(self.app, top, payload)
            ttk.Button(top, text="Close", command=top.destroy).pack(anchor="e", padx=8, pady=6)
            top.bind("<Escape>", lambda e: top.destroy())
        self.app.server.call("task.details", None, got)

    def _cell_menu(self, event, index):
        cell = self.cells[index]
        menu = tk.Menu(self.view, tearoff=0, **theme.menu_colors(self.app.palette()))
        menu.add_command(label=f"Distribution of «{cell['tok']}»",
                         command=lambda i=index: self.cell_detail(i))
        menu.add_command(label="Top-k of every token", command=self.show_details)
        menu.add_command(label="Copy token", command=lambda: self.app.copy(cell["tok"]))
        menu.add_separator()
        menu.add_command(label="Keep more candidates…", command=self.detail_knobs)
        popup(menu, event.x_root, event.y_root)

    def detail_knobs(self):
        menu = tk.Menu(self.view, tearoff=0, **theme.menu_colors(self.app.palette()))
        for label, value in (("off - fastest", 0), ("top 5", 5), ("top 25", 25),
                             ("every class / whole vocabulary", -1)):
            menu.add_command(label=label,
                             command=lambda v=value: self.page.run(
                                 [{"rpc": "task.set", "params": {"path": "topk_present",
                                                                "value": v},
                                   "toast": f"topk_present = {v}", "refresh": ["fields"]}]))
        popup(menu, self.view.winfo_pointerx(), self.view.winfo_pointery())

    def _transcript_menu(self, event):
        menu = tk.Menu(self.view, tearoff=0, **theme.menu_colors(self.app.palette()))
        menu.add_command(label="Copy all",
                         command=lambda: self.app.copy(self.view.text.get("1.0", "end-1c")))
        menu.add_command(label="Export…", command=self._export_transcript)
        menu.add_command(label="Clear", command=self.clear_view)
        popup(menu, event.x_root, event.y_root)

    # ── session state ─────────────────────────────────────────────────────────
    def task_state(self, state):
        self.has_model = bool(state.get("loaded"))
        task = self.page.spec["page"].get("task_type")
        self._edited_params = list(state.get("edited_params") or [])
        if task in _ANALYSIS_TASKS and not self._analysis_defaulted:
            self._analysis_defaulted = True
            self._select_analysis_tab()
        if not self.has_model:
            self.page.set_subtitle("no model loaded")
            self.busy_state(False)
            self._altering_plugins = []
            self._update_banner()
            inspector = self._inspector()
            if inspector is not None:
                if hasattr(inspector, "set_plugins"):
                    inspector.set_plugins([])
                if hasattr(inspector, "sync_panels"):
                    inspector.sync_panels()
            return
        self._last_backend_task = state.get("task")
        self.page.set_subtitle(
            f"{state.get('source')}   ·   active task: {state.get('task')}"
            + (f"   ·   sweep: {state['sweep']}" if state.get("sweep") else "")
            + (f"   ·   {state['sweeps']}-run sweep declared"
               if state.get("sweeps", 0) > 1 and not state.get("sweep") else "")
            + ("" if state.get("task") == task else f"   (switching to {task}…)"))
        entry = self.page.refs.get("model_entry")
        if isinstance(entry, ttk.Frame):
            entry = next((one for one in entry.winfo_children() if isinstance(one, ttk.Entry)), None)
        if state.get("source") and entry is not None and not entry.get().strip():
            entry.insert(0, state["source"])
        if not self.info_done:
            self.info_done = True
            self.model_info()
        self._update_banner()
        self.check_plugins()
        self.assume_task(state)

    def assume_task(self, state):
        """Every task page drives the one server-wide session, so arriving here switches the
        backend task whenever the active page differs from the server's current task."""
        task = self.page.spec["page"].get("task_type")
        if not task or not state.get("loaded", True):
            return
        if state.get("task") == task:
            self._switching_to = None
            if not self.page.data.get("fields"):
                self.page.fetch(["fields"])
            return
        if self.app.pages.get(self.app.current) is not self.page:
            return
        if self._switching_to == task:
            return
        self._switching_to = task

        def _done(res):
            self._switching_to = None
            if isinstance(res, tuple):
                self.app.toast(f"switch task to {task} failed: {res[1]}", error=True)
                return
            self._last_backend_task = task
            self.page.fetch(["state", "fields"])

        self.app.server.call("task.use", {"name": task}, _done)

    def _update_banner(self):
        banner = self.page.refs.get(self.node.get("banner", "banner"))
        if banner is None:
            return
        parts = []
        if self._altering_plugins:
            kinds = ", ".join(sorted({str(r.get("kind")) for r in self._altering_plugins}))
            parts.append(f"{len(self._altering_plugins)} active plugin(s): {kinds}")
        if self._edited_params:
            preview = ", ".join(self._edited_params[:3])
            if len(self._edited_params) > 3:
                preview += f" (+{len(self._edited_params) - 3} more)"
            parts.append(f"{len(self._edited_params)} edited parameter(s): {preview}")
        banner.configure(text=(f"⚠  {'; '.join(parts)}  |  model outputs may be modified"
                               if parts else ""))

    def check_plugins(self):
        """A mounted active runtime plugin can change what the model computes. Say so plainly."""
        if not self.has_model:
            return

        def got(payload):
            rows = (payload or {}).get("plugins") or [] if not isinstance(payload, tuple) else []
            self._altering_plugins = [
                row for row in rows
                if row.get("origin", "runtime") == "runtime"
                and bool(row.get("active", True))
                and row.get("state", "active") == "active"
                and not str(row.get("kind", "")).startswith("activation_store")
                and row.get("kind") != "activation_cache"
            ]
            self._update_banner()
            inspector = self._inspector()
            if inspector is not None:
                if hasattr(inspector, "set_plugins"):
                    inspector.set_plugins(rows)
                if hasattr(inspector, "sync_panels"):
                    inspector.sync_panels()
        self.app.server.call("plugin.list", None, got)

    def model_info(self):
        console = self.page.refs.get(self.node.get("info", "model_info"))
        text = getattr(console, "widget", console)
        if not isinstance(text, Console):
            return

        def got(payload):
            if payload and not isinstance(payload, tuple):
                text.clear()
                text.put(payload["text"])
        self.app.server.call("task.info", None, got)

    def run_summary(self, payload):
        """`task.run` / `task.run_dataset` answers with a summary: table + analysis draw it."""
        self._hide_progress()
        if not payload or isinstance(payload, tuple):
            return
        summary = payload.get("summary")
        if isinstance(summary, dict) and summary:
            self.show_analysis_summary(summary, title=f"{self.page.spec['page'].get('task_type')} run")
        self._put((payload.get("text") or "(no summary)") + "\n\n", "status")
        self._notify_inspector_feed_done()

    def export_tokens(self):
        rows = [{"position": index, "token": cell.get("tok"), "prediction": cell.get("label"),
                 "probability": cell.get("p"),
                 "candidates": "  ".join(f"{name} {q:.4g}"
                                         for name, q in (cell.get("top") or [])[1:])}
                for index, cell in enumerate(self.cells)]
        return rows


class MaskingBar(ttk.Frame):
    """Explicit mode selector and Insert [MASK] control bar shown above the prompt on Masking pages."""

    _HINTS = {
        "manual": "Type [MASK] or click Insert [MASK]",
        "maskerator": "Maskerator randomly masks tokens using masking parameters",
        "auto": "Uses [MASK] if present, otherwise runs Maskerator",
    }

    def __init__(self, app, parent, node, page):
        super().__init__(parent)
        self.app, self.page, self.node = app, page, node
        self.active = page.spec["page"].get("task_type") == "masking"
        self.mode_var = tk.StringVar(value="auto")
        if not self.active:
            self.configure(height=1)
            return
        bar = WrapFrame(self, padx=6, pady=2)
        bar.pack(fill="x", pady=(2, 2))
        ttk.Label(bar, text="Masking:", style="Head.TLabel")
        for val, lbl in (("manual", "Manual [MASK]"), ("maskerator", "Auto Maskerator"), ("auto", "Auto")):
            ttk.Radiobutton(bar, text=lbl, value=val, variable=self.mode_var,
                            command=self._mode_changed)
        self.insert_btn = ttk.Button(bar, text="Insert [MASK]", style="Ghost.TButton",
                                     command=self._insert_mask)
        self.hint_lbl = ttk.Label(bar, text=self._HINTS["auto"], style="Muted.TLabel")
        bar.relayout()
        self._bar = bar
        page.refs[node.get("id") or "masking_bar"] = self

    def _mode_changed(self):
        mode = self.mode_var.get()
        self._update_hint(mode)
        self.app.server.call("task.set", {"path": "mode", "value": mode},
                             lambda r: (not isinstance(r, tuple)) and self.page.fetch(["fields"]))

    def _update_hint(self, mode):
        if not self.active:
            return
        self.hint_lbl.configure(text=self._HINTS.get(mode, ""))
        self.insert_btn.configure(state="disabled" if mode == "maskerator" else "normal")
        self._bar.relayout()

    def _insert_mask(self):
        prompt = self.page.refs.get("prompt")
        if not isinstance(prompt, tk.Text):
            return
        idx = prompt.index(tk.INSERT)
        before = prompt.get(f"{idx} - 1c", idx) if idx != "1.0" else ""
        prefix = " " if before and not before.isspace() else ""
        prompt.insert(idx, f"{prefix}[MASK] ")
        prompt.focus_set()

    def refresh(self):
        if not self.active:
            return
        payload = self.page.data.get(self.node.get("fields_source", "fields"))
        if not isinstance(payload, dict):
            return
        for f in payload.get("fields") or []:
            if f.get("name") == "mode" and f.get("default"):
                mode = str(f["default"])
                self.mode_var.set(mode)
                self._update_hint(mode)
                break


@component("masking_bar")
def masking_bar(app, parent, node, page):
    return MaskingBar(app, parent, node, page)


_SECTION_TITLES = {
    "single batch related configs": "Presentation & display",
    "summary-related configs": "Summary & metrics",
    "summary related configs": "Summary & metrics",
}
_PRESENTATION_FIELDS = frozenset({"presentation", "topk_present"})


def _clean_section_title(raw: str) -> str:
    key = str(raw or "").strip().lower()
    if not key:
        return ""
    if key in _SECTION_TITLES:
        return _SECTION_TITLES[key]
    return str(raw).strip()


class TaskParamsPanel(ttk.Frame):
    """Live task parameters sidebar: filters to live basic options by default, with Auto-apply."""

    def __init__(self, app, parent, node, page):
        super().__init__(parent)
        self.app, self.page, self.node = app, page, node
        self.form = None
        self._forms = []
        self._sections = {}
        self._all_fields = []
        self._pending_jobs = {}
        self.auto_apply = tk.BooleanVar(value=True)
        self.show_all = tk.BooleanVar(value=False)

        hdr = WrapFrame(self, padx=4, pady=2)
        hdr.pack(fill="x", pady=(0, 3))
        ttk.Checkbutton(hdr, text="Auto-apply", variable=self.auto_apply)
        ttk.Checkbutton(hdr, text="Advanced", variable=self.show_all,
                        command=self._rebuild)
        ttk.Button(hdr, text="Apply", command=lambda: page.run([{"handler": "apply_params"}], {}))
        ttk.Button(hdr, text="Reload", style="Ghost.TButton",
                   command=lambda: page.fetch([node.get("fields_source", "fields")]))
        hdr.relayout()

        self.scroll = ScrollBox(app, self, width=260)
        self.scroll.pack(fill="both", expand=True, pady=(0, 3))
        vid = node.get("id") or "param_fields"
        page.refs[vid] = self
        page.getters[vid] = self.values

    def refresh(self):
        payload = self.page.data.get(self.node.get("fields_source", "fields"))
        if payload is None or isinstance(payload, tuple):
            return
        fields = payload.get("fields") if isinstance(payload, dict) else payload
        self._all_fields = list(fields or [])
        stream = self.page.refs.get("stream")
        if stream is not None and hasattr(stream, "sync_fields"):
            stream.sync_fields(self._all_fields)
        self._rebuild()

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

        core = []
        named_sections = {}
        expanded_map = {}

        for item in active_basic:
            sec = _clean_section_title(item.pop("section", ""))
            if item.get("name") in _PRESENTATION_FIELDS or sec == "Presentation & display":
                named_sections.setdefault("Presentation & display", []).append(item)
                expanded_map.setdefault("Presentation & display", True)
            elif sec:
                named_sections.setdefault(sec, []).append(item)
                expanded_map.setdefault(sec, True)
            else:
                core.append(item)

        adv_rest = []
        for item in adv_live:
            sec = _clean_section_title(item.pop("section", ""))
            if sec == "Masking":
                named_sections.setdefault("Masking", []).append(item)
                expanded_map.setdefault("Masking", False)
            else:
                adv_rest.append(item)
        if adv_rest:
            named_sections["Advanced"] = adv_rest
            expanded_map["Advanced"] = False

        if non_live:
            batch_items = []
            for item in non_live:
                item.pop("section", None)
                batch_items.append(item)
            named_sections["Batch / dataset only"] = batch_items
            expanded_map["Batch / dataset only"] = False

        sections = [(title, items, expanded_map.get(title, False))
                    for title, items in named_sections.items() if items]
        return core, sections

    def _visible_fields(self):
        core, sections = self._grouped_fields()
        out = [dict(f) for f in core]
        for title, items, _expanded in sections:
            for idx, item in enumerate(items):
                copy_item = dict(item)
                if idx == 0:
                    copy_item["section"] = title
                out.append(copy_item)
        return out

    def _rebuild(self):
        for child in self.scroll.inner.winfo_children():
            child.destroy()
        self._forms = []
        self._sections = {}
        core, sections = self._grouped_fields()
        if not core and not sections:
            ttk.Label(self.scroll.inner, text="No parameters for this task.",
                      style="Muted.TLabel").pack(anchor="w", padx=4, pady=6)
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
        if not self.auto_apply.get():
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
            if name in ("learning_signal", "mode", "all_token_probs"):
                self.page.fetch([self.node.get("fields_source", "fields")])

        self.app.server.call("task.set", {"path": name, "value": value}, _done)

    def values(self):
        out = {}
        for form in self._forms:
            out.update(form.values())
        return out


@component("task_params")
def task_params(app, parent, node, page):
    return TaskParamsPanel(app, parent, node, page)


class TaskInspector(ttk.Frame):
    """Tabbed right-hand inspector for Task pages: Parameters, Model, and dynamic plugin tabs."""

    def __init__(self, app, parent, node, page):
        super().__init__(parent)
        self.app, self.page, self.node = app, page, node
        self.slot = node.get("slot", "task_inspector")
        self._panels_meta = []
        self._pinned = set()
        self._hidden = set()
        self._dynamic_tabs = {}
        self._sync_in_flight = False
        self._sync_queued = False

        strip = ttk.Frame(self)
        strip.pack(side="top", fill="x", pady=(0, 2))
        self._status_lbl = ttk.Label(strip, text="", style="Muted.TLabel")
        self._status_lbl.pack(side="left", padx=(4, 0))
        self._panels_btn = ttk.Menubutton(strip, text="Panels ▾", style="Ghost.TButton")
        self._panels_menu = tk.Menu(self._panels_btn, tearoff=0,
                                    **theme.menu_colors(app.palette()))
        self._panels_btn["menu"] = self._panels_menu
        self._panels_btn.pack(side="right")
        self._panels_btn.bind("<Button-1>", lambda _e: self._rebuild_panels_menu(), add="+")

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True)

        self._params_tab = ttk.Frame(self.notebook)
        params_node = {"id": "param_fields", "fields_source": node.get("fields_source", "fields")}
        self.params = TaskParamsPanel(app, self._params_tab, params_node, page)
        self.params.pack(fill="both", expand=True, padx=4, pady=4)
        self.notebook.add(self._params_tab, text="Parameters")

        self._model_tab = ttk.Frame(self.notebook)
        self._build_model_tab(self._model_tab)
        self.notebook.add(self._model_tab, text="Model")

        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)
        self._rebuild_panels_menu()
        app.register_paintable(self)

        vid = node.get("id") or "inspector"
        page.refs[vid] = self

    def _build_model_tab(self, parent):
        bar = WrapFrame(parent, padx=4, pady=2)
        bar.pack(fill="x", padx=4, pady=(4, 4))
        ttk.Button(bar, text="Refresh", style="Ghost.TButton",
                   command=self.refresh_model_tab)
        ttk.Button(bar, text="Attach plugin…", style="Ghost.TButton",
                   command=lambda: PluginAttachDialog(self.app, self.page))
        self._detach_btn = ttk.Button(bar, text="Detach", style="Danger.TButton",
                                      state="disabled", command=self._detach_selected)
        ttk.Button(bar, text="Open Inspector", style="Ghost.TButton",
                   command=lambda: self.app.select_page("internals"))
        bar.relayout()

        ttk.Label(parent, text="Model info", style="Muted.TLabel").pack(
            anchor="w", padx=6, pady=(2, 2))
        self.model_info_console = Console(self.app, parent, height=6)
        self.model_info_console.pack(fill="both", expand=True, padx=4, pady=(0, 6))
        self.page.refs["model_info"] = self.model_info_console

        ttk.Label(parent, text="Mounted plugins", style="Muted.TLabel").pack(
            anchor="w", padx=6, pady=(2, 2))
        self.plugins_table = TableList(self.app, parent, height=6,
                                       on_select=self._on_plugin_select,
                                       on_menu=self._plugin_row_menu)
        self.plugins_table.headings(["state", "kind", "socket", "id"])
        self.plugins_table.fill([], "no plugin mounted")
        self.plugins_table.pack(fill="both", expand=True, padx=4, pady=(0, 4))

    def repaint(self, p):
        try:
            if self._panels_menu.winfo_exists():
                self._panels_menu.configure(**theme.menu_colors(p))
        except tk.TclError:
            pass

    def _on_plugin_select(self, row):
        try:
            self._detach_btn.configure(
                state="normal" if (row and row.get("id")) else "disabled")
        except tk.TclError:
            pass

    def _plugin_row_menu(self, menu, row):
        if not row or not row.get("id"):
            return
        pid = row["id"]
        if row.get("can_enable"):
            menu.add_command(label="Enable / Mount", command=lambda: self._toggle_plugin("plugin.enable", pid))
        if row.get("can_disable"):
            menu.add_command(label="Disable (keep available)", command=lambda: self._toggle_plugin("plugin.disable", pid))
        menu.add_command(label="Detach / Remove", command=self._detach_selected)
        menu.add_separator()
        menu.add_command(label="Copy plugin id", command=lambda: self.app.copy(pid))

    def _toggle_plugin(self, rpc_name, pid):
        def _done(res):
            if isinstance(res, tuple):
                return self.app.toast(str(res[1]), error=True)
            msg = (res or {}).get("msg") if isinstance(res, dict) else f"updated {pid}"
            self.app.toast(msg or f"updated {pid}")
            _refresh_task_states(self.app)
            self.sync_panels()
            internals = getattr(self.app, "pages", {}).get("internals")
            if internals is not None and hasattr(internals, "fetch"):
                internals.fetch(["plugins", "sockets", "params"])

        self.app.server.call(rpc_name, {"id": pid}, _done)

    def _detach_selected(self):
        row = self.plugins_table.selected()
        if not row or not row.get("id"):
            return
        pid = row["id"]

        def _done(res):
            if isinstance(res, tuple):
                return self.app.toast(str(res[1]), error=True)
            self.app.toast(f"detached {pid}")
            _refresh_task_states(self.app)
            self.sync_panels()
            internals = getattr(self.app, "pages", {}).get("internals")
            if internals is not None and hasattr(internals, "fetch"):
                internals.fetch(["plugins", "sockets", "params"])

        self.app.server.call("plugin.detach", {"id": pid}, _done)

    def set_plugins(self, rows):
        clean = [{
            "state": r.get("state", "active"),
            "kind": r.get("kind", ""),
            "socket": r.get("socket", ""),
            "id": r.get("id", ""),
            "can_enable": bool(r.get("can_enable", False)),
            "can_disable": bool(r.get("can_disable", True)),
        } for r in (rows or []) if isinstance(r, dict)]
        try:
            if self.plugins_table.winfo_exists():
                self.plugins_table.fill(clean, "no plugin mounted")
                self._on_plugin_select(self.plugins_table.selected())
        except tk.TclError:
            pass

    def refresh_model_tab(self):
        stream = self.page.refs.get("stream")
        if stream is not None:
            if hasattr(stream, "model_info"):
                stream.model_info()
            if hasattr(stream, "check_plugins"):
                stream.check_plugins()
            return
        self.app.server.call("plugin.list", None, lambda p: (
            self.set_plugins((p or {}).get("plugins") or [])
            if isinstance(p, dict) else None
        ))

    def _rebuild_panels_menu(self):
        try:
            if not self._panels_menu.winfo_exists():
                return
        except tk.TclError:
            return
        self._panels_menu.delete(0, "end")
        if not self._panels_meta:
            self._panels_menu.add_command(label="No plugin panels registered", state="disabled")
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
                suffix = " (mounted)" if mounted else ""
                self._panels_menu.add_command(
                    label=f"{mark}{title}{suffix}",
                    command=lambda p=pid: self.toggle_panel(p),
                )
        self._panels_menu.add_separator()
        self._panels_menu.add_command(label="Refresh panels", command=self.sync_panels)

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

    def sync_panels(self):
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

        try:
            self.app.server.call("plugin.gui_panels", {"slot": self.slot}, _got)
        except Exception:
            self._sync_in_flight = False

    def _apply_panels(self, panels):
        self._panels_meta = list(panels or [])
        visible = visible_slot_panels(self._panels_meta, pinned=self._pinned, hidden=self._hidden)
        wanted_by_id = {panel["id"]: panel for panel in visible}

        for pid in list(self._dynamic_tabs):
            if pid not in wanted_by_id:
                entry = self._dynamic_tabs.pop(pid)
                try:
                    self.notebook.forget(entry["frame"])
                except tk.TclError:
                    pass
                try:
                    entry["frame"].destroy()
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
                    self.app.log("GUI", f"plugin panel '{pid}' failed: {exc}")

        n_dyn = len(self._dynamic_tabs)
        try:
            self._status_lbl.configure(
                text=f"{n_dyn} plugin panel{'s' if n_dyn != 1 else ''}" if n_dyn else "")
        except tk.TclError:
            pass
        self._rebuild_panels_menu()

    def _on_tab_changed(self, _event=None):
        try:
            selected = str(self.notebook.select())
        except tk.TclError:
            return
        if selected == str(self._model_tab):
            self.refresh_model_tab()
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
            is_selected = str(entry["frame"]) == selected
            if is_selected or bool(entry["meta"].get("refresh_on_feed")):
                self._refresh_panel_page(entry["page"])

    def activated(self):
        self.sync_panels()

    def server_changed(self):
        self.sync_panels()
        for entry in list(self._dynamic_tabs.values()):
            entry["page"].server_changed()

    def on_event(self, server, name, data):
        for entry in list(self._dynamic_tabs.values()):
            entry["page"].on_event(server, name, data)


@component("task_inspector")
def task_inspector(app, parent, node, page):
    return TaskInspector(app, parent, node, page)


class DynamicPanelHost(ttk.Frame):
    """Domain-agnostic dynamic tabbed host for RPC-supplied declarative TOML panels."""

    def __init__(self, app, parent, node, page):
        super().__init__(parent)
        self.app, self.page, self.node = app, page, node
        self.slot = node.get("slot", "all")
        self.rpc = node.get("rpc", "")
        self.show_all = bool(node.get("show_all", False))
        self._menu_label = str(node.get("menu_label") or "Panels ▾")
        self._empty_label = str(node.get("empty_label") or "No panels available")
        self._refresh_label = str(node.get("refresh_label") or "Refresh")
        self._panels_meta = []
        self._pinned = set()
        self._hidden = set()
        self._dynamic_tabs = {}
        self._sync_in_flight = False
        self._sync_queued = False

        strip = ttk.Frame(self)
        strip.pack(side="top", fill="x", pady=(0, 4))
        self._status_lbl = ttk.Label(strip, text="", style="Muted.TLabel")
        self._status_lbl.pack(side="left", padx=(4, 0))
        self._refresh_btn = ttk.Button(strip, text=self._refresh_label, style="Ghost.TButton",
                                       command=self.sync_panels)
        self._refresh_btn.pack(side="right", padx=(4, 0))
        self._panels_btn = ttk.Menubutton(strip, text=self._menu_label, style="Ghost.TButton")
        self._panels_menu = tk.Menu(self._panels_btn, tearoff=0,
                                    **theme.menu_colors(app.palette()))
        self._panels_btn["menu"] = self._panels_menu
        self._panels_btn.pack(side="right")
        self._panels_btn.bind("<Button-1>", lambda _e: self._rebuild_menu(), add="+")

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True)
        self._empty_frame = ttk.Frame(self.notebook)
        ttk.Label(self._empty_frame, text=self._empty_label, style="Muted.TLabel").pack(
            padx=16, pady=24, anchor="center")
        self._empty_shown = False

        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)
        self._show_empty(True)
        self._rebuild_menu()
        app.register_paintable(self)

        vid = node.get("id") or f"panel_slot_{id(self)}"
        page.refs[vid] = self
        self.after(20, self.sync_panels)

    def _show_empty(self, show: bool):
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
                try:
                    self.notebook.forget(entry["frame"])
                except tk.TclError:
                    pass
                try:
                    entry["frame"].destroy()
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
        for entry in self._dynamic_tabs.values():
            if str(entry["frame"]) == selected:
                self._refresh_panel_page(entry["page"])
                break

    @staticmethod
    def _refresh_panel_page(panel_page):
        on_open = (panel_page.spec.get("page") or {}).get("on_open")
        panel_page.fetch(on_open or None)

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


@component("panel_slot")
def panel_slot(app, parent, node, page):
    return DynamicPanelHost(app, parent, node, page)


# ── the verbs the task page's buttons run ────────────────────────────────────────────────────
@component("chat_menu")
def chat_menu(app, parent, node, page):
    """The chat options, read from the server when the menu is opened: whether this model has a
    template at all, the toggles that template reads, and the system prompt."""
    button = ttk.Menubutton(parent, text=node.get("text", "Chat"),
                            style=node.get("style", "Ghost.TButton"))
    menu = tk.Menu(button, tearoff=0, **theme.menu_colors(app.palette()))
    button["menu"] = menu

    def show(_event=None):
        def got(state):
            if not state or isinstance(state, tuple):
                return
            menu.delete(0, "end")
            available = state.get("available")
            button.configure(state="normal" if available else "disabled")
            if not available:
                menu.add_command(label="no chat template for this model", state="disabled")
                return
            use = state.get("use")
            menu.add_command(label=f"{'✓ ' if use else '   '}Use chat template",
                             command=lambda: change({"use": not use}))
            menu.add_command(label="System prompt…", command=lambda: prompt("system"))
            menu.add_command(label="Chat template…", command=lambda: prompt("template"))
            menu.add_separator()
            var = page.vars.setdefault(node.get("var", "show_prompt"),
                                       tk.BooleanVar(value=False))
            menu.add_checkbutton(label="Show templated prompt", variable=var)
            features = state.get("features") or []
            if features:
                menu.add_separator()
                options = state.get("options") or {}
                for feature in features:
                    one = tk.BooleanVar(value=bool(options.get(feature, True)))
                    menu.add_checkbutton(
                        label=f"Template: {feature}", variable=one,
                        command=lambda f=feature, v=one, o=dict(options): change(
                            {"options": {**o, f: v.get()}}))
        app.server.call("task.chat", None, got)

    def change(payload):
        def done(result):
            if result and not isinstance(result, tuple):
                app.toast("chat settings updated")
        app.server.call("task.chat", payload, done)

    def prompt(kind):
        from tkinter.simpledialog import askstring
        if kind == "system":
            value = askstring("System prompt", "System prompt:", parent=page)
            method, label = "task.system", value
        else:
            value = askstring("Chat template",
                              "Template (on/off, or inline Jinja/.jinja path):", parent=page)
            method, label = "task.template", value
        if value is None:
            return
        app.server.call(method, {"text": label},
                        lambda r: r and not isinstance(r, tuple) and page.refs.get("stream")
                        and page.refs["stream"]._put(str(r.get("text", "")) + "\n", "meta"))

    button.bind("<Button-1>", show)
    page.refs[node.get("id") or "chat"] = button
    return button


@component("miniplot")
def miniplot(app, parent, node, page):
    """A small Tk chart (no matplotlib on a laptop): bars for a distribution, a scatter for the
    PCA of the per-sequence means. The page decides which by which question it asked."""
    from matformer.interface.gui.tk.panels import MiniPlot
    plot = MiniPlot(app, parent)
    page.refs[node.get("id") or "plot"] = plot
    return plot


@component("interactive_plot")
def interactive_plot(app, parent, node, page):
    """Generic 2D/3D interactive plot renderer consuming Plot / Plot3D payloads."""
    from matformer.interface.gui.tk.scatter_viz import InteractivePlotCanvas

    def _run(key, extra):
        steps = node.get(key)
        if steps:
            page.run(steps, extra)

    detach_steps = node.get("on_detach")
    gif_steps = node.get("on_export_gif")
    ctx_menu_items = node.get("menu")
    def _post_plot_menu(event, hit, selected_ids):
        if ctx_menu_items:
            ctx_extra = {"point": hit or {}, "selected_ids": list(selected_ids or ())}
            page.renderer.menu(app, page, ctx_menu_items, event, ctx_extra)
        elif node.get("on_context_menu"):
            _run("on_context_menu", {"event": event, "point": hit, "selected_ids": selected_ids})

    plot = InteractivePlotCanvas(
        app,
        parent,
        height=int(node.get("height", 340)),
        on_point_click=(lambda pt: _run("on_point_click", {"point": pt})) if node.get("on_point_click") else None,
        on_coord_click=(lambda coords: _run("on_coord_click", {"coords": coords})) if node.get("on_coord_click") else None,
        on_region_select=(lambda pts, bounds, centroid: _run(
            "on_region_select", {"points": pts, "bounds": bounds, "centroid": centroid}
        )) if node.get("on_region_select") else None,
        on_export_gif=(lambda: _run("on_export_gif", {})) if gif_steps else None,
        on_detach=(lambda: _run("on_detach", {})) if detach_steps else None,
        on_context_menu=_post_plot_menu if (ctx_menu_items or node.get("on_context_menu")) else None,
    )
    page.refs[node.get("id") or "plot"] = plot
    return plot


# ── the config editor: one tab per section the framework found ────────────────────────────────
_LAYER_SELECTORS = ("0", "even", "odd", "every_2", "every_4", "every_4_offset_3", "0_4", "4_8", "range_0_6")


def _match_layer_pattern(pattern: str, num_layers: int) -> list[int]:
    from matformer.utils.key_templates import parse_layer_spec
    return sorted(parse_layer_spec(str(pattern or "").strip(), num_layers))


def _tab_label(section):
    name = (section.get("name") or "").replace("_None", "")
    if not name or name == "default":
        return section["section"]
    return f"{section['section']}.{name}"


def _prepare_group_fields(fields):
    out, prev_group = [], None
    for f in fields:
        item = dict(f)
        grp = item.get("group")
        if grp and grp != prev_group:
            item["section"] = grp
        if grp:
            prefix = f"{grp.replace('_', ' ')} · "
            if str(item.get("label", "")).startswith(prefix):
                item["label"] = item["label"][len(prefix):]
        prev_group = grp
        out.append(item)
    return out


def _same_value(current, default, kind):
    if current == default:
        return True
    if kind == "json":
        if current in (None, "") and default in (None, ""):
            return True
        ref = default
        if isinstance(ref, str):
            try:
                ref = json.loads(ref)
            except (ValueError, TypeError):
                pass
        return current == ref
    if kind in ("float", "sci"):
        try:
            a, b = float(current), float(default)
            return abs(a - b) <= 1e-12 * max(1.0, abs(a), abs(b))
        except (TypeError, ValueError):
            return False
    return False


def _flatten_dict(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten_dict(v, key))
        else:
            out[key] = v
    return out


def _unflatten_dict(d):
    root = {}
    for k, v in (d or {}).items():
        parts = k.split(".")
        node = root
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = v
    return root


class CustomLayersDialog(tk.Toplevel):
    """Structured editor for model.custom_layers reusing default_layer field definitions,
    with live pattern matching preview and dynamic sequence_mixer schema switching."""

    def __init__(self, app, layer_fields, base_values, initial_rules, on_apply, num_layers: int = 12):
        super().__init__(app)
        self.app, self.on_apply = app, on_apply
        self.num_layers = max(1, int(num_layers or 12))
        self.base_values = dict(base_values)
        self.rules = {str(k): dict(v) for k, v in (initial_rules or {}).items()
                      if isinstance(v, dict)}
        self.active_key = None
        self._raw_layer_fields = list(layer_fields)
        self.layer_fields = self._normalize_layer_fields(layer_fields)
        self.title("Edit custom layers")
        self.transient(app)
        self._build()
        self.bind("<Escape>", lambda e: self.destroy())
        fit_dialog(self, 860, 580)

    def _normalize_layer_fields(self, raw_fields):
        out = []
        for f in raw_fields:
            item = dict(f)
            sub = item["name"]
            if sub.startswith("default_layer."):
                sub = sub[len("default_layer."):]
            item["name"] = sub
            item["toggle"] = True
            item["on"] = False
            grp = item.get("group") or ""
            item["group"] = grp[len("default_layer."):] if grp.startswith("default_layer.") else (grp or None)
            if "." in sub:
                item["label"] = sub.rsplit(".", 1)[-1].replace("_", " ").capitalize()
            else:
                item["label"] = sub.replace("_", " ").capitalize()
            if sub in self.base_values and self.base_values[sub] is not None:
                item["default"] = self.base_values[sub]
            out.append(item)
        return out

    def _build(self):
        bottom = ttk.Frame(self)
        bottom.pack(side="bottom", fill="x", padx=12, pady=10)
        ttk.Button(bottom, text="Apply", style="Accent.TButton", command=self._apply).pack(
            side="right", padx=4)
        ttk.Button(bottom, text="Cancel", style="Ghost.TButton", command=self.destroy).pack(
            side="right")

        pan = ttk.PanedWindow(self, orient="horizontal")
        pan.pack(fill="both", expand=True, padx=12, pady=(12, 4))

        left = ttk.Frame(pan)
        pan.add(left, weight=0)
        ttk.Label(left, text="Layer rules", style="Head.TLabel").pack(anchor="w")
        palette = self.app.palette()
        self.rule_list = tk.Listbox(left, width=22, height=16, exportselection=False,
                                    font=("TkFixedFont", 9), activestyle="none",
                                    bg=palette["surface"], fg=palette["text"],
                                    selectbackground=palette["accent_soft"],
                                    selectforeground=palette["text"],
                                    highlightthickness=1, highlightbackground=palette["border"], bd=0)
        self.rule_list.pack(fill="both", expand=True, pady=(4, 6))
        self.rule_list.bind("<<ListboxSelect>>", self._select_rule)
        lrow = ttk.Frame(left)
        lrow.pack(fill="x")
        ttk.Button(lrow, text="Add rule", command=self._add_rule).pack(side="left", padx=(0, 4))
        ttk.Button(lrow, text="Remove", style="Ghost.TButton", command=self._del_rule).pack(
            side="left")

        right = ttk.Frame(pan)
        pan.add(right, weight=1)
        top = ttk.Frame(right)
        top.pack(fill="x", pady=(0, 2))
        ttk.Label(top, text="Selector:").pack(side="left")
        self.sel_combo = ttk.Combobox(top, values=list(_LAYER_SELECTORS), width=18)
        self.sel_combo.pack(side="left", padx=6)
        self.sel_combo.bind("<KeyRelease>", lambda _e: self._update_preview())
        self.sel_combo.bind("<<ComboboxSelected>>", lambda _e: self._update_preview())
        ttk.Label(top, text="Valid: 0, even, odd, every_N, every_N_offset_K, S_E, range_S_E",
                  style="Muted.TLabel").pack(side="left")
        self.preview_lbl = ttk.Label(right, text="", style="Muted.TLabel")
        self.preview_lbl.pack(anchor="w", pady=(0, 4))
        ttk.Label(right, text="Tick fields to override from default_layer:",
                  style="Muted.TLabel").pack(anchor="w", pady=(0, 4))

        self.scroll = ScrollBox(self.app, right, width=10)
        self.scroll.pack(fill="both", expand=True)
        self.form = None
        self._refresh_list(select_first=True)

    def _update_preview(self):
        pat = self.sel_combo.get().strip()
        if not pat:
            self.preview_lbl.configure(text=f"Enter a pattern or click 'Add rule' (model has {self.num_layers} layers)")
            return
        matched = _match_layer_pattern(pat, self.num_layers)
        if matched:
            shown = ", ".join(str(i) for i in matched[:16])
            if len(matched) > 16:
                shown += f", … (+{len(matched) - 16})"
            self.preview_lbl.configure(
                text=f"Matches {len(matched)}/{self.num_layers} layer(s): [{shown}]",
                foreground=self.app.palette()["ok"])
        else:
            self.preview_lbl.configure(
                text=f"Matches 0/{self.num_layers} layers — check pattern syntax",
                foreground=self.app.palette()["warn"])

    def _on_field_change(self, name, value):
        if name != "sequence_mixer" or not value or not self.app.server.up:
            return
        cur_vals = self.form.values() if self.form else {}
        cur_vals["sequence_mixer"] = value

        def _got(res):
            if not self.winfo_exists() or isinstance(res, tuple) or not isinstance(res, dict):
                return
            new_sub = []
            for f in res.get("fields") or []:
                item = dict(f)
                item["name"] = f"sequence_mixer_config.{item['name']}"
                item["group"] = "sequence_mixer_config"
                new_sub.append(item)
            kept = [f for f in self.layer_fields if not f["name"].startswith("sequence_mixer_config.")]
            self.layer_fields = kept + self._normalize_layer_fields(new_sub)
            self._build_form(_unflatten_dict(cur_vals))

        self.app.server.call("config.variant_schema",
                             {"category": "sequence_mixer", "variant": str(value)}, _got)

    def _build_form(self, overrides=None):
        if self.form is not None:
            self.form.destroy()
        self.form = Form(self.app, self.scroll.inner, _prepare_group_fields(self.layer_fields),
                         on_field_change=self._on_field_change)
        self.form.pack(fill="x", anchor="n", padx=4, pady=4)
        for name, (_get, put, tog) in self.form.entries.items():
            if name in self.base_values and self.base_values[name] is not None:
                try:
                    put(self.base_values[name])
                except (ValueError, tk.TclError):
                    pass
            if tog is not None:
                tog.set(False)
        if overrides:
            self.form.load(_flatten_dict(overrides))

    def _commit_current(self):
        if self.form is None:
            return
        vals = _unflatten_dict(self.form.values())
        typed = self.sel_combo.get().strip()
        if self.active_key is None:
            if typed and vals:
                self.active_key = typed
                self.rules[self.active_key] = vals
            return
        new_key = typed or self.active_key
        if new_key != self.active_key:
            self.rules.pop(self.active_key, None)
            self.active_key = new_key
        self.rules[self.active_key] = vals

    def _refresh_list(self, select_key=None, select_first=False):
        self.rule_list.delete(0, "end")
        keys = list(self.rules.keys())
        for k in keys:
            self.rule_list.insert("end", k)
        target = select_key if select_key in keys else (keys[0] if (select_first and keys) else None)
        if target is not None:
            idx = keys.index(target)
            self.rule_list.selection_set(idx)
            self.active_key = target
            self.sel_combo.set(target)
            self._build_form(self.rules.get(target))
        else:
            self.active_key = None
            self.sel_combo.set("")
            self._build_form({})
        self._update_preview()

    def _select_rule(self, _event=None):
        sel = self.rule_list.curselection()
        if not sel:
            return
        chosen = self.rule_list.get(sel[0])
        if chosen == self.active_key:
            return
        self._commit_current()
        self.active_key = chosen
        self.sel_combo.set(chosen)
        self._build_form(self.rules.get(chosen))
        self._update_preview()

    def _add_rule(self):
        self._commit_current()
        typed = self.sel_combo.get().strip()
        chosen = typed if (typed and typed not in self.rules) else next(
            (s for s in _LAYER_SELECTORS if s not in self.rules), f"layer_{len(self.rules)}")
        self.rules[chosen] = {}
        self._refresh_list(select_key=chosen)

    def _del_rule(self):
        if self.active_key is None:
            return
        self.rules.pop(self.active_key, None)
        self.active_key = None
        self._refresh_list(select_first=True)

    def _apply(self):
        self._commit_current()
        cleaned = {k: v for k, v in self.rules.items() if k and v}
        if self.on_apply:
            self.on_apply(cleaned)
        self.destroy()


@component("section_tabs")
def section_tabs(app, parent, node, page):
    """One scrolling form per section of a config, lazily built per tab for instant opening,
    with section type switcher, basic/advanced split, dataset explorer and custom-layers editor."""
    tabs = ttk.Notebook(parent)
    blank = ttk.Frame(tabs)
    ttk.Label(blank, justify="center", style="Muted.TLabel",
              text=node.get("empty", "no config open")).pack(expand=True)
    tabs.add(blank, text="welcome")
    state = {"path": "", "tabs": {}, "order": [], "raw": None, "raw_tab": None,
             "raw_loaded": False, "raw_initial": "", "history": [], "extra_overrides": {},
             "want_select": None}

    def _model_field_value(entry, field_name):
        for form in (entry.get("basic_form"), entry.get("adv_form")):
            if form is not None and field_name in form.entries:
                try:
                    return form.entries[field_name][0]()
                except (KeyError, ValueError, tk.TclError):
                    pass
        for f in entry["section"]["fields"]:
            if f["name"] == field_name:
                return f.get("default")
        return None

    def _open_custom_layers(entry):
        fields = entry["section"]["fields"]
        layer_fields = [f for f in fields if f["name"].startswith("default_layer.")]
        if not layer_fields:
            return app.toast("no default_layer fields in this model", error=True)
        base_vals = {f["name"][len("default_layer."):]: _model_field_value(entry, f["name"])
                     for f in layer_fields}
        raw_rules = state["extra_overrides"].get("model.custom_layers")
        if raw_rules is None:
            raw_rules = _model_field_value(entry, "custom_layers")
        if isinstance(raw_rules, str):
            try:
                raw_rules = json.loads(raw_rules) if raw_rules.strip() else {}
            except ValueError:
                raw_rules = {}
        if not isinstance(raw_rules, dict):
            raw_rules = {}

        def on_apply(rules):
            state["extra_overrides"]["model.custom_layers"] = rules
            for form in (entry.get("basic_form"), entry.get("adv_form")):
                if form is not None and "custom_layers" in form.entries:
                    form.load({"custom_layers": rules})
            app.toast(f"custom_layers updated ({len(rules)} rule(s)); click Save to write")

        num_layers = _model_field_value(entry, "num_hidden_layers") or 12
        CustomLayersDialog(app, layer_fields, base_vals, raw_rules, on_apply, num_layers=num_layers)

    def _rebuild_section_forms(entry, preserve_values=None):
        scroll = entry.get("scroll")
        if scroll is None:
            return
        for child in list(scroll.inner.winfo_children()):
            child.destroy()
        sec = entry["section"]
        fields = sec["fields"]
        basic = [f for f in fields if not f.get("advanced")]
        advanced = [f for f in fields if f.get("advanced")]
        entry["basic_fields"] = basic
        entry["adv_fields"] = advanced
        entry["adv_form"] = None

        def _on_change(name, value, e=entry):
            if name == "default_layer.sequence_mixer" and value and app.server.up:
                cur_vals = {}
                for fm in (e.get("basic_form"), e.get("adv_form")):
                    if fm is not None:
                        cur_vals.update(fm.values())
                cur_vals[name] = value

                def _got(res):
                    if isinstance(res, tuple) or not isinstance(res, dict):
                        return
                    new_sub = []
                    for f in res.get("fields") or []:
                        item = dict(f)
                        item["name"] = f"default_layer.sequence_mixer_config.{item['name']}"
                        item["group"] = "default_layer · sequence_mixer_config"
                        new_sub.append(item)
                    kept = [f for f in e["section"]["fields"]
                            if not f["name"].startswith("default_layer.sequence_mixer_config.")]
                    e["section"]["fields"] = kept + new_sub
                    _rebuild_section_forms(e, preserve_values=cur_vals)
                    app.toast(f"loaded {value} mixer fields")

                app.server.call("config.variant_schema",
                                {"category": "sequence_mixer", "variant": str(value)}, _got)

        basic_form = Form(app, scroll.inner, _prepare_group_fields(basic), on_field_change=_on_change)
        basic_form.pack(fill="x", anchor="n", padx=8, pady=(6, 4))
        if preserve_values:
            basic_form.load(preserve_values)
        entry["basic_form"] = basic_form

        if advanced:
            adv_btn = ttk.Button(scroll.inner, text=f"Advanced options ({len(advanced)})",
                                 style="Ghost.TButton")
            adv_btn.pack(anchor="w", padx=8, pady=(6, 4))
            adv_holder = ttk.Frame(scroll.inner)

            def _toggle_adv(e=entry, btn=adv_btn, holder=adv_holder, adv=advanced, pv=preserve_values):
                e["adv_visible"] = not e["adv_visible"]
                if e["adv_visible"]:
                    if e["adv_form"] is None:
                        e["adv_form"] = Form(app, holder, _prepare_group_fields(adv), on_field_change=_on_change)
                        e["adv_form"].pack(fill="x", anchor="n")
                        if pv:
                            e["adv_form"].load(pv)
                    holder.pack(fill="x", anchor="n", padx=8, pady=(0, 8))
                    btn.configure(text=f"Hide advanced options ({len(adv)})")
                else:
                    holder.pack_forget()
                    btn.configure(text=f"Advanced options ({len(adv)})")

            adv_btn.configure(command=_toggle_adv)
            if entry.get("adv_visible"):
                entry["adv_visible"] = False
                _toggle_adv()

    def _build_section_tab(entry):
        entry["built"] = True
        sec = entry["section"]
        frame = entry["frame"]
        label = entry["label"]

        # Header bar: Section name, Type switcher, contextual action button
        hdr = ttk.Frame(frame)
        hdr.pack(fill="x", padx=10, pady=(8, 4))
        ttk.Label(hdr, text=f"Section: {label}", style="Head.TLabel").pack(side="left")
        ttk.Label(hdr, text="Type:", style="Muted.TLabel").pack(side="left", padx=(16, 4))
        variants = sec.get("variants") or []
        current_variant = sec.get("variant") or ""
        if variants:
            vcombo = ttk.Combobox(hdr, values=variants, state="readonly", width=20)
            vcombo.set(current_variant)
            vcombo.pack(side="left")

            def _switch_variant(_event=None, cb=vcombo, s=sec):
                chosen = cb.get()
                if not chosen or chosen == s.get("variant"):
                    return

                def _after(res):
                    if isinstance(res, tuple):
                        cb.set(s.get("variant") or "")
                        return app.toast(str(res[1]), error=True)
                    app.toast(f"{label}: type set to {chosen}")
                    show(res)

                app.server.call("config.set_variant",
                                {"path": state["path"], "section": s["section"],
                                 "variant": chosen, "name": s.get("name")}, _after)

            vcombo.bind("<<ComboboxSelected>>", _switch_variant)
        else:
            ttk.Label(hdr, text=current_variant or "default").pack(side="left")

        if sec["section"] == "data":
            def _explore(s=sec, lbl=label):
                def _got(res):
                    if isinstance(res, tuple):
                        return app.toast(str(res[1]), error=True)
                    title = f"Dataset — {lbl}" + (f" ({res.get('variant')})" if res.get("variant") else "")
                    page.renderer.result_window(app, title, res.get("samples", res))
                app.server.call("config.explore_data",
                                {"path": state["path"], "entry": s.get("name"), "n": 10}, _got)
            ttk.Button(hdr, text="Explore dataset…", style="Ghost.TButton",
                       command=_explore).pack(side="right")
        elif sec["section"] == "model":
            ttk.Button(hdr, text="Edit custom layers…", style="Ghost.TButton",
                       command=lambda e=entry: _open_custom_layers(e)).pack(side="right")

        ttk.Separator(frame, orient="horizontal").pack(fill="x", padx=8, pady=(2, 4))

        scroll = ScrollBox(app, frame, width=10)
        scroll.pack(fill="both", expand=True)
        entry["scroll"] = scroll
        _rebuild_section_forms(entry)

    def _ensure_tab(tab_id=None):
        if not tab_id:
            try:
                tab_id = tabs.select()
            except tk.TclError:
                return
        if tab_id == state["raw_tab"]:
            if state["raw"] is None:
                raw_frame = tabs.nametowidget(tab_id)
                state["raw"] = Console(app, raw_frame, editable=True)
                state["raw"].pack(fill="both", expand=True)
            if not state["raw_loaded"] and state["path"]:
                state["raw_loaded"] = True

                def _got_raw(res):
                    if isinstance(res, dict) and state["raw"] is not None:
                        txt = res.get("text", "")
                        state["raw_initial"] = txt
                        state["raw"].clear()
                        state["raw"].put(txt)
                        state["raw"].flush()

                app.server.call("fs.read", {"path": state["path"]}, _got_raw)
            return
        entry = state["tabs"].get(tab_id)
        if entry is not None and not entry["built"]:
            _build_section_tab(entry)

    tabs.bind("<<NotebookTabChanged>>", lambda _e: _ensure_tab())

    def show(payload):
        if not isinstance(payload, dict) or "sections" not in payload:
            page.set_subtitle("config.read failed")
            return
        prev_label = state.pop("want_select", None) or tabs.dsl_current()
        for tab_id in list(tabs.tabs()):
            w = tabs.nametowidget(tab_id)
            tabs.forget(tab_id)
            w.destroy()
        state["tabs"] = {}
        state["order"] = []
        state["extra_overrides"] = {}
        state["raw"] = None
        state["raw_tab"] = None
        state["raw_loaded"] = False
        state["raw_initial"] = ""
        state["want_select"] = None
        sections = payload["sections"]
        select_id = None
        for section in sections:
            label = _tab_label(section)
            tab = ttk.Frame(tabs)
            tabs.add(tab, text=label)
            tid = str(tab)
            entry = {"frame": tab, "section": section, "label": label, "built": False,
                     "basic_form": None, "adv_form": None, "adv_visible": False,
                     "basic_fields": [], "adv_fields": []}
            state["tabs"][tid] = entry
            state["order"].append(entry)
            if label == prev_label:
                select_id = tid
        raw_tab = ttk.Frame(tabs)
        tabs.add(raw_tab, text=node.get("raw_tab", "file"))
        state["raw_tab"] = str(raw_tab)
        if prev_label == node.get("raw_tab", "file"):
            select_id = state["raw_tab"]
        if select_id:
            tabs.select(select_id)
        elif tabs.tabs():
            tabs.select(tabs.tabs()[0])
        _ensure_tab(tabs.select() if tabs.tabs() else None)
        variant = next((s.get("variant") for s in sections if s["section"] == "model"), None)
        page.set_subtitle(f"{state['path']}   ·   {len(sections)} sections"
                          + (f"   ·   model: {variant}" if variant else ""))
        if state["path"] and state["path"] not in state["history"]:
            state["history"] = [state["path"]] + state["history"][:12]
        box = page.refs.get(node.get("path_combo", "config_path"))
        if box is not None:
            box.configure(values=state["history"])
            box.set(state["path"])

    def open_add_entry(sections_info, on_submit):
        by_cat = {row["category"]: row for row in sections_info if isinstance(row, dict) and row.get("category")}
        categories = sorted(by_cat)
        if not categories:
            return
        top = tk.Toplevel(app)
        top.title("Add entry")
        top.transient(app)
        body = ttk.Frame(top)
        body.pack(fill="both", expand=True, padx=14, pady=12)
        body.columnconfigure(1, weight=1)

        ttk.Label(body, text="Section:").grid(row=0, column=0, sticky="w", padx=(0, 10), pady=4)
        sec_cb = ttk.Combobox(body, values=categories, state="readonly", width=26)
        sec_cb.grid(row=0, column=1, sticky="ew", pady=4)

        ttk.Label(body, text="Variant:").grid(row=1, column=0, sticky="w", padx=(0, 10), pady=4)
        var_cb = ttk.Combobox(body, values=[], state="readonly", width=26)
        var_cb.grid(row=1, column=1, sticky="ew", pady=4)

        ttk.Label(body, text="Entry name:").grid(row=2, column=0, sticky="w", padx=(0, 10), pady=4)
        name_ent = ttk.Entry(body, width=26)
        name_ent.grid(row=2, column=1, sticky="ew", pady=4)
        name_hint = ttk.Label(body, text="", style="Muted.TLabel")
        name_hint.grid(row=3, column=1, sticky="w")

        def _on_sec(_event=None):
            info = by_cat.get(sec_cb.get(), {})
            variants = info.get("variants") or []
            var_cb.configure(values=variants, state="readonly" if variants else "normal")
            var_cb.set(info.get("default") or (variants[0] if variants else ""))
            is_multi = bool(info.get("multi", True))
            if is_multi:
                name_ent.configure(state="normal")
                name_hint.configure(text="Required for multi-entry sections (e.g. train, eval, my_plugin)")
            else:
                name_ent.delete(0, "end")
                name_ent.configure(state="disabled")
                name_hint.configure(text="Single-entry section (no entry name needed)")

        sec_cb.bind("<<ComboboxSelected>>", _on_sec)
        sec_cb.set("data" if "data" in by_cat else categories[0])
        _on_sec()

        bottom = ttk.Frame(top)
        bottom.pack(side="bottom", fill="x", padx=14, pady=(0, 12))

        def _ok():
            sec = sec_cb.get().strip()
            info = by_cat.get(sec, {})
            is_multi = bool(info.get("multi", True))
            name = name_ent.get().strip() if is_multi else ""
            if not sec or (is_multi and not name):
                return app.toast("section and entry name are required", error=True)
            state["want_select"] = f"{sec}.{name}" if (is_multi and name and name != "default") else sec
            on_submit(sec, var_cb.get().strip(), name)
            top.destroy()

        ttk.Button(bottom, text="Add", style="Accent.TButton", command=_ok).pack(side="right", padx=4)
        ttk.Button(bottom, text="Cancel", style="Ghost.TButton", command=top.destroy).pack(side="right")
        top.bind("<Escape>", lambda e: top.destroy())
        top.bind("<Return>", lambda e: _ok())
        fit_dialog(top, 440, 0)

    def overrides():
        out = []
        for entry in state["order"]:
            if not entry["built"]:
                continue
            section = entry["section"]
            prefix = (f"{section['section']}.{section['name']}"
                      if section.get("name") else section["section"])
            pairs = [(entry["basic_form"], entry["basic_fields"])]
            if entry["adv_form"] is not None:
                pairs.append((entry["adv_form"], entry["adv_fields"]))
            for form, fields in pairs:
                if form is None:
                    continue
                for field in fields:
                    full_key = f"{prefix}.{field['name']}"
                    if full_key in state["extra_overrides"]:
                        continue
                    try:
                        current = form.entries[field["name"]][0]()
                    except (KeyError, ValueError, tk.TclError):
                        continue
                    if _same_value(current, field.get("default"), field.get("kind")):
                        continue
                    out.append(f"{full_key}={json.dumps(current)}")
        for key, val in state["extra_overrides"].items():
            out.append(f"{key}={json.dumps(val)}")
        return out

    def dsl_dirty():
        if overrides():
            return True
        if state["raw"] is not None and state["raw_loaded"]:
            return state["raw"].text.get("1.0", "end-1c") != state["raw_initial"]
        return False

    def dsl_close():
        for tab_id in list(tabs.tabs()):
            w = tabs.nametowidget(tab_id)
            tabs.forget(tab_id)
            w.destroy()
        state["path"] = ""
        state["tabs"] = {}
        state["order"] = []
        state["extra_overrides"] = {}
        state["raw"] = None
        state["raw_tab"] = None
        state["raw_loaded"] = False
        state["raw_initial"] = ""
        b = ttk.Frame(tabs)
        ttk.Label(b, justify="center", style="Muted.TLabel",
                  text=node.get("empty", "no config open")).pack(expand=True)
        tabs.add(b, text="welcome")
        box = page.refs.get(node.get("path_combo", "config_path"))
        if box is not None:
            try:
                box.set("")
            except tk.TclError:
                pass
        page.set_subtitle("")

    tabs.show = show
    tabs.open_add_entry = open_add_entry
    tabs.dsl_overrides = overrides
    tabs.dsl_dirty = dsl_dirty
    tabs.dsl_close = dsl_close
    tabs.dsl_path = lambda: state["path"]
    tabs.dsl_set_path = lambda value: state.update(path=value)
    tabs.dsl_raw = lambda: (state["raw"].text.get("1.0", "end-1c") if state["raw"] else "")
    tabs.dsl_raw_into = lambda text: (
        state["raw"] and (state.update(raw_initial=text), state["raw"].clear(), state["raw"].put(text)))
    tabs.dsl_current = lambda: tabs.tab(tabs.select(), "text") if tabs.tabs() else ""
    page.refs[node.get("id") or "sheets"] = tabs
    return tabs


# ── Model Inspector dialogs: typed Plugin attach & Channel editor ─────────────────────────────
class PluginAttachDialog(tk.Toplevel):
    """Attach a runtime plugin with typed schema fields (plugin.schema) and optional state_dict."""

    def __init__(self, app, page, default_socket=""):
        super().__init__(app)
        self.app, self.page = app, page
        self.default_socket = default_socket or ""
        self.schema_form = None
        self.title("Attach plugin")
        self.transient(app)
        self._build()
        self._load_meta()
        self.bind("<Escape>", lambda e: self.destroy())
        fit_dialog(self, 780, 620)

    def _build(self):
        bottom = ttk.Frame(self)
        bottom.pack(side="bottom", fill="x", padx=14, pady=(0, 12))
        ttk.Button(bottom, text="Attach", style="Accent.TButton", command=self._attach).pack(
            side="right", padx=4)
        ttk.Button(bottom, text="Cancel", style="Ghost.TButton", command=self.destroy).pack(
            side="right")

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=14, pady=12)

        top = ttk.Frame(body)
        top.pack(fill="x", pady=(0, 8))
        top.columnconfigure(1, weight=1)
        ttk.Label(top, text="Plugin kind:").grid(row=0, column=0, sticky="w", padx=(0, 10), pady=3)
        self.kind_cb = ttk.Combobox(top, state="readonly", width=28)
        self.kind_cb.grid(row=0, column=1, sticky="ew", pady=3)
        self.kind_cb.bind("<<ComboboxSelected>>", lambda _e: self._load_schema())

        ttk.Label(top, text="Instance name (optional):").grid(row=1, column=0, sticky="w", padx=(0, 10), pady=3)
        self.name_ent = ttk.Entry(top)
        self.name_ent.grid(row=1, column=1, sticky="ew", pady=3)

        ttk.Label(top, text="Restore weights (.pt, optional):").grid(row=2, column=0, sticky="w", padx=(0, 10), pady=3)
        sd_row = ttk.Frame(top)
        sd_row.grid(row=2, column=1, sticky="ew", pady=3)
        self.sd_ent = ttk.Entry(sd_row)
        self.sd_ent.pack(side="left", fill="x", expand=True)
        ttk.Button(sd_row, text="...", width=3, command=self._pick_sd).pack(side="left", padx=(4, 0))

        self.sockets = DualList(self.app, body, height=7, left_title="Available sockets",
                                right_title="Selected sockets")
        self.sockets.pack(fill="both", expand=False, pady=(0, 8))
        if self.default_socket:
            self.sockets.set_selected([self.default_socket])

        ttk.Label(body, text="Plugin parameters", style="Head.TLabel").pack(anchor="w")
        self.scroll = ScrollBox(self.app, body, width=10)
        self.scroll.pack(fill="both", expand=True, pady=(4, 0))

    def _pick_sd(self):
        chosen = self.app.browse("", (".pt", ".pth", ".safetensors"))
        if chosen:
            self.sd_ent.delete(0, "end")
            self.sd_ent.insert(0, chosen)

    def _load_meta(self):
        def _got_kinds(payload):
            if not self.winfo_exists() or isinstance(payload, tuple):
                return
            kinds = [r["kind"] for r in (payload or {}).get("plugins", []) if r.get("kind")]
            self.kind_cb.configure(values=kinds)
            if kinds and not self.kind_cb.get():
                self.kind_cb.set(kinds[0])
                self._load_schema()

        def _got_sockets(payload):
            if not self.winfo_exists() or isinstance(payload, tuple):
                return
            addrs = [r["address"] for r in (payload or {}).get("sockets", []) if r.get("address")]
            self.sockets.set_available(addrs)

        self.app.server.call("plugin.kinds", None, _got_kinds)
        self.app.server.call("plugin.sockets", {"pattern": "*"}, _got_sockets)

    def _load_schema(self):
        kind = self.kind_cb.get().strip()
        if not kind:
            return

        def _got(payload):
            if not self.winfo_exists():
                return
            for child in self.scroll.inner.winfo_children():
                child.destroy()
            self.schema_form = None
            if isinstance(payload, tuple):
                ttk.Label(self.scroll.inner, text=str(payload[1]), style="Warn.TLabel").pack(anchor="w")
                return
            fields = (payload or {}).get("fields") or []
            if not fields:
                ttk.Label(self.scroll.inner, text="No extra parameters for this plugin.",
                          style="Muted.TLabel").pack(anchor="w", padx=4, pady=6)
                return
            self.schema_form = Form(self.app, self.scroll.inner, fields)
            self.schema_form.pack(fill="x", anchor="n", padx=4, pady=4)

        self.app.server.call("plugin.schema", {"kind": kind}, _got)

    def _attach(self):
        kind = self.kind_cb.get().strip()
        targets = self.sockets.get_selected()
        if not kind:
            return self.app.toast("select a plugin kind", error=True)
        if not targets:
            return self.app.toast("select at least one target socket", error=True)
        config = self.schema_form.values() if self.schema_form is not None else {}
        params = {"kind": kind, "socket": targets, "config": config}
        name = self.name_ent.get().strip()
        if name:
            params["name"] = name
        sd = self.sd_ent.get().strip()
        if sd:
            params["state_dict_path"] = sd

        def _done(res):
            if isinstance(res, tuple):
                return self.app.toast(str(res[1]), error=True)
            self.app.toast("plugin mounted")
            self.page.fetch(["plugins", "sockets", "params"])
            _refresh_task_states(self.app)
            slot = self.page.refs.get("plugin_panels")
            if slot is not None and hasattr(slot, "sync_panels"):
                slot.sync_panels()
            if self.winfo_exists():
                self.destroy()

        self.app.server.call("plugin.attach", params, _done)


def _parse_channel_range(spec: str, total: int) -> list:
    """Parse '0-63, 70, 80-85' into sorted valid channel indices in [0, total)."""
    out = set()
    for part in str(spec or "").split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            a_s, b_s = tok.split("-", 1)
            a, b = int(a_s.strip()), int(b_s.strip())
            lo, hi = min(a, b), max(a, b)
            for idx in range(max(0, lo), min(total, hi + 1)):
                out.add(idx)
        else:
            idx = int(tok)
            if 0 <= idx < total:
                out.add(idx)
    return sorted(out)


class ChannelEditorDialog(tk.Toplevel):
    """Scrollable channel/index editor for a stable model parameter (param.values + param.set_channels)."""

    PAGE_SIZE = 512

    def __init__(self, app, page, param_name):
        super().__init__(app)
        self.app, self.page, self.param_name = app, page, param_name
        self.offset = 0
        self.total = 0
        self.ndim = 1
        self.rows = []
        self.edits = {}
        self._anchor_iid = None
        self._range_indices = None
        self._cluster_selected = set()
        self._cluster_rects = {}      # idx -> (x0, y0, x1, y1)
        self._cluster_drag_start = None
        self._cluster_drag_box = None
        self.title(f"Edit channels - {param_name}")
        self.transient(app)
        self._build()
        self._fetch()
        self.bind("<Escape>", lambda e: self.destroy())
        fit_dialog(self, 760, 560)

    def _build(self):
        head = ttk.Frame(self)
        head.pack(fill="x", padx=12, pady=(10, 4))
        self.info_lbl = ttk.Label(head, text=f"Loading {self.param_name}…", style="Head.TLabel")
        self.info_lbl.pack(side="left")
        self.page_lbl = ttk.Label(head, text="", style="Muted.TLabel")
        self.page_lbl.pack(side="right")

        tools = WrapFrame(self, padx=4, pady=3)
        tools.pack(fill="x", padx=12, pady=(0, 4))
        ttk.Label(tools, text="Value:")
        self.val_ent = ttk.Entry(tools, width=12)
        self.val_ent.bind("<Return>", lambda _e: self._set_selected())
        ttk.Button(tools, text="Set selected", command=self._set_selected)
        ttk.Button(tools, text="Zero selected", style="Danger.TButton",
                   command=self._zero_selected)
        ttk.Button(tools, text="Zero entire weight", style="Danger.TButton",
                   command=self._zero_all_weight)
        ttk.Button(tools, text="Scale weight…", style="Ghost.TButton",
                   command=self._scale_all_weight)
        ttk.Button(tools, text="Restore weight", style="Ghost.TButton",
                   command=self._restore_weight)
        ttk.Button(tools, text="Reset edits", style="Ghost.TButton",
                   command=self._reset_edits)
        ttk.Label(tools, text="Range (e.g. 0-63):")
        self.range_ent = ttk.Entry(tools, width=14)
        self.range_ent.bind("<Return>", lambda _e: self._select_range())
        ttk.Button(tools, text="Select range", style="Ghost.TButton",
                   command=self._select_range)
        ttk.Button(tools, text="Select all", style="Ghost.TButton",
                   command=self._select_all)
        self.prev_btn = ttk.Button(tools, text="< Prev", style="Ghost.TButton",
                                   command=lambda: self._step(-self.PAGE_SIZE))
        self.next_btn = ttk.Button(tools, text="Next >", style="Ghost.TButton",
                                   command=lambda: self._step(self.PAGE_SIZE))
        tools.relayout()

        bottom = ttk.Frame(self)
        bottom.pack(side="bottom", fill="x", padx=12, pady=10)
        self.freeze_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(bottom, text="Freeze gradient after edit",
                        variable=self.freeze_var).pack(side="left")
        self.pending_lbl = ttk.Label(bottom, text="", style="Muted.TLabel")
        self.pending_lbl.pack(side="left", padx=12)
        ttk.Button(bottom, text="Apply", style="Accent.TButton", command=self._apply).pack(
            side="right", padx=4)
        ttk.Button(bottom, text="Close", style="Ghost.TButton", command=self.destroy).pack(
            side="right")

        mid = ttk.Notebook(self)
        mid.pack(fill="both", expand=True, padx=12, pady=4)
        self._view_tabs = mid

        # Tab 1: Table view
        tbl_tab = ttk.Frame(mid)
        mid.add(tbl_tab, text="Table")
        self.tree = ttk.Treeview(tbl_tab, show="headings", selectmode="extended", height=16)
        bar = ttk.Scrollbar(tbl_tab, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="both", expand=True)
        palette = self.app.palette()
        self.tree.tag_configure("odd", background=palette["surface"])
        self.tree.tag_configure("even", background=palette["zebra"])
        self.tree.tag_configure("edited", foreground=palette["accent"])
        self.tree.bind("<Button-1>", self._on_click, add="+")
        self.tree.bind("<Shift-Button-1>", self._on_shift_click)
        self.tree.bind("<Double-1>", self._edit_double)
        self.tree.bind("<<TreeviewSelect>>", lambda _e: self._sync_selection_from_tree())

        # Tab 2: Windows-9x-Defrag Cluster Map (norm in shades of blue, red=zero-ablated, yellow=other edit)
        map_tab = ttk.Frame(mid)
        mid.add(map_tab, text="Cluster map")
        map_top = ttk.Frame(map_tab)
        map_top.pack(fill="x", padx=4, pady=(4, 2))
        self.cluster_hover_lbl = ttk.Label(
            map_top, text="Click, Ctrl+click, Shift+click, or drag a box to select neurons",
            style="Muted.TLabel",
        )
        self.cluster_hover_lbl.pack(side="left")
        map_holder = ttk.Frame(map_tab)
        map_holder.pack(fill="both", expand=True)
        self.cluster_canvas = tk.Canvas(
            map_holder, bg=palette["surface"], highlightthickness=0, bd=0
        )
        cbar = ttk.Scrollbar(map_holder, orient="vertical", command=self.cluster_canvas.yview)
        self.cluster_canvas.configure(yscrollcommand=cbar.set)
        cbar.pack(side="right", fill="y")
        self.cluster_canvas.pack(side="left", fill="both", expand=True)
        self.cluster_canvas.bind("<Configure>", lambda _e: self._paint_cluster_map())
        self.cluster_canvas.bind("<Button-1>", self._cluster_press)
        self.cluster_canvas.bind("<B1-Motion>", self._cluster_drag)
        self.cluster_canvas.bind("<ButtonRelease-1>", self._cluster_release)
        self.cluster_canvas.bind("<Double-1>", self._cluster_double)
        self.cluster_canvas.bind("<Button-3>", self._cluster_menu)
        self.cluster_canvas.bind("<Motion>", self._cluster_motion)
        self.cluster_canvas.bind("<MouseWheel>", lambda e: self.cluster_canvas.yview_scroll(
            -1 if e.delta > 0 else 1, "units"))
        self.cluster_canvas.bind("<Button-4>", lambda _e: self.cluster_canvas.yview_scroll(-1, "units"))
        self.cluster_canvas.bind("<Button-5>", lambda _e: self.cluster_canvas.yview_scroll(1, "units"))
        legend = ttk.Frame(map_tab)
        legend.pack(fill="x", padx=6, pady=(3, 4))
        for swatch, lbl in (
            ("#d6e8ff", "Low norm"),
            ("#3b82f6", "Mid norm"),
            ("#0b3b91", "High norm"),
            ("#d9363e", "Zero-ablated"),
            ("#eab308", "Edited (non-zero)"),
            ("#22c55e", "Selected"),
        ):
            box = tk.Canvas(legend, width=12, height=12, highlightthickness=0, bd=0, bg=palette["bg"])
            box.create_rectangle(1, 1, 11, 11, fill=swatch, outline="#333333")
            box.pack(side="left", padx=(6, 2))
            ttk.Label(legend, text=lbl, style="Muted.TLabel").pack(side="left", padx=(0, 6))
        mid.bind("<<NotebookTabChanged>>", lambda _e: self._paint_cluster_map())

    def _on_click(self, event):
        iid = self.tree.identify_row(event.y)
        if iid:
            self._range_indices = None
            if not (event.state & 0x0001):   # non-Shift click updates anchor
                self._anchor_iid = iid

    def _on_shift_click(self, event):
        iid = self.tree.identify_row(event.y)
        if not iid:
            return
        children = list(self.tree.get_children())
        if not children:
            return
        anchor = self._anchor_iid if self._anchor_iid in children else (
            self.tree.focus() if self.tree.focus() in children else children[0]
        )
        i0, i1 = children.index(anchor), children.index(iid)
        lo, hi = min(i0, i1), max(i0, i1)
        self._range_indices = None
        self.tree.selection_set(children[lo:hi + 1])
        self.tree.focus(iid)
        self._update_sel_label()
        return "break"

    def _select_range(self):
        spec = self.range_ent.get().strip()
        if not spec:
            return self.app.toast("enter a range like 0-63 or 0-15,32", error=True)
        try:
            indices = _parse_channel_range(spec, self.total)
        except ValueError:
            return self.app.toast("invalid range syntax (use e.g. 0-63 or 0-15,32)", error=True)
        if not indices:
            return self.app.toast("range matched 0 channels", error=True)
        self._range_indices = indices
        children = set(self.tree.get_children())
        visible = [str(i) for i in indices if str(i) in children]
        self.tree.selection_set(visible)
        if visible:
            self._anchor_iid = visible[0]
            self.tree.see(visible[0])
        self._update_sel_label()

    def _select_all(self):
        children = list(self.tree.get_children())
        if self.total > len(children):
            self._range_indices = list(range(self.total))
        else:
            self._range_indices = None
        if children:
            self.tree.selection_set(children)
            self._anchor_iid = children[0]
        self._update_sel_label()

    def _update_sel_label(self):
        n_sel = len(self._selected_indices())
        bits = []
        if n_sel:
            bits.append(f"{n_sel} selected")
        if self.edits:
            bits.append(f"{len(self.edits)} pending edit(s)")
        self.pending_lbl.configure(text="  |  ".join(bits))

    def _fetch(self):
        def _got(payload):
            if not self.winfo_exists():
                return
            if isinstance(payload, tuple):
                self.app.toast(str(payload[1]), error=True)
                self.destroy()
                return
            self.rows = payload.get("rows") or []
            self.total = int(payload.get("total") or 0)
            self.ndim = int(payload.get("ndim") or 1)
            shape = "x".join(str(x) for x in (payload.get("shape") or []))
            self.info_lbl.configure(text=f"{self.param_name}  ({shape})")
            end = min(self.offset + len(self.rows), self.total)
            self.page_lbl.configure(text=f"channels {self.offset}..{max(self.offset, end - 1)} of {self.total}")
            self.prev_btn.configure(state="normal" if self.offset > 0 else "disabled")
            self.next_btn.configure(state="normal" if end < self.total else "disabled")
            cols = ["index", "value", "new_value"] if self.ndim <= 1 else [
                "index", "mean", "norm", "min", "max", "new_value"]
            self.tree.configure(columns=cols)
            for c in cols:
                self.tree.heading(c, text=c.replace("_", " ").capitalize(), anchor="e")
                self.tree.column(c, width=92 if c != "index" else 68, anchor="e", stretch=True)
            self._paint()

        self.app.server.call("param.values",
                             {"name": self.param_name, "offset": self.offset, "limit": self.PAGE_SIZE},
                             _got)

    def _paint(self):
        prev_sel = list(self.tree.selection())
        self.tree.delete(*self.tree.get_children())
        present = set()
        for i, row in enumerate(self.rows):
            idx = int(row["index"])
            iid = str(idx)
            present.add(iid)
            new_val = self.edits.get(idx)
            new_str = "" if new_val is None else f"{new_val:.6g}"
            vals = ([idx, row.get("value", ""), new_str] if self.ndim <= 1 else
                    [idx, row.get("value", ""), row.get("norm", ""), row.get("min", ""),
                     row.get("max", ""), new_str])
            tags = ["even" if i % 2 else "odd"]
            if new_val is not None:
                tags.append("edited")
            self.tree.insert("", "end", iid=iid, values=vals, tags=tags)
        if self._range_indices is not None:
            keep = [str(i) for i in self._range_indices if str(i) in present]
        else:
            keep = [iid for iid in prev_sel if iid in present]
        if keep:
            self.tree.selection_set(keep)
            self._cluster_selected = {int(i) for i in keep}
        self._paint_cluster_map()
        self._update_sel_label()

    def _sync_selection_from_tree(self):
        self._cluster_selected = {int(iid) for iid in self.tree.selection()}
        self._paint_cluster_map()
        self._update_sel_label()

    @staticmethod
    def _norm_blue_hex(frac: float) -> str:
        f = max(0.0, min(1.0, float(frac)))
        # Crisp light-ice blue (#d6e8ff) -> deep cobalt blue (#0b3b91)
        r = int(round(214 + (11 - 214) * f))
        g = int(round(232 + (59 - 232) * f))
        b = int(round(255 + (145 - 255) * f))
        return f"#{r:02x}{g:02x}{b:02x}"

    def _cluster_color(self, row, max_norm: float) -> str:
        idx = int(row["index"])
        if idx in self.edits:
            return "#d9363e" if abs(float(self.edits[idx])) < 1e-12 else "#eab308"
        raw_val = row.get("norm") if self.ndim > 1 else row.get("value")
        try:
            mag = abs(float(raw_val))
        except (TypeError, ValueError):
            mag = 0.0
        if mag < 1e-12:
            return "#d9363e"
        if row.get("edited"):
            return "#eab308"
        return self._norm_blue_hex(mag / max(max_norm, 1e-12))

    def _paint_cluster_map(self):
        if not hasattr(self, "cluster_canvas") or not self.cluster_canvas.winfo_exists():
            return
        c = self.cluster_canvas
        c.delete("all")
        self._cluster_rects = {}
        if not self.rows:
            return
        w = max(240, c.winfo_width() or 680)
        cell, gap, pad = 14, 3, 8
        step = cell + gap
        cols = max(8, (w - 2 * pad) // step)
        mags = []
        for row in self.rows:
            raw = row.get("norm") if self.ndim > 1 else row.get("value")
            try:
                mags.append(abs(float(raw)))
            except (TypeError, ValueError):
                pass
        max_norm = max(mags) if mags else 1.0
        selected = set(self._selected_indices())
        border_idle = self.app.palette().get("border_strong", "#555555")
        for pos, row in enumerate(self.rows):
            idx = int(row["index"])
            r_i, c_i = divmod(pos, cols)
            x0 = pad + c_i * step
            y0 = pad + r_i * step
            x1, y1 = x0 + cell, y0 + cell
            fill = self._cluster_color(row, max_norm)
            is_sel = idx in selected
            c.create_rectangle(
                x0, y0, x1, y1,
                fill=fill,
                outline="#22c55e" if is_sel else border_idle,
                width=2 if is_sel else 1,
            )
            self._cluster_rects[idx] = (x0, y0, x1, y1)
        total_rows = (len(self.rows) + cols - 1) // cols
        c.configure(scrollregion=(0, 0, w, pad * 2 + total_rows * step))

    def _cluster_hit(self, cx: float, cy: float):
        for idx, (x0, y0, x1, y1) in self._cluster_rects.items():
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                return idx
        return None

    def _cluster_motion(self, event):
        cx = self.cluster_canvas.canvasx(event.x)
        cy = self.cluster_canvas.canvasy(event.y)
        idx = self._cluster_hit(cx, cy)
        if idx is None:
            return
        row = next((r for r in self.rows if int(r["index"]) == idx), None)
        if not row:
            return
        status = ""
        if idx in self.edits:
            status = "  [ZEROED]" if abs(float(self.edits[idx])) < 1e-12 else f"  [EDIT={self.edits[idx]:.4g}]"
        if self.ndim > 1:
            txt = f"ch #{idx}  |  norm={row.get('norm', '')}  mean={row.get('value', '')}  min={row.get('min', '')}  max={row.get('max', '')}{status}"
        else:
            txt = f"ch #{idx}  |  value={row.get('value', '')}{status}"
        self.cluster_hover_lbl.configure(text=txt)

    def _cluster_press(self, event):
        cx = self.cluster_canvas.canvasx(event.x)
        cy = self.cluster_canvas.canvasy(event.y)
        self._range_indices = None
        self._cluster_drag_start = (cx, cy)
        hit = self._cluster_hit(cx, cy)
        shift = bool(event.state & 0x0001)
        ctrl = bool(event.state & 0x0004)
        if hit is not None:
            if shift and self._anchor_iid is not None:
                a = int(self._anchor_iid)
                lo, hi = min(a, hit), max(a, hit)
                in_page = {int(r["index"]) for r in self.rows}
                self._cluster_selected = {i for i in range(lo, hi + 1) if i in in_page}
            elif ctrl:
                if hit in self._cluster_selected:
                    self._cluster_selected.discard(hit)
                else:
                    self._cluster_selected.add(hit)
                self._anchor_iid = str(hit)
            else:
                self._cluster_selected = {hit}
                self._anchor_iid = str(hit)
            self._sync_tree_from_cluster()

    def _cluster_drag(self, event):
        if self._cluster_drag_start is None:
            return
        cx = self.cluster_canvas.canvasx(event.x)
        cy = self.cluster_canvas.canvasy(event.y)
        x0, y0 = self._cluster_drag_start
        if abs(cx - x0) < 4 and abs(cy - y0) < 4:
            return
        if self._cluster_drag_box is not None:
            self.cluster_canvas.delete(self._cluster_drag_box)
        self._cluster_drag_box = self.cluster_canvas.create_rectangle(
            x0, y0, cx, cy, outline="#22c55e", width=2, dash=(4, 2)
        )

    def _cluster_release(self, event):
        if self._cluster_drag_box is not None:
            self.cluster_canvas.delete(self._cluster_drag_box)
            self._cluster_drag_box = None
        if self._cluster_drag_start is None:
            return
        x0, y0 = self._cluster_drag_start
        self._cluster_drag_start = None
        x1 = self.cluster_canvas.canvasx(event.x)
        y1 = self.cluster_canvas.canvasy(event.y)
        if abs(x1 - x0) >= 6 or abs(y1 - y0) >= 6:
            rx0, rx1 = min(x0, x1), max(x0, x1)
            ry0, ry1 = min(y0, y1), max(y0, y1)
            picked = {
                idx for idx, (bx0, by0, bx1, by1) in self._cluster_rects.items()
                if bx1 >= rx0 and bx0 <= rx1 and by1 >= ry0 and by0 <= ry1
            }
            if event.state & 0x0004:
                self._cluster_selected |= picked
            else:
                self._cluster_selected = picked
            self._sync_tree_from_cluster()

    def _sync_tree_from_cluster(self):
        present = set(self.tree.get_children())
        keep = [str(i) for i in sorted(self._cluster_selected) if str(i) in present]
        self.tree.selection_set(keep)
        self._paint_cluster_map()
        self._update_sel_label()

    def _cluster_double(self, event):
        cx = self.cluster_canvas.canvasx(event.x)
        cy = self.cluster_canvas.canvasy(event.y)
        idx = self._cluster_hit(cx, cy)
        if idx is None:
            return
        self._open_channel_stat_dialog(idx)

    def _open_channel_stat_dialog(self, idx: int):
        row = next((r for r in self.rows if int(r["index"]) == idx), {})
        dlg = tk.Toplevel(self)
        dlg.title(f"Channel #{idx} — {self.param_name}")
        dlg.transient(self)
        dlg.configure(bg=self.app.palette()["bg"])
        body = ttk.Frame(dlg, padding=12)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text=f"{self.param_name}[{idx}]", style="Head.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
        stats = [("Mean / Value", row.get("value", "")), ("Norm", row.get("norm", "")),
                 ("Min", row.get("min", "")), ("Max", row.get("max", ""))]
        if idx in self.edits:
            stats.append(("Pending edit", f"{self.edits[idx]:.6g}"))
        r = 1
        for k, v in stats:
            if v == "":
                continue
            ttk.Label(body, text=f"{k}:", style="Muted.TLabel").grid(row=r, column=0, sticky="w", padx=(0, 10), pady=2)
            ttk.Label(body, text=str(v)).grid(row=r, column=1, sticky="w", pady=2)
            r += 1
        ttk.Separator(body, orient="horizontal").grid(row=r, column=0, columnspan=2, sticky="ew", pady=8)
        r += 1
        ttk.Label(body, text="Set value:").grid(row=r, column=0, sticky="w", padx=(0, 10), pady=3)
        val_ent = ttk.Entry(body, width=16)
        cur = self.edits.get(idx, row.get("value", 0.0))
        val_ent.insert(0, str(cur if cur not in (None, "") else 0.0))
        val_ent.grid(row=r, column=1, sticky="ew", pady=3)
        r += 1
        btns = ttk.Frame(body)
        btns.grid(row=r, column=0, columnspan=2, sticky="ew", pady=(10, 0))

        def _do_set():
            try:
                v = float(val_ent.get().strip())
            except ValueError:
                return self.app.toast("enter a valid float", error=True)
            self.edits[idx] = v
            self._paint()
            dlg.destroy()

        def _do_zero():
            self.edits[idx] = 0.0
            self._paint()
            dlg.destroy()

        def _do_apply_now():
            try:
                v = float(val_ent.get().strip())
            except ValueError:
                return self.app.toast("enter a valid float", error=True)
            self.edits[idx] = v
            dlg.destroy()
            self._apply()

        ttk.Button(btns, text="Zero", style="Danger.TButton", command=_do_zero).pack(side="left", padx=(0, 4))
        ttk.Button(btns, text="Stage", command=_do_set).pack(side="left", padx=(0, 4))
        ttk.Button(btns, text="Apply now", style="Accent.TButton", command=_do_apply_now).pack(side="right", padx=(4, 0))
        ttk.Button(btns, text="Close", style="Ghost.TButton", command=dlg.destroy).pack(side="right")
        body.columnconfigure(1, weight=1)
        fit_dialog(dlg, min_width=360, min_height=220)

    def _cluster_menu(self, event):
        cx = self.cluster_canvas.canvasx(event.x)
        cy = self.cluster_canvas.canvasy(event.y)
        idx = self._cluster_hit(cx, cy)
        if idx is not None and idx not in self._cluster_selected:
            self._cluster_selected = {idx}
            self._sync_tree_from_cluster()
        targets = self._selected_indices() or ([idx] if idx is not None else [])
        if not targets:
            return
        m = tk.Menu(self, tearoff=0, **theme.menu_colors(self.app.palette()))
        n = len(targets)
        lbl = f"channel #{targets[0]}" if n == 1 else f"{n} selected channels"

        def _set_prompt():
            from tkinter.simpledialog import askfloat
            v = askfloat("Set channel value", f"New value for {lbl}:", initialvalue=0.0, parent=self)
            if v is not None:
                for i in targets:
                    self.edits[i] = float(v)
                self._paint()

        def _zero_now():
            for i in targets:
                self.edits[i] = 0.0
            self._apply()

        def _scale_prompt():
            from tkinter.simpledialog import askfloat
            f = askfloat("Scale channels", f"Scale factor for {lbl}:", initialvalue=0.5, parent=self)
            if f is None:
                return
            self.app.server.call(
                "param.set_channels",
                {"name": self.param_name, "indices": targets, "scale": float(f),
                 "freeze_grad": bool(self.freeze_var.get())},
                lambda res: (
                    self.app.toast(str(res[1]), error=True) if isinstance(res, tuple)
                    else (self.app.toast(f"scaled {lbl} by {f:g}"), self.page.fetch(["params"]),
                          _refresh_task_states(self.app), self._fetch())
                ),
            )

        m.add_command(label=f"Zero ablate {lbl} (apply now)", command=_zero_now)
        m.add_command(label=f"Set value for {lbl}…", command=_set_prompt)
        m.add_command(label=f"Scale {lbl}…", command=_scale_prompt)
        if idx is not None:
            m.add_separator()
            m.add_command(label=f"Inspect stats & edit #{idx}…",
                          command=lambda i=idx: self._open_channel_stat_dialog(i))
        m.add_separator()
        m.add_command(label="Zero entire weight (all channels)", command=self._zero_all_weight)
        m.add_command(label="Restore original weight", command=self._restore_weight)
        popup(m, event.x_root, event.y_root)

    def _zero_all_weight(self):
        from tkinter import messagebox
        if not messagebox.askyesno(
            "Zero entire parameter",
            f"Zero ALL {self.total} channels of '{self.param_name}' on the live model?",
            parent=self,
        ):
            return

        def _done(res):
            if isinstance(res, tuple):
                return self.app.toast(str(res[1]), error=True)
            self.app.toast(str((res or {}).get("msg", f"zeroed all channels of {self.param_name}")))
            self.edits.clear()
            self.page.fetch(["params"])
            _refresh_task_states(self.app)
            self._fetch()

        self.app.server.call("param.zero_all",
                             {"name": self.param_name, "freeze_grad": bool(self.freeze_var.get())},
                             _done)

    def _scale_all_weight(self):
        from tkinter.simpledialog import askfloat
        factor = askfloat("Scale entire parameter", f"Scale ALL channels of '{self.param_name}' by:",
                          initialvalue=0.0, parent=self)
        if factor is None:
            return

        def _done(res):
            if isinstance(res, tuple):
                return self.app.toast(str(res[1]), error=True)
            self.app.toast(str((res or {}).get("msg", f"scaled {self.param_name} by {factor:g}")))
            self.edits.clear()
            self.page.fetch(["params"])
            _refresh_task_states(self.app)
            self._fetch()

        self.app.server.call("param.set_all",
                             {"name": self.param_name, "scale": float(factor),
                              "freeze_grad": bool(self.freeze_var.get())},
                             _done)

    def _restore_weight(self):
        def _done(res):
            if isinstance(res, tuple):
                return self.app.toast(str(res[1]), error=True)
            self.app.toast(str((res or {}).get("msg", f"restored {self.param_name}")))
            self.edits.clear()
            self.page.fetch(["params"])
            _refresh_task_states(self.app)
            self._fetch()

        self.app.server.call("param.restore", {"name": self.param_name}, _done)

    def _selected_indices(self):
        if self._range_indices is not None:
            return list(self._range_indices)
        if self._cluster_selected:
            return sorted(self._cluster_selected)
        return [int(iid) for iid in self.tree.selection()]

    def _set_selected(self):
        indices = self._selected_indices()
        if not indices:
            return self.app.toast("select one or more channels first", error=True)
        try:
            val = float(self.val_ent.get().strip())
        except ValueError:
            return self.app.toast("enter a valid number", error=True)
        for idx in indices:
            self.edits[idx] = val
        self._paint()

    def _zero_selected(self):
        indices = self._selected_indices()
        if not indices:
            return self.app.toast("select one or more channels to zero", error=True)
        for idx in indices:
            self.edits[idx] = 0.0
        self._paint()

    def _reset_edits(self):
        self.edits.clear()
        self._paint()

    def _edit_double(self, _event=None):
        from tkinter.simpledialog import askfloat
        sel = [int(iid) for iid in self.tree.selection()]
        if not sel:
            return
        idx = sel[0]
        cur = self.edits.get(idx)
        if cur is None:
            row = next((r for r in self.rows if int(r["index"]) == idx), {})
            cur = row.get("value", 0.0)
        val = askfloat("Set channel value", f"New value for channel [{idx}]:",
                       initialvalue=float(cur or 0.0), parent=self)
        if val is not None:
            self.edits[idx] = float(val)
            self._paint()

    def _step(self, delta):
        nxt = max(0, self.offset + delta)
        if nxt != self.offset and nxt < self.total:
            self.offset = nxt
            self._fetch()

    def _apply(self):
        if not self.edits:
            return self.app.toast("no channel edits to apply")
        payload = {"name": self.param_name,
                   "edits": {str(k): v for k, v in self.edits.items()},
                   "freeze_grad": bool(self.freeze_var.get())}

        def _done(res):
            if isinstance(res, tuple):
                return self.app.toast(str(res[1]), error=True)
            self.app.toast(str((res or {}).get("msg", "channels updated")))
            self.edits.clear()
            self.page.fetch(["params"])
            _refresh_task_states(self.app)
            self._fetch()

        self.app.server.call("param.set_channels", payload, _done)


class RunDatasetDialog(tk.Toplevel):
    """Run the active task over a dataset file/MDAT and display a summary (no per-row annotation file)."""

    def __init__(self, app, page):
        super().__init__(app)
        self.app, self.page = app, page
        task = page.spec["page"].get("task_type", "task")
        self.title(f"Run {task} on dataset")
        self.transient(app)
        self._build(task)
        self.bind("<Escape>", lambda e: self.destroy())
        fit_dialog(self, 560, 0)

    def _build(self, task):
        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=14, pady=12)
        body.columnconfigure(1, weight=1)

        ttk.Label(body, text="Dataset (jsonl/csv/conll/mdat):").grid(
            row=0, column=0, sticky="w", padx=(0, 10), pady=4)
        prow = ttk.Frame(body)
        prow.grid(row=0, column=1, sticky="ew", pady=4)
        self.path_ent = ttk.Entry(prow)
        self.path_ent.pack(side="left", fill="x", expand=True)
        ttk.Button(prow, text="...", width=3, command=self._pick).pack(side="left", padx=(4, 0))

        ttk.Label(body, text="Text column:").grid(row=1, column=0, sticky="w", padx=(0, 10), pady=4)
        self.col_ent = ttk.Entry(body)
        self.col_ent.insert(0, "text")
        self.col_ent.grid(row=1, column=1, sticky="ew", pady=4)

        ttk.Label(body, text="Label column (optional):").grid(row=2, column=0, sticky="w", padx=(0, 10), pady=4)
        self.lbl_ent = ttk.Entry(body)
        self.lbl_ent.grid(row=2, column=1, sticky="ew", pady=4)

        ttk.Label(body, text="MDAT dataset (optional):").grid(row=3, column=0, sticky="w", padx=(0, 10), pady=4)
        self.ds_ent = ttk.Entry(body)
        self.ds_ent.grid(row=3, column=1, sticky="ew", pady=4)

        ttk.Label(body, text="Sample limit (optional):").grid(row=4, column=0, sticky="w", padx=(0, 10), pady=4)
        self.limit_ent = ttk.Entry(body)
        self.limit_ent.grid(row=4, column=1, sticky="ew", pady=4)

        ttk.Label(body, text="Batch size (optional):").grid(row=5, column=0, sticky="w", padx=(0, 10), pady=4)
        self.bs_ent = ttk.Entry(body)
        self.bs_ent.insert(0, "8")
        self.bs_ent.grid(row=5, column=1, sticky="ew", pady=4)

        self.per_tok_var = tk.BooleanVar(value=False)
        if task in ("evaluation", "masking"):
            ttk.Checkbutton(body, text="Compute per-token perplexity statistics",
                            variable=self.per_tok_var).grid(
                row=6, column=0, columnspan=2, sticky="w", pady=(6, 2))

        bottom = ttk.Frame(self)
        bottom.pack(side="bottom", fill="x", padx=14, pady=(0, 12))
        ttk.Button(bottom, text="Run", style="Accent.TButton", command=self._run).pack(
            side="right", padx=4)
        ttk.Button(bottom, text="Cancel", style="Ghost.TButton", command=self.destroy).pack(
            side="right")

    def _pick(self):
        chosen = self.app.browse("", (".jsonl", ".json", ".csv", ".conll", ".conllu", ".mdat"))
        if chosen:
            self.path_ent.delete(0, "end")
            self.path_ent.insert(0, chosen)

    def _run(self):
        path = self.path_ent.get().strip()
        task = self.page.spec["page"].get("task_type", "")
        if not path and task != "static_model_analysis":
            return self.app.toast("choose a dataset file or MDAT folder", error=True)
        params = {"input": path or None,
                  "column": self.col_ent.get().strip() or "text",
                  "label": self.lbl_ent.get().strip() or None,
                  "dataset": self.ds_ent.get().strip() or None,
                  "per_token_stats": bool(self.per_tok_var.get())}
        for key, ent in (("limit", self.limit_ent), ("batch_size", self.bs_ent)):
            raw = ent.get().strip()
            if raw:
                try:
                    params[key] = int(raw)
                except ValueError:
                    return self.app.toast(f"{key} must be an integer", error=True)
        stream = self.page.refs.get("stream")
        if stream is not None:
            stream.start_progress(f"Running {task} on dataset…")
        self.destroy()

        def _done(payload):
            if stream is not None:
                stream._hide_progress()
            if isinstance(payload, tuple):
                return self.app.toast(str(payload[1]), error=True)
            if stream is not None:
                stream.run_summary(payload)

        self.app.server.call("task.run_dataset", params, _done)


@handler("run_dataset_dialog")
def run_dataset_dialog(app, page, ctx):
    RunDatasetDialog(app, page)


@handler("plugin_attach_dialog")
def plugin_attach_dialog(app, page, ctx):
    row = ctx.get("row") or {}
    PluginAttachDialog(app, page, default_socket=row.get("address", ""))


@handler("param_edit_channels")
def param_edit_channels(app, page, ctx):
    name = (ctx.get("row") or {}).get("name")
    if not name:
        return app.toast("select a parameter first", error=True)
    if "N" in name.split("."):
        return app.toast("uncheck 'Collapse layers' to edit channels of a specific weight", error=True)
    ChannelEditorDialog(app, page, name)


class ClusterMapDialog(tk.Toplevel):
    """Generic scrollable block/cluster map window (domain-agnostic Tk primitive).
    Driven by `spec`: title, hint, legend, palettes, fetch(cb), format_hover(item, block),
    on_double(item), and menu_items(item, refresh_fn)."""

    DEFAULT_PALETTE = ((214, 232, 255), (11, 59, 145))

    def __init__(self, app, spec: dict):
        super().__init__(app)
        self.app = app
        self.spec = dict(spec or {})
        self.groups = []
        self._hit_boxes = []
        self.title(str(self.spec.get("title") or "Cluster Map"))
        self.transient(app)
        self.configure(bg=app.palette()["bg"])
        self._build()
        self.reload()
        self.bind("<Escape>", lambda _e: self.destroy())
        fit_dialog(self, 980, 680)

    def _build(self):
        top = ttk.Frame(self)
        top.pack(fill="x", padx=12, pady=(10, 4))
        ttk.Label(top, text=str(self.spec.get("heading") or self.spec.get("title") or "Cluster Map"),
                  style="Head.TLabel").pack(side="left")
        ttk.Button(top, text="Refresh", style="Ghost.TButton", command=self.reload).pack(side="right")
        self.filter_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.filter_var, width=24).pack(side="right", padx=(4, 8))
        ttk.Label(top, text="Filter:", style="Muted.TLabel").pack(side="right")
        self.filter_var.trace_add("write", lambda *_: self._paint())

        self.hover_lbl = ttk.Label(self, text=str(self.spec.get("hint") or ""),
                                   style="Muted.TLabel", anchor="w")
        self.hover_lbl.pack(fill="x", padx=12, pady=(0, 4))

        p = self.app.palette()
        legend_items = self.spec.get("legend") or []
        if legend_items:
            legend = ttk.Frame(self)
            legend.pack(fill="x", padx=12, pady=(0, 4))
            for swatch, lbl in legend_items:
                bx = tk.Canvas(legend, width=11, height=11, highlightthickness=0, bd=0, bg=p["bg"])
                bx.create_rectangle(1, 1, 10, 10, fill=swatch, outline="#333333")
                bx.pack(side="left", padx=(6, 2))
                ttk.Label(legend, text=lbl, style="Muted.TLabel").pack(side="left", padx=(0, 6))

        holder = ttk.Frame(self)
        holder.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        self.canvas = tk.Canvas(holder, bg=p["surface"], highlightthickness=1,
                                highlightbackground=p["border"], bd=0)
        vbar = ttk.Scrollbar(holder, orient="vertical", command=self.canvas.yview)
        hbar = ttk.Scrollbar(holder, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=vbar.set, xscrollcommand=hbar.set)
        vbar.pack(side="right", fill="y")
        hbar.pack(side="bottom", fill="x")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _e: self._paint())
        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<Double-1>", self._on_double)
        self.canvas.bind("<Button-3>", self._on_menu)
        self.canvas.bind("<MouseWheel>", lambda e: self.canvas.yview_scroll(-1 if e.delta > 0 else 1, "units"))
        self.canvas.bind("<Button-4>", lambda _e: self.canvas.yview_scroll(-1, "units"))
        self.canvas.bind("<Button-5>", lambda _e: self.canvas.yview_scroll(1, "units"))

    def reload(self):
        fetcher = self.spec.get("fetch")
        if not callable(fetcher):
            return
        self.hover_lbl.configure(text="Loading…")

        def _got(groups, status_text=None):
            if not self.winfo_exists():
                return
            self.groups = list(groups or [])
            if status_text:
                self.hover_lbl.configure(text=status_text)
            self._paint()

        fetcher(_got)

    def _lerp_hex(self, kind: str, frac: float) -> str:
        palettes = self.spec.get("palettes") or {}
        lo, hi = palettes.get(kind, self.DEFAULT_PALETTE)
        f = max(0.0, min(1.0, float(frac)))
        r = int(round(lo[0] + (hi[0] - lo[0]) * f))
        g = int(round(lo[1] + (hi[1] - lo[1]) * f))
        b = int(round(lo[2] + (hi[2] - lo[2]) * f))
        return f"#{r:02x}{g:02x}{b:02x}"

    def _paint(self):
        if not self.canvas.winfo_exists():
            return
        c = self.canvas
        c.delete("all")
        self._hit_boxes = []
        if not self.groups:
            return
        p = self.app.palette()
        needle = self.filter_var.get().strip().lower()
        w = max(480, c.winfo_width() or 900)
        pad, cell, gap, label_w = 10, 11, 2, 240
        step = cell + gap
        cols = max(8, (w - label_w - 2 * pad) // step)
        y = pad
        max_x = w
        for g in self.groups:
            sec_title = str(g.get("section") or "")
            items = [
                it for it in (g.get("items") or g.get("params") or [])
                if not needle or needle in str(it.get("name", "")).lower() or needle in sec_title.lower()
            ]
            if not items:
                continue
            c.create_line(pad, y, max(w - pad, label_w + cols * step), y, fill=p["border_strong"], width=1)
            y += 5
            c.create_text(pad, y + 6, text=sec_title, anchor="w",
                          fill=p["text"], font=("TkDefaultFont", 9, "bold"))
            y += 18
            for it in items:
                iname = str(it.get("name", ""))
                short = iname if len(iname) <= 34 else "…" + iname[-33:]
                kind = str(it.get("kind") or it.get("component") or "")
                blocks = it.get("blocks") or []
                max_val = max((abs(float(b.get("value", b.get("norm", 0.0)))) for b in blocks), default=1.0) or 1.0
                c.create_text(pad + 6, y + cell * 0.5, text=short, anchor="w",
                              fill=p["muted"], font=("TkFixedFont", 8))
                for bi, b in enumerate(blocks):
                    row_i, col_i = divmod(bi, cols)
                    x0 = label_w + col_i * step
                    y0 = y + row_i * step
                    x1, y1 = x0 + cell, y0 + cell
                    if b.get("zeroed"):
                        fill = "#d9363e"
                    elif b.get("edited"):
                        fill = "#eab308"
                    else:
                        val = abs(float(b.get("value", b.get("norm", 0.0))))
                        fill = self._lerp_hex(kind, val / max_val)
                    c.create_rectangle(x0, y0, x1, y1, fill=fill, outline=p["border"], width=1)
                    self._hit_boxes.append((x0, y0, x1, y1, it, b))
                    max_x = max(max_x, x1 + pad)
                n_rows = max(1, (len(blocks) + cols - 1) // cols)
                y += n_rows * step + 5
            y += 4
        c.configure(scrollregion=(0, 0, max_x, y + pad))

    def _hit(self, event):
        cx, cy = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        for x0, y0, x1, y1, it, b in self._hit_boxes:
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                return it, b
        return None

    def _on_motion(self, event):
        got = self._hit(event)
        if not got:
            return
        it, b = got
        fmt = self.spec.get("format_hover")
        txt = fmt(it, b) if callable(fmt) else f"{it.get('name', '')} [{b.get('start', 0)}..{b.get('end', 0)}]"
        self.hover_lbl.configure(text=txt)

    def _on_double(self, event):
        got = self._hit(event)
        if not got:
            return
        fn = self.spec.get("on_double")
        if callable(fn):
            fn(got[0], got[1], self)

    def _on_menu(self, event):
        got = self._hit(event)
        if not got:
            return
        builder = self.spec.get("menu_items")
        if not callable(builder):
            return
        entries = builder(got[0], got[1], self) or []
        if not entries:
            return
        m = tk.Menu(self, tearoff=0, **theme.menu_colors(self.app.palette()))
        for entry in entries:
            if entry == "-" or entry.get("sep"):
                m.add_separator()
            else:
                m.add_command(label=str(entry["label"]), command=entry["command"])
        popup(m, event.x_root, event.y_root)


@component("slider_list")
def slider_list(app, parent, node, page):
    """Generic row-of-sliders list widget (100% TOML-driven, domain-agnostic).
    Reads label_key, sub_key, value_key, min, max, empty, on_change, on_remove, actions from node."""
    outer = ttk.Frame(parent)
    hdr = ttk.Frame(outer)
    hdr.pack(fill="x", pady=(0, 3))
    if node.get("title"):
        ttk.Label(hdr, text=node["title"], style="Head.TLabel").pack(side="left")
    _btn_styles = {"primary": "Accent.TButton", "ghost": "Ghost.TButton", "danger": "Danger.TButton"}
    for act in reversed(node.get("actions") or []):
        style = _btn_styles.get(act.get("variant"), "Ghost.TButton")
        ttk.Button(
            hdr, text=act.get("text", ""), style=style,
            command=lambda steps=act.get("do", []): page.run(steps),
        ).pack(side="right", padx=(4, 0))

    scroll = ScrollBox(app, outer, width=180)
    scroll.pack(fill="both", expand=True)
    timers = {}
    label_key = node.get("label_key", "id")
    sub_key = node.get("sub_key", "")
    value_key = node.get("value_key", "value")
    lo = float(node.get("min", -5.0))
    hi = float(node.get("max", 5.0))
    empty_txt = node.get("empty", "No items.")
    on_change = node.get("on_change") or []
    on_remove = node.get("on_remove") or []

    def show(rows):
        for child in list(scroll.inner.winfo_children()):
            child.destroy()
        items = [r for r in (rows or []) if isinstance(r, dict)]
        if not items:
            ttk.Label(scroll.inner, text=empty_txt, style="Muted.TLabel").pack(anchor="w", padx=6, pady=6)
            return
        for row in items:
            rid = str(row.get(label_key) or row.get("id") or "")
            sub = str(row.get(sub_key) or "") if sub_key else ""
            val0 = float(row.get(value_key) if row.get(value_key) is not None else 0.0)
            rframe = ttk.Frame(scroll.inner)
            rframe.pack(fill="x", padx=4, pady=2)
            ttk.Label(rframe, text=rid, style="Head.TLabel", width=14).pack(side="left")
            if sub:
                ttk.Label(rframe, text=f"@ {sub}", style="Muted.TLabel", width=24).pack(side="left", padx=(4, 6))
            vvar = tk.DoubleVar(value=val0)
            ent = ttk.Entry(rframe, width=6)
            ent.insert(0, f"{val0:.2f}")

            def _commit(raw_val, r=row, key=rid, box=ent):
                try:
                    num = round(float(raw_val), 4)
                except ValueError:
                    return
                box.delete(0, "end")
                box.insert(0, f"{num:.2f}")
                if key in timers:
                    try:
                        outer.after_cancel(timers[key])
                    except tk.TclError:
                        pass
                if on_change:
                    timers[key] = outer.after(
                        120,
                        lambda r0=r, v0=num: page.run(on_change, {"row": r0, "value": v0}),
                    )

            ttk.Scale(rframe, from_=lo, to=hi, variable=vvar,
                      command=lambda v, fn=_commit: fn(v)).pack(side="left", fill="x", expand=True, padx=(0, 6))
            ent.bind("<Return>", lambda _e, box=ent, var=vvar, fn=_commit: (
                var.set(float(box.get() or 0)), fn(box.get())))
            ent.pack(side="left", padx=(0, 4))
            if on_remove:
                ttk.Button(
                    rframe, text="✕", width=3, style="Ghost.TButton",
                    command=lambda r0=row: page.run(on_remove, {"row": r0}),
                ).pack(side="right")

    outer.show = show
    page.refs[node.get("id") or "slider_list"] = outer
    return outer


@handler("watch_refresh")
def watch_refresh(app, page, ctx):
    step = ctx.get("step") or {}
    name, source = step.get("var"), step.get("source")
    var = page.vars.get(name)
    if var is None or not source:
        return
    wired = page.data.setdefault("_watched_vars", set())
    if (name, source) in wired:
        return
    wired.add((name, source))
    var.watch(lambda _val, s=source: page.fetch([s]))


"""MDAT page extras: the advanced menu generated from the facade's own signatures, and the dialog
that runs one of those operations. Both are genuinely data-driven (the server owns the method
list), so they stay code; the page layout, tables, pager and browser are mdat.toml.
"""
class MdatMenus(ttk.Frame):
    """The Advanced: bar. One menubutton per group the page declares; the items are the server's
    own method list, so a new facade operation is discovered, never enumerated here."""

    def __init__(self, app, parent, node, page):
        super().__init__(parent)
        self.app, self.page, self.node = app, page, node
        declared = page.spec.get("methods") or {}
        self.groups = [(title, list(operations)) for title, operations in declared.get("groups") or []]
        ttk.Label(self, text=node.get("label", "Advanced:"),
                  style="Faint.TLabel").pack(side="left", padx=(0, 4))
        self.menus = {}
        for title, _operations in self.groups:
            button = ttk.Menubutton(self, text=title, style="Ghost.TButton")
            menu = tk.Menu(button, tearoff=0, **theme.menu_colors(app.palette()))
            button["menu"] = menu
            button.pack(side="left", padx=1)
            self.menus[title] = menu
        self.fill()

    def methods(self):
        return {m["name"]: m for m in (self.page.data.get("methods") or [])
                if isinstance(m, dict)}

    def fill(self):
        methods = self.methods()
        for title, operations in self.groups:
            menu = self.menus.get(title)
            if menu is None:
                continue
            menu.delete(0, "end")
            for name in operations:
                method = methods.get(name)
                label = name.replace("_", " ").capitalize()
                if method and method.get("args"):
                    menu.add_command(label=f"{label}…",
                                     command=lambda n=name, m=method: self.open(n, m))
                else:
                    menu.add_command(label=label, command=lambda n=name: self.run(n))
            menu.add_separator()
            menu.add_command(label="Type the command instead…", command=self.focus_line)

    def open(self, name, method):
        from matformer.interface.gui.core.schema import dialog_spec
        background = name in (self.page.spec.get("methods", {}).get("background") or [])
        self.page.renderer.open_dialog(self.app, dialog_spec(name, method, {}, background),
                                       {"_page": self.page})

    def refresh(self):
        self.fill()

    def run(self, name):
        self.app.server.call("mdat.call", {"cmd": name, "args": {}}, lambda payload: None)
        refresh = self.node.get("refresh") or ["datasets", "views", "strategies"]
        self.page.fetch(refresh)

    def focus_line(self):
        entry = self.page.refs.get("cmdline")
        if entry is not None:
            try:
                entry.focus_set()
            except tk.TclError:
                pass


@component("command_menus")
def command_menus(app, parent, node, page):
    return MdatMenus(app, parent, node, page)

# ── analysis view (also the `analysis` component) ───────────────────────────────────────────
class AnalysisView(ttk.Frame):
    def __init__(self, app, parent):
        super().__init__(parent)
        from matformer.interface.gui.tk.panels import MiniPlot
        self.app, self.rows, self.time_series = app, [], False
        self._raw_summary = None
        self.title = ""
        bar = WrapFrame(self, padx=4, pady=3)
        bar.pack(fill="x", pady=(0, 4))
        ttk.Label(bar, text="View")
        self.view = ttk.Combobox(bar, values=["Table", "Histogram", "Scatter", "Outliers"],
                                 width=11, state="readonly")
        self.view.set("Table")
        self.view.bind("<<ComboboxSelected>>", lambda e: self._render())
        ttk.Label(bar, text="Kind")
        self.kind = ttk.Combobox(bar, width=13, state="readonly")
        self.kind.bind("<<ComboboxSelected>>", lambda e: self._metrics())
        ttk.Label(bar, text="Metric")
        self.metric = ttk.Combobox(bar, width=18, state="readonly")
        self.metric.bind("<<ComboboxSelected>>", lambda e: self._render())
        ttk.Label(bar, text="Subject")
        self.filter = ttk.Entry(bar, width=18)
        self.filter.bind("<Return>", lambda e: self._render())
        ttk.Button(bar, text="Apply", style="Ghost.TButton", command=self._render)
        ttk.Button(bar, text="Save summary…", style="Ghost.TButton", command=self.save_summary)
        ttk.Button(bar, text="Export…", style="Ghost.TButton", command=self.export)
        self.count = ttk.Label(bar, text="", style="Muted.TLabel")
        bar.relayout()
        self.pan = ttk.PanedWindow(self, orient="horizontal")
        self.pan.pack(fill="both", expand=True)
        self.left = ttk.Frame(self.pan)
        self.pan.add(self.left, weight=2)
        self.table = TableList(app, self.left, height=14,
                               on_double=lambda row: row and self.app.copy(row.get("key", "")))
        self.base_columns = ["subject", "metric", "value", "key"]
        self.table.headings(self.base_columns)
        self.table.fill([], "run an analysis first")
        self.table.pack(fill="both", expand=True)
        self.right = ttk.Frame(self.pan)
        self.pan.add(self.right, weight=3)
        self.plot = MiniPlot(app, self.right)
        self.plot.pack(fill="both", expand=True)

    def refresh(self):
        source = getattr(self, "dsl_source", None)
        payload = self.page.data.get(source) if source and getattr(self, "page", None) else None
        if payload is None:
            return
        if isinstance(payload, dict) and any(isinstance(value, list) for value in payload.values()):
            self.show_metrics(payload)
        else:
            self.show_summary(payload)

    def save_summary(self):
        from pathlib import Path
        from matformer.interface.gui.core import exports
        if not self._raw_summary and not self.rows:
            return self.app.toast("no summary to save", error=True)
        formats = [("JSON", "*.json"), ("CSV", "*.csv"), ("Markdown", "*.md")]
        stem = (self.title or "summary").replace(" ", "_")
        path = self.app.renderer.export_ask("Save summary", f"{stem}.json", formats)
        if not path:
            return
        ext = Path(path).suffix.lower()
        if ext == ".json":
            payload = self._raw_summary if self._raw_summary is not None else {
                r["key"]: r["value"] for r in self.rows}
            Path(path).write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        elif ext == ".md":
            rows = [{"key": r["key"], "value": r["value"]} for r in self._filtered()]
            if not rows and isinstance(self._raw_summary, dict):
                rows = [{"key": k, "value": v} for k, v in self._raw_summary.items()]
            lines = [f"# {self.title or 'Summary'}\n", "| Key | Value |", "| --- | --- |"]
            for row in rows:
                lines.append(f"| {row['key']} | {row['value']} |")
            Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
        else:
            rows = [{"subject": r["subject"], "metric": r["metric"], "value": r["value"],
                     "key": r["key"]} for r in self._filtered()]
            if not rows and isinstance(self._raw_summary, dict):
                rows = [{"key": k, "value": v} for k, v in self._raw_summary.items()]
            exports.write_rows(path, rows, title=self.title or "Summary")
        self.app.toast(f"saved {path}")

    def export(self):
        from matformer.interface.gui.core import exports
        rows = [{key: row.get(key) for key in ("subject", "metric", "value", "key", "layer",
                                               "kind", "x")} for row in self._filtered()]
        if not rows:
            return self.app.toast("nothing to export", error=True)
        path = self.app.renderer.export_ask(
            "Export the analysis", f"{self.metric.get() or 'analysis'}.csv", exports.TABLE_FORMATS)
        if path:
            exports.write_rows(path, rows, title=f"Analysis - {self.metric.get()}")
            self.app.toast(f"saved {path}")

    def show_summary(self, summary, title=""):
        self._raw_summary = dict(summary) if isinstance(summary, dict) else None
        self.rows = parse_flat(summary)
        self.time_series = False
        self.title = title
        self._kinds()

    def show_metrics(self, metrics, title=""):
        self.rows = analysis_rows(metrics)
        self.time_series = True
        self.title = title
        self._kinds()

    def _kinds(self):
        kinds = sorted({row["kind"] for row in self.rows})
        self.kind["values"] = ["all", *kinds]
        if self.kind.get() not in self.kind["values"]:
            self.kind.set("all")
        self._metrics()

    def _filtered(self):
        kind = self.kind.get()
        text = self.filter.get().strip().lower()
        rows = [row for row in self.rows if kind in ("", "all") or row["kind"] == kind]
        if text:
            rows = [row for row in rows if text in row["subject"].lower()
                    or text in row["key"].lower()]
        return rows

    def _metrics(self):
        rows = self._filtered()
        names = sorted({row["metric"] for row in rows})
        self.metric["values"] = names
        if self.metric.get() not in names:
            self.metric.set(names[0] if names else "")
        self._render()

    def _selected(self):
        return [row for row in self._filtered() if row["metric"] == self.metric.get()]

    def _pane(self, show_left, show_right):
        panes = set(self.pan.panes())
        if show_left and str(self.left) not in panes:
            self.pan.insert(0, self.left, weight=2)
        if not show_left and str(self.left) in panes:
            self.pan.forget(self.left)
        if show_right and str(self.right) not in panes:
            self.pan.add(self.right, weight=3)
        if not show_right and str(self.right) in panes:
            self.pan.forget(self.right)

    def _render(self):
        rows = self._filtered()
        view = self.view.get()
        self._pane(view in ("Table", "Outliers"), view in ("Histogram", "Scatter", "Outliers"))
        self.count.configure(text=f"{len(rows)} numeric values")
        if view != "Outliers" and self.table.columns != self.base_columns:
            self.table.headings(self.base_columns)
        if view != "Outliers":
            shown = rows[:2000]
            self.table.fill([{"subject": row["subject"], "metric": row["metric"],
                              "value": f"{row['value']:.6g}", "key": row["key"]}
                             for row in shown],
                            "no numeric value for this summary"
                            if not rows else f"showing {len(shown)} of {len(rows)} rows")
        picked = self._selected()
        if view == "Histogram":
            self._histogram(picked)
        elif view == "Scatter":
            self._scatter(picked)
        elif view == "Outliers":
            self._outliers(picked)
        else:
            self.plot.clear()

    def _histogram(self, rows):
        values = [row["value"] for row in rows]
        edges, counts = histogram(values)
        if not values:
            return self.plot.clear()
        self.plot.bars(edges, counts, f"{self.metric.get()}  ({len(values)} values)")

    def _scatter(self, rows):
        if not rows:
            return self.plot.clear()
        self.plot.scatter(scatter_points(rows, self.time_series),
                          title=f"{self.metric.get()} across "
                                + ("steps" if self.time_series else "subjects"))

    def _outliers(self, rows):
        if not rows:
            return self.plot.clear()
        ranked, mean, std = outliers(rows)
        self.table.headings(["subject", "metric", "value", "z", "key"])
        self.table.fill([{"subject": row["subject"], "metric": row["metric"],
                          "value": f"{row['value']:.6g}", "z": f"{z:.2f}", "key": row["key"]}
                         for z, row in ranked[:30]], "no outlier")
        self.plot.scatter([{"x": float(index), "y": z}
                           for index, (z, _row) in enumerate(ranked[:60])],
                          title=f"|z| of {self.metric.get()} — mean {mean:.4g}, std {std:.4g}")


@component("analysis")
def analysis(app, parent, node, page):
    view = AnalysisView(app, parent)
    view.page = page
    view.node = node
    if node.get("source"):
        view.dsl_source = node["source"]
        page.refs[node.get("id") or "analysis"] = view
        page.analysis_views = getattr(page, "analysis_views", [])
        page.analysis_views.append(node.get("id") or "analysis")
    return view


# ── generic verbs a page composes (spec editor, column chooser, saved views) ──────────────────
@handler("edit_spec")
def edit_spec(app, page, ctx):
    """Edit one dict of a list from a field schema declared in the step. A page that has a list of
    panels, columns or rules gets an editor without a Python class."""
    step = ctx["step"]
    fields = step.get("fields") or []
    key = step.get("list")
    items = page.data.get(key) or []
    spec = ctx.get("spec")
    if spec is None:
        index = (ctx.get("row") or {}).get("index")
        if index is not None and 0 <= int(index) < len(items):
            spec = items[int(index)]

    def save(new):
        items = page.data.setdefault(key, [])
        if spec in items:
            items[items.index(spec)] = new
        else:
            items.append(new)
        if step.get("refresh"):
            page.fetch(step["refresh"] if isinstance(step["refresh"], list) else [step["refresh"]])
        page.paint()

    SpecDialog(page.view, step.get("title", "Edit"), fields, spec, save)


@handler("choose_columns")
def choose_columns(app, page, ctx):
    step = ctx["step"]
    available = page.data.get(step.get("available")) or []
    current = page.data.get(step.get("current"))

    def save(chosen):
        page.data[step.get("current")] = chosen
        page.paint()

    ColumnsDialog(page.view, available, current, save)


def _view_dir():
    from pathlib import Path
    folder = Path.home() / ".matformer" / "views"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _saved_state(page, keys):
    return {key: page.data.get(key) for key in keys}


def _save_state(page, keys):
    from tkinter.simpledialog import askstring
    name = askstring("Save view", "Name:", parent=page.view)
    if not name:
        return
    path = _view_dir() / f"{name}.plotview.json"
    path.write_text(json.dumps(_saved_state(page, keys), indent=1), "utf-8")
    page.app.toast(f"view saved: {path}")


def _load_state(page, keys):
    from tkinter.simpledialog import askstring
    options = sorted(p.stem for p in _view_dir().glob("*.plotview.json"))
    if not options:
        return page.app.toast("no saved views yet")
    choice = askstring("Load view", f"saved views: {', '.join(options)}", parent=page.view)
    if choice in options:
        saved = json.loads((_view_dir() / f"{choice}.plotview.json").read_text("utf-8"))
        for key in keys:
            if key in saved:
                page.data[key] = saved[key]
        page.paint()


def _reset_state(page, keys):
    for key in keys:
        page.data[key] = [] if key in ("panels", "wide_columns") else None
    page.paint()


@handler("view_menu")
def view_menu(app, page, ctx):
    keys = ctx["step"].get("keys") or []
    menu = tk.Menu(page.view, tearoff=0, **theme.menu_colors(app.palette()))
    menu.add_command(label="Save view…", command=lambda: _save_state(page, keys))
    menu.add_command(label="Load view…", command=lambda: _load_state(page, keys))
    menu.add_command(label="Reset view", command=lambda: _reset_state(page, keys))
    popup(menu, page.view.winfo_pointerx(), page.view.winfo_pointery())
