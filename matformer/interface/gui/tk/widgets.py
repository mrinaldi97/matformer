"""Domain-agnostic Tk widgets (Console, TableList, Form, DualList, ScrollBox, ActionHub, dialogs)."""
import tkinter as tk
from tkinter import ttk

from matformer.interface.gui.tk import theme
from matformer.interface.gui.tk.theme import icon, icon_for    # noqa: F401  (re-exported: one icons API)
from matformer.utils.presentations.progress import natural_sort_key

RIGHT_COLUMNS = {"size", "docs", "step", "steps", "progress", "tokens", "chunks", "count",
                 "mem_used_mib", "mem_total_mib", "util", "version", "index"}
# Columns that are an identifier or a small number: they never need the room a sentence needs.
NARROW_COLUMNS = {"key", "id", "#", "n", "position", "row", "num", "number", "len", "length",
                  "epoch", "layer", "head", "index", "k", "rank", "step", "steps", "docs",
                  "tokens", "chunks", "count", "version", "exit", "p", "prob", "probability",
                  "util", "port", "at"}
TIME_COLUMNS = {"started", "ended", "mtime", "date", "time"}


def _width(column, sample_value=""):
    """A starting width for a column: short for ids and numbers, roomier for words."""
    name = (column or "").lower()
    if name in NARROW_COLUMNS:
        return 58
    if name in RIGHT_COLUMNS:
        return 82
    return max(90, min(420, 48 + 8 * max(len(column), len(str(sample_value)) // 2)))


def fmt_time(value):
    text = str(value or "")
    return text.replace("T", " ")[:16] if len(text) >= 16 else text


# ── context menus ────────────────────────────────────────────────────────────────────────────
_CURRENT = {}


def popup(menu, x, y):
    """Post a context menu; the previous one is always released first."""
    prev = _CURRENT.get("m")
    if prev is not None:
        try:
            prev.unpost()
            prev.grab_release()
        except tk.TclError:
            pass
        _CURRENT["m"] = None
    _CURRENT["m"] = menu
    menu.bind("<Unmap>", lambda e: _release(menu), add="+")
    menu.tk_popup(x, y)


def _release(menu):
    _CURRENT["m"] = None
    try:
        menu.grab_release()
    except tk.TclError:
        pass


# ── tooltip ──────────────────────────────────────────────────────────────────────────────────
_TIP = {"w": None, "job": None}


def tooltip(text, x, y):
    """A tooltip that cannot survive its owner: overrideredirect windows stay on screen even
    when the app loses focus, so every tooltip also self-destructs after a moment and on any
    click anywhere."""
    dismiss()
    if not text:
        return
    w = tk.Toplevel()
    w.wm_overrideredirect(True)
    w.wm_geometry(f"+{x + 12}+{y + 14}")
    tk.Label(w, text=text, relief="flat", background="#2b2b2b", foreground="#f0f0f0",
             font=("TkDefaultFont", 8), padx=6, pady=3, justify="left").pack()
    w.bind("<Enter>", lambda e: dismiss())
    _TIP["w"] = w
    _TIP["job"] = w.after(3000, dismiss)


def dismiss():
    if _TIP["job"] is not None:
        try:
            if _TIP["w"] is not None:
                _TIP["w"].after_cancel(_TIP["job"])
        except Exception:
            pass
        _TIP["job"] = None
    if _TIP["w"] is not None:
        try:
            _TIP["w"].destroy()
        except tk.TclError:
            pass
        _TIP["w"] = None


def bind_text_menu(app, text_widget, editable=False, on_clear=None):
    """Attach a themed right-click menu (Copy, Select all, Clear, Export...) to any tk.Text."""
    from tkinter import filedialog

    def _copy():
        try:
            content = text_widget.get("sel.first", "sel.last")
        except tk.TclError:
            content = text_widget.get("1.0", "end-1c")
        if content:
            text_widget.clipboard_clear()
            text_widget.clipboard_append(content)
            if hasattr(app, "toast"):
                app.toast("copied to clipboard")

    def _select_all():
        text_widget.tag_add("sel", "1.0", "end-1c")

    def _clear():
        if on_clear is not None:
            on_clear()
            return
        prev = str(text_widget.cget("state"))
        text_widget.configure(state="normal")
        text_widget.delete("1.0", "end")
        if prev == "disabled" and not editable:
            text_widget.configure(state="disabled")

    def _export():
        path = filedialog.asksaveasfilename(defaultextension=".txt", initialfile="log.txt",
                                            filetypes=[("Text", "*.txt"), ("Log", "*.log"), ("All", "*.*")])
        if not path:
            return
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text_widget.get("1.0", "end-1c"))
        if hasattr(app, "toast"):
            app.toast(f"exported to {path}")

    def _show(e):
        m = tk.Menu(text_widget, tearoff=0, **theme.menu_colors(app.palette()))
        m.add_command(label="Copy", command=_copy)
        m.add_command(label="Select all", command=_select_all)
        m.add_separator()
        m.add_command(label="Clear", command=_clear)
        m.add_command(label="Export…", command=_export)
        popup(m, e.x_root, e.y_root)

    text_widget.bind("<Button-3>", _show, add="+")


# ── atoms ────────────────────────────────────────────────────────────────────────────────────
class Console(ttk.Frame):
    """A text well with tags and auto-scroll. Editable=True turns it into an editor.
    Content is always copyable (Ctrl+C); right-click offers Copy, Select all, Clear, Export."""

    def __init__(self, app, parent, editable=False, wrap="word", height=0):
        super().__init__(parent)
        self.app = app
        self._editable = editable
        self.text = tk.Text(self, wrap=wrap, padx=12, pady=10, font=("TkFixedFont", 9),
                            state="normal" if editable else "disabled", spacing3=4,
                            **({"height": max(1, height)} if height else {}))
        self.bar = ttk.Scrollbar(self, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=self._scroll)
        self.bar.pack(side="right", fill="y")
        if wrap == "none":
            self.xbar = ttk.Scrollbar(self, orient="horizontal", command=self.text.xview)
            self.text.configure(xscrollcommand=self.xbar.set)
            self.xbar.pack(side="bottom", fill="x")
        self.text.pack(side="left", fill="both", expand=True)
        self.autoscroll = True
        self._max_lines = 3000
        self._pending = []
        self._paused = False
        self._paused_buf = []
        self._on_pause_change = None
        self._flush_job = None
        self._last_text = ""
        self._mirrors = []
        self.text.bind("<MouseWheel>", self._wheel, add="+")
        self.text.bind("<Button-4>", self._wheel, add="+")
        self.text.bind("<Button-5>", self._wheel, add="+")
        bind_text_menu(app, self.text, editable=editable, on_clear=self.clear)
        app.register_paintable(self)
        self.repaint(app.palette())

    @property
    def paused(self):
        return self._paused

    def set_paused(self, paused: bool):
        paused = bool(paused)
        if paused == self._paused:
            return
        self._paused = paused
        if not paused and self._paused_buf:
            self._pending.extend(self._paused_buf)
            self._paused_buf.clear()
            self.flush()
        if callable(self._on_pause_change):
            try:
                self._on_pause_change(self._paused, len(self._paused_buf))
            except Exception:
                pass

    def toggle_pause(self):
        self.set_paused(not self._paused)
        return self._paused

    def _scroll(self, *args):
        self.bar.set(*args)
        if len(args) == 2:
            try:
                self.autoscroll = float(args[1]) > 0.97
            except ValueError:
                pass

    def _wheel(self, e):
        self.text.yview_scroll(-1 if getattr(e, "num", 0) == 4 or e.delta > 0 else 1, "units")
        self.autoscroll = self.text.yview()[1] > 0.97
        return "break"

    def _sync_mirrors(self, method_name, *args, **kwargs):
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
        """Copy text & tags from another Console and optionally subscribe to future updates."""
        if other is None or other is self:
            return
        try:
            other.flush()
            self.clear()
            self.text.configure(state="normal")
            active_tags: list[str] = []
            for kind, val, _idx in other.text.dump("1.0", "end-1c", text=True, tag=True):
                if kind == "tagon":
                    if val != "sel" and val not in active_tags:
                        active_tags.append(val)
                elif kind == "tagoff":
                    if val in active_tags:
                        active_tags.remove(val)
                elif kind == "text" and val:
                    self.text.insert("end", val, tuple(active_tags) if active_tags else "")
            self._last_text = other._last_text
            if not self._editable:
                self.text.configure(state="disabled")
            if self.autoscroll:
                self.text.see("end")
        except tk.TclError:
            pass
        if mirror and hasattr(other, "_mirrors") and self not in other._mirrors:
            other._mirrors.append(self)

    def put(self, text, tag=None):
        """Queue a chunk and flush smoothly in batches so rapid logs/streams stay responsive."""
        if not text:
            return
        self._sync_mirrors("put", text, tag)
        if self._paused:
            self._paused_buf.append((text, tag or ""))
            if len(self._paused_buf) > self._max_lines:
                del self._paused_buf[:200]
            if callable(self._on_pause_change):
                try:
                    self._on_pause_change(True, len(self._paused_buf))
                except Exception:
                    pass
            return
        self._pending.append((text, tag or ""))
        if self._flush_job is None:
            try:
                self._flush_job = self.after(20, self.flush)
            except tk.TclError:
                self.flush()

    def flush(self):
        self._flush_job = None
        if not self._pending:
            return
        chunks, self._pending = self._pending, []
        try:
            if not self.text.winfo_exists():
                return
            stick = not self.text.winfo_ismapped() or self.autoscroll
            self.text.configure(state="normal")
            for text, tag in chunks:
                self.text.insert("end", text, tag)
            # Keep buffer bounded so long training/server logs never bog down Tk
            lines = int(self.text.index("end-1c").split(".")[0])
            if lines > self._max_lines:
                excess = lines - self._max_lines + 200
                self.text.delete("1.0", f"{excess}.0")
            if stick:
                self.text.see("end")
            if not self._editable:
                self.text.configure(state="disabled")
        except tk.TclError:
            pass

    def set_text(self, text, tag=None):
        """Incremental update for polled consoles (e.g. job logs): no-op when unchanged,
        appends only the delta when text extends the previous snapshot, and preserves scroll."""
        text = text or ""
        self._sync_mirrors("set_text", text, tag)
        if text == self._last_text and not self._pending:
            return
        if self._last_text and text.startswith(self._last_text):
            delta = text[len(self._last_text):]
            self._last_text = text
            if delta:
                self.put(delta, tag)
            return
        try:
            y0, y1 = self.text.yview()
            at_bottom = self.autoscroll or (y1 >= 0.96 and bool(self._last_text))
        except tk.TclError:
            y0, at_bottom = 0.0, False
        had_prev = bool(self._last_text)
        self.clear()
        self._last_text = text
        if text:
            self.put(text, tag)
            self.flush()
            try:
                if at_bottom:
                    self.text.see("end")
                    self.autoscroll = True
                elif had_prev:
                    self.text.yview_moveto(y0)
                    self.autoscroll = False
                else:
                    self.text.see("1.0")
                    self.autoscroll = False
            except tk.TclError:
                pass

    line = put

    def clear(self):
        self._sync_mirrors("clear")
        self._pending.clear()
        if self._flush_job is not None:
            try:
                self.after_cancel(self._flush_job)
            except tk.TclError:
                pass
            self._flush_job = None
        self._last_text = ""
        self._mirrors = []
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        if not self._editable:
            self.text.configure(state="disabled")

    def repaint(self, p):
        theme.text_colors(self.text, p)
        self.text.tag_configure("meta", foreground=p["muted"])
        self.text.tag_configure("status", foreground=p["ok"])
        self.text.tag_configure("err", foreground=p["err"])
        self.text.tag_configure("you", foreground=p["accent"], font=("TkFixedFont", 9, "bold"))
        if not self._editable:
            self.text.configure(state="disabled")


class TableList(ttk.Frame):
    """Treeview over dicts: zebra rows, right-aligned numerics, human timestamps, sortable
    headers, upsert for live updates, empty-state caption, tooltips on truncated cells."""

    def __init__(self, app, parent, on_double=None, on_menu=None, status_col=None, height=14,
                 on_select=None, multi=False):
        super().__init__(parent)
        self.app, self.columns, self.rows = app, [], []
        self.status_col, self.aligns = status_col, {}
        self._user_resized = set()
        self._mirrors = []
        self._fitted = False
        self._drag_sep_cols = None
        self.tree = ttk.Treeview(
            self, show="headings", height=height,
            selectmode="extended" if multi else "browse",
        )
        self.bar = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        self.xbar = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=self.bar.set, xscrollcommand=self.xbar.set)
        self.bar.pack(side="right", fill="y")
        self.xbar.pack(side="bottom", fill="x")
        self.tree.pack(fill="both", expand=True)
        self.empty = ttk.Label(self.tree, text="", style="Muted.TLabel", anchor="center")
        self.on_double, self.on_menu_cb = on_double, on_menu
        self.tree.bind("<Double-1>", lambda e: self.on_double and self.on_double(self.selected()))
        if on_select:
            self.tree.bind("<<TreeviewSelect>>", lambda e: on_select(self.selected()))
        if on_menu:
            self.tree.bind("<Button-3>", self._menu)
        self.tree.bind("<ButtonPress-1>", self._on_press, add="+")
        self.tree.bind("<ButtonRelease-1>", self._on_release, add="+")
        self.tree.bind("<Motion>", self._hover)
        self.tree.bind("<Leave>", lambda e: dismiss())
        app.register_paintable(self)
        self.repaint(app.palette())
        self._tags(app.palette())

    def _on_press(self, e):
        if self.tree.identify_region(e.x, e.y) != "separator":
            self._drag_sep_cols = None
            return
        col_ref = self.tree.identify_column(e.x)
        try:
            idx = int(str(col_ref).lstrip("#")) - 1
        except (TypeError, ValueError):
            self._drag_sep_cols = None
            return
        if 0 <= idx < len(self.columns):
            touched = [self.columns[idx]]
            if idx + 1 < len(self.columns):
                touched.append(self.columns[idx + 1])
            self._drag_sep_cols = touched
            # Disable stretch on dragged columns so Tk does not snap widths back on release
            for c in touched:
                self._user_resized.add(c)
                try:
                    cur_w = int(self.tree.column(c, "width"))
                    self.tree.column(c, width=cur_w, minwidth=36, stretch=False)
                except tk.TclError:
                    pass

    def _on_release(self, _e):
        if not self._drag_sep_cols:
            return
        for c in self._drag_sep_cols:
            self._user_resized.add(c)
            try:
                cur_w = int(self.tree.column(c, "width"))
                self.tree.column(c, width=cur_w, minwidth=36, stretch=False)
            except tk.TclError:
                pass
        self._drag_sep_cols = None

    def headings(self, columns):
        new_cols = list(columns)
        if new_cols != self.columns:
            self._user_resized.clear()
            self._fitted = False
        self.columns = new_cols
        self.tree.configure(columns=self.columns)
        for i, c in enumerate(self.columns):
            anchor = "e" if c in RIGHT_COLUMNS else "w"
            self.aligns[c] = anchor
            self.tree.heading(c, text=c.replace("_", " ").capitalize(),
                              command=lambda c=c: self.sort(c), anchor=anchor)
            self.tree.column(c, width=_width(c), minwidth=36, anchor=anchor, stretch=False)

    def fit(self, force: bool = False):
        """Auto-size un-resized columns once from content, without overwriting user drags."""
        if not self.columns:
            return
        if self._fitted and not force:
            return
        widths = {}
        for column in self.columns:
            longest = max([len(str(row.get(column, ""))) for row in self.rows[:60]] + [len(column)])
            widths[column] = int(max(48, min(460, 22 + 7.4 * longest)))
        # Keep stretch=False on all columns so every column header divider resizes freely
        for column in self.columns:
            if column in self._user_resized:
                continue
            minw = 126 if column in TIME_COLUMNS else 40
            self.tree.column(column, width=max(minw, widths[column]), minwidth=36, stretch=False)
        if self.rows:
            self._fitted = True

    def sync_from(self, other, *, mirror: bool = True):
        if other is None or other is self:
            return
        if other.columns and not self.columns:
            self.headings(list(other.columns))
        if other.rows:
            self.fill(list(other.rows))
        if mirror and hasattr(other, "_mirrors") and self not in other._mirrors:
            other._mirrors.append(self)

    def fill(self, rows, empty="Nothing to show."):
        self.rows = list(rows)
        if not self.columns and rows:
            self.headings(list(rows[0]))
        self.tree.delete(*self.tree.get_children())
        for i, r in enumerate(self.rows):
            self.tree.insert("", "end", iid=str(i), values=self._values(r), tags=self._tags_of(r, i))
        self.fit()
        self._empty_text(empty)
        if self._mirrors:
            alive = []
            for m in self._mirrors:
                try:
                    if m.winfo_exists():
                        if self.columns and m.columns != self.columns:
                            m.headings(list(self.columns))
                        m.fill(list(self.rows), empty)
                        alive.append(m)
                except tk.TclError:
                    pass
            self._mirrors = alive

    def _values(self, r):
        out = []
        for c in self.columns:
            v = r.get(c, "")
            if c == "progress" and isinstance(v, (int, float)) and not isinstance(v, bool):
                frac = v if v <= 1 else v / 100
                k = int(round(frac * 8))
                v = f"{'▰' * k}{'▱' * (8 - k)} {int(frac * 100)}%"
            elif c in TIME_COLUMNS:
                v = fmt_time(v)
            elif isinstance(v, float):
                v = f"{v:.4g}"
            out.append("" if v is None else v)
        return out

    def _tags(self, p):
        self.tree.tag_configure("odd", background=p["surface"])
        self.tree.tag_configure("even", background=p["zebra"])
        self.tree.tag_configure("dim", foreground=p["faint"])
        for status, key in (("running", "accent"), ("starting", "accent"), ("done", "ok"),
                            ("failed", "err"), ("cancelled", "muted"), ("queued", "muted"),
                            ("expired", "muted")):
            self.tree.tag_configure(f"st_{status}", foreground=p[key])

    def _tags_of(self, r, i):
        t = ["even" if i % 2 else "odd"]
        if self.status_col and r.get(self.status_col) in ("running", "starting", "done", "failed",
                                                          "cancelled", "queued", "expired"):
            t.append(f"st_{r[self.status_col]}")
        return t

    def _empty_text(self, text):
        if not self.rows and text:
            self.empty.configure(text=text)
            self.empty.place(relx=0.5, rely=0.5, anchor="center")
        else:
            self.empty.place_forget()

    def sort(self, column):
        reverse = getattr(self, "sort_reverse", False) and getattr(self, "sort_key", None) == column
        self.sort_key, self.sort_reverse = column, reverse

        def keyf(r):
            v = r.get(column)
            try:
                return (0, float(v), ())
            except (TypeError, ValueError):
                return (1, 0.0, natural_sort_key(v))
        self.rows.sort(key=keyf, reverse=reverse)
        self.tree.delete(*self.tree.get_children())
        for i, r in enumerate(self.rows):
            self.tree.insert("", "end", iid=str(i), values=self._values(r), tags=self._tags_of(r, i))

    def upsert(self, key, row):
        for i, r in enumerate(self.rows):
            if r.get(key) == row.get(key):
                self.rows[i] = row
                self.tree.item(str(i), values=self._values(row), tags=self._tags_of(row, i))
                return
        self.rows.append(row)
        self.tree.insert("", "end", iid=str(len(self.rows) - 1), values=self._values(row),
                         tags=self._tags_of(row, len(self.rows) - 1))
        self._empty_text("")

    def selected(self):
        sel = self.tree.selection()
        return self.rows[int(sel[0])] if sel else None

    def selected_rows(self):
        out = []
        for iid in self.tree.selection():
            try:
                idx = int(iid)
                if 0 <= idx < len(self.rows):
                    out.append(self.rows[idx])
            except (TypeError, ValueError):
                pass
        return out

    def _hover(self, e):
        if self.tree.identify_region(e.x, e.y) != "cell":
            return dismiss()
        col, iid = self.tree.identify_column(e.x), self.tree.identify_row(e.y)
        if not iid or not col:
            return
        value = str(self.tree.set(iid, col))
        if len(value) * 7 > self.tree.column(col, "width"):
            tooltip(value, e.x_root, e.y_root)
        else:
            dismiss()

    def _menu(self, e):
        node = self.tree.identify_row(e.y)
        if not node:
            return
        if node not in self.tree.selection():
            self.tree.selection_set(node)
        m = tk.Menu(self, tearoff=0, **theme.menu_colors(self.app.palette()))
        self.on_menu_cb(m, self.selected())
        if m.index("end") is not None:
            popup(m, e.x_root, e.y_root)

    def repaint(self, p):
        self._tags(p)


class SearchableCombobox(ttk.Combobox):
    """A combobox whose list filters as you type. The dropdown stays open, so a long list of
    databanks is a couple of keystrokes away instead of a scroll."""

    def __init__(self, master, **kw):
        kw.setdefault("state", "normal")
        super().__init__(master, **kw)
        self._all = list(self["values"])
        self.bind("<KeyRelease>", self._filter, add="+")
        self.bind("<<ComboboxSelected>>", self._selected, add="+")

    def _filter(self, event):
        if event.keysym in ("Up", "Down", "Return", "Escape", "Tab", "Shift_L", "Shift_R",
                            "Control_L", "Control_R", "Alt_L", "Alt_R"):
            return
        typed = self.get().strip().lower()
        values = self._all if not typed else [v for v in self._all if typed in str(v).lower()]
        ttk.Combobox.configure(self, values=values)
        if values:
            try:
                self.tk.call("ttk::combobox::Post", self)
            except tk.TclError:
                pass

    def _selected(self, _event):
        ttk.Combobox.configure(self, values=self._all)

    def configure(self, **kw):
        if "values" in kw:
            self._all = list(kw["values"])
        return super().configure(**kw)

    def set_values(self, values):
        self._all = list(values or [])
        ttk.Combobox.configure(self, values=self._all)


class ScrollBox(ttk.Frame):
    """Scrollable holder for forms and wide content with clear vertical (& optional horizontal) bars."""

    def __init__(self, app, parent, width=300, horizontal=False, fit_height=0):
        super().__init__(parent)
        self._horizontal = bool(horizontal)
        self._fit_height = int(fit_height)   # >0: request the content height, capped at this
        self.canvas = tk.Canvas(self, bd=0, highlightthickness=0, width=width)
        self.bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.xbar = ttk.Scrollbar(self, orient="horizontal", command=self.canvas.xview) if horizontal else None
        self.inner = ttk.Frame(self.canvas)
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", self._region)
        if not horizontal:
            self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(
                self._win, width=max(e.width, 1)))
        self.canvas.configure(yscrollcommand=self._scroll)
        if self.xbar is not None:
            self.canvas.configure(xscrollcommand=self.xbar.set)
            self.xbar.pack(side="bottom", fill="x")
        self.bar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.bind("<Enter>", lambda e: self._wheel_on())
        self.bind("<Leave>", lambda e: self._wheel_off())
        app.register_paintable(self)
        self.repaint(app.palette())

    def _region(self, _e=None):
        bbox = self.canvas.bbox("all")
        if bbox:
            self.canvas.configure(scrollregion=bbox)
        if self._fit_height:
            self.canvas.configure(height=min(self.inner.winfo_reqheight(), self._fit_height))

    def _scroll(self, first, last):
        self.bar.set(first, last)

    def _wheel(self, e):
        if not self.winfo_exists() or not self.winfo_ismapped() or not getattr(self, "_wheel_active", False):
            return
        if getattr(e, "state", 0) & 0x4:
            return
        target = getattr(e, "widget", None)
        if isinstance(target, (tk.Text, ttk.Treeview, tk.Listbox, ttk.Combobox)):
            return
        d = -1 if getattr(e, "num", 0) == 4 or e.delta > 0 else 1
        self.canvas.yview_scroll(d, "units")

    def _wheel_on(self):
        self._wheel_active = True
        if not getattr(self, "_wheel_bound", False):
            self._wheel_bound = True
            self.winfo_toplevel().bind("<MouseWheel>", self._wheel, add="+")
            self.winfo_toplevel().bind("<Button-4>", self._wheel, add="+")
            self.winfo_toplevel().bind("<Button-5>", self._wheel, add="+")

    def _wheel_off(self):
        self._wheel_active = False

    def repaint(self, p):
        self.canvas.configure(bg=p["surface"])


def _format_section_title(raw: str) -> str:
    text = str(raw or "").replace(".", " · ").replace("_", " ").strip()
    if not text:
        return ""
    if text.isupper() and len(text) > 4:
        return text[0] + text[1:].lower()
    return text[0].upper() + text[1:]


class CollapsibleSection(ttk.Frame):
    def __init__(self, app, parent, title: str, expanded: bool = True):
        super().__init__(parent)
        self.app = app
        self._title = _format_section_title(title)
        self._expanded = bool(expanded)

        self.header = ttk.Frame(self, cursor="hand2")
        self.header.pack(fill="x", pady=(6, 2))
        self._glyph = ttk.Label(self.header, text="▾" if self._expanded else "▸",
                                style="Muted.TLabel", cursor="hand2")
        self._glyph.pack(side="left", padx=(0, 4))
        self._label = ttk.Label(self.header, text=self._title,
                                style="Muted.TLabel", cursor="hand2")
        self._label.pack(side="left", padx=(0, 8))
        self._line = ttk.Separator(self.header, orient="horizontal")
        self._line.pack(side="left", fill="x", expand=True)

        for widget in (self.header, self._glyph, self._label, self._line):
            widget.bind("<Button-1>", lambda _e: self.toggle())

        self.body = ttk.Frame(self)
        if self._expanded:
            self.body.pack(fill="x", expand=False, pady=(2, 4))

    @property
    def expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, value: bool):
        want = bool(value)
        if want == self._expanded:
            return
        self._expanded = want
        self._glyph.configure(text="▾" if want else "▸")
        if want:
            self.body.pack(fill="x", expand=False, pady=(2, 4))
        else:
            self.body.pack_forget()
        self._notify_scrollbox()

    def toggle(self):
        self.set_expanded(not self._expanded)

    def _notify_scrollbox(self):
        cur = self.master
        while cur is not None:
            if isinstance(cur, ScrollBox):
                try:
                    cur.update_idletasks()
                    cur._region()
                except tk.TclError:
                    pass
                break
            cur = getattr(cur, "master", None)


class WrapFrame(ttk.Frame):
    """Flow-layout container: lays out children left-to-right and wraps onto new rows when narrow."""

    def __init__(self, parent, padx=4, pady=3, align="left", **kw):
        super().__init__(parent, **kw)
        self._padx = padx
        self._pady = pady
        self._align = align
        self._job = None
        self._last_sig = None
        self.bind("<Configure>", self._schedule, add="+")
        self.bind("<Map>", self._schedule, add="+")
        self.after(40, self._schedule)

    def relayout(self):
        self._last_sig = None
        self._schedule()

    def _schedule(self, _event=None):
        if self._job is not None:
            return
        try:
            self._job = self.after_idle(self._layout)
        except tk.TclError:
            self._job = None

    def _layout(self):
        self._job = None
        try:
            if not self.winfo_exists():
                return
        except tk.TclError:
            return
        children = [w for w in self.winfo_children()
                    if w.winfo_exists() and not getattr(w, "_wrap_hidden", False)]
        if not children:
            if self._last_sig != ("empty",):
                self._last_sig = ("empty",)
                self.pack_propagate(False)
                self.configure(height=1)
            return
        avail = self.winfo_width()
        if avail <= 1:
            parent_w = self.master.winfo_width() if self.master and self.master.winfo_exists() else 0
            avail = max(200, parent_w - 32) if parent_w > 60 else 900
        items = []
        for child in children:
            mgr = child.winfo_manager()
            if mgr == "pack":
                child.pack_forget()
            elif mgr == "grid":
                child.grid_forget()
            cw = max(1, child.winfo_reqwidth())
            ch = max(1, child.winfo_reqheight())
            items.append((child, cw, ch))
        sig = (avail, tuple((id(c), cw, ch) for c, cw, ch in items))
        if sig == self._last_sig:
            return
        self._last_sig = sig
        rows, cur_row, x, row_h = [], [], 0, 0
        px, py = self._padx, self._pady
        for child, cw, ch in items:
            step = (px if cur_row else 0) + cw
            if cur_row and x + step > avail:
                rows.append((cur_row, x, row_h))
                cur_row, x, row_h = [], 0, 0
                step = cw
            cur_row.append((child, cw, ch))
            x += step
            row_h = max(row_h, ch)
        if cur_row:
            rows.append((cur_row, x, row_h))
        y = 0
        for r_items, row_w, rh in rows:
            rx = max(0, avail - row_w) if self._align == "right" else 0
            for child, cw, ch in r_items:
                child.place(x=rx, y=y + (rh - ch) // 2, width=cw, height=ch)
                rx += cw + px
            y += rh + py
        total_h = max(1, y - py if rows else 1)
        self.pack_propagate(False)
        if int(self.cget("height") or 0) != total_h:
            self.configure(height=total_h)


class Page(ttk.Frame):
    """Header (title, subtitle, wrapping actions) + body — the skeleton every screen shares
    so the suite has one face. Subclasses pack content into self.body."""

    def __init__(self, app, parent, title, subtitle=""):
        super().__init__(parent)
        self.app = app
        head = ttk.Frame(self)
        head.pack(fill="x", padx=16, pady=(10, 4))
        top_row = ttk.Frame(head)
        top_row.pack(fill="x")
        self.title_lbl = ttk.Label(top_row, text=title, style="Title.TLabel")
        self.title_lbl.pack(side="left", anchor="w")
        self.server_tag = ttk.Label(top_row, text="", style="Faint.TLabel")
        self.server_tag.pack(side="right", anchor="e")
        self.subtitle = ttk.Label(head, text=subtitle, style="Subtitle.TLabel")
        self.subtitle.pack(anchor="w", fill="x")
        self.actions = WrapFrame(head, padx=4, pady=3, align="left")
        self.actions.pack(fill="x", pady=(4, 0))
        self.body = ttk.Frame(self)
        self.body.pack(fill="both", expand=True, padx=16, pady=(4, 10))

    def hide_header(self):
        for child in self.winfo_children()[:1]:
            child.pack_forget()

    def set_subtitle(self, text):
        self.subtitle.configure(text=text)

    def set_server(self, name):
        self.server_tag.configure(text=f"server: {name}")


def fit_dialog(window, width=None, height=None, margin=18):
    """Size a Toplevel to its content (accepting pixels or 0..1 screen ratios), clamped cleanly
    to the display so dialogs remain usable at 1024x768 as well as 1440x900+."""
    window.update_idletasks()
    screen_w, screen_h = window.winfo_screenwidth(), window.winfo_screenheight()
    if isinstance(width, float) and 0.0 < width <= 1.0:
        width = int(screen_w * width)
    if isinstance(height, float) and 0.0 < height <= 1.0:
        height = int(screen_h * height)
    max_w = max(320, min(screen_w - 32, int(screen_w * 0.92)))
    max_h = max(240, min(screen_h - 60, int(screen_h * 0.88)))
    wanted_w = max(int(width or 0), window.winfo_reqwidth() + margin)
    wanted_h = max(int(height or 0), window.winfo_reqheight() + margin)
    wanted_w = min(wanted_w, max_w)
    wanted_h = min(wanted_h, max_h)
    parent = getattr(window, "master", None)
    try:
        if parent is not None and parent.winfo_exists() and parent.winfo_width() > 1:
            x = parent.winfo_rootx() + max(0, (parent.winfo_width() - wanted_w) // 2)
            y = parent.winfo_rooty() + max(0, (parent.winfo_height() - wanted_h) // 2)
        else:
            x = max(0, (screen_w - wanted_w) // 2)
            y = max(0, (screen_h - wanted_h) // 2)
    except tk.TclError:
        x = y = 20
    window.geometry(f"{wanted_w}x{wanted_h}+{max(0, x)}+{max(0, y)}")
    window.minsize(min(wanted_w, max_w, 420), min(wanted_h, max_h, 280))
    return wanted_w, wanted_h


def tip(widget, text):
    """Attach the existing tooltip to a widget on hover."""
    widget.bind("<Enter>", lambda e: tooltip(text, e.x_root, e.y_root), add="+")
    widget.bind("<Leave>", lambda e: dismiss(), add="+")


def placeholder(entry, text):
    """ttk.Entry has no placeholder; emulate it (restored on focus-out when left empty)."""
    entry._ph = text
    entry.insert(0, text)
    entry.configure(foreground="#808080")

    def focus_in(_):
        if entry.get() == entry._ph:
            entry.delete(0, "end")
            entry.configure(foreground="")

    def focus_out(_):
        if not entry.get().strip():
            entry.delete(0, "end")
            entry.insert(0, entry._ph)
            entry.configure(foreground="#808080")
    entry.bind("<FocusIn>", focus_in, add="+")
    entry.bind("<FocusOut>", focus_out, add="+")


def _fmt_prop_value(key: str, val) -> str:
    if val is None:
        return "—"
    if isinstance(val, bool):
        return "Yes" if val else "No"
    lk = str(key).lower()
    if isinstance(val, int) and any(tok in lk for tok in ("size", "bytes")) and not lk.endswith("_count") and val >= 0:
        n = float(val)
        for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
            if n < 1024.0 or unit == "TiB":
                return f"{val:,} B" if unit == "B" else f"{n:.2f} {unit} ({val:,} B)"
            n /= 1024.0
    if isinstance(val, float):
        return f"{val:.6g}"
    if isinstance(val, (list, tuple)):
        if not val:
            return "—"
        if all(not isinstance(x, (dict, list)) for x in val):
            return ", ".join(str(x) for x in val)
        return f"{len(val)} item(s)"
    return str(val)


def _render_properties_dict(app, holder, data: dict, empty="(empty)"):
    """Classic OS-style tabbed Properties sheet for structured dict payloads."""
    scalars = []
    sections = []
    for k, v in data.items():
        if isinstance(v, dict) and v:
            sections.append((str(k), v))
        elif isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            sections.append((str(k), v))
        else:
            scalars.append((str(k), v))

    nb = ttk.Notebook(holder)
    nb.pack(fill="both", expand=True)

    general = ttk.Frame(nb, padding=8)
    nb.add(general, text="General")

    # Classic summary header (name/id/type/path when present)
    head_keys = ("name", "id", "kind", "type", "status", "path", "folder")
    summary_pairs = [(k, data[k]) for k in head_keys if k in data and data[k] not in (None, "")]
    if summary_pairs:
        card = ttk.Frame(general)
        card.pack(fill="x", pady=(0, 6))
        title_txt = str(summary_pairs[0][1])
        ttk.Label(card, text=title_txt, style="Head.TLabel").pack(anchor="w")
        sub_bits = [f"{k}: {_fmt_prop_value(k, v)}" for k, v in summary_pairs[1:4]]
        if sub_bits:
            ttk.Label(card, text="  ·  ".join(sub_bits), style="Muted.TLabel").pack(anchor="w", pady=(1, 0))
        ttk.Separator(general, orient="horizontal").pack(fill="x", pady=(0, 6))

    prop_rows = [{"property": k, "value": _fmt_prop_value(k, v)} for k, v in scalars]
    t = TableList(app, general, on_menu=_table_menu, height=min(18, max(6, len(prop_rows) + 1)))
    t.headings(["property", "value"])
    t.fill(prop_rows, empty)
    t.pack(fill="both", expand=True)

    for sec_name, sec_val in sections:
        tab = ttk.Frame(nb, padding=6)
        nb.add(tab, text=sec_name.replace("_", " ").capitalize())
        if isinstance(sec_val, dict):
            srows = [{"property": str(sk), "value": _fmt_prop_value(str(sk), sv)
                      if not isinstance(sv, (dict, list)) else _dump(sv)}
                     for sk, sv in sec_val.items()]
            st = TableList(app, tab, on_menu=_table_menu)
            st.headings(["property", "value"])
            st.fill(srows, empty)
            st.pack(fill="both", expand=True)
        else:
            cols = []
            for item in sec_val:
                for ck in item.keys():
                    if ck not in cols:
                        cols.append(ck)
            st = TableList(app, tab, on_menu=_table_menu)
            st.headings(cols)
            st.fill(sec_val, empty)
            st.pack(fill="both", expand=True)

    raw_tab = ttk.Frame(nb, padding=4)
    nb.add(raw_tab, text="Raw JSON")
    c = Console(app, raw_tab)
    c.put(_dump(data))
    c.pack(fill="both", expand=True)
    return nb


def show_payload(app, parent, payload, empty="(empty)"):
    """Render a server answer: Table -> TableList, dict -> OS Properties sheet, str -> Console."""
    for w in parent.winfo_children():
        w.destroy()
    holder = ttk.Frame(parent)
    holder.pack(fill="both", expand=True)
    if isinstance(payload, dict) and payload.get("__table__"):
        t = TableList(app, holder, on_menu=_table_menu)
        t.headings(payload["columns"])
        t.fill(payload["rows"], empty)
        t.pack(fill="both", expand=True)
        return t
    if isinstance(payload, list) and payload and isinstance(payload[0], dict):
        t = TableList(app, holder, on_menu=_table_menu)
        t.headings(list(payload[0]))
        t.fill(payload, empty)
        t.pack(fill="both", expand=True)
        return t
    if isinstance(payload, dict) and payload:
        return _render_properties_dict(app, holder, payload, empty=empty)
    c = Console(app, holder)
    text = payload if isinstance(payload, str) else _dump(payload)
    c.put(text.strip() or empty)
    c.pack(fill="both", expand=True)
    return c


def _table_menu(m, row):
    if not row:
        return
    def copy_all():
        top = m.winfo_toplevel()
        top.clipboard_clear()
        top.clipboard_append(chr(10).join(str(r) for r in row.values()))
    m.add_command(label="Copy row", command=copy_all)


def _dump(obj):
    import json
    return json.dumps(obj, indent=1, default=str) if not isinstance(obj, str) else obj


class CollapsibleTreeTable(ttk.Frame):
    """Generic collapsible key/value tree-table with live filter and expand/collapse controls."""

    def __init__(self, app, parent, columns=("Key", "Value"), height=18, empty="(empty)"):
        super().__init__(parent)
        self.app = app
        self._empty = empty
        self._nodes = []
        self._open_depth = 1
        self._meta = {}

        top = ttk.Frame(self)
        top.pack(fill="x", pady=(0, 6))
        ttk.Label(top, text="Filter:", style="Muted.TLabel").pack(side="left")
        self._filter_var = tk.StringVar()
        ent = ttk.Entry(top, textvariable=self._filter_var)
        ent.pack(side="left", fill="x", expand=True, padx=(4, 6))
        self._filter_var.trace_add("write", lambda *_: self._render())
        ttk.Button(top, text="Expand all", style="Ghost.TButton",
                   command=lambda: self._set_all_open(True)).pack(side="left", padx=(0, 4))
        ttk.Button(top, text="Collapse all", style="Ghost.TButton",
                   command=lambda: self._set_all_open(False)).pack(side="left")

        box = ttk.Frame(self)
        box.pack(fill="both", expand=True)
        key_col = columns[0] if columns else "Key"
        val_col = columns[1] if len(columns) > 1 else "Value"
        self.tree = ttk.Treeview(box, columns=("value",), show="tree headings",
                                 selectmode="browse", height=height)
        self.tree.heading("#0", text=key_col, anchor="w")
        self.tree.heading("value", text=val_col, anchor="w")
        self.tree.column("#0", width=260, minwidth=140, anchor="w", stretch=False)
        self.tree.column("value", width=360, minwidth=140, anchor="w", stretch=True)
        ybar = ttk.Scrollbar(box, orient="vertical", command=self.tree.yview)
        xbar = ttk.Scrollbar(box, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
        ybar.pack(side="right", fill="y")
        xbar.pack(side="bottom", fill="x")
        self.tree.pack(side="left", fill="both", expand=True)
        self.tree.bind("<Button-3>", self._menu)

    def set_nodes(self, nodes, open_depth=1, empty=None):
        self._nodes = list(nodes or [])
        self._open_depth = int(open_depth)
        if empty is not None:
            self._empty = empty
        self._render()

    def show(self, payload):
        if isinstance(payload, list):
            self.set_nodes(payload)
        elif isinstance(payload, dict) and "nodes" in payload:
            self.set_nodes(payload.get("nodes") or [], open_depth=payload.get("open_depth", 1))

    def _matches(self, node, needle: str) -> bool:
        if needle in str(node.get("key", "")).lower() or needle in str(node.get("value", "")).lower():
            return True
        return any(self._matches(ch, needle) for ch in (node.get("children") or ()))

    def _insert_nodes(self, parent_iid, nodes, depth, needle: str):
        for node in nodes:
            if needle and not self._matches(node, needle):
                continue
            children = node.get("children") or []
            is_open = bool(needle) or (depth < self._open_depth)
            iid = self.tree.insert(
                parent_iid, "end",
                text=str(node.get("key", "")),
                values=(str(node.get("value", "")),),
                open=is_open and bool(children),
            )
            self._meta[iid] = (str(node.get("key", "")), str(node.get("value", "")))
            if children:
                self._insert_nodes(iid, children, depth + 1, needle)

    def _render(self):
        self._meta.clear()
        self.tree.delete(*self.tree.get_children())
        needle = self._filter_var.get().strip().lower()
        self._insert_nodes("", self._nodes, 0, needle)
        if not self.tree.get_children():
            self.tree.insert("", "end", text=self._empty, values=("",))

    def _set_all_open(self, opened: bool):
        def walk(items):
            for iid in items:
                kids = self.tree.get_children(iid)
                if kids:
                    self.tree.item(iid, open=opened)
                    walk(kids)
        walk(self.tree.get_children(""))

    def _menu(self, event):
        iid = self.tree.identify_row(event.y)
        if not iid or iid not in self._meta:
            return
        self.tree.selection_set(iid)
        key, val = self._meta[iid]
        m = tk.Menu(self, tearoff=0, **theme.menu_colors(self.app.palette()))
        m.add_command(label="Copy value", command=lambda: self._copy(val))
        m.add_command(label="Copy key = value", command=lambda: self._copy(f"{key} = {val}"))
        popup(m, event.x_root, event.y_root)

    def _copy(self, text):
        try:
            top = self.winfo_toplevel()
            top.clipboard_clear()
            top.clipboard_append(text)
            if hasattr(self.app, "toast"):
                self.app.toast("copied to clipboard")
        except tk.TclError:
            pass


# matformer/interface/gui/forms.py
"""Schema -> working form. The single place that draws fields: the plugin dock, the task page
(whose schema the server generates from the task's own dataclass via `task.fields`) and any future
editor all speak this one field language.

Kinds: text, int, bigint, float, sci, bool, choice, radio, json, path.
A field spec: {name, label?, kind/type, default?, doc?, options?, hint?, root?, exts?, toggle?, on?}
"""
import json
import tkinter as tk
from tkinter import ttk


def _set_entry(w, v):
    w.delete(0, "end")
    w.insert(0, "" if v is None else str(v))


def _option_items(f):
    """Options as (value, label, doc): a bare list, or dicts with value/label/doc."""
    out = []
    for option in f.get("options") or []:
        if isinstance(option, dict):
            out.append((option.get("value"), option.get("label", str(option.get("value"))),
                        option.get("doc", "")))
        else:
            out.append((option, str(option), ""))
    return out


def _text(app, parent, f):
    w = ttk.Entry(parent)
    if f.get("hint"):
        placeholder(w, f["hint"])

    def _get():
        val = w.get()
        return "" if val == getattr(w, "_ph", None) else val

    return w, _get, lambda v: _set_entry(w, v)


def _fmt_float_display(name: str, v):
    if isinstance(v, float) and not isinstance(v, bool):
        if name in ("lr", "min_lr", "weight_decay", "rms_norm_eps", "eps", "qk_norm_eps") or (0 < abs(v) < 1e-2):
            s = f"{v:.4e}"
            mant, exp = s.split("e")
            mant = mant.rstrip("0").rstrip(".")
            return f"{mant}e{int(exp)}"
        return f"{v:g}"
    return v


def _num(app, parent, f, integer=True):
    fname = f.get("name", "").rsplit(".", 1)[-1]
    allow_blank = bool(f.get("optional")) or f.get("default") in (None, "")
    if not integer and fname in ("lr", "min_lr", "weight_decay", "rms_norm_eps", "eps", "qk_norm_eps"):
        w, _, put = _text(app, parent, f)
        return w, (lambda: float(w.get()) if w.get().strip() else None), \
            lambda v: put("" if v in (None, "") else _fmt_float_display(fname, v))
    w = ttk.Spinbox(parent, from_=f.get("min", -10 ** 12), to=f.get("max", 10 ** 12),
                    increment=f.get("step", 1 if integer else 0.1))

    def _get():
        raw = w.get().strip()
        if not raw:
            return None if allow_blank else (0 if integer else 0.0)
        return int(float(raw)) if integer else float(raw)

    def _put(v):
        if v in (None, ""):
            _set_entry(w, "")
        else:
            _set_entry(w, _fmt_float_display(fname, v) if not integer else v)

    return w, _get, _put


def _sci(app, parent, f):                                      # learning rates: 3e-4
    w, _, put = _text(app, parent, f)
    allow_blank = bool(f.get("optional")) or f.get("default") in (None, "")
    return w, (lambda: float(w.get().strip()) if w.get().strip() else (None if allow_blank else 0.0)), \
        lambda v: put("" if v in (None, "") else _fmt_float_display("lr", v))


def _bool(app, parent, f):
    v = tk.BooleanVar()
    w = ttk.Checkbutton(parent, variable=v)
    return w, v.get, lambda x: v.set(bool(x))


def _choice(app, parent, f):
    items = _option_items(f)
    labels = [label for _v, label, _d in items]
    vals = labels or list(f.get("options", []))
    use_search = bool(f.get("searchable")) or len(vals) > 8
    if use_search:
        w = SearchableCombobox(parent, values=vals)
    else:
        state = "normal" if (f.get("editable") or not vals) else "readonly"
        w = ttk.Combobox(parent, values=vals, state=state)
    lookup = {label: value for value, label, _d in items}
    return w, (lambda: lookup.get(w.get(), w.get())), \
        lambda v: w.set(next((label for value, label, _d in items if value == v), "" if v is None else str(v)))


def _radio(app, parent, f):
    items = _option_items(f)
    var = tk.StringVar()
    lookup = {}
    has_docs = any(doc for _v, _l, doc in items)
    w = ttk.Frame(parent) if has_docs else WrapFrame(parent, padx=10, pady=2)
    for value, label, doc in items:
        lookup[label] = value
        if has_docs:
            row = ttk.Frame(w)
            row.pack(fill="x", anchor="w", pady=1)
            ttk.Radiobutton(row, text=label, value=label, variable=var).pack(side="left")
            if doc:
                ttk.Label(row, text=f"  {doc}", style="Muted.TLabel").pack(side="left")
        else:
            ttk.Radiobutton(w, text=label, value=label, variable=var)
    return w, (lambda: lookup.get(var.get(), var.get())), \
        lambda v: var.set(next((label for value, label, _d in items if value == v), str(v)))


def _multi(app, parent, f):
    w = WrapFrame(parent, padx=10, pady=2)
    pairs = []
    for value, label, _doc in _option_items(f):
        var = tk.BooleanVar()
        ttk.Checkbutton(w, text=label, variable=var)
        pairs.append((value, var))
    return w, (lambda: [value for value, var in pairs if var.get()]), \
        lambda values: [var.set(value in (values or [])) for value, var in pairs]


def _json(app, parent, f):                                     # lists/dicts/tuples, edited as JSON
    w, get, put = _text(app, parent, f)
    return w, (lambda: json.loads(get()) if get().strip() else None), \
        lambda v: put(json.dumps(v) if isinstance(v, (list, dict, tuple)) else v)


def _path(app, parent, f):
    holder = ttk.Frame(parent)
    w, get, put = _text(app, holder, f)
    w.pack(side="left", fill="x", expand=True)

    def pick():
        p = app.browse(f.get("root") or "", f.get("exts", ()))
        if p:
            put(p)
    ttk.Button(holder, text="...", width=3, command=pick).pack(side="left", padx=(4, 0))
    return holder, get, put


def _paths(app, parent, f):
    holder = ttk.Frame(parent)
    box = tk.Listbox(holder, height=f.get("rows", 4), font=("TkFixedFont", 9), activestyle="none")
    box.pack(side="left", fill="both", expand=True)
    app.register_paintable(box)

    def add():
        path = app.browse(f.get("root") or "", f.get("exts", ()))
        if path:
            box.insert("end", path)

    def remove():
        for index in reversed(box.curselection()):
            box.delete(index)
    side = ttk.Frame(holder)
    side.pack(side="left", padx=(4, 0))
    ttk.Button(side, text="Add…", width=7, command=add).pack(fill="x")
    ttk.Button(side, text="Remove", width=7, style="Ghost.TButton",
               command=remove).pack(fill="x")
    return holder, (lambda: list(box.get(0, "end"))), \
        lambda values: (box.delete(0, "end"), [box.insert("end", str(v)) for v in (values or [])])


def _mapping(app, parent, f):
    w = ttk.Frame(parent)
    w.columnconfigure(1, weight=1)
    keys = f.get("options") or list((f.get("default") or {}).keys())
    entries = []
    for index, key in enumerate(keys):
        ttk.Label(w, text=str(key)).grid(row=index, column=0, sticky="w", padx=(0, 8))
        var = tk.StringVar(value=str((f.get("default") or {}).get(key, "")))
        ttk.Entry(w, textvariable=var).grid(row=index, column=1, sticky="ew")
        entries.append((key, var))
    return w, (lambda: {key: var.get() for key, var in entries}), \
        lambda values: [var.set(str((values or {}).get(key, ""))) for key, var in entries]


def _tasks(app, parent, f):
    """Rows of the columns the field declares: a list editor, not a bespoke dialog."""
    columns = f.get("columns") or [
        {"name": "type", "label": "Task"}, {"name": "name", "label": "Name"},
        {"name": "data", "kind": "path", "label": "Data"}]
    holder = ttk.Frame(parent)
    hdr = ttk.Frame(holder)
    hdr.pack(fill="x", pady=(0, 2))
    for column in columns:
        lbl = ttk.Label(hdr, text=column.get("label", column["name"]).capitalize(),
                        style="Muted.TLabel", width=column.get("width", 14))
        lbl.pack(side="left", padx=2, fill="x" if column.get("kind") == "path" else "none",
                 expand=(column.get("kind") == "path"))
    ttk.Label(hdr, text="", width=3).pack(side="right")
    rows = []

    def add(initial=None):
        initial = initial or {}
        frame = ttk.Frame(holder)
        frame.pack(fill="x", pady=1)
        ttk.Button(frame, text="✕", width=2, style="Ghost.TButton",
                   command=lambda fr=frame: drop(fr)).pack(side="right")
        getters = {}
        for column in columns:
            name = column["name"]
            kind = column.get("kind", "text")
            if kind == "choice":
                items = _option_items(column)
                var = tk.StringVar(value=str(initial.get(name, column.get("default", ""))))
                box = ttk.Combobox(frame, values=[label for _v, label, _d in items],
                                   state="readonly", width=column.get("width", 14),
                                   textvariable=var)
                box.pack(side="left", padx=2)
                lookup = {label: value for value, label, _d in items}
                getters[name] = lambda v=var, t=lookup: t.get(v.get(), v.get())
            elif kind == "path":
                var = tk.StringVar(value=str(initial.get(name, column.get("default", "")) or ""))
                inner = ttk.Frame(frame)
                inner.pack(side="left", fill="x", expand=True, padx=2)
                entry = ttk.Entry(inner, textvariable=var)
                entry.pack(side="left", fill="x", expand=True)
                ttk.Button(inner, text="...", width=3,
                           command=lambda v=var: _pick_into(app, v)).pack(side="left")
                getters[name] = var.get
            else:
                var = tk.StringVar(value=str(initial.get(name, column.get("default", "")) or ""))
                ttk.Entry(frame, textvariable=var, width=column.get("width", 12)
                          ).pack(side="left", padx=2)
                getters[name] = var.get
        rows.append((frame, getters))

    def drop(frame):
        for index, (one, _get) in enumerate(rows):
            if one is frame:
                rows.pop(index)
                break
        frame.destroy()

    def values():
        out = []
        for _frame, getters in rows:
            row = {name: get() for name, get in getters.items()}
            if any(str(v or "").strip() for v in row.values()):
                out.append(row)
        return out

    def replace_rows(rows_in):
        for frame, _ in list(rows):
            frame.destroy()
        rows.clear()
        for row in (rows_in or []):
            add(row if isinstance(row, dict) else {"type": row})

    ttk.Button(holder, text="Add row", style="Ghost.TButton",
               command=lambda: add({})).pack(anchor="w", pady=(3, 0))
    for initial in f.get("default") or [{}]:
        add(initial if isinstance(initial, dict) else {"type": initial})
    return holder, values, replace_rows


def _pick_into(app, var):
    path = app.browse()
    if path:
        var.set(path)


def _textarea(app, parent, f):
    holder = ttk.Frame(parent)
    w = tk.Text(holder, height=f.get("rows", 6), wrap=f.get("wrap", "word"),
                font=("TkFixedFont", 9), padx=6, pady=4)
    bar = ttk.Scrollbar(holder, command=w.yview)
    w.configure(yscrollcommand=bar.set)
    bar.pack(side="right", fill="y")
    w.pack(side="left", fill="both", expand=True)
    app.register_paintable(w)
    theme.text_colors(w, app.palette())
    bind_text_menu(app, w, editable=True)
    return holder, (lambda: w.get("1.0", "end-1c")), \
        lambda v: (w.delete("1.0", "end"), w.insert("1.0", "" if v is None else str(v)))


class DualList(ttk.Frame):
    """Generic two-pane shuttle selector (Available <-> Selected) with live glob/substring filter
    and optional Collapse/Expand template grouping (CheckpointHolder.collapse_template)."""

    def __init__(self, app, parent, *, available=None, selected=None, height=8,
                 left_title="Available", right_title="Selected", on_change=None):
        super().__init__(parent)
        self.app, self.on_change = app, on_change
        self._all = []
        self._selected = []
        self._collapsed = False
        self._right_title = right_title
        self.columnconfigure(0, weight=1)
        self.columnconfigure(2, weight=1)
        self.rowconfigure(2, weight=1)

        # Left header + Collapse/Expand toggle + live filter
        left_hdr = ttk.Frame(self)
        left_hdr.grid(row=0, column=0, sticky="ew")
        ttk.Label(left_hdr, text=left_title, style="Head.TLabel").pack(side="left")
        self._collapse_btn = ttk.Button(left_hdr, text="Collapse", width=9, style="Ghost.TButton",
                                        command=self._toggle_collapse)
        self._collapse_btn.pack(side="right")
        self._right_lbl = ttk.Label(self, text=f"{right_title} (0)", style="Head.TLabel")
        self._right_lbl.grid(row=0, column=2, sticky="w")

        self._filter = ttk.Entry(self)
        self._filter.grid(row=1, column=0, sticky="ew", pady=(2, 4))
        placeholder(self._filter, "filter (substring or *glob*)…")
        self._filter.bind("<KeyRelease>", lambda _e: self._paint_left())

        # Left listbox + scrollbar
        left_wrap = ttk.Frame(self)
        left_wrap.grid(row=2, column=0, sticky="nsew")
        self.left = tk.Listbox(left_wrap, height=height, selectmode=tk.EXTENDED,
                               exportselection=False, font=("TkFixedFont", 9), activestyle="none")
        lbar = ttk.Scrollbar(left_wrap, command=self.left.yview)
        self.left.configure(yscrollcommand=lbar.set)
        lbar.pack(side="right", fill="y")
        self.left.pack(side="left", fill="both", expand=True)
        self.left.bind("<Double-1>", lambda _e: self._add_selected())

        # Center shuttle buttons
        mid = ttk.Frame(self)
        mid.grid(row=2, column=1, padx=6, sticky="ns")
        for text, cmd, tip_text in (
                (">", self._add_selected, "Add selected"),
                (">>", self._add_filtered, "Add all matching filter"),
                ("<", self._remove_selected, "Remove selected"),
                ("<<", self._clear_selected, "Clear all")):
            btn = ttk.Button(mid, text=text, width=4, style="Ghost.TButton", command=cmd)
            btn.pack(pady=2)
            tip(btn, tip_text)

        # Right listbox + scrollbar
        right_wrap = ttk.Frame(self)
        right_wrap.grid(row=2, column=2, sticky="nsew")
        self.right = tk.Listbox(right_wrap, height=height, selectmode=tk.EXTENDED,
                                exportselection=False, font=("TkFixedFont", 9), activestyle="none")
        rbar = ttk.Scrollbar(right_wrap, command=self.right.yview)
        self.right.configure(yscrollcommand=rbar.set)
        rbar.pack(side="right", fill="y")
        self.right.pack(side="left", fill="both", expand=True)
        self.right.bind("<Double-1>", lambda _e: self._remove_selected())

        app.register_paintable(self)
        self.repaint(app.palette())
        self.repaint(app.palette())
        if available:
            self.set_available(available)
        if selected:
            self.set_selected(selected)

    def _query(self):
        raw = self._filter.get().strip()
        return "" if raw == getattr(self._filter, "_ph", None) else raw

    def _toggle_collapse(self):
        self._collapsed = not self._collapsed
        self._collapse_btn.configure(text="Expand" if self._collapsed else "Collapse")
        self._paint_left()

    def _filtered_left(self):
        selected_set = set(self._selected)
        source = self._all
        if self._collapsed and source:
            from matformer.interface.gui.core.app import collapse_items
            source = collapse_items(source)
        pool = [item for item in source if item not in selected_set]
        query = self._query()
        if not query:
            return pool
        if any(ch in query for ch in "*?["):
            import fnmatch
            return [item for item in pool if fnmatch.fnmatchcase(item.lower(), query.lower())]
        low = query.lower()
        return [item for item in pool if low in item.lower()]

    def _paint_left(self):
        self.left.delete(0, "end")
        for item in self._filtered_left():
            self.left.insert("end", item)

    def _paint_right(self):
        self.right.delete(0, "end")
        for item in self._selected:
            self.right.insert("end", item)
        self._right_lbl.configure(text=f"{self._right_title} ({len(self._selected)})")

    def _changed(self):
        self._paint_left()
        self._paint_right()
        if self.on_change is not None:
            self.on_change()

    def _add_selected(self):
        picked = [self.left.get(i) for i in self.left.curselection()]
        if not picked:
            return
        seen = set(self._selected)
        for item in picked:
            if item not in seen:
                self._selected.append(item)
                seen.add(item)
        self._changed()

    def _add_filtered(self):
        seen = set(self._selected)
        added = False
        for item in self._filtered_left():
            if item not in seen:
                self._selected.append(item)
                seen.add(item)
                added = True
        if added:
            self._changed()

    def _remove_selected(self):
        drop = {self.right.get(i) for i in self.right.curselection()}
        if not drop:
            return
        self._selected = [item for item in self._selected if item not in drop]
        self._changed()

    def _clear_selected(self):
        if not self._selected:
            return
        self._selected = []
        self._changed()

    def set_available(self, items):
        self._all = list(dict.fromkeys(str(one) for one in (items or [])))
        self._paint_left()
        self._paint_right()

    def get_selected(self) -> list:
        return list(self._selected)

    def set_selected(self, items):
        if isinstance(items, str):
            items = [one.strip() for one in items.split(",") if one.strip()]
        self._selected = list(dict.fromkeys(str(one) for one in (items or [])))
        self._paint_left()
        self._paint_right()

    def repaint(self, p):
        for box in (self.left, self.right):
            box.configure(bg=p["surface"], fg=p["text"],
                          selectbackground=p["accent_soft"], selectforeground=p["text"],
                          highlightthickness=1, highlightbackground=p["border"], bd=0)


def _slider_field(app, parent, f):
    holder = ttk.Frame(parent)
    lo = float(f.get("min", 0))
    hi = float(f.get("max", 100))
    step = float(f.get("step", 1))
    is_int = step.is_integer() and lo.is_integer() and hi.is_integer()
    readout = ttk.Label(holder, width=6, anchor="e")

    def _snap(val):
        raw = float(val)
        if step > 0:
            raw = round((raw - lo) / step) * step + lo
        raw = max(lo, min(hi, raw))
        return int(round(raw)) if is_int else round(raw, 4)

    def _on_move(v):
        readout.configure(text=str(_snap(v)))

    scale = ttk.Scale(holder, from_=lo, to=hi, command=_on_move)
    scale.pack(side="left", fill="x", expand=True)
    readout.pack(side="left", padx=(6, 0))
    init = f.get("default", lo)
    scale.set(float(init))
    readout.configure(text=str(_snap(init)))
    return holder, (lambda: _snap(scale.get())), lambda v: (scale.set(float(lo if v in (None, "") else v)), readout.configure(text=str(_snap(lo if v in (None, "") else v))))


def _local_path(app, parent, f, *, is_dir: bool = False):
    from tkinter import filedialog
    holder = ttk.Frame(parent)
    w, get, put = _text(app, holder, f)
    w.pack(side="left", fill="x", expand=True)

    def pick():
        title = f.get("pick_title") or ("Select folder" if is_dir else "Select file")
        init_dir = f.get("initialdir") or ""
        kw = {"parent": parent.winfo_toplevel(), "title": title}
        if init_dir:
            kw["initialdir"] = init_dir
        chosen = filedialog.askdirectory(**kw) if is_dir else filedialog.askopenfilename(**kw)
        if chosen:
            put(chosen)

    ttk.Button(holder, text="Browse…", style="Ghost.TButton", command=pick).pack(side="left", padx=(4, 0))
    return holder, get, put


def _dual_list_field(app, parent, f):
    items = [v for v, _l, _d in _option_items(f)]
    w = DualList(app, parent, available=items, height=f.get("height", 8),
                 left_title=f.get("left_title", "Available"),
                 right_title=f.get("right_title", "Selected"))
    return w, w.get_selected, w.set_selected


KINDS = {"text": _text, "int": lambda a, p, f: _num(a, p, f, True),
         "bigint": lambda a, p, f: _num(a, p, f, True), "float": lambda a, p, f: _num(a, p, f, False),
         "sci": _sci, "bool": _bool, "choice": _choice, "radio": _radio, "slider": _slider_field,
         "json": _json, "path": _path, "paths": _paths,
         "local_file": lambda a, p, f: _local_path(a, p, f, is_dir=False),
         "local_dir": lambda a, p, f: _local_path(a, p, f, is_dir=True),
         "multi": _multi, "mapping": _mapping,
         "tasks": _tasks, "textarea": _textarea, "dual_list": _dual_list_field}


def _set_widget_state(widget, state):
    try:
        widget.configure(state=state)
    except tk.TclError:
        for child in widget.winfo_children():
            _set_widget_state(child, state)


class Form(ttk.Frame):
    """Draws a list of field specs in two columns; values()/load() speak the field names.
    `run(method)` is handed to every command button the spec declares."""

    def __init__(self, app, parent, fields, on_change=None, on_field_change=None,
                 label_minsize=150, on_lookup=None, context=None):
        super().__init__(parent)
        self.app = app
        self.on_change = on_change
        self.on_field_change = on_field_change
        self.on_lookup = on_lookup
        self._context = dict(context or {})
        self._loading = False
        self._last_values = {}
        self.entries, self.widgets, self.r = {}, {}, 0
        self._when_rows = []
        self.columnconfigure(0, minsize=label_minsize)
        self.columnconfigure(2, weight=1)
        for f in fields:
            self._add(f)
        if self._when_rows:
            self._update_visibility()

    def _add(self, f):
        row_widgets = []
        if f.get("section"):
            hdr = ttk.Frame(self)
            hdr.grid(row=self.r, column=0, columnspan=3, sticky="ew", pady=(8, 3))
            ttk.Label(hdr, text=_format_section_title(f["section"]),
                      style="Muted.TLabel").pack(side="left", padx=(0, 8))
            ttk.Separator(hdr, orient="horizontal").pack(side="left", fill="x", expand=True)
            row_widgets.append(hdr)
            self.r += 1
        kind = f.get("kind") or f.get("type")
        if kind not in KINDS:
            kind = "text"                                       # an unknown kind is just text
        has_lookup = bool(f.get("lookup") and self.on_lookup is not None)
        holder = ttk.Frame(self) if (f.get("toggle") or has_lookup) else None
        w, get, put = KINDS[kind](self.app, holder or self, f)
        tog = None
        if holder is not None:
            if f.get("toggle"):                                # unticked = parameter not sent
                tog = tk.BooleanVar(value=bool(f.get("on", False)))
                cb = ttk.Checkbutton(holder, variable=tog)
                _set_widget_state(w, "normal" if tog.get() else "disabled")
                tog.trace_add("write", lambda *_: _set_widget_state(w, "normal" if tog.get() else "disabled"))
                cb.pack(side="left")
            w.pack(side="left", fill="x", expand=True, padx=(4 if f.get("toggle") else 0, 0))
            if has_lookup:
                spec_lk = f["lookup"]
                btn_lbl = spec_lk.get("label") or "Load…"
                ttk.Button(
                    holder, text=btn_lbl, style="Ghost.TButton",
                    command=lambda fn=f["name"], lk=spec_lk: self.on_lookup(fn, lk, self),
                ).pack(side="left", padx=(4, 0))
            outer = holder
        else:
            outer = w
        lbl_text = f.get("label", f["name"].replace("_", " ").capitalize())
        if f.get("required"):
            lbl_text += " *"
        lbl_w = ttk.Label(self, text=lbl_text + ":")
        lbl_w.grid(row=self.r, column=0, sticky="w", padx=(0, 10), pady=2)
        outer.grid(row=self.r, column=1, columnspan=2, sticky="ew", pady=2)
        row_widgets.extend([lbl_w, outer])
        self.r += 1
        if f.get("doc"):
            doc_w = ttk.Label(self, text=f["doc"], style="Muted.TLabel",
                              wraplength=320, justify="left")
            doc_w.grid(row=self.r, column=1, columnspan=2, sticky="w")
            row_widgets.append(doc_w)
            self.r += 1
        if f.get("when"):
            self._when_rows.append((f["when"], row_widgets))
        self.entries[f["name"]] = (get, put, tog)
        self.widgets[f["name"]] = w
        if "default" in f and f["default"] is not None:
            self.load({f["name"]: f["default"]})
        if self.on_change is not None or self.on_field_change is not None or self._when_rows or f.get("when"):
            self._wire(outer, f["name"])

    def _update_visibility(self):
        from matformer.interface.gui.core import expr
        vals = self.values()
        ctx = {**self._context, "data": vals, "value": vals, "answers": vals}
        for cond, widgets_list in self._when_rows:
            show = expr.test(cond, ctx)
            for w in widgets_list:
                if show:
                    w.grid()
                else:
                    w.grid_remove()

    def set_field_options(self, name, options):
        """Dynamically populate a Combobox/Entry field's dropdown options in place."""
        w = self.widgets.get(name)
        if isinstance(w, ttk.Combobox):
            vals = [str(o.get("value") if isinstance(o, dict) else o) for o in (options or [])]
            w.configure(values=vals)
            if vals and not w.get().strip():
                w.set(vals[0])
                self._emit_change(name)
        elif w is not None and options:
            entry = self.entries.get(name)
            if entry and not str(entry[0]() or "").strip():
                first = options[0].get("value") if isinstance(options[0], dict) else options[0]
                entry[1](str(first))
                self._emit_change(name)

    def _emit_change(self, name):
        if self._loading:
            return
        if name in self.entries:
            get, _, tog = self.entries[name]
            if tog is not None and not tog.get():
                return
            try:
                value = get()
            except (ValueError, tk.TclError):
                return
            if name in self._last_values and self._last_values[name] == value:
                return
            self._last_values[name] = value
        else:
            value = None
        if self._when_rows:
            self._update_visibility()
        if self.on_change is not None:
            self.on_change()
        if self.on_field_change is not None and name in self.entries:
            self.on_field_change(name, value)

    def _wire(self, widget, name):
        """Notify listeners when a control commits a change (never on spurious FocusOut)."""
        for child in widget.winfo_children():
            self._wire(child, name)
        cb = lambda n=name: self._emit_change(n)
        if isinstance(widget, (ttk.Checkbutton, ttk.Radiobutton)):
            try:
                widget.configure(command=cb)
            except tk.TclError:
                pass
        elif isinstance(widget, ttk.Spinbox):
            try:
                widget.configure(command=cb)
            except tk.TclError:
                pass
            for event in ("<Return>", "<FocusOut>"):
                try:
                    widget.bind(event, lambda _e, fn=cb: fn(), add="+")
                except tk.TclError:
                    pass
        elif isinstance(widget, ttk.Scale):
            try:
                widget.bind("<ButtonRelease-1>", lambda _e, fn=cb: fn(), add="+")
            except tk.TclError:
                pass
        elif isinstance(widget, ttk.Combobox):
            # Only react to real selection or Enter — NOT FocusOut (opening the popdown fires
            # FocusOut on X11, which used to destroy & blink the Combobox before it could open!)
            for event in ("<<ComboboxSelected>>", "<Return>"):
                try:
                    widget.bind(event, lambda _e, fn=cb: fn(), add="+")
                except tk.TclError:
                    pass
        elif isinstance(widget, ttk.Entry):
            for event in ("<Return>", "<FocusOut>"):
                try:
                    widget.bind(event, lambda _e, fn=cb: fn(), add="+")
                except tk.TclError:
                    pass

    def values(self):
        out = {}
        for name, (get, _, tog) in self.entries.items():
            if tog is not None and not tog.get():
                continue
            try:
                value = get()
            except (ValueError, tk.TclError):
                continue
            if value is not None:
                out[name] = value
        return out

    def load(self, d):
        self._loading = True
        try:
            for name, (get, put, tog) in self.entries.items():
                if name in d:
                    try:
                        put(d[name])
                        if tog is not None:
                            tog.set(True)
                        self._last_values[name] = get()
                    except (ValueError, tk.TclError):
                        pass
        finally:
            self._loading = False


class SpecDialog(tk.Toplevel):
    """Edit one dict from a field schema. The schema is data, so a page can describe its own
    editor without a Python class; `on_save(spec)` receives the new dict."""

    def __init__(self, parent, title, fields, spec=None, on_save=None):
        super().__init__(parent)
        self.title(title)
        self.geometry("520x520")
        self.transient(parent)
        self.spec, self.on_save = dict(spec or {}), on_save
        bottom = ttk.Frame(self)
        bottom.pack(side="bottom", fill="x", padx=12, pady=10)
        ttk.Button(bottom, text="Save", style="Accent.TButton",
                   command=self._ok).pack(side="right", padx=4)
        ttk.Button(bottom, text="Cancel", command=self.destroy).pack(side="right")
        scroll = ScrollBox(parent.winfo_toplevel(), self, width=10)
        scroll.pack(fill="both", expand=True, padx=12, pady=12)
        prepared = [dict(field, default=self.spec.get(field["name"], field.get("default")))
                    for field in fields]
        self.form = Form(parent.winfo_toplevel(), scroll.inner, prepared)
        self.form.pack(fill="x")
        self.bind("<Escape>", lambda e: self.destroy())
        fit_dialog(self, 520, 0)

    def _ok(self):
        spec = dict(self.spec)
        spec.update({key: value for key, value in self.form.values().items()
                     if value not in (None, "")})
        if self.on_save:
            self.on_save(spec)
        self.destroy()


class ColumnsDialog(tk.Toplevel):
    """Pick a subset of column names; `on_save(names)` receives the selection, run first."""

    def __init__(self, parent, available, current, on_save=None):
        super().__init__(parent)
        self.title("Columns")
        self.geometry("380x560")
        self.transient(parent)
        self.on_save = on_save
        bottom = ttk.Frame(self)
        bottom.pack(side="bottom", fill="x", padx=10, pady=8)
        ttk.Button(bottom, text="OK", style="Accent.TButton",
                   command=self._ok).pack(side="right", padx=4)
        ttk.Button(bottom, text="Cancel", command=self.destroy).pack(side="right")
        self.vars = {}
        scroll = ScrollBox(parent.winfo_toplevel(), self, width=10)
        scroll.pack(fill="both", expand=True, padx=10, pady=10)
        for index, name in enumerate(available):
            var = tk.BooleanVar(value=name in (current or []) or index < 5)
            ttk.Checkbutton(scroll.inner, text=name, variable=var).pack(anchor="w")
            self.vars[name] = var
        self.bind("<Escape>", lambda e: self.destroy())

    def _ok(self):
        chosen = ["run"] + [name for name, var in self.vars.items()
                            if var.get() and name != "run"]
        if self.on_save:
            self.on_save(chosen)
        self.destroy()


class ActionHub(ttk.Frame):
    """Generic card-grid / action-hub widget driven purely by declarative spec dicts."""

    def __init__(self, app, parent, spec=None, on_action=None):
        super().__init__(parent)
        self.app = app
        self.on_action = on_action
        self._spec = {}
        self._cards = []
        self._panel_width = 620
        self._build_shell()
        app.register_paintable(self)
        if spec:
            self.set_spec(spec)
        else:
            self.repaint(app.palette())

    def _build_shell(self):
        self.canvas = tk.Canvas(self, bd=0, highlightthickness=0)
        self.vbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vbar.set)
        self.vbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        self.outer = tk.Frame(self.canvas, bd=0, highlightthickness=0)
        self._win_id = self.canvas.create_window((0, 0), window=self.outer, anchor="nw")

        self.panel = tk.Frame(self.outer, bd=0, highlightthickness=1, padx=32, pady=28)
        self.panel.pack(pady=36)

        self.title_lbl = tk.Label(self.panel, text="", font=("TkDefaultFont", 17, "bold"), anchor="w")
        self.title_lbl.pack(fill="x")
        self.sub_lbl = tk.Label(self.panel, text="", font=("TkDefaultFont", 10), anchor="w", justify="left")
        self.sub_lbl.pack(fill="x", pady=(4, 18))

        self.cards_frame = tk.Frame(self.panel, bd=0, highlightthickness=0)
        self.cards_frame.pack(fill="both", expand=True)

        self.footer_row = tk.Frame(self.panel, bd=0, highlightthickness=0)
        self.footer_row.pack(fill="x", pady=(16, 0))
        self.note_lbl = tk.Label(self.footer_row, text="", font=("TkDefaultFont", 9), anchor="w")
        self.note_lbl.pack(side="left")
        self.footer_btns = tk.Frame(self.footer_row, bd=0, highlightthickness=0)
        self.footer_btns.pack(side="right")

        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.outer.bind("<Configure>", self._sync_scrollregion)
        self.canvas.bind("<Enter>", lambda _e: self._wheel_bind(True))
        self.canvas.bind("<Leave>", lambda _e: self._wheel_bind(False))

    def _wheel(self, e):
        if not self.winfo_exists() or not getattr(self, "_wheel_active", False):
            return
        self.canvas.yview_scroll(-1 if getattr(e, "num", 0) == 4 or e.delta > 0 else 1, "units")

    def _wheel_bind(self, active: bool):
        self._wheel_active = active
        if active and not getattr(self, "_wheel_bound", False):
            self._wheel_bound = True
            self.canvas.bind_all("<MouseWheel>", self._wheel, add="+")
            self.canvas.bind_all("<Button-4>", self._wheel, add="+")
            self.canvas.bind_all("<Button-5>", self._wheel, add="+")

    def _relayout_panel(self, width=None):
        try:
            w = max(int(width or self.canvas.winfo_width() or 0), 320)
            self.canvas.itemconfigure(self._win_id, width=w)
            panel_w = min(self._panel_width, max(360, w - 64))
            self.panel.configure(width=panel_w)
            self.sub_lbl.configure(wraplength=max(260, panel_w - 64))
            self._sync_scrollregion()
        except tk.TclError:
            pass

    def _on_canvas_configure(self, event):
        self._relayout_panel(event.width)

    def _sync_scrollregion(self, _event=None):
        try:
            self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        except tk.TclError:
            pass

    def _dispatch(self, steps, ctx=None):
        if callable(self.on_action):
            self.on_action(steps, ctx or {})
        elif hasattr(self.app, "shell") and steps:
            self.app.shell.run(steps, ctx or {})

    def set_spec(self, spec: dict):
        self._spec = dict(spec or {})
        self.title_lbl.configure(text=self._spec.get("title", ""))
        self.sub_lbl.configure(text=self._spec.get("subtitle", ""))
        for child in self.cards_frame.winfo_children():
            child.destroy()
        self._cards = []

        cards = list(self._spec.get("cards") or [])
        cols = int(self._spec.get("columns") or (2 if len(cards) >= 5 else 1))
        self._panel_width = int(self._spec.get("width") or (780 if cols == 2 else 600))
        for c in range(4):
            self.cards_frame.columnconfigure(c, weight=0, uniform="", minsize=0)
        for c in range(cols):
            self.cards_frame.columnconfigure(c, weight=1, uniform="hub_card")
        self.after_idle(self._relayout_panel)

        wrap = 240 if cols == 2 else 390
        for idx, item in enumerate(cards):
            r, c = divmod(idx, cols)
            steps = item.get("do") or []
            ctx = dict(item.get("ctx") or {})
            self._add_card(
                title=item.get("title", ""),
                subtitle=item.get("subtitle", ""),
                action_label=item.get("action_label") or ("Launch" if item.get("primary") else "Open"),
                primary=bool(item.get("primary", False)),
                command=lambda s=steps, cx=ctx: self._dispatch(s, cx),
                row=r, col=c, cols=cols, wrap=wrap,
            )

        for child in self.footer_btns.winfo_children():
            child.destroy()
        for idx, item in enumerate(list(self._spec.get("footer") or [])):
            steps = item.get("do") or []
            ctx = dict(item.get("ctx") or {})
            ttk.Button(
                self.footer_btns, text=item.get("text", ""), style="Ghost.TButton",
                command=lambda s=steps, cx=ctx: self._dispatch(s, cx),
            ).pack(side="right", padx=(6 if idx else 0, 0))

        if "note" in self._spec:
            self.set_note(self._spec.get("note", ""))
        self.repaint(self.app.palette())
        try:
            w = max(self.canvas.winfo_width(), 640)
            self.panel.configure(width=min(self._panel_width, max(360, w - 64)))
        except tk.TclError:
            pass
        self.after_idle(self._sync_scrollregion)

    def _add_card(self, *, title: str, subtitle: str, action_label: str, primary: bool,
                  command, row: int, col: int, cols: int, wrap: int):
        card = tk.Frame(self.cards_frame, bd=0, highlightthickness=1, padx=14, pady=10, cursor="hand2")
        padx = (0, 6) if (cols == 2 and col == 0) else ((6, 0) if cols == 2 else 0)
        card.grid(row=row, column=col, sticky="nsew", padx=padx, pady=5)

        left = tk.Frame(card, bd=0, highlightthickness=0, cursor="hand2")
        left.pack(side="left", fill="both", expand=True)
        t_lbl = tk.Label(left, text=title, font=("TkDefaultFont", 10, "bold"), anchor="w", cursor="hand2")
        t_lbl.pack(fill="x")
        s_lbl = tk.Label(left, text=subtitle, font=("TkDefaultFont", 9), anchor="w",
                         justify="left", wraplength=wrap, cursor="hand2")
        if subtitle:
            s_lbl.pack(fill="x", pady=(2, 0))

        ttk.Button(
            card, text=action_label, style="Accent.TButton" if primary else "Ghost.TButton",
            width=9, command=command,
        ).pack(side="right", padx=(10, 0))

        for widget in (card, left, t_lbl, s_lbl):
            widget.bind("<Button-1>", lambda _e, fn=command: fn())
            widget.bind("<Enter>", lambda _e, c=card, lf=left, tl=t_lbl, sl=s_lbl: self._hover(c, lf, tl, sl, True))
            widget.bind("<Leave>", lambda _e, c=card, lf=left, tl=t_lbl, sl=s_lbl: self._hover(c, lf, tl, sl, False))
        self._cards.append((card, left, t_lbl, s_lbl))

    def _hover(self, card, left, t_lbl, s_lbl, entering: bool):
        p = self.app.palette()
        bg = p["hover"] if entering else p["surface"]
        for w in (card, left, t_lbl, s_lbl):
            try:
                w.configure(bg=bg)
            except tk.TclError:
                pass

    def set_note(self, text: str):
        try:
            self.note_lbl.configure(text=str(text or ""))
        except tk.TclError:
            pass

    def show(self, payload):
        if isinstance(payload, dict):
            if "cards" in payload or "title" in payload:
                self.set_spec(payload)
            elif "note" in payload:
                self.set_note(payload["note"])
        elif payload is not None:
            self.set_note(str(payload))

    def repaint(self, p):
        try:
            self.canvas.configure(bg=p["bg"])
            self.outer.configure(bg=p["bg"])
            self.panel.configure(bg=p["surface"], highlightbackground=p["border"], highlightcolor=p["border"])
            self.title_lbl.configure(bg=p["surface"], fg=p["text"])
            self.sub_lbl.configure(bg=p["surface"], fg=p["muted"])
            self.cards_frame.configure(bg=p["surface"])
            self.footer_row.configure(bg=p["surface"])
            self.footer_btns.configure(bg=p["surface"])
            self.note_lbl.configure(bg=p["surface"], fg=p["faint"])
            for card, left, t_lbl, s_lbl in self._cards:
                card.configure(bg=p["surface"], highlightbackground=p["border"])
                left.configure(bg=p["surface"])
                t_lbl.configure(bg=p["surface"], fg=p["text"])
                s_lbl.configure(bg=p["surface"], fg=p["muted"])
        except tk.TclError:
            pass


class StreamingCommandDialog(tk.Toplevel):
    """Generic non-blocking command runner dialog taking a `runner(on_step, on_line, cancel)` callback."""

    def __init__(self, parent, app, title: str, runner, on_finish=None):
        import shlex
        import threading
        super().__init__(parent)
        self.app = app
        self._runner = runner
        self.on_finish = on_finish
        self._shlex = shlex
        self._cancel = threading.Event()
        self._running = True
        self._backgrounded = False

        self.title(title)
        self.transient(parent)
        self.minsize(620, 380)

        footer = ttk.Frame(self)
        footer.pack(side="bottom", fill="x", padx=12, pady=(4, 10))
        self.state_lbl = ttk.Label(footer, text="Starting…", style="Muted.TLabel")
        self.state_lbl.pack(side="left", fill="x", expand=True)
        self.stop_btn = ttk.Button(footer, text="Stop", style="Danger.TButton", command=self._stop)
        self.stop_btn.pack(side="right", padx=(6, 0))
        self.bg_btn = ttk.Button(footer, text="Background", style="Ghost.TButton", command=self._background)
        self.bg_btn.pack(side="right", padx=(6, 0))
        ttk.Button(footer, text="Close", command=self._close).pack(side="right")

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=12, pady=(10, 4))
        if app is not None and hasattr(app, "palette"):
            self.console = Console(app, body, height=18)
            self.console.pack(fill="both", expand=True)
        else:
            self.console = None
            self.text = tk.Text(body, height=18, wrap="word", state="disabled")
            self.text.pack(fill="both", expand=True)

        self.protocol("WM_DELETE_WINDOW", self._close)
        fit_dialog(self, 680, 420)
        threading.Thread(target=self._run, daemon=True).start()

    def _emit(self, line: str, tag: str | None = None):
        if not self.winfo_exists():
            return
        if self.console is not None:
            self.console.put(line, tag)
        else:
            self.text.configure(state="normal")
            self.text.insert("end", line)
            self.text.see("end")
            self.text.configure(state="disabled")

    def _set_status(self, text: str):
        if self.winfo_exists():
            self.state_lbl.configure(text=text)

    def _stop(self):
        self._cancel.set()
        self._set_status("Stopping…")

    def _schedule(self, fn):
        target = self if self.winfo_exists() else self.app
        if target is not None:
            try:
                target.after(0, fn)
            except tk.TclError:
                pass

    def _background(self):
        self._backgrounded = True
        if self.app is not None and hasattr(self.app, "toast"):
            self.app.toast(f"{self.title()} moved to background (see Log)")
        if self.winfo_exists():
            self.destroy()

    def _close(self):
        if self._running:
            self._background()
            return
        if self.winfo_exists():
            self.destroy()

    def _run(self):
        def _on_step(idx, total, label, cmd):
            header = f"[{idx}/{total}] {label}\n$ {self._shlex.join(cmd)}\n"
            self._schedule(lambda s=label: self._set_status(f"{s}…"))
            self._schedule(lambda h=header: self._emit(h, "meta"))
            if self.app is not None and hasattr(self.app, "log"):
                self._schedule(lambda s=label, c=cmd[0]: (
                    self.app.log("CMD", f"{s}: {c}"),
                    self.app.status(f"[{idx}/{total}]: {s}…") if self._backgrounded else None,
                ))

        def _on_line(raw):
            if self._backgrounded and self.app is not None and hasattr(self.app, "log"):
                self._schedule(lambda ln=raw.rstrip(): self.app.log("CMD", ln) if ln else None)
            else:
                self._schedule(lambda ln=raw: self._emit(ln))

        res = self._runner(_on_step, _on_line, self._cancel)
        ok = bool((res or {}).get("ok"))
        last_error = str((res or {}).get("error") or "")

        def done():
            self._running = False
            if self.winfo_exists():
                self.stop_btn.configure(state="disabled")
                self.bg_btn.configure(state="disabled")
                if ok:
                    self._set_status("Complete.")
                    self._emit("\nDone.\n", "meta")
                else:
                    self._emit(f"\nError: {last_error}\n", "err")
                    self._set_status(last_error or "Failed.")
            elif self.app is not None and hasattr(self.app, "toast"):
                if ok:
                    self.app.toast(f"{self.title()}: complete")
                else:
                    self.app.toast(f"{self.title()} failed: {last_error}", error=True)
            if callable(self.on_finish):
                self.on_finish(ok, last_error)

        self._schedule(done)


class ItemPickerDialog(tk.Toplevel):
    """Generic modal table picker with optional secondary action button."""

    def __init__(self, app, parent=None, *, title: str = "Select item",
                 columns: list[str] = ("name",), rows_fn=None,
                 accept_label: str = "Select", empty: str = "No items.",
                 extra_button: tuple[str, callable] | None = None, on_pick=None):
        super().__init__(parent or app)
        self.app = app
        self._rows_fn = rows_fn
        self._empty = empty
        self._on_pick = on_pick
        self.chosen = None
        self.title(title)
        self.transient(parent or app)

        footer = ttk.Frame(self)
        footer.pack(side="bottom", fill="x", padx=14, pady=(6, 12))
        if extra_button is not None:
            btn_lbl, btn_cb = extra_button
            ttk.Button(footer, text=btn_lbl, style="Ghost.TButton",
                       command=lambda: btn_cb(self)).pack(side="left")
        ttk.Button(footer, text=accept_label, style="Accent.TButton",
                   command=self._accept).pack(side="right", padx=(6, 0))
        ttk.Button(footer, text="Cancel", style="Ghost.TButton",
                   command=self.destroy).pack(side="right")

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=14, pady=(12, 6))
        self.table = TableList(app, body, on_double=lambda _r=None: self._accept(), height=8)
        self.table.headings(list(columns))
        self.table.pack(fill="both", expand=True)
        self.refresh()
        self.bind("<Return>", lambda _e: self._accept())
        self.bind("<Escape>", lambda _e: self.destroy())
        fit_dialog(self, 560, 320)

    def refresh(self):
        rows = list(self._rows_fn() or []) if callable(self._rows_fn) else []
        self.table.fill(rows, self._empty)
        if rows:
            try:
                self.table.tree.selection_set("0")
            except tk.TclError:
                pass

    def _accept(self):
        row = self.table.selected()
        if not row:
            return
        self.chosen = row
        if callable(self._on_pick):
            self._on_pick(row)
        self.destroy()
