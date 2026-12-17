"""Domain-agnostic Layer-3 cell/block heatmap grids & paginated indexed table-map editors.

Zero Matformer concepts: any application (disk analyzer, spreadsheet, tensor/matrix viewer,
telemetry heatmap) can drive `BlockMapDialog` and `PagedTableMapEditor` purely via spec dicts.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import simpledialog, ttk

from matformer.interface.gui.core import i18n
from matformer.interface.gui.tk import theme
from matformer.interface.gui.tk.widgets import WrapFrame, fit_dialog, popup


def parse_index_range(spec: str, total: int) -> list[int]:
    """Parse '0-63, 70, 80-85' into sorted valid indices in [0, total)."""
    out: set[int] = set()
    for part in str(spec or "").split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            a_s, b_s = tok.split("-", 1)
            lo, hi = sorted((int(a_s.strip()), int(b_s.strip())))
            out.update(range(max(0, lo), min(total, hi + 1)))
        else:
            idx = int(tok)
            if 0 <= idx < total:
                out.add(idx)
    return sorted(out)


def lerp_rgb_hex(lo: tuple[int, int, int], hi: tuple[int, int, int], frac: float) -> str:
    f = max(0.0, min(1.0, float(frac)))
    r = int(round(lo[0] + (hi[0] - lo[0]) * f))
    g = int(round(lo[1] + (hi[1] - lo[1]) * f))
    b = int(round(lo[2] + (hi[2] - lo[2]) * f))
    return f"#{r:02x}{g:02x}{b:02x}"


def _draw_legend(parent, items, bg: str) -> None:
    if not items:
        return
    bar = ttk.Frame(parent)
    bar.pack(fill="x", padx=6, pady=(2, 4))
    for swatch, lbl in items:
        bx = tk.Canvas(bar, width=11, height=11, highlightthickness=0, bd=0, bg=bg)
        bx.create_rectangle(1, 1, 10, 10, fill=swatch, outline="#333333")
        bx.pack(side="left", padx=(6, 2))
        ttk.Label(bar, text=lbl, style="Muted.TLabel").pack(side="left", padx=(0, 6))


class BlockMapDialog(tk.Toplevel):
    """Scrollable grouped block/heatmap map driven entirely by a spec dict."""

    DEFAULT_PALETTE = ((214, 232, 255), (11, 59, 145))

    def __init__(self, app, spec: dict):
        super().__init__(app)
        self.app = app
        self.spec = dict(spec or {})
        self.groups: list[dict] = []
        self._hit_boxes: list[tuple] = []
        self.title(str(self.spec.get("title") or i18n.t("cluster_grid.title")))
        self.transient(app)
        self.configure(bg=app.palette()["bg"])
        self._build()
        self.reload()
        self.bind("<Escape>", lambda _e: self.destroy())
        fit_dialog(self, 980, 680)

    def _build(self):
        top = ttk.Frame(self)
        top.pack(fill="x", padx=12, pady=(10, 4))
        ttk.Label(top, text=str(self.spec.get("heading") or self.spec.get("title") or ""),
                  style="Head.TLabel").pack(side="left")
        ttk.Button(top, text=i18n.t("common.refresh"), style="Ghost.TButton",
                   command=self.reload).pack(side="right")
        self.filter_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.filter_var, width=24).pack(side="right", padx=(4, 8))
        ttk.Label(top, text=i18n.t("common.filter"), style="Muted.TLabel").pack(side="right")
        self.filter_var.trace_add("write", lambda *_: self._paint())

        self.hover_lbl = ttk.Label(self, text=str(self.spec.get("hint") or ""),
                                   style="Muted.TLabel", anchor="w")
        self.hover_lbl.pack(fill="x", padx=12, pady=(0, 4))

        p = self.app.palette()
        _draw_legend(self, self.spec.get("legend") or [], p["bg"])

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
        self.hover_lbl.configure(text=i18n.t("common.loading"))

        def _got(groups, status_text=None):
            if not self.winfo_exists():
                return
            self.groups = list(groups or [])
            if status_text:
                self.hover_lbl.configure(text=status_text)
            self._paint()

        fetcher(_got)

    def _paint(self):
        if not self.canvas.winfo_exists():
            return
        c = self.canvas
        c.delete("all")
        self._hit_boxes = []
        if not self.groups:
            return
        p = self.app.palette()
        palettes = self.spec.get("palettes") or {}
        needle = self.filter_var.get().strip().lower()
        w = max(480, c.winfo_width() or 900)
        pad, cell, gap, label_w = 10, 11, 2, 240
        step = cell + gap
        cols = max(8, (w - label_w - 2 * pad) // step)
        y, max_x = pad, w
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
            c.create_text(pad, y + 6, text=sec_title, anchor="w", fill=p["text"],
                          font=("TkDefaultFont", 9, "bold"))
            y += 18
            for it in items:
                iname = str(it.get("name", ""))
                short = iname if len(iname) <= 34 else "…" + iname[-33:]
                kind = str(it.get("kind") or it.get("component") or "")
                blocks = it.get("blocks") or []
                max_val = max((abs(float(b.get("value", b.get("norm", 0.0)))) for b in blocks), default=1.0) or 1.0
                c.create_text(pad + 6, y + cell * 0.5, text=short, anchor="w",
                              fill=p["muted"], font=("TkFixedFont", 8))
                lo_rgb, hi_rgb = palettes.get(kind, self.DEFAULT_PALETTE)
                for bi, b in enumerate(blocks):
                    row_i, col_i = divmod(bi, cols)
                    x0, y0 = label_w + col_i * step, y + row_i * step
                    x1, y1 = x0 + cell, y0 + cell
                    if b.get("zeroed"):
                        fill = "#d9363e"
                    elif b.get("edited"):
                        fill = "#eab308"
                    else:
                        fill = lerp_rgb_hex(lo_rgb, hi_rgb, abs(float(b.get("value", b.get("norm", 0.0)))) / max_val)
                    c.create_rectangle(x0, y0, x1, y1, fill=fill, outline=p["border"], width=1)
                    self._hit_boxes.append((x0, y0, x1, y1, it, b))
                    max_x = max(max_x, x1 + pad)
                y += max(1, (len(blocks) + cols - 1) // cols) * step + 5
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
        fmt = self.spec.get("format_hover")
        txt = fmt(got[0], got[1]) if callable(fmt) else f"{got[0].get('name', '')} [{got[1].get('start', 0)}..{got[1].get('end', 0)}]"
        self.hover_lbl.configure(text=txt)

    def _on_double(self, event):
        got = self._hit(event)
        fn = self.spec.get("on_double")
        if got and callable(fn):
            fn(got[0], got[1], self)

    def _on_menu(self, event):
        got = self._hit(event)
        builder = self.spec.get("menu_items")
        if not got or not callable(builder):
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


class PagedTableMapEditor(tk.Toplevel):
    """Generic paginated Table + Heatmap Grid editor for indexed numeric series/items."""

    _BTN_STYLES = {"primary": "Accent.TButton", "danger": "Danger.TButton", "ghost": "Ghost.TButton"}

    def __init__(self, app, spec: dict):
        super().__init__(app)
        self.app = app
        self.spec = dict(spec or {})
        self.page_size = int(self.spec.get("page_size") or 512)
        self.offset = 0
        self.total = 0
        self.rows: list[dict] = []
        self.columns: list[str] = []
        self.edits: dict[int, float] = {}
        self._anchor_iid = None
        self._range_indices: list[int] | None = None
        self._grid_selected: set[int] = set()
        self._rects: dict[int, tuple[float, float, float, float]] = {}
        self._drag_start = None
        self._drag_box = None
        self.title(str(self.spec.get("title") or "Editor"))
        self.transient(app)
        self._build()
        self.reload()
        self.bind("<Escape>", lambda _e: self.destroy())
        fit_dialog(self, 760, 560)

    def _build(self):
        head = ttk.Frame(self)
        head.pack(fill="x", padx=12, pady=(10, 4))
        self.info_lbl = ttk.Label(head, text=str(self.spec.get("loading_text") or i18n.t("common.loading")),
                                  style="Head.TLabel")
        self.info_lbl.pack(side="left")
        self.page_lbl = ttk.Label(head, text="", style="Muted.TLabel")
        self.page_lbl.pack(side="right")

        tools = WrapFrame(self, padx=4, pady=3)
        tools.pack(fill="x", padx=12, pady=(0, 4))
        ttk.Label(tools, text="Value:")
        self.val_ent = ttk.Entry(tools, width=12)
        self.val_ent.bind("<Return>", lambda _e: self._set_selected())
        ttk.Button(tools, text="Set selected", command=self._set_selected)
        ttk.Button(tools, text="Zero selected", style="Danger.TButton", command=self._zero_selected)
        for act in self.spec.get("toolbar_actions") or []:
            st = self._BTN_STYLES.get(act.get("variant"), "TButton")
            fn = act.get("command")
            ttk.Button(tools, text=str(act.get("label", "")), style=st,
                       command=(lambda f=fn: f(self)) if callable(fn) else None)
        ttk.Button(tools, text="Reset edits", style="Ghost.TButton", command=self.clear_edits)
        ttk.Label(tools, text="Range (e.g. 0-63):")
        self.range_ent = ttk.Entry(tools, width=14)
        self.range_ent.bind("<Return>", lambda _e: self._select_range())
        ttk.Button(tools, text="Select range", style="Ghost.TButton", command=self._select_range)
        ttk.Button(tools, text="Select all", style="Ghost.TButton", command=self._select_all)
        self.prev_btn = ttk.Button(tools, text="< Prev", style="Ghost.TButton",
                                   command=lambda: self._step(-self.page_size))
        self.next_btn = ttk.Button(tools, text="Next >", style="Ghost.TButton",
                                   command=lambda: self._step(self.page_size))
        tools.relayout()

        bottom = ttk.Frame(self)
        bottom.pack(side="bottom", fill="x", padx=12, pady=10)
        opt = self.spec.get("bottom_option")
        self.option_var = tk.BooleanVar(value=bool(opt.get("default", True)) if isinstance(opt, dict) else False)
        if isinstance(opt, dict) and opt.get("label"):
            ttk.Checkbutton(bottom, text=opt["label"], variable=self.option_var).pack(side="left")
        self.pending_lbl = ttk.Label(bottom, text="", style="Muted.TLabel")
        self.pending_lbl.pack(side="left", padx=12)
        ttk.Button(bottom, text=i18n.t("common.apply"), style="Accent.TButton",
                   command=self.apply_edits).pack(side="right", padx=4)
        ttk.Button(bottom, text=i18n.t("common.close"), style="Ghost.TButton",
                   command=self.destroy).pack(side="right")

        mid = ttk.Notebook(self)
        mid.pack(fill="both", expand=True, padx=12, pady=4)
        p = self.app.palette()

        tbl_tab = ttk.Frame(mid)
        mid.add(tbl_tab, text=str(self.spec.get("table_tab_label") or "Table"))
        self.tree = ttk.Treeview(tbl_tab, show="headings", selectmode="extended", height=16)
        bar = ttk.Scrollbar(tbl_tab, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="both", expand=True)
        self.tree.tag_configure("odd", background=p["surface"])
        self.tree.tag_configure("even", background=p["zebra"])
        self.tree.tag_configure("edited", foreground=p["accent"])
        self.tree.bind("<Button-1>", self._on_click, add="+")
        self.tree.bind("<Shift-Button-1>", self._on_shift_click)
        self.tree.bind("<Double-1>", self._edit_double)
        self.tree.bind("<<TreeviewSelect>>", lambda _e: self._sync_from_tree())

        map_tab = ttk.Frame(mid)
        mid.add(map_tab, text=str(self.spec.get("map_tab_label") or "Cluster map"))
        self.hover_lbl = ttk.Label(
            map_tab,
            text=str(self.spec.get("map_hint") or "Click, Ctrl+click, Shift+click, or drag a box to select"),
            style="Muted.TLabel",
            anchor="w",
        )
        self.hover_lbl.pack(fill="x", padx=4, pady=(4, 2))
        holder = ttk.Frame(map_tab)
        holder.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(holder, bg=p["surface"], highlightthickness=0, bd=0)
        cbar = ttk.Scrollbar(holder, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=cbar.set)
        cbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _e: self._paint_grid())
        self.canvas.bind("<Button-1>", self._grid_press)
        self.canvas.bind("<B1-Motion>", self._grid_drag)
        self.canvas.bind("<ButtonRelease-1>", self._grid_release)
        self.canvas.bind("<Double-1>", self._grid_double)
        self.canvas.bind("<Button-3>", self._grid_menu)
        self.canvas.bind("<Motion>", self._grid_motion)
        self.canvas.bind("<MouseWheel>", lambda e: self.canvas.yview_scroll(-1 if e.delta > 0 else 1, "units"))
        self.canvas.bind("<Button-4>", lambda _e: self.canvas.yview_scroll(-1, "units"))
        self.canvas.bind("<Button-5>", lambda _e: self.canvas.yview_scroll(1, "units"))
        _draw_legend(map_tab, self.spec.get("legend") or [], p["bg"])
        mid.bind("<<NotebookTabChanged>>", lambda _e: self._paint_grid())

    def option_value(self) -> bool:
        return bool(self.option_var.get())

    def selected_indices(self) -> list[int]:
        if self._range_indices is not None:
            return list(self._range_indices)
        if self._grid_selected:
            return sorted(self._grid_selected)
        return [int(iid) for iid in self.tree.selection()]

    def clear_edits(self):
        self.edits.clear()
        self._paint()

    def stage_value(self, indices: list[int], value: float, *, apply_now: bool = False):
        for i in indices:
            self.edits[int(i)] = float(value)
        if apply_now:
            self.apply_edits()
        else:
            self._paint()

    def reload(self):
        fetcher = self.spec.get("fetch_page")
        if not callable(fetcher):
            return

        def _got(payload):
            if not self.winfo_exists():
                return
            if payload is None or isinstance(payload, tuple):
                if isinstance(payload, tuple):
                    self.app.toast(str(payload[1]), error=True)
                self.destroy()
                return
            self.rows = list(payload.get("rows") or [])
            self.total = int(payload.get("total") or 0)
            self.columns = list(payload.get("columns") or ["index", "value", "new_value"])
            self.info_lbl.configure(text=str(payload.get("heading") or self.spec.get("title") or ""))
            end = min(self.offset + len(self.rows), self.total)
            noun = self.spec.get("item_plural", "items")
            self.page_lbl.configure(text=f"{noun} {self.offset}..{max(self.offset, end - 1)} of {self.total}")
            self.prev_btn.configure(state="normal" if self.offset > 0 else "disabled")
            self.next_btn.configure(state="normal" if end < self.total else "disabled")
            self.tree.configure(columns=self.columns)
            for c in self.columns:
                self.tree.heading(c, text=c.replace("_", " ").capitalize(), anchor="e")
                self.tree.column(c, width=92 if c != "index" else 68, anchor="e", stretch=True)
            self._paint()

        fetcher(self.offset, self.page_size, _got)

    def _paint(self):
        prev_sel = list(self.tree.selection())
        self.tree.delete(*self.tree.get_children())
        present: set[str] = set()
        fmt_row = self.spec.get("format_row")
        for i, row in enumerate(self.rows):
            idx = int(row["index"])
            iid = str(idx)
            present.add(iid)
            new_val = self.edits.get(idx)
            vals = fmt_row(row, new_val) if callable(fmt_row) else [
                ("" if new_val is None else f"{new_val:.6g}") if c == "new_value" else row.get(c, "")
                for c in self.columns
            ]
            tags = ["even" if i % 2 else "odd"]
            if new_val is not None:
                tags.append("edited")
            self.tree.insert("", "end", iid=iid, values=vals, tags=tags)
        keep = (
            [str(i) for i in self._range_indices if str(i) in present]
            if self._range_indices is not None
            else [iid for iid in prev_sel if iid in present]
        )
        if keep:
            self.tree.selection_set(keep)
            self._grid_selected = {int(i) for i in keep}
        self._paint_grid()
        self._update_sel_label()

    def _paint_grid(self):
        if not hasattr(self, "canvas") or not self.canvas.winfo_exists():
            return
        c = self.canvas
        c.delete("all")
        self._rects = {}
        if not self.rows:
            return
        w = max(240, c.winfo_width() or 680)
        cell, gap, pad = 14, 3, 8
        step = cell + gap
        cols = max(8, (w - 2 * pad) // step)
        mag_fn = self.spec.get("magnitude_of") or (lambda r: abs(float(r.get("norm", r.get("value", 0.0)) or 0.0)))
        mags = []
        for r in self.rows:
            try:
                mags.append(float(mag_fn(r)))
            except (TypeError, ValueError):
                pass
        max_mag = max(mags) if mags else 1.0
        color_fn = self.spec.get("cell_color")
        selected = set(self.selected_indices())
        border_idle = self.app.palette().get("border_strong", "#555555")
        for pos, row in enumerate(self.rows):
            idx = int(row["index"])
            r_i, c_i = divmod(pos, cols)
            x0, y0 = pad + c_i * step, pad + r_i * step
            x1, y1 = x0 + cell, y0 + cell
            edit_val = self.edits.get(idx)
            if callable(color_fn):
                fill = color_fn(row, edit_val, max_mag)
            elif edit_val is not None:
                fill = "#d9363e" if abs(edit_val) < 1e-12 else "#eab308"
            else:
                fill = lerp_rgb_hex((214, 232, 255), (11, 59, 145), mag_fn(row) / max(max_mag, 1e-12))
            is_sel = idx in selected
            c.create_rectangle(x0, y0, x1, y1, fill=fill,
                               outline="#22c55e" if is_sel else border_idle, width=2 if is_sel else 1)
            self._rects[idx] = (x0, y0, x1, y1)
        total_rows = (len(self.rows) + cols - 1) // cols
        c.configure(scrollregion=(0, 0, w, pad * 2 + total_rows * step))

    def _on_click(self, event):
        iid = self.tree.identify_row(event.y)
        if iid:
            self._range_indices = None
            if not (event.state & 0x0001):
                self._anchor_iid = iid

    def _on_shift_click(self, event):
        iid = self.tree.identify_row(event.y)
        children = list(self.tree.get_children())
        if not iid or not children:
            return
        anchor = self._anchor_iid if self._anchor_iid in children else (
            self.tree.focus() if self.tree.focus() in children else children[0]
        )
        lo, hi = sorted((children.index(anchor), children.index(iid)))
        self._range_indices = None
        self.tree.selection_set(children[lo : hi + 1])
        self.tree.focus(iid)
        self._update_sel_label()
        return "break"

    def _sync_from_tree(self):
        self._grid_selected = {int(iid) for iid in self.tree.selection()}
        self._paint_grid()
        self._update_sel_label()

    def _sync_from_grid(self):
        present = set(self.tree.get_children())
        self.tree.selection_set([str(i) for i in sorted(self._grid_selected) if str(i) in present])
        self._paint_grid()
        self._update_sel_label()

    def _hit(self, cx: float, cy: float):
        for idx, (x0, y0, x1, y1) in self._rects.items():
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                return idx
        return None

    def _grid_motion(self, event):
        idx = self._hit(self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))
        if idx is None:
            return
        row = next((r for r in self.rows if int(r["index"]) == idx), None)
        if not row:
            return
        fmt = self.spec.get("format_hover")
        txt = fmt(row, self.edits.get(idx)) if callable(fmt) else f"#{idx}  value={row.get('value', '')}"
        self.hover_lbl.configure(text=txt)

    def _grid_press(self, event):
        cx, cy = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        self._range_indices = None
        self._drag_start = (cx, cy)
        hit = self._hit(cx, cy)
        if hit is None:
            return
        if (event.state & 0x0001) and self._anchor_iid is not None:
            lo, hi = sorted((int(self._anchor_iid), hit))
            in_page = {int(r["index"]) for r in self.rows}
            self._grid_selected = {i for i in range(lo, hi + 1) if i in in_page}
        elif event.state & 0x0004:
            self._grid_selected.symmetric_difference_update({hit})
            self._anchor_iid = str(hit)
        else:
            self._grid_selected = {hit}
            self._anchor_iid = str(hit)
        self._sync_from_grid()

    def _grid_drag(self, event):
        if self._drag_start is None:
            return
        cx, cy = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        x0, y0 = self._drag_start
        if abs(cx - x0) < 4 and abs(cy - y0) < 4:
            return
        if self._drag_box is not None:
            self.canvas.delete(self._drag_box)
        self._drag_box = self.canvas.create_rectangle(x0, y0, cx, cy, outline="#22c55e", width=2, dash=(4, 2))

    def _grid_release(self, event):
        if self._drag_box is not None:
            self.canvas.delete(self._drag_box)
            self._drag_box = None
        if self._drag_start is None:
            return
        x0, y0 = self._drag_start
        self._drag_start = None
        x1, y1 = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        if abs(x1 - x0) >= 6 or abs(y1 - y0) >= 6:
            rx0, rx1 = sorted((x0, x1))
            ry0, ry1 = sorted((y0, y1))
            picked = {
                idx for idx, (bx0, by0, bx1, by1) in self._rects.items()
                if bx1 >= rx0 and bx0 <= rx1 and by1 >= ry0 and by0 <= ry1
            }
            self._grid_selected = (self._grid_selected | picked) if (event.state & 0x0004) else picked
            self._sync_from_grid()

    def _grid_double(self, event):
        idx = self._hit(self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))
        if idx is not None:
            self.open_item_inspector(idx)

    def open_item_inspector(self, idx: int):
        row = next((r for r in self.rows if int(r["index"]) == idx), {})
        dlg = tk.Toplevel(self)
        dlg.title(f"#{idx} — {self.spec.get('title', 'Item')}")
        dlg.transient(self)
        dlg.configure(bg=self.app.palette()["bg"])
        body = ttk.Frame(dlg, padding=12)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        stats_fn = self.spec.get("item_stats")
        stats = list(stats_fn(row, self.edits.get(idx)) if callable(stats_fn)
                     else [(k.capitalize(), v) for k, v in row.items() if v != ""])
        r = 0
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

        def _read_float():
            try:
                return float(val_ent.get().strip())
            except ValueError:
                self.app.toast("enter a valid float", error=True)
                return None

        ttk.Button(btns, text="Zero", style="Danger.TButton",
                   command=lambda: (self.stage_value([idx], 0.0), dlg.destroy())).pack(side="left", padx=(0, 4))
        ttk.Button(btns, text="Stage",
                   command=lambda: ((v := _read_float()) is not None and (self.stage_value([idx], v), dlg.destroy()))
                   ).pack(side="left", padx=(0, 4))
        ttk.Button(btns, text="Apply now", style="Accent.TButton",
                   command=lambda: ((v := _read_float()) is not None and (dlg.destroy(), self.stage_value([idx], v, apply_now=True)))
                   ).pack(side="right", padx=(4, 0))
        ttk.Button(btns, text=i18n.t("common.close"), style="Ghost.TButton", command=dlg.destroy).pack(side="right")
        fit_dialog(dlg, 360, 240)

    def _grid_menu(self, event):
        idx = self._hit(self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))
        if idx is not None and idx not in self._grid_selected:
            self._grid_selected = {idx}
            self._sync_from_grid()
        targets = self.selected_indices() or ([idx] if idx is not None else [])
        if not targets:
            return
        builder = self.spec.get("context_menu")
        entries = builder(targets, idx, self) if callable(builder) else []
        if not entries:
            return
        m = tk.Menu(self, tearoff=0, **theme.menu_colors(self.app.palette()))
        for entry in entries:
            if entry == "-" or entry.get("sep"):
                m.add_separator()
            else:
                m.add_command(label=str(entry["label"]), command=entry["command"])
        popup(m, event.x_root, event.y_root)

    def _select_range(self):
        spec = self.range_ent.get().strip()
        if not spec:
            return self.app.toast("enter a range like 0-63 or 0-15,32", error=True)
        try:
            indices = parse_index_range(spec, self.total)
        except ValueError:
            return self.app.toast("invalid range syntax (use e.g. 0-63 or 0-15,32)", error=True)
        if not indices:
            return self.app.toast("range matched 0 items", error=True)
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
        self._range_indices = list(range(self.total)) if self.total > len(children) else None
        if children:
            self.tree.selection_set(children)
            self._anchor_iid = children[0]
        self._update_sel_label()

    def _update_sel_label(self):
        n_sel = len(self.selected_indices())
        bits = []
        if n_sel:
            bits.append(f"{n_sel} selected")
        if self.edits:
            bits.append(f"{len(self.edits)} pending edit(s)")
        self.pending_lbl.configure(text="  |  ".join(bits))

    def _set_selected(self):
        indices = self.selected_indices()
        if not indices:
            return self.app.toast("select one or more items first", error=True)
        try:
            val = float(self.val_ent.get().strip())
        except ValueError:
            return self.app.toast("enter a valid number", error=True)
        self.stage_value(indices, val)

    def _zero_selected(self):
        indices = self.selected_indices()
        if not indices:
            return self.app.toast("select one or more items to zero", error=True)
        self.stage_value(indices, 0.0)

    def _edit_double(self, _event=None):
        sel = [int(iid) for iid in self.tree.selection()]
        if not sel:
            return
        idx = sel[0]
        cur = self.edits.get(idx)
        if cur is None:
            row = next((r for r in self.rows if int(r["index"]) == idx), {})
            cur = row.get("value", 0.0)
        val = simpledialog.askfloat("Set value", f"New value for [{idx}]:",
                                    initialvalue=float(cur or 0.0), parent=self)
        if val is not None:
            self.stage_value([idx], float(val))

    def _step(self, delta: int):
        nxt = max(0, self.offset + delta)
        if nxt != self.offset and nxt < self.total:
            self.offset = nxt
            self.reload()

    def apply_edits(self):
        if not self.edits:
            return self.app.toast("no edits to apply")
        fn = self.spec.get("on_apply")
        if callable(fn):
            fn(dict(self.edits), self.option_value(), self)
