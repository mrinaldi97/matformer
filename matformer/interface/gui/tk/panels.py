"""Tk plot panels and dashboard grid (Layer 3 — domain-agnostic)."""
import bisect
import colorsys
import json
import math
import time

import tkinter as tk
from tkinter import ttk

from matformer.interface.gui.core import exports
from matformer.interface.gui.core.panels import (AGGS, KINDS, SPLITS, SPEC_FIELDS, XAXES, Context,
                                       aggregate, axis_values, defaults, matches, panel_points)
from matformer.interface.gui.core.plot_math import (
    clean_xy as _clean_xy,
    clip_polyline as _clip_polyline,
    clip_segment as _clip_segment,
    clip_x as _clip_x,
    downsample as _downsample,
    fmt_tick as _fmt,
    interp_y as _interp_y,
    rgb_blend as _blend,
)
from matformer.interface.gui.tk import theme
from matformer.interface.gui.tk.components import component
from matformer.interface.gui.tk.export_dialog import open_export_dialog
from matformer.interface.gui.tk.widgets import ScrollBox, TableList, popup, tip
from matformer.utils.presentations.metrics import ema

PALETTE_LIGHT = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00",
                 "#56B4E9", "#8C564B", "#332288", "#117733", "#882255"]
PALETTE_DARK = ["#56B4E9", "#FF8C42", "#4CC38A", "#E392C2", "#F2C94C",
                "#79A6F6", "#D98A6C", "#B085F5", "#76D7C4", "#F5B7B1"]
PALETTE_CYCLE = PALETTE_DARK


def series_color(index, palette):
    """Colorblind-friendly distinct colors per run/series, adapted to light and dark themes."""
    cycle = PALETTE_DARK if palette.get("name") == "dark" else PALETTE_LIGHT
    if index < len(cycle):
        return cycle[index]
    hue = (index * 0.618033988749895) % 1.0
    sat, val = (0.62, 0.90) if palette.get("name") == "dark" else (0.72, 0.78)
    return hex_of(colorsys.hsv_to_rgb(hue, sat, val))


def hex_of(rgb):
    return "#%02x%02x%02x" % tuple(int(round(channel * 255)) for channel in rgb)


def _effective_smooth(spec) -> float:
    smooth = float(spec.get("smooth", 0.0) or 0.0)
    fetched = float(spec.get("_fetched_smooth", 0.0) or 0.0)
    if smooth <= 0.0 or fetched > 0.0:
        return 0.0
    return smooth


class TablePanel:
    """Table panel rendering either metric aggregates per run or a server-side Table RPC."""

    kind = "table"
    needs_axes = False

    def __init__(self, spec, context, page=None):
        self.spec, self.context, self.page = spec, context, page

    def widget(self, parent, app):
        frame = ttk.Frame(parent)
        table = TableList(app, frame, height=10)
        rows, columns = self._rows()
        table.headings(columns or ["value"])
        table.fill(rows, "no data")
        table.pack(fill="both", expand=True)
        bar = ttk.Frame(frame)
        bar.pack(fill="x", pady=2)
        ttk.Button(bar, text="Export…", style="Ghost.TButton",
                   command=lambda: _export_table_dialog(app, frame, self)).pack(side="right")
        return frame, table

    def _rows(self):
        if self.spec.get("source") == "rpc":
            payload = self.context.rpc(self.spec.get("method"), self.spec.get("params") or {})
            if isinstance(payload, dict) and payload.get("__table__"):
                return payload["rows"], payload["columns"]
            return [], ["value"]
        keys = [k for k in self.context.keys() if matches(k, self.spec.get("metrics", "*"))]
        columns = ["run"] + keys
        rows = []
        for run in self.context.runs():
            row = {"run": run}
            for key in keys:
                xs, ys = self.context.series(run, key)
                if ys:
                    _x, values = aggregate(list(zip(xs, ys)), self.spec.get("agg", "last"))
                    row[key] = values[0]
            rows.append(row)
        return rows, columns


def _export_table_dialog(app, parent, panel):
    rows, columns = panel._rows()
    if not rows:
        return app.toast("no table rows to export", error=True)
    title = panel.spec.get("title") or panel.spec.get("metrics") or "table"

    def _on_data(path, opts):
        exports.write_rows(path, rows, columns, title)
        app.toast(f"saved {path}")

    open_export_dialog(app, parent, {
        "title": f"Export · {title}",
        "modes": ("data",),
        "data": {
            "granularities": [("summary", "Table rows")],
            "default_granularity": "summary",
            "formats": ["CSV", "JSON", "HTML", "TXT"],
            "default_format": "CSV",
            "default_filename": exports.safe_filename(title, "table"),
        },
        "on_export_data": _on_data,
    })


class MiniPlot(tk.Canvas):
    def __init__(self, app, parent):
        palette = app.palette()
        super().__init__(parent, bg=palette["surface"], highlightthickness=0)
        self.app, self.kind, self.data = app, None, None
        self.bind("<Configure>", lambda e: self.redraw())
        app.register_paintable(self)

    def repaint(self, palette):
        try:
            self.configure(bg=palette["surface"])
        except tk.TclError:
            return
        self.redraw()

    def bars(self, edges, counts, title=""):
        self.kind, self.data = "bars", (edges, counts, title)
        self.redraw()

    def scatter(self, points, variance=None, title=""):
        self.kind, self.data = "scatter", (points, variance, title)
        self.redraw()

    def clear(self):
        self.kind, self.data = None, None
        self.redraw()

    def redraw(self):
        self.delete("all")
        p, w, h = self.app.palette(), self.winfo_width(), self.winfo_height()
        try:
            self.configure(bg=p["surface"])
        except tk.TclError:
            return
        if w < 40 or h < 40:
            return
        if not self.kind:
            self.create_text(w / 2, h / 2, text="Summary, histogram, scatter or outliers",
                             fill=p["faint"], font=("TkDefaultFont", 10))
            return
        left, top, right, bottom = 56, 26, w - 16, h - 38
        self.create_line(left, bottom, right, bottom, fill=p["border"])
        self.create_line(left, top, left, bottom, fill=p["border"])
        if self.kind == "bars":
            edges, counts, title = self.data
            high = max(counts) or 1
            width = (right - left) / max(len(counts), 1)
            for i, count in enumerate(counts):
                x0 = left + i * width + 1
                x1 = left + (i + 1) * width - 1
                y0 = bottom - (count / high) * (bottom - top)
                self.create_rectangle(x0, y0, x1, bottom, fill=p["accent"], outline="")
            for i in (0, len(counts) // 2, len(counts)):
                if 0 <= i < len(edges):
                    x = left + (i / max(len(counts), 1)) * (right - left)
                    self.create_text(x, bottom + 14, text=f"{edges[i]:.3g}", fill=p["muted"],
                                     font=("TkDefaultFont", 8))
            self.create_text(left, top - 10, anchor="w", text=title or f"max {high:.0f}",
                             fill=p["text"], font=("TkDefaultFont", 9, "bold"))
            self.create_text(right, top + 2, anchor="e", text=f"n={sum(counts):.0f}",
                             fill=p["muted"], font=("TkDefaultFont", 8))
        else:
            points, variance, title = self.data
            if not points:
                return
            xs = [one["x"] for one in points]
            ys = [one["y"] for one in points]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            spanx, spany = (x1 - x0) or 1, (y1 - y0) or 1
            for one in points:
                x = left + (one["x"] - x0) / spanx * (right - left)
                y = bottom - (one["y"] - y0) / spany * (bottom - top)
                self.create_oval(x - 3, y - 3, x + 3, y + 3, fill=p["accent"], outline="")
            self.create_text(left, top - 10, anchor="w", text=title or "scatter",
                             fill=p["text"], font=("TkDefaultFont", 9, "bold"))
            self.create_text(left - 6, bottom + 14, anchor="e", text=f"{x0:.3g}",
                             fill=p["muted"], font=("TkDefaultFont", 8))
            self.create_text(right, bottom + 14, anchor="e", text=f"{x1:.3g}",
                             fill=p["muted"], font=("TkDefaultFont", 8))
            self.create_text(left - 6, top, anchor="e", text=f"{y1:.3g}",
                             fill=p["muted"], font=("TkDefaultFont", 8))
            self.create_text(left - 6, bottom, anchor="e", text=f"{y0:.3g}",
                             fill=p["muted"], font=("TkDefaultFont", 8))


class TkPlotCanvas(tk.Canvas):
    """One panel, drawn cleanly with Tk primitives and full interaction."""

    _HOVER_THROTTLE_S = 0.03
    _MAX_HOVER_ROWS = 6

    def __init__(self, app, parent, spec, context, host, readout_cb=None,
                 origin_spec=None, height=250):
        palette = app.palette()
        super().__init__(parent, bg=palette["surface"], highlightthickness=0, bd=0,
                         height=height, takefocus=1)
        self.app, self.spec, self.context, self.host = app, spec, context, host
        self.page = getattr(host, "page", host)
        self.origin_spec = origin_spec if origin_spec is not None else spec
        self._readout_cb = readout_cb
        self.xlim = None
        self.full_xlim = None
        self._drag = None
        self._lines = []
        self._plot_bounds = None
        self._redraw_job = None
        self._lines_cache_key = None
        self._lines_cache_val = None
        self._hover_items = None
        self._hover_job = None
        self._last_hover_ts = 0.0
        self._pending_hover_x = None
        self.bind("<Configure>", lambda _e: self.schedule_redraw())
        self.bind("<Map>", lambda _e: self.schedule_redraw())
        self.bind("<Motion>", self._motion)
        self.bind("<Leave>", lambda _e: self._clear_hover())
        self.bind("<Button-1>", self._press)
        self.bind("<B1-Motion>", self._drag_motion)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<Double-1>", lambda _e: self.reset())
        self.bind("<Button-3>", self._menu)
        self.bind("<Control-Button-4>", lambda e: self._wheel(e, 1))
        self.bind("<Control-Button-5>", lambda e: self._wheel(e, -1))
        self.bind("<Control-MouseWheel>", self._wheel_event)
        for seq, d in (("<Control-plus>", 1), ("<Control-equal>", 1), ("<Control-KP_Add>", 1),
                       ("<Control-minus>", -1), ("<Control-KP_Subtract>", -1)):
            self.bind(seq, lambda _e, dir_=d: self._key_zoom(dir_))
        self.bind("<Enter>", lambda _e: self.focus_set())
        self.schedule_redraw()

    def invalidate_cache(self):
        self._lines_cache_key = None
        self._lines_cache_val = None

    def schedule_redraw(self, *, invalidate=False):
        if invalidate:
            self.invalidate_cache()
        if self._redraw_job is not None:
            try:
                self.after_cancel(self._redraw_job)
            except tk.TclError:
                pass
            self._redraw_job = None
        try:
            self._redraw_job = self.after_idle(self._run_scheduled_redraw)
        except tk.TclError:
            self._redraw_job = None

    def _run_scheduled_redraw(self):
        self._redraw_job = None
        try:
            if not self.winfo_exists():
                return
        except tk.TclError:
            return
        self._draw_now()

    def _series_version(self):
        page_data = getattr(self.page, "data", None)
        pver = page_data.get("_series_version", 0) if isinstance(page_data, dict) else 0
        hver = getattr(self.host, "_local_version", 0)
        return (pver, hver)

    def _visible_lines(self):
        smooth = _effective_smooth(self.spec)
        kind = self.spec.get("kind", "line")
        logy = bool(self.spec.get("logy")) and kind in ("line", "scatter")
        hires = bool(self.spec.get("hires") or getattr(self.host, "hires_enabled", False))
        width = max(120, self.winfo_width() - 76)
        width_bucket = 0 if hires else max(120, (width // 40) * 40)
        palette = self.app.palette()
        cache_key = (
            self._series_version(),
            self.xlim,
            round(smooth, 4),
            logy,
            hires,
            width_bucket,
            self.spec.get("focus"),
            kind,
            self.spec.get("metrics"),
            self.spec.get("split"),
            self.spec.get("agg"),
            self.spec.get("color"),
            palette.get("name"),
        )
        if cache_key == self._lines_cache_key and self._lines_cache_val is not None:
            lines, cached_full_xlim = self._lines_cache_val
            self.full_xlim = cached_full_xlim
            return lines

        max_pts = 0 if hires else min(2400, max(160, width_bucket * 2))
        lines = []
        full_lo, full_hi = None, None
        for index, (label, xs, ys, run, key) in enumerate(panel_points(self.spec, self.context)):
            x_values, values = _clean_xy(xs, ys, logy=logy)
            if not x_values:
                continue
            if smooth > 0.0 and len(values) > 1 and kind == "line":
                values = ema(values, smooth)
                if logy:
                    kept = [(x, y) for x, y in zip(x_values, values) if y > 0.0]
                    if not kept:
                        continue
                    x_values = [p[0] for p in kept]
                    values = [p[1] for p in kept]
            full_lo = x_values[0] if full_lo is None else min(full_lo, x_values[0])
            full_hi = x_values[-1] if full_hi is None else max(full_hi, x_values[-1])
            if self.xlim and kind in ("line", "scatter"):
                lo_x, hi_x = self.xlim
                if kind == "line":
                    x_values, values = _clip_x(x_values, values, lo_x, hi_x, logy=logy)
                else:
                    i0 = bisect.bisect_left(x_values, lo_x)
                    i1 = bisect.bisect_right(x_values, hi_x)
                    x_values, values = x_values[i0:i1], values[i0:i1]
            if not x_values:
                continue
            if max_pts > 0 and len(x_values) > max_pts and kind in ("line", "scatter"):
                x_values, values = _downsample(x_values, values, max_pts=max_pts)
            colour = self.spec.get("color") or series_color(index, palette)
            if self.spec.get("focus") and run and run != self.spec["focus"]:
                colour = _blend(colour, palette["surface"], 0.72)
            lines.append((label, x_values, values, colour, run, key))
        if full_lo is not None and full_hi is not None:
            self.full_xlim = (full_lo - 0.5, full_hi + 0.5) if full_lo == full_hi else (full_lo, full_hi)
        else:
            self.full_xlim = None
        self._lines_cache_key = cache_key
        self._lines_cache_val = (lines, self.full_xlim)
        return lines

    def _bounds(self, lines, kind):
        if kind == "bar":
            if not lines:
                return None
            ys = [line[2][-1] if line[2] else 0.0 for line in lines]
            low, high = -0.5, max(0.5, len(lines) - 0.5)
            y_low, y_high = min(min(ys), 0.0), max(max(ys), 0.0)
            if y_low == y_high:
                y_low, y_high = y_low - 0.5, y_high + 0.5
            pad = (y_high - y_low) * 0.08
            return low, high, y_low - pad, y_high + pad
        if kind == "histogram":
            ys = [y for _l, _x, yvals, _c, _r, _k in lines for y in yvals if math.isfinite(y)]
            if not ys:
                return None
            low, high = min(ys), max(ys)
            if low == high:
                low, high = low - 0.5, high + 0.5
            return low, high, 0.0, 1.0
        xs = [x for _l, xvals, _y, _c, _r, _k in lines for x in xvals]
        ys = [y for _l, _x, yvals, _c, _r, _k in lines for y in yvals]
        if not xs or not ys:
            return None
        if self.xlim:
            low, high = self.xlim
        else:
            low, high = min(xs), max(xs)
            if low == high:
                low, high = low - 0.5, high + 0.5
        logy = bool(self.spec.get("logy")) and kind in ("line", "scatter")
        if logy:
            ys = [math.log10(y) for y in ys if y > 0.0]
            if not ys:
                return None
        y_low, y_high = min(ys), max(ys)
        if y_low == y_high:
            delta = 0.5 if logy else (abs(y_low) * 0.1 if y_low != 0.0 else 0.5)
            y_low -= delta
            y_high += delta
        pad = (y_high - y_low) * 0.08
        return low, high, y_low - pad, y_high + pad

    def redraw(self):
        if self._redraw_job is not None:
            try:
                self.after_cancel(self._redraw_job)
            except tk.TclError:
                pass
            self._redraw_job = None
        self._draw_now()

    def _draw_now(self):
        self._hover_items = None
        if self._hover_job is not None:
            try:
                self.after_cancel(self._hover_job)
            except tk.TclError:
                pass
            self._hover_job = None
        self.delete("all")
        self._plot_bounds = None
        width, height = self.winfo_width(), self.winfo_height()
        if width < 70 or height < 60:
            return
        palette = self.app.palette()
        self.configure(bg=palette["surface"])
        lines = self._visible_lines()
        kind = self.spec.get("kind", "line")
        bounds = self._bounds(lines, kind)
        if bounds is None:
            self._lines = []
            page_data = getattr(self.page, "data", None)
            fetching = isinstance(page_data, dict) and page_data.get("_fetching")
            if fetching:
                msg = "loading…"
            elif self.spec.get("logy"):
                msg = "no positive data (Log-Y)"
            else:
                msg = "no data"
            self.create_text(width / 2, height / 2, text=msg,
                             fill=palette["muted"], font=("TkDefaultFont", 9))
            return
        low, high, y_low, y_high = bounds
        has_legend = bool(lines) and kind in ("line", "scatter")
        left, right = 60, 16
        top = 24 if has_legend else 12
        bottom = 28
        plot_w = max(1, width - left - right)
        plot_h = max(1, height - top - bottom)
        logy = bool(self.spec.get("logy")) and kind in ("line", "scatter")
        self._plot_bounds = (low, high, y_low, y_high, left, right, top, bottom, plot_w, plot_h, logy)

        x_span = (high - low) or 1.0
        y_span = (y_high - y_low) or 1.0

        def px(x):
            return left + (x - low) / x_span * plot_w

        def py(y):
            val = math.log10(y) if logy else y
            return top + (y_high - val) / y_span * plot_h

        grid_color = _blend(palette["border"], palette["surface"], 0.55)
        self.create_rectangle(left, top, left + plot_w, top + plot_h,
                              fill=palette["surface"], outline=palette["border"])

        if kind != "histogram":
            n_ticks = 4
            for i in range(n_ticks + 1):
                frac = i / n_ticks
                x = left + plot_w * frac
                y = top + plot_h * frac
                if 0 < i < n_ticks:
                    self.create_line(x, top + 1, x, top + plot_h - 1, fill=grid_color)
                    self.create_line(left + 1, y, left + plot_w - 1, y, fill=grid_color)
                if kind != "bar":
                    x_val = low + (high - low) * frac
                    anchor = "w" if i == 0 else ("e" if i == n_ticks else "center")
                    self.create_text(x, top + plot_h + 13, text=_fmt(x_val), anchor=anchor,
                                     fill=palette["muted"], font=("TkDefaultFont", 8))
                y_val = y_high - (y_high - y_low) * frac
                shown = (10.0 ** y_val) if logy else y_val
                self.create_text(left - 6, y, text=_fmt(shown), anchor="e",
                                 fill=palette["muted"], font=("TkDefaultFont", 8))

        if kind == "bar":
            self._draw_bars(lines, left, top, plot_w, plot_h, y_low, y_high, palette)
        elif kind == "histogram":
            self._draw_histogram(lines, left, top, plot_w, plot_h, palette)
        else:
            self._draw_series(lines, kind, px, py, palette, left, top, left + plot_w, top + plot_h)
            self._draw_top_legend(lines, left, plot_w, palette)
        self._lines = lines

    def _draw_series(self, lines, kind, px, py, palette, xmin, ymin, xmax, ymax):
        focus = self.spec.get("focus")
        for _label, xs, ys, colour, run, _key in lines:
            pts = [(px(x), py(y)) for x, y in zip(xs, ys)]
            if not pts:
                continue
            if kind == "scatter":
                for x, y in pts:
                    if xmin <= x <= xmax and ymin <= y <= ymax:
                        self.create_oval(x - 2.5, y - 2.5, x + 2.5, y + 2.5,
                                         fill=colour, outline=palette["surface"], width=0.5)
            elif len(pts) == 1:
                x, y = pts[0]
                if xmin <= x <= xmax and ymin <= y <= ymax:
                    self.create_oval(x - 4, y - 4, x + 4, y + 4,
                                     fill=colour, outline=palette["surface"], width=1.2)
            else:
                lw = 2.4 if (focus and run == focus) else 1.8
                for chunk in _clip_polyline(pts, xmin, ymin, xmax, ymax):
                    flat = [coord for pt in chunk for coord in pt]
                    self.create_line(*flat, fill=colour, width=lw, capstyle="round", joinstyle="round")

    def _draw_bars(self, lines, left, top, plot_w, plot_h, y_low, y_high, palette):
        count = max(1, len(lines))
        slot = plot_w / count
        y_span = (y_high - y_low) or 1.0
        zero = top + (y_high - 0.0) / y_span * plot_h
        zero = max(top, min(top + plot_h, zero))
        self.create_line(left, zero, left + plot_w, zero, fill=palette["border_strong"])
        for index, (label, _xs, ys, colour, _run, _key) in enumerate(lines):
            value = ys[-1] if ys else 0.0
            y = top + (y_high - value) / y_span * plot_h
            x0 = left + index * slot + slot * 0.14
            x1 = left + (index + 1) * slot - slot * 0.14
            self.create_rectangle(x0, min(y, zero), x1, max(y, zero), fill=colour, outline="")
            self.create_text((x0 + x1) / 2, top + plot_h + 13, text=label[:14],
                             fill=palette["muted"], font=("TkDefaultFont", 7))

    def _draw_histogram(self, lines, left, top, plot_w, plot_h, palette):
        values = [y for _label, _xs, ys, _c, _r, _k in lines for y in ys if math.isfinite(y)]
        if not values:
            return
        count = max(2, min(60, int(self.spec.get("bins", 30))))
        low, high = min(values), max(values)
        span = (high - low) or 1.0
        counts = [0] * count
        for value in values:
            index = min(count - 1, max(0, int((value - low) / span * count)))
            counts[index] += 1
        peak = max(counts) or 1
        slot = plot_w / count
        colour = self.spec.get("color") or series_color(0, palette)
        for index, number in enumerate(counts):
            x0 = left + index * slot
            x1 = max(x0 + 1, x0 + slot - 1)
            y = top + plot_h - (number / peak) * plot_h
            self.create_rectangle(x0, y, x1, top + plot_h, fill=colour, outline="")
        self.create_text(left - 6, top, text=str(peak), anchor="e",
                         fill=palette["muted"], font=("TkDefaultFont", 8))
        self.create_text(left - 6, top + plot_h, text="0", anchor="e",
                         fill=palette["muted"], font=("TkDefaultFont", 8))
        self.create_text(left, top + plot_h + 13, text=_fmt(low), anchor="w",
                         fill=palette["muted"], font=("TkDefaultFont", 8))
        self.create_text(left + plot_w, top + plot_h + 13, text=_fmt(high), anchor="e",
                         fill=palette["muted"], font=("TkDefaultFont", 8))

    def _draw_top_legend(self, lines, left, plot_w, palette):
        """Compact horizontal legend in the reserved top strip so curves are never obscured."""
        x = left + 2
        y = 11
        limit = left + plot_w - 34
        shown = 0
        # Strip shared project prefix ("project/") when every run belongs to the same project,
        # and include distinguishing metric names when a panel plots multiple metrics per run.
        runs = [r for _l, _x, _y, _c, r, _k in lines if r]
        keys = {k for _l, _x, _y, _c, _r, k in lines if k}
        prefixes = {r.split("/", 1)[0] + "/" for r in runs if "/" in r}
        shared_prefix = next(iter(prefixes)) if len(prefixes) == 1 and len(runs) == len(lines) else ""
        multi_metric = len(keys) > 1
        max_chars = 28 if len(lines) <= 2 else (24 if len(lines) <= 4 else 16)
        for label, _xs, _ys, colour, run, key in lines:
            short_run = run[len(shared_prefix):] if (run and shared_prefix and run.startswith(shared_prefix)) else (run or label)
            if multi_metric and key:
                short_key = key.split("/", 1)[0] if "/" in key and len({k.split("/", 1)[0] for k in keys}) == len(keys) else key
                raw = f"{short_run} ({short_key})"
            else:
                raw = short_run if run else label
            text = raw if len(raw) <= max_chars else raw[:max_chars - 1] + "…"
            est_w = 18 + int(len(text) * 5.6) + 10
            if shown > 0 and x + est_w > limit:
                rem = len(lines) - shown
                self.create_text(x + 2, y, text=f"+{rem}", anchor="w",
                                 fill=palette["muted"], font=("TkDefaultFont", 7, "bold"))
                break
            self.create_line(x, y, x + 11, y, fill=colour, width=2.4)
            self.create_text(x + 15, y, text=text, anchor="w", fill=palette["text"],
                             font=("TkDefaultFont", 7))
            x += est_w
            shown += 1

    # ── interaction ───────────────────────────────────────────────────────────
    def _nearest_all(self, px_x):
        if not self._plot_bounds or not self._lines:
            return None, []
        low, high, _yl, _yh, left, _r, _t, _b, plot_w, _ph, _logy = self._plot_bounds
        if not (left <= px_x <= left + plot_w):
            return None, []
        target = low + (px_x - left) / plot_w * (high - low)
        hits = []
        best_x = None
        best_dist = None
        for label, xs, ys, colour, _run, _key in self._lines:
            if not xs:
                continue
            pos = bisect.bisect_left(xs, target)
            cand = pos if pos < len(xs) else len(xs) - 1
            if pos > 0 and abs(xs[pos - 1] - target) < abs(xs[cand] - target):
                cand = pos - 1
            dist = abs(xs[cand] - target)
            x_val, y_val = xs[cand], ys[cand]
            hits.append((dist, label, x_val, y_val, colour))
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_x = x_val
        hits.sort(key=lambda item: item[0])
        return best_x, hits

    def _ensure_hover_items(self, palette):
        if self._hover_items is not None:
            return self._hover_items
        vline = self.create_line(0, 0, 0, 0, fill=palette["border_strong"],
                                 dash=(3, 3), state="hidden", tags="hover")
        markers = [
            self.create_oval(0, 0, 0, 0, fill=palette["accent"], outline=palette["surface"],
                             width=1.2, state="hidden", tags="hover")
            for _ in range(self._MAX_HOVER_ROWS)
        ]
        box = self.create_rectangle(0, 0, 0, 0, fill=palette["surface"],
                                    outline=palette["border_strong"], width=1,
                                    state="hidden", tags="hover")
        header = self.create_text(0, 0, text="", anchor="w", fill=palette["muted"],
                                  font=("TkDefaultFont", 8, "bold"), state="hidden", tags="hover")
        row_dots = [
            self.create_oval(0, 0, 0, 0, fill=palette["accent"], outline="",
                             state="hidden", tags="hover")
            for _ in range(self._MAX_HOVER_ROWS)
        ]
        row_texts = [
            self.create_text(0, 0, text="", anchor="w", fill=palette["text"],
                             font=("TkDefaultFont", 8), state="hidden", tags="hover")
            for _ in range(self._MAX_HOVER_ROWS)
        ]
        self._hover_items = {
            "vline": vline, "markers": markers, "box": box,
            "header": header, "dots": row_dots, "texts": row_texts,
        }
        return self._hover_items

    def _hide_hover_items(self):
        if not self._hover_items:
            return
        items = self._hover_items
        for cid in (items["vline"], items["box"], items["header"],
                    *items["markers"], *items["dots"], *items["texts"]):
            try:
                self.itemconfigure(cid, state="hidden")
            except tk.TclError:
                self._hover_items = None
                return

    def _motion(self, event):
        if not self._lines or not self._plot_bounds or self.spec.get("kind", "line") in ("bar", "histogram"):
            self._hide_hover_items()
            return
        self._pending_hover_x = event.x
        now = time.monotonic()
        elapsed = now - self._last_hover_ts
        if elapsed >= self._HOVER_THROTTLE_S:
            if self._hover_job is not None:
                try:
                    self.after_cancel(self._hover_job)
                except tk.TclError:
                    pass
                self._hover_job = None
            self._update_hover(event.x)
        elif self._hover_job is None:
            wait_ms = max(1, int((self._HOVER_THROTTLE_S - elapsed) * 1000))
            self._hover_job = self.after(wait_ms, self._flush_hover)

    def _flush_hover(self):
        self._hover_job = None
        if self._pending_hover_x is not None:
            self._update_hover(self._pending_hover_x)

    def _update_hover(self, px_x):
        self._last_hover_ts = time.monotonic()
        if not self._lines or not self._plot_bounds or self.spec.get("kind", "line") in ("bar", "histogram"):
            self._hide_hover_items()
            return
        best_x, hits = self._nearest_all(px_x)
        if best_x is None or not hits:
            self._hide_hover_items()
            if self._readout_cb is not None:
                self._readout_cb("")
            return
        palette = self.app.palette()
        items = self._ensure_hover_items(palette)
        low, high, y_low, y_high, left, _r, top, _b, plot_w, plot_h, logy = self._plot_bounds
        x_span = (high - low) or 1.0
        y_span = (y_high - y_low) or 1.0
        cx = left + (best_x - low) / x_span * plot_w
        self.coords(items["vline"], cx, top, cx, top + plot_h)
        self.itemconfigure(items["vline"], fill=palette["border_strong"], state="normal")
        shown_hits = hits[:self._MAX_HOVER_ROWS]
        for idx in range(self._MAX_HOVER_ROWS):
            marker = items["markers"][idx]
            if idx < len(shown_hits):
                _d, _label, hx, hy, colour = shown_hits[idx]
                if math.isfinite(hy) and (not logy or hy > 0.0):
                    px = left + (hx - low) / x_span * plot_w
                    yv = math.log10(hy) if logy else hy
                    py = top + (y_high - yv) / y_span * plot_h
                    if left <= px <= left + plot_w and top <= py <= top + plot_h:
                        self.coords(marker, px - 3.5, py - 3.5, px + 3.5, py + 3.5)
                        self.itemconfigure(marker, fill=colour, outline=palette["surface"], state="normal")
                        continue
            self.itemconfigure(marker, state="hidden")
        header = f"x = {_fmt(best_x)}"
        rows = [(f"{label[:20]}: {_fmt(hy)}", colour) for _d, label, _hx, hy, colour in shown_hits]
        max_len = max([len(header)] + [len(txt) + 3 for txt, _ in rows])
        box_w = min(260, max(108, int(max_len * 6.0) + 18))
        box_h = 18 + len(rows) * 14 + 4
        if cx + 10 + box_w <= left + plot_w:
            bx = cx + 10
        else:
            bx = max(left + 4, cx - 10 - box_w)
        by = top + 6
        self.coords(items["box"], bx, by, bx + box_w, by + box_h)
        self.itemconfigure(items["box"], fill=palette["surface"], outline=palette["border_strong"], state="normal")
        self.coords(items["header"], bx + 7, by + 9)
        self.itemconfigure(items["header"], text=header, fill=palette["muted"], state="normal")
        ry = by + 23
        for idx in range(self._MAX_HOVER_ROWS):
            dot = items["dots"][idx]
            txt_id = items["texts"][idx]
            if idx < len(rows):
                txt, colour = rows[idx]
                self.coords(dot, bx + 7, ry - 3, bx + 13, ry + 3)
                self.itemconfigure(dot, fill=colour, state="normal")
                self.coords(txt_id, bx + 18, ry)
                self.itemconfigure(txt_id, text=txt, fill=palette["text"], state="normal")
                ry += 14
            else:
                self.itemconfigure(dot, state="hidden")
                self.itemconfigure(txt_id, state="hidden")
        if self._readout_cb is not None:
            _d, top_lbl, top_x, top_y, _c = hits[0]
            self._readout_cb(f"x {_fmt(top_x)} · {_fmt(top_y)} ({top_lbl[:18]})")

    def _clear_hover(self):
        self._pending_hover_x = None
        if self._hover_job is not None:
            try:
                self.after_cancel(self._hover_job)
            except tk.TclError:
                pass
            self._hover_job = None
        self._hide_hover_items()
        if self._readout_cb is not None:
            self._readout_cb("")

    def _press(self, event):
        if event.num == 3:
            self._menu(event)
            return
        if not self._plot_bounds:
            return
        left, plot_w = self._plot_bounds[4], self._plot_bounds[8]
        if left <= event.x <= left + plot_w:
            self._drag = event.x

    def _drag_motion(self, event):
        if self._drag is None or not self._plot_bounds:
            return
        left, top, plot_w, plot_h = (self._plot_bounds[4], self._plot_bounds[6],
                                     self._plot_bounds[8], self._plot_bounds[9])
        x0 = max(left, min(left + plot_w, self._drag))
        x1 = max(left, min(left + plot_w, event.x))
        self.delete("drag")
        palette = self.app.palette()
        self.create_rectangle(min(x0, x1), top, max(x0, x1), top + plot_h,
                              fill=palette["accent_soft"], stipple="gray25",
                              outline=palette["accent"], width=1, tags="drag")

    def _release(self, event):
        if self._drag is None:
            return
        start, self._drag = self._drag, None
        self.delete("drag")
        if not self._plot_bounds or abs(event.x - start) < 6:
            return
        left, plot_w = self._plot_bounds[4], self._plot_bounds[8]
        x0 = max(left, min(left + plot_w, min(start, event.x)))
        x1 = max(left, min(left + plot_w, max(start, event.x)))
        if x1 - x0 < 4:
            return
        low, high = self._pixel_domain(x0, x1, left, plot_w)
        self.set_xlim(low, high, source=self)

    def _pixel_domain(self, x0, x1, left, plot_w):
        low, high = self.xlim or self.full_xlim or (0.0, 1.0)
        return (low + (x0 - left) / plot_w * (high - low),
                low + (x1 - left) / plot_w * (high - low))

    def _wheel(self, event, direction):
        if not self.full_xlim or not self._plot_bounds:
            return "break"
        left, plot_w = self._plot_bounds[4], self._plot_bounds[8]
        low, high = self.xlim or self.full_xlim
        factor = 0.8 if direction > 0 else 1.25
        anchor = low + max(0.0, min(1.0, (event.x - left) / plot_w)) * (high - low)
        self.set_xlim(anchor - (anchor - low) * factor, anchor + (high - anchor) * factor,
                      source=self)
        return "break"

    def _wheel_event(self, event):
        return self._wheel(event, 1 if event.delta > 0 else -1)

    def _key_zoom(self, direction):
        if not self.full_xlim:
            return "break"
        low, high = self.xlim or self.full_xlim
        factor = 0.8 if direction > 0 else 1.25
        mid = 0.5 * (low + high)
        half = 0.5 * (high - low) * factor
        self.set_xlim(mid - half, mid + half, source=self)
        return "break"

    def _menu(self, event):
        if hasattr(self.host, "_panel_menu"):
            self.host._panel_menu(event, self.origin_spec, self)

    def reset(self):
        self.set_xlim(None, None, source=self)

    def set_xlim(self, low, high, source=None):
        self.xlim = None if low is None else (low, high)
        self.schedule_redraw()
        xlink = getattr(self.host, "xlink", None)
        if xlink is not None and xlink.get() and source is not None:
            for _spec, canvas, _panel in getattr(self.host, "_canvases", []):
                if canvas is source or not isinstance(canvas, TkPlotCanvas):
                    continue
                if self.xlim is None:
                    canvas.xlim = None
                    canvas.schedule_redraw()
                else:
                    peer_range = canvas.full_xlim
                    if peer_range is not None and peer_range[1] >= self.xlim[0] and peer_range[0] <= self.xlim[1]:
                        canvas.xlim = self.xlim
                        canvas.schedule_redraw()


class DetachedPlotWindow(tk.Toplevel):
    """Full-size resizable standalone plot window with zoom, smoothing, Log-Y, Hi-res, and unified export."""

    def __init__(self, app, spec, context, page):
        super().__init__(app)
        self.app, self.context, self.page = app, context, page
        self._base_context = context
        self._hires_series = None
        self._local_version = 0
        self.spec = dict(spec)
        self.xlink = None
        self.hires_enabled = bool(self.spec.get("hires", False))
        title = self.spec.get("title") or self.spec.get("metrics") or "Plot"
        self.title(f"Plot · {title}")
        sw, sh = app.winfo_screenwidth(), app.winfo_screenheight()
        self.geometry(f"{min(920, int(sw * 0.78))}x{min(580, int(sh * 0.72))}")
        self.minsize(min(540, int(sw * 0.52)), min(360, int(sh * 0.45)))
        self.transient(app)

        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=10, pady=(8, 4))
        ttk.Label(bar, text="Smooth").pack(side="left")
        self.smooth_var = tk.DoubleVar(value=float(self.spec.get("smooth", 0.0) or 0.0))
        self.smooth_lbl = ttk.Label(bar, text=f"{self.smooth_var.get():.2f}", style="Muted.TLabel", width=4)
        scale = ttk.Scale(bar, from_=0.0, to=0.98, variable=self.smooth_var, length=120,
                          command=self._on_smooth)
        scale.pack(side="left", padx=(4, 2))
        self.smooth_lbl.pack(side="left", padx=(0, 8))

        self.logy_var = tk.BooleanVar(value=bool(self.spec.get("logy", False)))
        ttk.Checkbutton(bar, text="Log-Y", variable=self.logy_var,
                        command=self._on_opts).pack(side="left", padx=(0, 8))

        self.hires_var = tk.BooleanVar(value=self.hires_enabled)
        ttk.Checkbutton(bar, text="Hi-res", variable=self.hires_var,
                        command=self._on_hires).pack(side="left", padx=(0, 8))

        ttk.Label(bar, text="Kind").pack(side="left")
        self.kind_var = tk.StringVar(value=self.spec.get("kind", "line"))
        kind_cb = ttk.Combobox(bar, values=["line", "scatter", "bar", "histogram"],
                               textvariable=self.kind_var, state="readonly", width=10)
        kind_cb.pack(side="left", padx=(4, 8))
        kind_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_opts())

        ttk.Button(bar, text="Reset zoom", style="Ghost.TButton",
                   command=self._reset).pack(side="left", padx=2)
        ttk.Button(bar, text="Export…", style="Accent.TButton",
                   command=self._open_export).pack(side="right", padx=2)

        foot = ttk.Frame(self)
        foot.pack(side="bottom", fill="x", padx=10, pady=(2, 6))
        self.readout = ttk.Label(foot, text="", style="Muted.TLabel")
        self.readout.pack(side="left")
        ttk.Label(foot, text="Drag to zoom · Ctrl+Scroll / Ctrl± to zoom · Double-click to reset",
                  style="Faint.TLabel").pack(side="right")

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=10, pady=2)
        self.canvas = TkPlotCanvas(
            app, body, self.spec, self.context, self,
            readout_cb=lambda txt: self.readout.winfo_exists() and self.readout.configure(text=txt),
            height=420)
        self.canvas.pack(fill="both", expand=True)
        for seq, d in (("<Control-plus>", 1), ("<Control-equal>", 1), ("<Control-KP_Add>", 1),
                       ("<Control-minus>", -1), ("<Control-KP_Subtract>", -1)):
            self.bind(seq, lambda _e, dir_=d: self.canvas._key_zoom(dir_))
        self.bind("<Escape>", lambda _e: self.destroy())

    def notify_live_update(self):
        if not self.winfo_exists():
            return
        if not self.hires_enabled:
            self._local_version += 1
            self.canvas.schedule_redraw(invalidate=True)

    def _on_smooth(self, _val=None):
        v = round(float(self.smooth_var.get()), 2)
        self.smooth_lbl.configure(text=f"{v:.2f}")
        self.spec["smooth"] = v
        if self._hires_series is not None:
            self.spec["_fetched_smooth"] = 0.0
        self.canvas.schedule_redraw()

    def _on_opts(self):
        self.spec["logy"] = bool(self.logy_var.get())
        self.spec["kind"] = self.kind_var.get() or "line"
        self.canvas.schedule_redraw()

    def _on_hires(self):
        enabled = bool(self.hires_var.get())
        self.hires_enabled = enabled
        self.spec["hires"] = enabled
        if enabled:
            if self._hires_series is not None:
                self._use_hires_context()
            elif hasattr(self.page, "run"):
                self.page.run([{"handler": "runs_fetch_hires_panel"}],
                              {"spec": dict(self.spec), "on_data": self._got_hires})
        else:
            self.context = self._base_context
            self.canvas.context = self._base_context
            self.spec["_fetched_smooth"] = float((getattr(self.page, "data", None) or {}).get("_fetched_smooth") or 0.0)
            self._local_version += 1
            self.canvas.schedule_redraw(invalidate=True)

    def _got_hires(self, series_map):
        if not self.winfo_exists():
            return
        self._hires_series = dict(series_map or {})
        if self.hires_enabled:
            self._use_hires_context()

    def _use_hires_context(self):
        smap = self._hires_series or {}
        runs_list = sorted({r for r, _k in smap}) or self._base_context.runs()
        keys_list = sorted({k for _r, k in smap}) or self._base_context.keys()

        def _get_series(run, key):
            pts = smap.get((run, key)) or []
            return tuple(zip(*pts)) if pts else ([], [])

        hctx = Context(
            runs=lambda: list(runs_list),
            series=_get_series,
            keys=lambda: list(keys_list),
            config=self._base_context.config,
            rpc=self._base_context.rpc,
        )
        self.context = hctx
        self.canvas.context = hctx
        self.spec["_fetched_smooth"] = 0.0
        self._local_version += 1
        self.canvas.schedule_redraw(invalidate=True)

    def _reset(self):
        self.canvas.reset()

    def _open_export(self):
        if hasattr(self.page, "run"):
            self.page.run([{"handler": "runs_export"}],
                          {"panel": dict(self.spec), "parent": self, "context": self.context})

    def _panel_menu(self, event, _spec, _canvas):
        menu = tk.Menu(self, tearoff=0, **theme.menu_colors(self.app.palette()))
        menu.add_command(label="Reset zoom", command=self._reset)
        menu.add_command(label="Log Y", command=lambda: (
            self.logy_var.set(not self.logy_var.get()), self._on_opts()))
        menu.add_command(label="Hi-res", command=lambda: (
            self.hires_var.set(not self.hires_var.get()), self._on_hires()))
        menu.add_separator()
        menu.add_command(label="Export…", command=self._open_export)
        popup(menu, event.x_root, event.y_root)


def _plot_get(page, name, default=None):
    fn = page.getters.get(name)
    return fn() if fn else default


def _plot_bump(page):
    page.data["plot_state"] = int(page.data.get("plot_state") or 0) + 1
    page.paint("plot_state")


def _plot_state(page):
    page.data.setdefault("series", {})
    page.data.setdefault("ticked", set())
    page.data.setdefault("configs", {})
    page.data.setdefault("meta", {})
    page.data.setdefault("focus", None)
    page.data.setdefault("baseline", None)
    return page.data


def _plot_series(page, run, key):
    points = (page.data.get("series") or {}).get((run, key)) or []
    return tuple(zip(*points)) if points else ([], [])


# ── the plot grid ───────────────────────────────────────────────────────────────────────────
class _Getter:
    def __init__(self, page, name, default=None):
        self.page, self.name, self.default = page, name, default

    def get(self):
        return _plot_get(self.page, self.name, self.default)


class PlotGrid(ttk.Frame):
    """The panel canvas. Drawing, hover, zoom, detach and per-panel menus are canvas behaviour."""

    def __init__(self, app, parent, node, page):
        super().__init__(parent)
        self.app, self.page, self.node = app, page, node
        self.xlink = _Getter(page, "xlink", True)
        self._canvases = []
        self._tables = []
        self._cards = []
        self._layout_key = None
        self._last_domain_key = None
        self._rpc_cache = {}
        self._rpc_pending = set()
        self.box = ScrollBox(app, self, width=10)
        self.box.pack(fill="both", expand=True)
        self.grid = tk.Frame(self.box.inner, bg=app.palette()["bg"])
        self.grid.pack(fill="both", expand=True)
        app.register_paintable(self)

    @property
    def hires_enabled(self):
        return bool((self.page.data or {}).get("hires") or _plot_get(self.page, "hires", False))

    def repaint(self, palette):
        try:
            self.grid.configure(bg=palette["bg"])
        except tk.TclError:
            pass
        self._layout_key = None
        self.redraw()

    def refresh(self):
        self.redraw()

    def open_export(self, export_spec, parent=None):
        return open_export_dialog(self.app, parent or self, export_spec)

    def scroll_to_panel(self, spec):
        frame = next((f for s, f in self._cards if s is spec), None)
        if frame is None:
            return
        try:
            self.grid.update_idletasks()
            total_h = max(1, self.grid.winfo_height())
            frac = max(0.0, min(1.0, frame.winfo_y() / total_h))
            self.box.canvas.yview_moveto(frac)
        except tk.TclError:
            pass

    def focus_run(self, run_id):
        """Open a run directly in Run Inspector when available; also focus it in Runs & Compare."""
        state = _plot_state(self.page)
        matched = None
        for rid, meta in state["meta"].items():
            if run_id == rid or run_id in rid or run_id in (meta.get("run") or ""):
                matched = rid
                break
        target_id = matched or run_id
        if "run_detail" in getattr(self.app, "pages", {}):
            detail_page = self.app.pages["run_detail"]
            detail_page.data["pending_run_id"] = target_id
            already = getattr(self.app, "current", None) == "run_detail"
            self.app.select_page("run_detail")
            if already or not getattr(getattr(self.app, "server", None), "up", False):
                detail_page.run([{"handler": "run_detail_open"}], {"run_id": target_id})
            return
        if matched:
            state["ticked"].add(matched)
            state["focus"] = matched
            self.page.run([{"handler": "runs_fetch_series"}], {})
        self.page.paint()
        _plot_bump(self.page)

    def _active_runs(self):
        state = _plot_state(self.page)
        rendered = state.get("rendered_ticked")
        return sorted(rendered) if rendered is not None else sorted(state["ticked"])

    def context(self):
        state = _plot_state(self.page)
        return Context(
            runs=self._active_runs,
            series=lambda run, key: _plot_series(self.page, run, key),
            keys=lambda: sorted({key for (_run, key) in state["series"]}),
            config=lambda run: state["configs"].get(run, {}),
            rpc=lambda method, params=None: self._rpc_table(method, params))

    def _rpc_table(self, method, params):
        if not method:
            return None
        key = (method, json.dumps(params or {}, sort_keys=True, default=str))
        if key in self._rpc_cache:
            return self._rpc_cache[key]
        if key not in self._rpc_pending:
            self._rpc_pending.add(key)

            def _got(result, k=key):
                self._rpc_pending.discard(k)
                self._rpc_cache[k] = None if isinstance(result, tuple) else result
                if self.winfo_exists():
                    self.after_idle(self.redraw)

            self.app.server.call(method, params or {}, _got)
        return None

    def _panel_spec(self, spec):
        return {
            **spec,
            "focus": self.page.data.get("focus"),
            "baseline": self.page.data.get("baseline"),
            "_fetched_smooth": float(self.page.data.get("_fetched_smooth") or 0.0),
            "hires": self.hires_enabled,
        }

    def redraw(self):
        visible = [spec for spec in (self.page.data.get("panels") or [])
                   if spec.get("visible", True)]
        default_cols = int(self.node.get("default_cols", 2) or 2)
        columns = max(1, int(_plot_get(self.page, "cols", default_cols) or default_cols))
        xaxis = _plot_get(self.page, "xaxis", "step") or "step"
        domain_key = (tuple(self._active_runs()), xaxis)
        domain_changed = (self._last_domain_key is not None and domain_key != self._last_domain_key)
        self._last_domain_key = domain_key

        layout = (columns, tuple((id(spec), spec.get("span", 1), spec.get("kind", "line"),
                                  spec.get("title") or spec.get("metrics", ""))
                                 for spec in visible))
        if layout == self._layout_key and (self._canvases or self._tables):
            for spec, canvas, _panel in self._canvases:
                canvas.spec.clear()
                canvas.spec.update(self._panel_spec(spec))
                if domain_changed:
                    canvas.xlim = None
                canvas.schedule_redraw()
            for spec, table, panel in self._tables:
                panel.spec.clear()
                panel.spec.update(self._panel_spec(spec))
                rows, cols = panel._rows()
                table.headings(cols or ["value"])
                table.fill(rows, "no data")
            self._notify_detached()
            return
        self._layout_key = layout
        for widget in self.grid.winfo_children():
            widget.destroy()
        self._canvases = []
        self._tables = []
        self._cards = []
        if not visible:
            ttk.Label(self.grid, text="No visible plots — click + Add plot… or tick runs to plot",
                      style="Muted.TLabel").grid(row=0, column=0, pady=36, columnspan=4)
            return
        context = self.context()
        palette = self.app.palette()
        cell = 0
        for spec in visible:
            panel_spec = self._panel_spec(spec)
            is_table = panel_spec.get("kind") == "table"
            panel = TablePanel(panel_spec, context, self.page) if is_table else None
            frame = tk.Frame(self.grid, bg=palette["surface"],
                             highlightbackground=palette["border"], highlightthickness=1)
            span = min(columns, max(1, int(spec.get("span", 1) or 1)))
            if cell % columns + span > columns:
                cell += columns - (cell % columns)
            frame.grid(row=cell // columns, column=cell % columns, columnspan=span, sticky="nsew",
                       padx=4, pady=4)
            cell += span
            self._cards.append((spec, frame))
            head = ttk.Frame(frame)
            head.pack(fill="x")
            title = ttk.Label(head, text=spec.get("title") or spec.get("metrics", ""),
                              style="Head.TLabel")
            title.pack(side="left", padx=6, pady=3)
            readout = ttk.Label(head, text="", style="Muted.TLabel")
            readout.pack(side="left", padx=6)
            for glyph, action, doc in (
                    ("✕", lambda s=spec: self.page.run(
                        [{"handler": "runs_del_panel"}], {"panel": s}), "Remove plot"),
                    ("⧉", lambda s=spec: self.page.run(
                        [{"handler": "runs_dup_panel"}], {"panel": s}), "Duplicate plot"),
                    ("✎", lambda s=spec: self.page.run(
                        [{"handler": "runs_edit_panel"}], {"panel": s}), "Edit plot"),
                    ("⤢", lambda s=spec: self._resize(s), "Cycle width"),
                    ("↗", lambda s=spec: self._detach_panel(s), "Detach to window…")):
                button = ttk.Button(head, text=glyph, width=2, style="Ghost.TButton",
                                    command=action)
                button.pack(side="right")
                tip(button, doc)
            title.bind("<Button-3>", lambda e, s=spec: self._panel_menu(e, s, self._canvas_of(s)))
            body = tk.Frame(frame, bg=palette["surface"])
            body.pack(fill="both", expand=True)
            if not is_table:
                canvas = TkPlotCanvas(
                    self.app, body, panel_spec, context, self,
                    readout_cb=lambda txt, lbl=readout: lbl.winfo_exists() and lbl.configure(text=txt),
                    origin_spec=spec)
                canvas.pack(fill="both", expand=True)
                self._canvases.append((spec, canvas, panel))
            else:
                widget = panel.widget(body, self.app)
                if isinstance(widget, tuple):
                    widget[0].pack(fill="both", expand=True)
                    self._tables.append((spec, widget[1], panel))
                elif widget is not None:
                    widget.pack(fill="both", expand=True)
        for index in range(columns):
            self.grid.grid_columnconfigure(index, weight=1)

    def _resize(self, spec):
        spec["span"] = 1 + (int(spec.get("span", 1) or 1)) % 3
        _plot_bump(self.page)

    def _notify_detached(self):
        alive = []
        for win in getattr(self, "_detached", ()):
            try:
                if win.winfo_exists():
                    win.notify_live_update()
                    alive.append(win)
            except tk.TclError:
                pass
        self._detached = alive

    def _detach_panel(self, spec):
        win = DetachedPlotWindow(self.app, self._panel_spec(spec), self.context(), self.page)
        self._detached = getattr(self, "_detached", [])
        self._detached.append(win)
        return win

    def _panel_menu(self, event, spec, canvas=None):
        menu = tk.Menu(self, tearoff=0, **theme.menu_colors(self.app.palette()))
        target_canvas = canvas if isinstance(canvas, TkPlotCanvas) else self._canvas_of(spec)
        menu.add_command(label="Detach to window…", command=lambda s=spec: self._detach_panel(s))
        menu.add_command(label="Reset zoom", command=lambda c=target_canvas: c and c.reset())
        menu.add_separator()
        menu.add_command(label="Export…",
                         command=lambda s=spec: self.page.run(
                             [{"handler": "runs_export"}], {"panel": dict(self._panel_spec(s))}))
        menu.add_separator()
        menu.add_command(label="Toggle Log Y", command=lambda s=spec: (
            s.update(logy=not s.get("logy")), _plot_bump(self.page)))
        kind_menu = tk.Menu(menu, tearoff=0, **theme.menu_colors(self.app.palette()))
        for kind in KINDS:
            kind_menu.add_command(label=kind,
                                  command=lambda k=kind, s=spec: (s.update(kind=k), _plot_bump(self.page)))
        menu.add_cascade(label="Plot kind", menu=kind_menu)
        menu.add_command(label="Cycle width (1 / 2 / 3)", command=lambda s=spec: self._resize(s))
        menu.add_separator()
        menu.add_command(label="Edit panel…",
                         command=lambda s=spec: self.page.run([{"handler": "runs_edit_panel"}], {"panel": s}))
        menu.add_command(label="Remove panel",
                         command=lambda s=spec: self.page.run([{"handler": "runs_del_panel"}], {"panel": s}))
        popup(menu, event.x_root, event.y_root)

    def _canvas_of(self, spec):
        return next((canvas for s, canvas, _panel in self._canvases if s is spec), None)


@component("plot_grid")
def plot_grid(app, parent, node, page):
    return PlotGrid(app, parent, node, page)


