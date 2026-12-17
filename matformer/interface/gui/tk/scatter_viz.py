"""Domain-agnostic 2D/3D interactive scatter/trajectory canvas consuming Plot / Plot3D payloads."""
from __future__ import annotations

import math
import tkinter as tk
from tkinter import filedialog, ttk

from matformer.interface.gui.core.plot_math import clip_polyline
from matformer.interface.gui.tk import theme
from matformer.utils.presentations.viz_objects import Plot, Plot3D

PALETTE_COLORS = (
    "#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed",
    "#0891b2", "#db2777", "#65a30d", "#ea580c", "#4f46e5",
    "#0d9488", "#9333ea", "#b91c1c", "#1d4ed8", "#15803d",
)

_CURSORS = {
    "select": "arrow",
    "pan": "fleur",
    "zoom": "sizing",
    "pin": "crosshair",
}


class InteractivePlotCanvas(ttk.Frame):
    """Reusable 2D/3D scatter, histogram, and trajectory widget."""

    def __init__(
        self,
        app,
        parent,
        *,
        on_point_click=None,
        on_coord_click=None,
        on_region_select=None,
        on_export_gif=None,
        on_detach=None,
        on_context_menu=None,
        height: int = 340,
    ):
        super().__init__(parent)
        self.app = app
        self.on_point_click = on_point_click
        self.on_coord_click = on_coord_click
        self.on_region_select = on_region_select
        self.on_export_gif = on_export_gif
        self.on_detach = on_detach
        self.on_context_menu = on_context_menu

        self._plot: Plot | Plot3D | None = None
        self._raw_payload: dict | None = None
        self._tool_var = tk.StringVar(value="pan")
        self._mode_3d = False
        self._elev = 24.0
        self._azim = 35.0
        self._zoom = 1.0
        self._pan = [0.0, 0.0]
        self._bounds = (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
        self._screen_pts: list[dict] = []
        self._selected_ids: set = set()
        self._highlighted_id = None
        self._drag_mode: str | None = None
        self._drag_start = None
        self._drag_rect = None
        self._hover_idx: int | None = None
        self._hover_items: list[int] = []
        self._pin_counter = 0

        self._trajectory: list[dict] = []
        self._traj_step = tk.IntVar(value=0)
        self._traj_playing = False
        self._traj_job = None
        self._mirrors: list[InteractivePlotCanvas] = []

        self._build(height)
        app.register_paintable(self)
        self.repaint(app.palette())

    def _build(self, height: int):
        head = ttk.Frame(self)
        head.pack(fill="x", pady=(0, 2))
        self.title_lbl = ttk.Label(head, text="", style="Head.TLabel")
        self.title_lbl.pack(side="left", padx=(0, 8))
        if self.on_detach is not None:
            ttk.Button(head, text="Detach Plot", style="Ghost.TButton",
                       command=self.on_detach).pack(side="right")
        bar = ttk.Frame(self)
        bar.pack(fill="x", pady=(0, 3))

        self._tool_btns = {}
        tools_box = ttk.Frame(bar)
        tools_box.pack(side="left", padx=(0, 6))
        for mode, label in (("pan", "Move"), ("select", "Select"), ("zoom", "Zoom"), ("pin", "Pin +")):
            btn = ttk.Button(
                tools_box, text=label, style="Ghost.TButton", width=6,
                command=lambda m=mode: self.set_tool(m),
            )
            btn.pack(side="left", padx=(0, 2))
            self._tool_btns[mode] = btn

        ttk.Button(bar, text="Reset", style="Ghost.TButton",
                   command=self.reset_view).pack(side="left", padx=(4, 2))
        bar2 = ttk.Frame(self)
        bar2.pack(fill="x", pady=(0, 3))
        ttk.Button(bar2, text="Clear sel", style="Ghost.TButton",
                   command=self.clear_selection).pack(side="left", padx=(0, 2))
        ttk.Button(bar2, text="Clear pins", style="Ghost.TButton",
                   command=self.clear_overlays).pack(side="left", padx=(0, 2))
        ttk.Button(bar2, text="Export…", style="Ghost.TButton",
                   command=self._export_menu).pack(side="left", padx=(0, 2))

        self.canvas = tk.Canvas(self, height=height, highlightthickness=1, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _e: self.redraw())
        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<Leave>", lambda _e: self._clear_hover())
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<ButtonPress-3>", self._on_pan_press)
        self.canvas.bind("<B3-Motion>", self._on_pan_drag)
        self.canvas.bind("<ButtonRelease-3>", self._on_pan_release)
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<Button-4>", self._on_wheel)
        self.canvas.bind("<Button-5>", self._on_wheel)
        for seq, factor in (("<Control-plus>", 1.2), ("<Control-equal>", 1.2), ("<Control-KP_Add>", 1.2),
                            ("<Control-minus>", 1.0 / 1.2), ("<Control-KP_Subtract>", 1.0 / 1.2)):
            self.canvas.bind(seq, lambda _e, f=factor: self._zoom_by(f))
        self.canvas.bind("<Enter>", lambda _e: self.canvas.focus_set())

        self._replay_bar = ttk.Frame(self)
        self._play_btn = ttk.Button(self._replay_bar, text="Play", width=8,
                                    style="Ghost.TButton", command=self._toggle_play)
        self._play_btn.pack(side="left", padx=(0, 4))
        self._step_scale = ttk.Scale(
            self._replay_bar, from_=0, to=0, orient="horizontal",
            variable=self._traj_step, command=self._on_scrub,
        )
        self._step_scale.pack(side="left", fill="x", expand=True, padx=4)
        self._traj_lbl = ttk.Label(self._replay_bar, text="", style="Muted.TLabel")
        self._traj_lbl.pack(side="left", padx=6)
        if self.on_export_gif is not None:
            ttk.Button(self._replay_bar, text="Export GIF…", style="Ghost.TButton",
                       command=self.on_export_gif).pack(side="right", padx=(4, 0))

        self.readout = ttk.Label(self, text="No data loaded.", anchor="w", font=("TkDefaultFont", 9))
        self.readout.pack(fill="x", pady=(3, 0))
        self.set_tool("pan")

    # ── Tool modes ──────────────────────────────────────────────────────────
    def set_tool(self, mode: str):
        if mode not in _CURSORS:
            mode = "pan"
        self._tool_var.set(mode)
        for key, btn in self._tool_btns.items():
            btn.configure(style="Accent.TButton" if key == mode else "Ghost.TButton")
        try:
            self.canvas.configure(cursor=_CURSORS[mode])
        except tk.TclError:
            pass
        hints = {
            "pan": "Move mode: drag to pan/rotate · wheel to zoom · switch to Select or Pin + for clicks",
            "select": "Select mode: click point to inspect · drag box to select cluster",
            "zoom": "Zoom mode: drag box to zoom in · right-click to zoom out · wheel to zoom",
            "pin": "Pin mode: click any spot to drop a cross & compute inverse model coordinates",
        }
        if self._plot is not None:
            self.readout.configure(text=hints[mode])

    # ── Public API ──────────────────────────────────────────────────────────
    def set_plot(self, payload: Plot | Plot3D | dict | None):
        if payload is None:
            self._plot = None
            self._raw_payload = None
            self.title_lbl.configure(text="")
            self.readout.configure(text="No data loaded.")
            self.redraw()
            return
        if isinstance(payload, dict):
            self._raw_payload = payload
            self._plot = Plot.from_dict(payload)
        else:
            self._plot = payload
            self._raw_payload = payload.asdict()
        self._mode_3d = isinstance(self._plot, Plot3D) or any(
            s.z is not None for s in (*self._plot.series, *self._plot.overlays)
        )
        if isinstance(self._plot, Plot3D):
            self._elev = self._plot.elevation
            self._azim = self._plot.azimuth
        self.title_lbl.configure(text=self._plot.title or "")
        self._selected_ids.clear()
        self._highlighted_id = None
        self._compute_bounds()
        self.reset_view()
        self._sync_mirrors("set_plot", self._raw_payload)

    def sync_from(self, other, *, mirror: bool = True):
        if getattr(other, "_raw_payload", None) is not None:
            self.set_plot(other._raw_payload)
        if mirror and hasattr(other, "_mirrors") and self not in other._mirrors:
            other._mirrors.append(self)

    def _sync_mirrors(self, method_name: str, *args, **kwargs):
        alive = []
        for m in self._mirrors:
            try:
                if m.winfo_exists():
                    getattr(m, method_name)(*args, **kwargs)
                    alive.append(m)
            except tk.TclError:
                pass
        self._mirrors = alive

    def _zoom_by(self, factor: float):
        if self._plot is None:
            return "break"
        self._zoom = max(0.2, min(40.0, self._zoom * factor))
        self.redraw()
        return "break"

    def open_detached(self, title: str = "Plot", controls: list[dict] | None = None):
        """Open a decorated floating window containing a compact synced control bar + live mirrored plot."""
        win = tk.Toplevel(self.app)
        win.title(title or (self._plot.title if self._plot else "Plot"))
        sw, sh = self.app.winfo_screenwidth(), self.app.winfo_screenheight()
        win.geometry(f"{min(1040, int(sw * 0.78))}x{min(680, int(sh * 0.78))}")
        win.minsize(min(600, int(sw * 0.52)), min(420, int(sh * 0.50)))
        win.configure(bg=self.app.palette()["bg"])

        if controls:
            cbar = ttk.Frame(win, padding=(8, 6, 8, 2))
            cbar.pack(fill="x")
            for item in controls:
                kind = item.get("kind", "button")
                if kind == "label":
                    ttk.Label(cbar, text=item.get("text", ""), style="Muted.TLabel").pack(side="left", padx=(4, 2))
                elif kind == "combo":
                    var = tk.StringVar(value=str(item.get("value", "")))
                    cb = ttk.Combobox(cbar, values=list(item.get("values") or ()),
                                      textvariable=var, width=int(item.get("width", 14)),
                                      state="readonly" if item.get("readonly", True) else "normal")
                    cb.pack(side="left", padx=2)
                    on_ch = item.get("on_change")
                    if callable(on_ch):
                        cb.bind("<<ComboboxSelected>>", lambda _e, v=var, fn=on_ch: fn(v.get()))
                elif kind == "check":
                    var = tk.BooleanVar(value=bool(item.get("value", False)))
                    on_ch = item.get("on_change")
                    ttk.Checkbutton(
                        cbar, text=item.get("text", ""), variable=var,
                        command=(lambda v=var, fn=on_ch: fn(bool(v.get()))) if callable(on_ch) else None,
                    ).pack(side="left", padx=(6, 2))
                elif kind == "button":
                    ttk.Button(
                        cbar, text=item.get("text", ""), width=item.get("width"),
                        style="Accent.TButton" if item.get("primary") else "Ghost.TButton",
                        command=item.get("command"),
                    ).pack(side="left", padx=2)

        body = ttk.Frame(win, padding=8)
        body.pack(fill="both", expand=True)
        mirror = InteractivePlotCanvas(
            self.app, body,
            on_point_click=self.on_point_click,
            on_coord_click=self.on_coord_click,
            on_region_select=self.on_region_select,
            on_export_gif=self.on_export_gif,
            on_detach=None,
            on_context_menu=self.on_context_menu,
            height=460,
        )
        mirror.pack(fill="both", expand=True)
        if self._raw_payload is not None:
            mirror.set_plot(self._raw_payload)
        elif self._plot is not None:
            mirror.set_plot(self._plot.asdict())
        if self._trajectory:
            mirror.set_trajectory(self._trajectory)
        try:
            mirror.set_readout(self.readout.cget("text"))
        except tk.TclError:
            pass
        self._mirrors.append(mirror)
        for seq, factor in (("<Control-plus>", 1.2), ("<Control-equal>", 1.2), ("<Control-KP_Add>", 1.2),
                            ("<Control-minus>", 1.0 / 1.2), ("<Control-KP_Subtract>", 1.0 / 1.2)):
            win.bind(seq, lambda _e, f=factor, m=mirror: m._zoom_by(f))
        win.bind("<Escape>", lambda _e: win.destroy())
        return win

    def set_bars(self, edges: list[float], counts: list[float], title: str = "Histogram"):
        xs = [(edges[i] + edges[i + 1]) * 0.5 for i in range(min(len(counts), max(0, len(edges) - 1)))]
        p = Plot(kind="hist", title=title, x_label="value", y_label="count")
        p.add_series("count", xs, counts[:len(xs)], kind="hist", color=PALETTE_COLORS[0])
        self.set_plot(p)

    def add_overlay_points(self, name: str, points: list[dict], *, color: str = "#111111",
                           marker: str = "x", kind: str = "cross", append: bool = False):
        if self._plot is None:
            self._plot = Plot(kind="scatter", title="Projection")
        existing = next((o for o in self._plot.overlays if o.name == name), None)
        xs = [float(pt["x"]) for pt in points]
        ys = [float(pt["y"]) for pt in points]
        has_z = any("z" in pt and pt["z"] is not None for pt in points)
        zs = [float(pt.get("z", 0.0)) for pt in points] if has_z else None
        ids = [pt.get("id", f"{name}:{i}") for i, pt in enumerate(points)]
        labels = [str(pt.get("label", "")) for pt in points]
        texts = [str(pt.get("text", "")) for pt in points]
        meta = [dict(pt) for pt in points]

        if append and existing is not None:
            existing.x.extend(xs)
            existing.y.extend(ys)
            if existing.z is not None or zs is not None:
                if existing.z is None:
                    existing.z = [0.0] * (len(existing.x) - len(xs))
                existing.z.extend(zs if zs is not None else [0.0] * len(xs))
            existing.ids.extend(ids)
            existing.labels.extend(labels)
            existing.texts.extend(texts)
            existing.meta.extend(meta)
        else:
            self._plot.overlays = [o for o in self._plot.overlays if o.name != name]
            self._plot.add_overlay(
                name, xs, ys, z=zs, kind=kind, color=color, marker=marker, size=7.0,
                ids=ids, labels=labels, texts=texts, meta=meta,
            )
        self.redraw()
        self._sync_mirrors("add_overlay_points", name, points, color=color, marker=marker, kind=kind, append=append)

    def clear_overlays(self, name: str | None = None):
        if self._plot is None:
            return
        if name is None:
            self._plot.overlays = [o for o in self._plot.overlays if o.name == "_trajectory"]
        else:
            self._plot.overlays = [o for o in self._plot.overlays if o.name != name]
        self.redraw()
        self._sync_mirrors("clear_overlays", name)

    def highlight_point(self, point_id):
        self._highlighted_id = str(point_id) if point_id is not None else None
        self.redraw()
        self._sync_mirrors("highlight_point", point_id)
        if self._highlighted_id is not None:
            hit = next((pt for pt in self._screen_pts if str(pt.get("id")) == self._highlighted_id), None)
            if hit:
                self._draw_hover_box(hit)
                self.readout.configure(
                    text=f"Highlighted id={hit['id']}  label={hit.get('label') or '-'}  "
                         f"({hit['x']:.3f}, {hit['y']:.3f})  {(hit.get('text') or '')[:80]}"
                )

    def set_trajectory(self, steps: list[dict], *, auto_show: bool = True):
        self._stop_play()
        self._trajectory = list(steps or [])
        if self._trajectory and auto_show:
            self._step_scale.configure(from_=0, to=max(0, len(self._trajectory) - 1))
            self._traj_step.set(len(self._trajectory) - 1)
            if not self._replay_bar.winfo_ismapped():
                self._replay_bar.pack(fill="x", pady=(3, 0), before=self.readout)
            self._sync_trajectory_overlay()
        else:
            if self._replay_bar.winfo_ismapped():
                self._replay_bar.pack_forget()
            if self._plot is not None:
                self._plot.overlays = [o for o in self._plot.overlays if o.name != "_trajectory"]
            self.redraw()
        self._sync_mirrors("set_trajectory", steps, auto_show=auto_show)

    def reset_view(self):
        self._zoom = 1.0
        self._pan = [0.0, 0.0]
        if isinstance(self._plot, Plot3D):
            self._elev = self._plot.elevation
            self._azim = self._plot.azimuth
        self.redraw()

    def clear_selection(self):
        self._selected_ids.clear()
        self._highlighted_id = None
        self.redraw()

    def set_readout(self, text: str):
        self.readout.configure(text=text)

    def repaint(self, p):
        self.canvas.configure(bg=p["surface"], highlightbackground=p["border"])
        self.redraw()

    # ── Geometry & drawing ──────────────────────────────────────────────────
    def _compute_bounds(self):
        if self._plot is None:
            self._bounds = (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
            return
        xs, ys, zs = [], [], []
        for s in (*self._plot.series, *self._plot.overlays):
            xs.extend(float(v) for v in s.x)
            ys.extend(float(v) for v in s.y)
            if s.z is not None:
                zs.extend(float(v) for v in s.z)

        def _span(vals):
            if not vals:
                return -1.0, 1.0
            lo, hi = min(vals), max(vals)
            if abs(hi - lo) < 1e-9:
                return lo - 1.0, hi + 1.0
            pad = (hi - lo) * 0.08
            return lo - pad, hi + pad

        x0, x1 = _span(xs)
        y0, y1 = _span(ys)
        z0, z1 = _span(zs) if zs else (-1.0, 1.0)
        self._bounds = (x0, x1, y0, y1, z0, z1)

    def _view_bounds_2d(self):
        x0, x1, y0, y1, _, _ = self._bounds
        cx, cy = (x0 + x1) * 0.5 + self._pan[0], (y0 + y1) * 0.5 + self._pan[1]
        hw = (x1 - x0) * 0.5 / max(self._zoom, 0.05)
        hh = (y1 - y0) * 0.5 / max(self._zoom, 0.05)
        return cx - hw, cx + hw, cy - hh, cy + hh

    def _to_screen_2d(self, x: float, y: float, w: int, h: int, pad=(48, 18, 32, 22)):
        pl, pr, pb, pt = pad
        vx0, vx1, vy0, vy1 = self._view_bounds_2d()
        pw = max(1.0, w - pl - pr)
        ph = max(1.0, h - pt - pb)
        sx = pl + (x - vx0) / max(vx1 - vx0, 1e-12) * pw
        sy = pt + (1.0 - (y - vy0) / max(vy1 - vy0, 1e-12)) * ph
        return sx, sy

    def _to_data_2d(self, sx: float, sy: float, w: int, h: int, pad=(48, 18, 32, 22)):
        pl, pr, pb, pt = pad
        vx0, vx1, vy0, vy1 = self._view_bounds_2d()
        pw = max(1.0, w - pl - pr)
        ph = max(1.0, h - pt - pb)
        x = vx0 + (sx - pl) / pw * (vx1 - vx0)
        y = vy0 + (1.0 - (sy - pt) / ph) * (vy1 - vy0)
        return x, y

    def _project_3d(self, x: float, y: float, z: float, w: int, h: int):
        x0, x1, y0, y1, z0, z1 = self._bounds
        nx = 2.0 * (x - x0) / max(x1 - x0, 1e-12) - 1.0
        ny = 2.0 * (y - y0) / max(y1 - y0, 1e-12) - 1.0
        nz = 2.0 * (z - z0) / max(z1 - z0, 1e-12) - 1.0
        az = math.radians(self._azim)
        el = math.radians(self._elev)
        ca, sa = math.cos(az), math.sin(az)
        ce, se = math.cos(el), math.sin(el)
        rx = nx * ca - nz * sa
        rz1 = nx * sa + nz * ca
        ry = ny * ce - rz1 * se
        rz = ny * se + rz1 * ce
        cam = 3.4
        scale = min(w, h) * 0.34 * self._zoom
        persp = cam / max(0.6, cam - rz)
        sx = w * 0.5 + rx * scale * persp
        sy = h * 0.5 - ry * scale * persp
        return sx, sy, rz

    def redraw(self):
        if not self.canvas.winfo_exists():
            return
        c = self.canvas
        c.delete("all")
        self._screen_pts = []
        self._hover_items = []
        w = max(200, c.winfo_width() or 520)
        h = max(160, c.winfo_height() or 320)
        p = self.app.palette()
        if self._plot is None:
            c.create_text(w * 0.5, h * 0.5, text="No plot data yet. Choose an address and click Plot.",
                          fill=p["muted"], font=("TkDefaultFont", 10))
            return
        if self._mode_3d:
            self._draw_3d(c, w, h, p)
        elif self._plot.kind in ("hist", "bar"):
            self._draw_bars(c, w, h, p)
        else:
            self._draw_2d(c, w, h, p)

    def _draw_bars(self, c, w: int, h: int, p: dict):
        pad = (48, 18, 32, 22)
        pl, pr, pb, pt = pad
        vx0, vx1, vy0, vy1 = self._view_bounds_2d()
        vy0 = min(0.0, vy0)
        self._draw_axes_2d(c, w, h, p, pad, (vx0, vx1, vy0, vy1))
        for si, s in enumerate(self._plot.series):
            color = s.color or PALETTE_COLORS[si % len(PALETTE_COLORS)]
            n = min(len(s.x), len(s.y))
            if not n:
                continue
            bw = max(2.0, (w - pl - pr) / max(n, 1) * 0.82)
            for i in range(n):
                sx, sy = self._to_screen_2d(s.x[i], s.y[i], w, h, pad)
                _, sy0 = self._to_screen_2d(s.x[i], 0.0, w, h, pad)
                c.create_rectangle(sx - bw * 0.5, sy, sx + bw * 0.5, sy0, fill=color, outline="")

    def _draw_axes_2d(self, c, w: int, h: int, p: dict, pad, bounds):
        pl, pr, pb, pt = pad
        vx0, vx1, vy0, vy1 = bounds
        c.create_rectangle(pl, pt, w - pr, h - pb, outline=p["border"])
        for t in range(5):
            frac = t / 4.0
            xv = vx0 + frac * (vx1 - vx0)
            yv = vy0 + frac * (vy1 - vy0)
            sx = pl + frac * (w - pl - pr)
            sy = pt + (1.0 - frac) * (h - pt - pb)
            c.create_line(sx, pt, sx, h - pb, fill=p["zebra"])
            c.create_line(pl, sy, w - pr, sy, fill=p["zebra"])
            c.create_text(sx, h - pb + 12, text=f"{xv:.3g}", fill=p["muted"], font=("TkDefaultFont", 8))
            c.create_text(pl - 6, sy, text=f"{yv:.3g}", anchor="e", fill=p["muted"], font=("TkDefaultFont", 8))
        if self._plot.x_label:
            c.create_text((pl + w - pr) * 0.5, h - 6, text=self._plot.x_label,
                          fill=p["muted"], font=("TkDefaultFont", 8))
        if self._plot.y_label:
            c.create_text(10, pt + 8, text=self._plot.y_label, anchor="nw",
                          fill=p["muted"], font=("TkDefaultFont", 8))

    def _draw_2d(self, c, w: int, h: int, p: dict):
        pad = (48, 18, 32, 22)
        pl, pr, pb, pt = pad
        self._draw_axes_2d(c, w, h, p, pad, self._view_bounds_2d())
        legend_items = []
        hi_pt = None
        for si, s in enumerate(self._plot.series):
            color = s.color or PALETTE_COLORS[si % len(PALETTE_COLORS)]
            if s.name:
                legend_items.append((s.name, color, s.marker))
            n = min(len(s.x), len(s.y))
            r = max(2.8, s.size)
            if s.kind == "line" and n >= 2:
                raw_pts = [self._to_screen_2d(s.x[i], s.y[i], w, h, pad) for i in range(n)]
                for chunk in clip_polyline(raw_pts, pl, pt, w - pr, h - pb):
                    c.create_line(*[v for pt_xy in chunk for v in pt_xy], fill=color, width=1.8)
                continue
            for i in range(n):
                sx, sy = self._to_screen_2d(s.x[i], s.y[i], w, h, pad)
                if sx < pl - 4 or sx > w - pr + 4 or sy < pt - 4 or sy > h - pb + 4:
                    continue
                pid = s.ids[i] if i < len(s.ids) else f"{si}:{i}"
                is_sel = pid in self._selected_ids
                is_hi = self._highlighted_id is not None and str(pid) == self._highlighted_id
                outline = p["text"] if is_sel else ""
                ow = 2 if is_sel else 0
                c.create_oval(sx - r, sy - r, sx + r, sy + r, fill=color, outline=outline, width=ow)
                info = {
                    "sx": sx, "sy": sy, "x": s.x[i], "y": s.y[i], "z": None,
                    "id": pid, "series": s.name, "overlay": False,
                    "label": s.labels[i] if i < len(s.labels) else s.name,
                    "text": s.texts[i] if i < len(s.texts) else "",
                    "meta": s.meta[i] if i < len(s.meta) else {},
                }
                self._screen_pts.append(info)
                if is_hi:
                    hi_pt = info
        if hi_pt is not None:
            sx, sy = hi_pt["sx"], hi_pt["sy"]
            c.create_oval(sx - 10, sy - 10, sx + 10, sy + 10, outline="#f59e0b", width=3)
            c.create_oval(sx - 5, sy - 5, sx + 5, sy + 5, fill="#f59e0b", outline=p["text"], width=1.5)
        for ov in self._plot.overlays:
            color = p["text"] if (not ov.color or ov.color == "#111111") else ov.color
            if ov.name and not ov.name.startswith("_"):
                legend_items.append((ov.name, color, "x"))
            n = min(len(ov.x), len(ov.y))
            if ov.kind == "trail" and n >= 2:
                raw_pts = [self._to_screen_2d(ov.x[i], ov.y[i], w, h, pad) for i in range(n)]
                for chunk in clip_polyline(raw_pts, pl, pt, w - pr, h - pb):
                    c.create_line(*[v for pt_xy in chunk for v in pt_xy], fill=color, width=2, dash=(4, 2))
            for i in range(n):
                sx, sy = self._to_screen_2d(ov.x[i], ov.y[i], w, h, pad)
                is_head = (ov.kind == "trail" and i == n - 1)
                self._draw_cross(c, sx, sy, 8 if is_head else 6.5, color, p["surface"])
                lbl = ov.labels[i] if i < len(ov.labels) else ov.name
                if ov.name in ("live", "pinned") and lbl:
                    c.create_text(sx + 9, sy - 9, text=str(lbl)[:20], anchor="sw",
                                  fill=color, font=("TkDefaultFont", 8, "bold"))
                self._screen_pts.append({
                    "sx": sx, "sy": sy, "x": ov.x[i], "y": ov.y[i], "z": None,
                    "id": ov.ids[i] if i < len(ov.ids) else f"ov:{i}",
                    "series": ov.name, "overlay": True,
                    "label": lbl,
                    "text": ov.texts[i] if i < len(ov.texts) else "",
                    "meta": ov.meta[i] if i < len(ov.meta) else {},
                })
        if legend_items:
            self._draw_legend(c, w, p, legend_items[:12])

    def _draw_3d(self, c, w: int, h: int, p: dict):
        x0, x1, y0, y1, z0, z1 = self._bounds
        corners = [
            self._project_3d(ax, ay, az, w, h)
            for ax in (x0, x1) for ay in (y0, y1) for az in (z0, z1)
        ]
        for a, b in ((0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
                     (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)):
            c.create_line(corners[a][0], corners[a][1], corners[b][0], corners[b][1],
                          fill=p["border"], dash=(2, 3))
        for idx, lbl in ((4, self._plot.x_label or "PC1"),
                         (2, self._plot.y_label or "PC2"),
                         (1, getattr(self._plot, "z_label", "") or "PC3")):
            c.create_line(corners[0][0], corners[0][1], corners[idx][0], corners[idx][1],
                          fill=p["muted"], width=1.5)
            c.create_text(corners[idx][0], corners[idx][1], text=lbl,
                          fill=p["text"], font=("TkDefaultFont", 8, "bold"))

        draw_items = []
        legend_items = []
        for si, s in enumerate(self._plot.series):
            color = s.color or PALETTE_COLORS[si % len(PALETTE_COLORS)]
            if s.name:
                legend_items.append((s.name, color, s.marker))
            zs = s.z if s.z is not None else [0.0] * len(s.x)
            n = min(len(s.x), len(s.y), len(zs))
            for i in range(n):
                sx, sy, depth = self._project_3d(s.x[i], s.y[i], zs[i], w, h)
                pid = s.ids[i] if i < len(s.ids) else f"{si}:{i}"
                draw_items.append((depth, False, color, max(2.8, s.size), {
                    "sx": sx, "sy": sy, "x": s.x[i], "y": s.y[i], "z": zs[i],
                    "id": pid, "series": s.name, "overlay": False,
                    "label": s.labels[i] if i < len(s.labels) else s.name,
                    "text": s.texts[i] if i < len(s.texts) else "",
                    "meta": s.meta[i] if i < len(s.meta) else {},
                }))
        for ov in self._plot.overlays:
            color = p["text"] if (not ov.color or ov.color == "#111111") else ov.color
            if ov.name and not ov.name.startswith("_"):
                legend_items.append((ov.name, color, "x"))
            zs = ov.z if ov.z is not None else [0.0] * len(ov.x)
            n = min(len(ov.x), len(ov.y), len(zs))
            proj = [self._project_3d(ov.x[i], ov.y[i], zs[i], w, h) for i in range(n)]
            if ov.kind == "trail" and n >= 2:
                flat = []
                for sx, sy, _ in proj:
                    flat.extend((sx, sy))
                c.create_line(*flat, fill=color, width=2, dash=(4, 2))
            for i, (sx, sy, depth) in enumerate(proj):
                draw_items.append((depth + 0.01, True, color, 7.0, {
                    "sx": sx, "sy": sy, "x": ov.x[i], "y": ov.y[i], "z": zs[i],
                    "id": ov.ids[i] if i < len(ov.ids) else f"ov:{i}",
                    "series": ov.name, "overlay": True,
                    "label": ov.labels[i] if i < len(ov.labels) else ov.name,
                    "text": ov.texts[i] if i < len(ov.texts) else "",
                    "meta": ov.meta[i] if i < len(ov.meta) else {},
                }))
        draw_items.sort(key=lambda item: item[0])
        for _depth, is_ov, color, r, info in draw_items:
            sx, sy = info["sx"], info["sy"]
            if is_ov:
                self._draw_cross(c, sx, sy, r, color, p["surface"])
            else:
                sel = info["id"] in self._selected_ids
                hi = self._highlighted_id is not None and str(info["id"]) == self._highlighted_id
                if hi:
                    c.create_oval(sx - 10, sy - 10, sx + 10, sy + 10, outline="#f59e0b", width=3)
                c.create_oval(sx - r, sy - r, sx + r, sy + r, fill=color,
                              outline=p["text"] if sel else "", width=2 if sel else 0)
            self._screen_pts.append(info)
        if legend_items:
            self._draw_legend(c, w, p, legend_items[:12])
        c.create_text(w - 10, 10, anchor="ne",
                      text=f"3D  drag in Move mode to rotate (az={int(self._azim)}° el={int(self._elev)}°)",
                      fill=p["muted"], font=("TkDefaultFont", 8))

    @staticmethod
    def _draw_cross(c, sx: float, sy: float, r: float, color: str, halo: str):
        c.create_line(sx - r, sy - r, sx + r, sy + r, fill=halo, width=5)
        c.create_line(sx - r, sy + r, sx + r, sy - r, fill=halo, width=5)
        c.create_line(sx - r, sy - r, sx + r, sy + r, fill=color, width=2.4)
        c.create_line(sx - r, sy + r, sx + r, sy - r, fill=color, width=2.4)

    @staticmethod
    def _draw_legend(c, w: int, p: dict, items):
        x0 = max(56, w - 165)
        y0 = 26
        lh = 16
        c.create_rectangle(x0 - 6, y0 - 4, w - 12, y0 + len(items) * lh + 4,
                           fill=p["surface"], outline=p["border"])
        for i, (name, color, marker) in enumerate(items):
            yy = y0 + i * lh + 6
            if marker == "x":
                c.create_line(x0, yy - 4, x0 + 8, yy + 4, fill=color, width=2)
                c.create_line(x0, yy + 4, x0 + 8, yy - 4, fill=color, width=2)
            else:
                c.create_oval(x0, yy - 4, x0 + 8, yy + 4, fill=color, outline="")
            c.create_text(x0 + 14, yy, anchor="w", text=str(name)[:20],
                          fill=p["text"], font=("TkDefaultFont", 8))

    # ── In-canvas hover tooltip (readable & never hidden behind dock) ───────
    def _clear_hover(self):
        self._hover_idx = None
        for iid in self._hover_items:
            try:
                self.canvas.delete(iid)
            except tk.TclError:
                pass
        self._hover_items = []

    def _draw_hover_box(self, pt: dict):
        self._clear_hover()
        c = self.canvas
        p = self.app.palette()
        w = max(200, c.winfo_width() or 520)
        h = max(160, c.winfo_height() or 320)
        meta = pt.get("meta") or {}
        coords = (f"({pt['x']:.3f}, {pt['y']:.3f}, {pt['z']:.3f})"
                  if pt.get("z") is not None else f"({pt['x']:.3f}, {pt['y']:.3f})")
        lbl = pt.get("label") or pt.get("series") or ""
        addr = meta.get("address") or ""
        header = f"{'[LIVE] ' if pt.get('overlay') else ''}{pt.get('id')}  ·  {lbl}"
        if addr:
            header += f"  @ {addr}"
        snippet = (pt.get("text") or "").replace("\n", " ").strip()[:110]
        lines = [header, coords]
        if snippet:
            lines.append(snippet)
        text = "\n".join(lines)
        sx, sy = float(pt["sx"]), float(pt["sy"])
        ring = c.create_oval(sx - 7, sy - 7, sx + 7, sy + 7, outline=p["accent"], width=2)
        tx = sx + 14
        ty = sy - 12
        t_id = c.create_text(tx, ty, text=text, anchor="nw", fill=p["text"],
                             font=("TkDefaultFont", 10), width=min(340, w - 40))
        bx0, by0, bx1, by1 = c.bbox(t_id)
        bw, bh = (bx1 - bx0) + 14, (by1 - by0) + 10
        if tx + bw > w - 8:
            tx = max(8, sx - bw - 12)
        if ty + bh > h - 8:
            ty = max(8, sy - bh - 12)
        if ty < 8:
            ty = 8
        c.coords(t_id, tx + 7, ty + 5)
        bg = c.create_rectangle(tx, ty, tx + bw, ty + bh, fill=p["surface"],
                                outline=p["accent"], width=1.5)
        c.tag_raise(t_id, bg)
        self._hover_items = [ring, bg, t_id]

    # ── Mouse interaction ───────────────────────────────────────────────────
    def _nearest_point(self, mx: float, my: float, max_dist: float = 11.0):
        best_i, best_d = None, max_dist * max_dist
        for i, pt in enumerate(self._screen_pts):
            dx = pt["sx"] - mx
            dy = pt["sy"] - my
            d2 = dx * dx + dy * dy
            if d2 <= best_d:
                best_d = d2
                best_i = i
        return best_i

    def _on_motion(self, event):
        if self._plot is None or self._drag_start is not None:
            return
        idx = self._nearest_point(event.x, event.y, 11.0)
        if idx != self._hover_idx:
            self._hover_idx = idx
            if idx is not None:
                pt = self._screen_pts[idx]
                self._draw_hover_box(pt)
                coords = (f"({pt['x']:.3f}, {pt['y']:.3f}, {pt['z']:.3f})"
                          if pt["z"] is not None else f"({pt['x']:.3f}, {pt['y']:.3f})")
                addr = (pt.get("meta") or {}).get("address") or ""
                addr_s = f"  [{addr}]" if addr else ""
                snippet = (pt.get("text") or "").replace("\n", " ")[:90]
                lbl = pt.get("label") or pt.get("series") or ""
                tag = "[LIVE] " if pt.get("overlay") else ""
                self.readout.configure(text=f"{tag}id={pt['id']}  label={lbl}{addr_s}  {coords}  {snippet}")
            else:
                self._clear_hover()
        if idx is None and not self._mode_3d:
            w = max(200, self.canvas.winfo_width() or 520)
            h = max(160, self.canvas.winfo_height() or 320)
            dx, dy = self._to_data_2d(event.x, event.y, w, h)
            self.readout.configure(text=f"cursor ({dx:.4f}, {dy:.4f})  |  tool: {self._tool_var.get().upper()}")

    def _on_press(self, event):
        if self._plot is None:
            return
        self._clear_hover()
        self._drag_start = (event.x, event.y)
        tool = "pin" if (event.state & 0x0001) else self._tool_var.get()
        if tool == "pan":
            self._drag_mode = "rotate" if self._mode_3d else "pan"
        elif tool == "zoom":
            self._drag_mode = "zoom_box" if not self._mode_3d else "rotate"
        elif tool == "pin":
            self._drag_mode = "pin"
        else:
            self._drag_mode = "rotate" if self._mode_3d else "select"

    def _on_drag(self, event):
        if self._drag_start is None:
            return
        x0, y0 = self._drag_start
        if self._drag_mode == "rotate":
            dx, dy = event.x - x0, event.y - y0
            self._drag_start = (event.x, event.y)
            self._azim = (self._azim + dx * 0.6) % 360.0
            self._elev = max(-89.0, min(89.0, self._elev + dy * 0.6))
            self.redraw()
        elif self._drag_mode == "pan":
            vx0, vx1, vy0, vy1 = self._view_bounds_2d()
            w = max(200, self.canvas.winfo_width() or 520)
            h = max(160, self.canvas.winfo_height() or 320)
            self._pan[0] -= (event.x - x0) / w * (vx1 - vx0)
            self._pan[1] += (event.y - y0) / h * (vy1 - vy0)
            self._drag_start = (event.x, event.y)
            self.redraw()
        elif self._drag_mode in ("select", "zoom_box"):
            if abs(event.x - x0) < 6 and abs(event.y - y0) < 6:
                return
            if self._drag_rect is not None:
                self.canvas.delete(self._drag_rect)
            color = self.app.palette()["ok"] if self._drag_mode == "zoom_box" else self.app.palette()["accent"]
            self._drag_rect = self.canvas.create_rectangle(
                x0, y0, event.x, event.y, outline=color, width=2, dash=(4, 2),
            )

    def _on_release(self, event):
        if self._drag_rect is not None:
            self.canvas.delete(self._drag_rect)
            self._drag_rect = None
        start = self._drag_start
        mode = self._drag_mode
        self._drag_start = None
        self._drag_mode = None
        if start is None or self._plot is None:
            return
        x0, y0 = start
        moved = math.hypot(event.x - x0, event.y - y0)
        w = max(200, self.canvas.winfo_width() or 520)
        h = max(160, self.canvas.winfo_height() or 320)

        if mode == "zoom_box" and moved >= 10 and not self._mode_3d:
            rx0, rx1 = min(x0, event.x), max(x0, event.x)
            ry0, ry1 = min(y0, event.y), max(y0, event.y)
            dx0, dy1 = self._to_data_2d(rx0, ry0, w, h)
            dx1, dy0 = self._to_data_2d(rx1, ry1, w, h)
            bx0, bx1, by0, by1, _, _ = self._bounds
            span_x, span_y = max(bx1 - bx0, 1e-9), max(by1 - by0, 1e-9)
            self._pan[0] = (dx0 + dx1) * 0.5 - (bx0 + bx1) * 0.5
            self._pan[1] = (dy0 + dy1) * 0.5 - (by0 + by1) * 0.5
            zx = span_x / max(abs(dx1 - dx0), 1e-9)
            zy = span_y / max(abs(dy1 - dy0), 1e-9)
            self._zoom = max(0.2, min(40.0, min(zx, zy)))
            self.redraw()
            return
        if mode == "zoom_box" and moved < 10:
            self._zoom = min(40.0, self._zoom * 1.35)
            self.redraw()
            return
        if mode == "select" and moved >= 8:
            rx0, rx1 = min(x0, event.x), max(x0, event.x)
            ry0, ry1 = min(y0, event.y), max(y0, event.y)
            picked = [pt for pt in self._screen_pts
                      if not pt.get("overlay") and rx0 <= pt["sx"] <= rx1 and ry0 <= pt["sy"] <= ry1]
            self._selected_ids = {pt["id"] for pt in picked}
            self.redraw()
            if picked:
                cx = sum(pt["x"] for pt in picked) / len(picked)
                cy = sum(pt["y"] for pt in picked) / len(picked)
                dx0, dy1 = self._to_data_2d(rx0, ry0, w, h)
                dx1, dy0 = self._to_data_2d(rx1, ry1, w, h)
                self.readout.configure(
                    text=f"Selected {len(picked)} point(s)  |  centroid=({cx:.4f}, {cy:.4f})"
                )
                if self.on_region_select is not None:
                    self.on_region_select(picked, (dx0, dy0, dx1, dy1), (cx, cy))
            return
        if mode == "pin" and moved < 8 and not self._mode_3d:
            dx, dy = self._to_data_2d(event.x, event.y, w, h)
            self._pin_counter += 1
            pin_id = f"pin#{self._pin_counter}"
            self.add_overlay_points(
                "pinned",
                [{"x": dx, "y": dy, "id": pin_id, "label": pin_id,
                  "text": f"Pinned coordinate ({dx:.4f}, {dy:.4f})"}],
                color="#dc2626", marker="x", kind="cross", append=True,
            )
            self.readout.configure(text=f"Pinned {pin_id} at ({dx:.4f}, {dy:.4f}) — computing inverse coordinates…")
            if self.on_coord_click is not None:
                self.on_coord_click([dx, dy])
            return
        # Deliberate click in Select mode ONLY (moving/panning never triggers accidental point opens!)
        if mode == "select" and moved < 5:
            idx = self._nearest_point(event.x, event.y, 11.0)
            if idx is not None:
                pt = self._screen_pts[idx]
                if self.on_point_click is not None:
                    self.on_point_click(pt)

    def _on_pan_press(self, event):
        if self._plot is None:
            return
        self._pan_origin = (event.x, event.y)
        self._pan_moved = False
        if self._tool_var.get() == "zoom":
            self._zoom = max(0.2, self._zoom / 1.35)
            self.redraw()
            return
        self._pan_start = (event.x, event.y)

    def _on_pan_drag(self, event):
        if getattr(self, "_pan_origin", None):
            ox, oy = self._pan_origin
            if abs(event.x - ox) > 4 or abs(event.y - oy) > 4:
                self._pan_moved = True
        if not getattr(self, "_pan_start", None) or self._mode_3d:
            return
        x0, y0 = self._pan_start
        self._pan_start = (event.x, event.y)
        vx0, vx1, vy0, vy1 = self._view_bounds_2d()
        w = max(200, self.canvas.winfo_width() or 520)
        h = max(160, self.canvas.winfo_height() or 320)
        self._pan[0] -= (event.x - x0) / w * (vx1 - vx0)
        self._pan[1] += (event.y - y0) / h * (vy1 - vy0)
        self.redraw()

    def _on_pan_release(self, event):
        moved = bool(getattr(self, "_pan_moved", False))
        self._pan_start = None
        self._pan_origin = None
        if not moved and self.on_context_menu is not None and self._tool_var.get() != "zoom":
            idx = self._nearest_point(event.x, event.y, 12.0)
            hit = self._screen_pts[idx] if idx is not None else None
            self.on_context_menu(event, hit, list(self._selected_ids))

    def _on_wheel(self, event):
        if self._plot is None:
            return
        factor = 1.15 if (getattr(event, "num", 0) == 4 or getattr(event, "delta", 0) > 0) else 1 / 1.15
        self._zoom = max(0.2, min(40.0, self._zoom * factor))
        self.redraw()
        return "break"

    # ── Trajectory replay ───────────────────────────────────────────────────
    def _on_scrub(self, _val=None):
        self._sync_trajectory_overlay()

    def _sync_trajectory_overlay(self):
        if not self._trajectory:
            return
        k = max(0, min(len(self._trajectory) - 1, int(round(self._traj_step.get()))))
        prefix = self._trajectory[:k + 1]
        cur = prefix[-1]
        tok = str(cur.get("token", ""))
        self._traj_lbl.configure(text=f"step {k + 1}/{len(self._trajectory)}  {tok!r}")
        self.add_overlay_points("_trajectory", prefix, color="#111111", marker="x", kind="trail")

    def _toggle_play(self):
        if self._traj_playing:
            self._stop_play()
            return
        if not self._trajectory:
            return
        self._traj_playing = True
        self._play_btn.configure(text="Pause")
        if int(round(self._traj_step.get())) >= len(self._trajectory) - 1:
            self._traj_step.set(0)
        self._advance_play()

    def _advance_play(self):
        if not self._traj_playing or not self.winfo_exists():
            return
        k = int(round(self._traj_step.get()))
        self._sync_trajectory_overlay()
        if k + 1 < len(self._trajectory):
            self._traj_step.set(k + 1)
            self._traj_job = self.after(350, self._advance_play)
        else:
            self._stop_play()

    def _stop_play(self):
        self._traj_playing = False
        if self._traj_job is not None:
            try:
                self.after_cancel(self._traj_job)
            except tk.TclError:
                pass
            self._traj_job = None
        if hasattr(self, "_play_btn") and self._play_btn.winfo_exists():
            self._play_btn.configure(text="Play")

    # ── Export (uses shared ExportDialog with persistent Settings…) ─────────
    def _export_menu(self):
        if self._plot is None:
            return self.app.toast("nothing to export yet", error=True)
        from matformer.interface.gui.tk.export_dialog import open_export_dialog

        def _do_image(path, opts):
            try:
                plot_copy = Plot.from_dict(self._plot.asdict())
                if opts.get("title"):
                    plot_copy.title = opts["title"]
                if opts.get("x_label"):
                    plot_copy.x_label = opts["x_label"]
                if opts.get("y_label"):
                    plot_copy.y_label = opts["y_label"]
                prefs = opts.get("prefs") or {}
                plot_copy.render_matplotlib(
                    save_to=path,
                    dpi=int(prefs.get("dpi", 200)),
                    figsize=(float(prefs.get("width_in", 7.5)), float(prefs.get("height_in", 4.5))),
                )
                self.app.toast(f"exported {path}")
            except Exception as exc:
                self.app.toast(f"export failed: {exc}", error=True)

        def _do_data(path, opts):
            try:
                low = path.lower()
                if low.endswith(".json"):
                    with open(path, "w", encoding="utf-8") as fh:
                        fh.write(self._plot.to_json())
                else:
                    with open(path, "w", encoding="utf-8") as fh:
                        fh.write(self._plot.to_csv())
                self.app.toast(f"exported {path}")
            except Exception as exc:
                self.app.toast(f"export failed: {exc}", error=True)

        open_export_dialog(self.app, self, {
            "title": "Export scatter / embedding plot",
            "modes": ("image", "data"),
            "initial_mode": "image",
            "image": {
                "title": self._plot.title or "",
                "x_label": self._plot.x_label or "",
                "y_label": self._plot.y_label or "",
                "default_filename": self._plot.title or "scatter_plot",
            },
            "data": {
                "default_filename": self._plot.title or "scatter_data",
                "granularities": [("raw", "Points table")],
            },
            "on_export_image": _do_image,
            "on_export_data": _do_data,
        })
