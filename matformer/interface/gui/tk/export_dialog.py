import tkinter as tk
from tkinter import filedialog, ttk

from matformer.interface.gui.core import exports
from matformer.interface.gui.tk.widgets import fit_dialog


class _FilterChecklist(ttk.Frame):
    """Compact searchable multi-select checklist for runs or metrics."""

    def __init__(self, parent, label, items, selected=None, height=6):
        super().__init__(parent)
        self._all = list(items or [])
        self._checked = set(selected) if selected is not None else set(self._all)
        self._shown = []

        hdr = ttk.Frame(self)
        hdr.pack(fill="x", pady=(0, 2))
        ttk.Label(hdr, text=label, style="Head.TLabel").pack(side="left")
        self._count_lbl = ttk.Label(hdr, text="", style="Muted.TLabel")
        self._count_lbl.pack(side="left", padx=(6, 0))
        ttk.Button(hdr, text="None", style="Ghost.TButton",
                   command=self._select_none).pack(side="right", padx=(2, 0))
        ttk.Button(hdr, text="All", style="Ghost.TButton",
                   command=self._select_all).pack(side="right")

        self._filter_var = tk.StringVar()
        ent = ttk.Entry(self, textvariable=self._filter_var)
        ent.pack(fill="x", pady=(0, 3))
        self._filter_var.trace_add("write", lambda *_: self._refill())

        box_frame = ttk.Frame(self)
        box_frame.pack(fill="both", expand=True)
        self._list = tk.Listbox(box_frame, height=height, activestyle="none", exportselection=False)
        sb = ttk.Scrollbar(box_frame, orient="vertical", command=self._list.yview)
        self._list.configure(yscrollcommand=sb.set)
        self._list.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self._list.bind("<ButtonRelease-1>", self._toggle_clicked)
        self._list.bind("<space>", self._toggle_active)
        self._refill()

    def _refill(self):
        needle = self._filter_var.get().strip().lower()
        self._shown = [item for item in self._all if not needle or needle in item.lower()]
        self._list.delete(0, "end")
        for item in self._shown:
            prefix = "☑ " if item in self._checked else "☐ "
            self._list.insert("end", prefix + item)
        self._count_lbl.configure(text=f"({len(self._checked)}/{len(self._all)})")

    def _toggle_index(self, idx):
        if 0 <= idx < len(self._shown):
            item = self._shown[idx]
            if item in self._checked:
                self._checked.discard(item)
            else:
                self._checked.add(item)
            prefix = "☑ " if item in self._checked else "☐ "
            self._list.delete(idx)
            self._list.insert(idx, prefix + item)
            self._list.selection_set(idx)
            self._count_lbl.configure(text=f"({len(self._checked)}/{len(self._all)})")

    def _toggle_clicked(self, event):
        idx = self._list.nearest(event.y)
        self._toggle_index(idx)

    def _toggle_active(self, _event):
        sel = self._list.curselection()
        if sel:
            self._toggle_index(sel[0])
        return "break"

    def _select_all(self):
        self._checked.update(self._shown)
        self._refill()

    def _select_none(self):
        self._checked.difference_update(self._shown)
        self._refill()

    def selected(self) -> list:
        return [item for item in self._all if item in self._checked]


class ExportSettingsDialog(tk.Toplevel):
    """Persistent export defaults (DPI, figure dimensions, font size, default style)."""

    def __init__(self, app, parent, prefs, on_save):
        super().__init__(parent)
        self.title("Export Settings")
        self.transient(parent)
        self.resizable(False, False)
        self._on_save = on_save

        body = ttk.Frame(self, padding=14)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)

        self.dpi_var = tk.StringVar(value=str(prefs.get("dpi", 200)))
        self.w_var = tk.StringVar(value=str(prefs.get("width_cm", 19.0)))
        self.h_var = tk.StringVar(value=str(prefs.get("height_cm", 11.5)))
        self.font_var = tk.StringVar(value=str(prefs.get("font_size", 10)))
        self.style_var = tk.StringVar(value=str(prefs.get("default_style", "default")))

        rows = [
            ("DPI", ttk.Spinbox(body, from_=72, to=600, increment=10, textvariable=self.dpi_var, width=12)),
            ("Width (cm)", ttk.Spinbox(body, from_=5.0, to=60.0, increment=0.5, textvariable=self.w_var, width=12)),
            ("Height (cm)", ttk.Spinbox(body, from_=4.0, to=50.0, increment=0.5, textvariable=self.h_var, width=12)),
            ("Font size (pt)", ttk.Spinbox(body, from_=6, to=28, increment=1, textvariable=self.font_var, width=12)),
            ("Default style", ttk.Combobox(body, values=list(exports.EXPORT_STYLES),
                                           textvariable=self.style_var, state="readonly", width=14)),
        ]
        for r, (lbl, widget) in enumerate(rows):
            ttk.Label(body, text=lbl).grid(row=r, column=0, sticky="w", padx=(0, 12), pady=4)
            widget.grid(row=r, column=1, sticky="ew", pady=4)

        foot = ttk.Frame(self, padding=(14, 0, 14, 12))
        foot.pack(fill="x")
        ttk.Button(foot, text="Save defaults", style="Accent.TButton",
                   command=self._save).pack(side="right", padx=(4, 0))
        ttk.Button(foot, text="Cancel", style="Ghost.TButton",
                   command=self.destroy).pack(side="right")
        self.bind("<Escape>", lambda _e: self.destroy())
        self.bind("<Return>", lambda _e: self._save())
        fit_dialog(self, 340, 0)

    def _save(self):
        try:
            updated = {
                "dpi": int(float(self.dpi_var.get())),
                "width_cm": float(self.w_var.get()),
                "height_cm": float(self.h_var.get()),
                "font_size": int(float(self.font_var.get())),
                "default_style": self.style_var.get() or "default",
            }
        except ValueError:
            return
        self._on_save(updated)
        self.destroy()


class ExportDialog(tk.Toplevel):
    """Generic reusable export dialog supporting Image and Data/Time-series modes."""

    def __init__(self, app, parent, spec: dict):
        super().__init__(parent or app)
        self.app = app
        self.spec = dict(spec or {})
        self.prefs = exports.get_export_prefs(app)
        if isinstance(self.spec.get("prefs"), dict):
            self.prefs.update(self.spec["prefs"])

        self.modes = tuple(self.spec.get("modes") or ("image", "data"))
        self.title(self.spec.get("title") or "Export")
        self.transient(parent or app)

        outer = ttk.Frame(self, padding=12)
        outer.pack(fill="both", expand=True)

        self._nb = None
        if len(self.modes) > 1:
            self._nb = ttk.Notebook(outer)
            self._nb.pack(fill="both", expand=True)
            if "image" in self.modes:
                img_tab = ttk.Frame(self._nb, padding=10)
                self._nb.add(img_tab, text="Image")
                self._build_image_tab(img_tab)
            if "data" in self.modes:
                data_tab = ttk.Frame(self._nb, padding=10)
                self._nb.add(data_tab, text="Data")
                self._build_data_tab(data_tab)
            init = self.spec.get("initial_mode")
            if init in self.modes:
                self._nb.select(self.modes.index(init))
        else:
            body = ttk.Frame(outer)
            body.pack(fill="both", expand=True)
            if self.modes[0] == "image":
                self._build_image_tab(body)
            else:
                self._build_data_tab(body)

        foot = ttk.Frame(self, padding=(12, 0, 12, 12))
        foot.pack(fill="x")
        ttk.Button(foot, text="Settings…", style="Ghost.TButton",
                   command=self._open_settings).pack(side="left")
        self._prefs_lbl = ttk.Label(foot, text=self._prefs_summary(), style="Muted.TLabel")
        self._prefs_lbl.pack(side="left", padx=(8, 0))
        ttk.Button(foot, text="Export…", style="Accent.TButton",
                   command=self._submit).pack(side="right", padx=(6, 0))
        ttk.Button(foot, text="Cancel", style="Ghost.TButton",
                   command=self.destroy).pack(side="right")

        self.bind("<Escape>", lambda _e: self.destroy())
        fit_dialog(self, 540, 0)

    def _prefs_summary(self) -> str:
        return f"{self.prefs['dpi']} DPI · {self.prefs['width_cm']}×{self.prefs['height_cm']} cm"

    def _build_image_tab(self, parent):
        img = self.spec.get("image") or {}
        parent.columnconfigure(1, weight=1)
        self.img_fmt = tk.StringVar(value=str(img.get("format") or "PNG").upper())
        self.img_title = tk.StringVar(value=str(img.get("title") or ""))
        self.img_xlabel = tk.StringVar(value=str(img.get("x_label") or ""))
        self.img_ylabel = tk.StringVar(value=str(img.get("y_label") or ""))
        self.img_style = tk.StringVar(value=str(img.get("style") or self.prefs.get("default_style", "default")))
        self.img_legend = tk.BooleanVar(value=bool(img.get("show_legend", self.prefs.get("show_legend", True))))
        self.img_hires = tk.BooleanVar(value=bool(img.get("hi_res", self.prefs.get("hi_res", False))))

        rows = [
            ("Format", ttk.Combobox(parent, values=["PNG", "SVG", "PDF"],
                                    textvariable=self.img_fmt, state="readonly", width=12)),
            ("Title", ttk.Entry(parent, textvariable=self.img_title)),
            ("X label", ttk.Entry(parent, textvariable=self.img_xlabel)),
            ("Y label", ttk.Entry(parent, textvariable=self.img_ylabel)),
            ("Color style", ttk.Combobox(parent, values=list(exports.EXPORT_STYLES),
                                         textvariable=self.img_style, state="readonly", width=16)),
        ]
        for r, (lbl, widget) in enumerate(rows):
            ttk.Label(parent, text=lbl).grid(row=r, column=0, sticky="w", padx=(0, 12), pady=4)
            widget.grid(row=r, column=1, sticky="ew", pady=4)

        opts = ttk.Frame(parent)
        opts.grid(row=len(rows), column=0, columnspan=2, sticky="w", pady=(8, 2))
        ttk.Checkbutton(opts, text="Show legend", variable=self.img_legend).pack(side="left", padx=(0, 14))
        if img.get("allow_hires", True):
            ttk.Checkbutton(opts, text="Hi-res (full data)", variable=self.img_hires).pack(side="left", padx=(0, 14))
        self.img_smooth = tk.BooleanVar(value=bool(img.get("apply_smooth", False)))
        if img.get("allow_smooth", False):
            ttk.Checkbutton(opts, text="Apply smoothing", variable=self.img_smooth).pack(side="left")

    def _build_data_tab(self, parent):
        dspec = self.spec.get("data") or {}
        runs = list(dspec.get("runs") or [])
        metrics = list(dspec.get("metrics") or [])
        self._runs_picker = None
        self._metrics_picker = None

        if runs or metrics:
            pickers = ttk.Frame(parent)
            pickers.pack(fill="both", expand=True, pady=(0, 8))
            if runs:
                sel_runs = dspec.get("selected_runs")
                self._runs_picker = _FilterChecklist(pickers, "Runs", runs, selected=sel_runs, height=6)
                self._runs_picker.pack(side="left", fill="both", expand=True, padx=(0, 6 if metrics else 0))
            if metrics:
                sel_metrics = dspec.get("selected_metrics")
                self._metrics_picker = _FilterChecklist(pickers, "Metrics", metrics, selected=sel_metrics, height=6)
                self._metrics_picker.pack(side="left", fill="both", expand=True)

        grid = ttk.Frame(parent)
        grid.pack(fill="x")
        grid.columnconfigure(1, weight=1)

        granularities = list(dspec.get("granularities") or [
            ("raw", "Full every-step (raw)"),
            ("downsampled", "Downsampled (plotted)"),
            ("summary", "Summary table"),
        ])
        self._gran_map = {label: key for key, label in granularities}
        default_gran = dspec.get("default_granularity") or granularities[0][0]
        default_gran_label = next((lbl for k, lbl in granularities if k == default_gran), granularities[0][1])
        self.data_gran = tk.StringVar(value=default_gran_label)
        ttk.Label(grid, text="Granularity").grid(row=0, column=0, sticky="w", padx=(0, 12), pady=4)
        ttk.Combobox(grid, values=[lbl for _k, lbl in granularities],
                     textvariable=self.data_gran, state="readonly").grid(row=0, column=1, sticky="ew", pady=4)

        formats = list(dspec.get("formats") or ["CSV", "JSON", "JSONL"])
        self.data_fmt = tk.StringVar(value=str(dspec.get("default_format") or formats[0]).upper())
        ttk.Label(grid, text="Format").grid(row=1, column=0, sticky="w", padx=(0, 12), pady=4)
        ttk.Combobox(grid, values=formats, textvariable=self.data_fmt,
                     state="readonly", width=14).grid(row=1, column=1, sticky="w", pady=4)

        self.data_dest = tk.StringVar(value="local")
        ttk.Label(grid, text="Destination").grid(row=2, column=0, sticky="w", padx=(0, 12), pady=4)
        dest_row = ttk.Frame(grid)
        dest_row.grid(row=2, column=1, sticky="w", pady=4)
        ttk.Radiobutton(dest_row, text="Local file", value="local", variable=self.data_dest).pack(side="left", padx=(0, 8))
        ttk.Radiobutton(dest_row, text="Server file", value="remote", variable=self.data_dest).pack(side="left", padx=(0, 8))
        ttk.Radiobutton(dest_row, text="Open in textarea", value="textarea", variable=self.data_dest).pack(side="left")

    def _open_settings(self):
        def _saved(updated):
            self.prefs = exports.save_export_prefs(self.app, {**self.prefs, **updated})
            if hasattr(self, "img_style") and updated.get("default_style"):
                self.img_style.set(updated["default_style"])
            self._prefs_lbl.configure(text=self._prefs_summary())
            cb = self.spec.get("on_save_prefs")
            if callable(cb):
                cb(self.prefs)

        ExportSettingsDialog(self.app, self, self.prefs, _saved)

    def _active_mode(self) -> str:
        if self._nb is None:
            return self.modes[0]
        idx = self._nb.index(self._nb.select())
        return self.modes[idx]

    def _submit(self):
        mode = self._active_mode()
        if mode == "image":
            fmt = (self.img_fmt.get() or "PNG").lower()
            img = self.spec.get("image") or {}
            stem = exports.safe_filename(img.get("default_filename") or self.img_title.get() or "plot")
            ftypes = [(f"{fmt.upper()}", f"*.{fmt}"), *exports.IMAGE_FORMATS, ("All files", "*.*")]
            path = filedialog.asksaveasfilename(
                parent=self, title="Export image",
                defaultextension=f".{fmt}", initialfile=f"{stem}.{fmt}", filetypes=ftypes)
            if not path:
                return
            opts = {
                "format": fmt,
                "title": self.img_title.get().strip(),
                "x_label": self.img_xlabel.get().strip(),
                "y_label": self.img_ylabel.get().strip(),
                "style": self.img_style.get() or "default",
                "show_legend": bool(self.img_legend.get()),
                "hi_res": bool(self.img_hires.get()),
                "apply_smooth": bool(getattr(self, "img_smooth", None) and self.img_smooth.get()),
                "prefs": dict(self.prefs),
            }
            cb = self.spec.get("on_export_image")
            self.destroy()
            if callable(cb):
                cb(path, opts)
        else:
            fmt = (self.data_fmt.get() or "CSV").lower()
            dspec = self.spec.get("data") or {}
            stem = exports.safe_filename(dspec.get("default_filename") or "export")
            dest = getattr(self, "data_dest", None).get() if hasattr(self, "data_dest") else "local"
            path = None
            if dest == "local":
                ftypes = [(f"{fmt.upper()}", f"*.{fmt}"), *exports.DATA_FORMATS, ("All files", "*.*")]
                path = filedialog.asksaveasfilename(
                    parent=self, title="Export data",
                    defaultextension=f".{fmt}", initialfile=f"{stem}.{fmt}", filetypes=ftypes)
                if not path:
                    return
            elif dest == "remote":
                from tkinter import simpledialog
                path = simpledialog.askstring(
                    "Save on server", f"Remote path on {getattr(self.app, 'server_name', 'server')}:",
                    initialvalue=f"{stem}.{fmt}", parent=self)
                if not path:
                    return
            opts = {
                "format": fmt,
                "destination": dest,
                "granularity": self._gran_map.get(self.data_gran.get(), "raw"),
                "runs": self._runs_picker.selected() if self._runs_picker is not None else list(dspec.get("selected_runs") or dspec.get("runs") or []),
                "metrics": self._metrics_picker.selected() if self._metrics_picker is not None else list(dspec.get("selected_metrics") or dspec.get("metrics") or []),
            }
            cb = self.spec.get("on_export_data")
            self.destroy()
            if callable(cb):
                cb(path, opts)


def open_export_dialog(app, parent, spec: dict) -> ExportDialog:
    return ExportDialog(app, parent, spec)
