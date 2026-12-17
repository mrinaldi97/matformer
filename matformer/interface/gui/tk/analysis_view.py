"""Domain-agnostic Layer-3 tabular/numeric analysis view & declarative slider list."""
from __future__ import annotations

import json
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from matformer.interface.gui.core import exports
from matformer.interface.gui.core.analysis import (
    histogram,
    metrics_rows as analysis_rows,
    outliers,
    parse_flat,
    scatter_points,
)
from matformer.interface.gui.tk.widgets import ScrollBox, TableList, WrapFrame


def build_slider_list(app, parent, node, page):
    """Generic TOML-driven row-of-sliders list widget."""
    outer = ttk.Frame(parent)
    hdr = ttk.Frame(outer)
    hdr.pack(fill="x", pady=(0, 3))
    if node.get("title"):
        ttk.Label(hdr, text=node["title"], style="Head.TLabel").pack(side="left")
    btn_styles = {"primary": "Accent.TButton", "ghost": "Ghost.TButton", "danger": "Danger.TButton"}
    for act in reversed(node.get("actions") or []):
        ttk.Button(
            hdr,
            text=act.get("text", ""),
            style=btn_styles.get(act.get("variant"), "Ghost.TButton"),
            command=lambda steps=act.get("do", []): page.run(steps),
        ).pack(side="right", padx=(4, 0))

    scroll = ScrollBox(app, outer, width=180)
    scroll.pack(fill="both", expand=True)
    timers = {}
    label_key = node.get("label_key", "id")
    sub_key = node.get("sub_key", "")
    value_key = node.get("value_key", "value")
    lo, hi = float(node.get("min", -5.0)), float(node.get("max", 5.0))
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


class DataAnalysisView(ttk.Frame):
    """Generic numeric summary & metrics explorer (Table / Histogram / Scatter / Outliers)."""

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
        self.view.bind("<<ComboboxSelected>>", lambda _e: self._render())
        ttk.Label(bar, text="Kind")
        self.kind = ttk.Combobox(bar, width=13, state="readonly")
        self.kind.bind("<<ComboboxSelected>>", lambda _e: self._metrics())
        ttk.Label(bar, text="Metric")
        self.metric = ttk.Combobox(bar, width=18, state="readonly")
        self.metric.bind("<<ComboboxSelected>>", lambda _e: self._render())
        ttk.Label(bar, text="Subject")
        self.filter = ttk.Entry(bar, width=18)
        self.filter.bind("<Return>", lambda _e: self._render())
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
        self._mirrors = []
        self._last_metrics = None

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
        if other is None or other is self:
            return
        if getattr(other, "time_series", False) and getattr(other, "_last_metrics", None) is not None:
            self.show_metrics(other._last_metrics, title=other.title)
        elif getattr(other, "_raw_summary", None) is not None:
            self.show_summary(other._raw_summary, title=other.title)
        if mirror and hasattr(other, "_mirrors") and self not in other._mirrors:
            other._mirrors.append(self)

    def refresh(self):
        source = getattr(self, "dsl_source", None)
        payload = self.page.data.get(source) if source and getattr(self, "page", None) else None
        if payload is None:
            return
        if isinstance(payload, dict) and any(isinstance(v, list) for v in payload.values()):
            self.show_metrics(payload)
        else:
            self.show_summary(payload)

    def save_summary(self):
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
            lines.extend(f"| {row['key']} | {row['value']} |" for row in rows)
            Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
        else:
            rows = [{"subject": r["subject"], "metric": r["metric"], "value": r["value"],
                     "key": r["key"]} for r in self._filtered()]
            if not rows and isinstance(self._raw_summary, dict):
                rows = [{"key": k, "value": v} for k, v in self._raw_summary.items()]
            exports.write_rows(path, rows, title=self.title or "Summary")
        self.app.toast(f"saved {path}")

    def export(self):
        rows = [{k: row.get(k) for k in ("subject", "metric", "value", "key", "layer", "kind", "x")}
                for row in self._filtered()]
        if not rows:
            return self.app.toast("nothing to export", error=True)
        path = self.app.renderer.export_ask(
            "Export the analysis", f"{self.metric.get() or 'analysis'}.csv", exports.TABLE_FORMATS)
        if path:
            exports.write_rows(path, rows, title=f"Analysis - {self.metric.get()}")
            self.app.toast(f"saved {path}")

    def show_summary(self, summary, title=""):
        self._raw_summary = dict(summary) if isinstance(summary, dict) else None
        self._last_metrics = None
        self.rows = parse_flat(summary)
        self.time_series = False
        self.title = title
        self._kinds()
        self._sync_mirrors("show_summary", summary, title=title)

    def show_metrics(self, metrics, title=""):
        self._last_metrics = metrics
        self.rows = analysis_rows(metrics)
        self.time_series = True
        self.title = title
        self._kinds()
        self._sync_mirrors("show_metrics", metrics, title=title)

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
            rows = [row for row in rows if text in row["subject"].lower() or text in row["key"].lower()]
        return rows

    def _metrics(self):
        names = sorted({row["metric"] for row in self._filtered()})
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
            self.table.fill([{"subject": r["subject"], "metric": r["metric"],
                              "value": f"{r['value']:.6g}", "key": r["key"]} for r in shown],
                            "no numeric value for this summary" if not rows
                            else f"showing {len(shown)} of {len(rows)} rows")
        picked = self._selected()
        if view == "Histogram":
            values = [r["value"] for r in picked]
            edges, counts = histogram(values)
            self.plot.bars(edges, counts, f"{self.metric.get()}  ({len(values)} values)") if values else self.plot.clear()
        elif view == "Scatter":
            self.plot.scatter(scatter_points(picked, self.time_series),
                              title=f"{self.metric.get()} across " + ("steps" if self.time_series else "subjects")) if picked else self.plot.clear()
        elif view == "Outliers":
            if not picked:
                return self.plot.clear()
            ranked, mean, std = outliers(picked)
            self.table.headings(["subject", "metric", "value", "z", "key"])
            self.table.fill([{"subject": r["subject"], "metric": r["metric"], "value": f"{r['value']:.6g}",
                              "z": f"{z:.2f}", "key": r["key"]} for z, r in ranked[:30]], "no outlier")
            self.plot.scatter([{"x": float(i), "y": z} for i, (z, _r) in enumerate(ranked[:60])],
                              title=f"|z| of {self.metric.get()} — mean {mean:.4g}, std {std:.4g}")
        else:
            self.plot.clear()
