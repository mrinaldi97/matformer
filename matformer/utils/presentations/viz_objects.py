# matformer/utils/presentations/viz_objects.py
from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from matformer.utils import env_variables
from matformer.utils.presentations.base import PresentationObject, dc_asdict, dc_from_dict


@dataclass
class PlotSeries:
    name: str
    x: list[float] = field(default_factory=list)
    y: list[float] = field(default_factory=list)
    z: Optional[list[float]] = None
    kind: str = "scatter"
    color: Optional[str] = None
    marker: str = "o"
    size: float = 4.0
    ids: list[Any] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    meta: list[dict[str, Any]] = field(default_factory=list)

    def asdict(self) -> dict[str, Any]:
        return dc_asdict(self, omit_empty=("z", "color", "ids", "labels", "texts", "meta"))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PlotSeries":
        return dc_from_dict(cls, {"name": "", **d})


@dataclass
class Plot(PresentationObject):
    _payload_marker = "__plot__"

    kind: str = "scatter"
    title: str = ""
    x_label: str = ""
    y_label: str = ""
    series: list[PlotSeries] = field(default_factory=list)
    overlays: list[PlotSeries] = field(default_factory=list)
    annotations: list[dict[str, Any]] = field(default_factory=list)
    bounds: Optional[dict[str, float]] = None
    options: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def add_series(self, name: str, x, y, **kwargs) -> PlotSeries:
        s = PlotSeries(name=name, x=list(x), y=list(y), **kwargs)
        self.series.append(s)
        return s

    def add_overlay(self, name: str, x, y, *, kind: str = "cross",
                    color: str = "#111111", marker: str = "x", size: float = 7.0, **kwargs) -> PlotSeries:
        s = PlotSeries(name=name, x=list(x), y=list(y), kind=kind, color=color, marker=marker, size=size, **kwargs)
        self.overlays.append(s)
        return s

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Plot":
        if cls is Plot and (d.get("__plot3d__") or d.get("z_label") is not None):
            return Plot3D.from_dict(d)
        return super().from_dict(d)

    def to_csv(self) -> str:
        buf, all_series = io.StringIO(), (*self.series, *self.overlays)
        has_z = any(s.z is not None for s in all_series)
        w = csv.writer(buf)
        w.writerow(["group", "series", "id", "label", "x", "y"] + (["z"] if has_z else []) + ["text"])
        for grp, items in (("series", self.series), ("overlay", self.overlays)):
            for s in items:
                for i in range(min(len(s.x), len(s.y))):
                    row = [grp, s.name, s.ids[i] if i < len(s.ids) else "",
                           s.labels[i] if i < len(s.labels) else "", s.x[i], s.y[i]]
                    if has_z:
                        row.append(s.z[i] if s.z is not None and i < len(s.z) else "")
                    row.append(s.texts[i] if i < len(s.texts) else "")
                    w.writerow(row)
        return buf.getvalue()

    def _draw_series(self, ax, s: PlotSeries) -> None:
        if not s.x or not s.y:
            return
        kw: dict[str, Any] = {"label": s.name or None, **({"color": s.color} if s.color else {})}
        if s.kind == "line":
            ax.plot(s.x, s.y, **kw)
        elif s.kind == "trail":
            ax.plot(s.x, s.y, linestyle="-", marker=s.marker or "x", markersize=max(4.0, s.size), **kw)
        elif s.kind in ("bar", "hist"):
            ax.bar(s.x, s.y, **kw)
        else:
            ax.scatter(s.x, s.y, s=max(8.0, s.size * s.size), marker=(s.marker or "o"), **kw)

    def _configure_axes(self, ax) -> None:
        if self.options.get("log_y"):
            ax.set_yscale("log")
        ax.grid(True, alpha=0.25)

    def render_matplotlib(self, ax=None, *, save_to: Optional[str | Path] = None,
                          dpi: Optional[int] = None, figsize=(7, 5)):
        dpi = env_variables.PLOT_DEFAULT_DPI if dpi is None else dpi
        created = ax is None
        if created:
            import matplotlib.pyplot as plt
            if isinstance(self, Plot3D):
                fig = plt.figure(figsize=figsize)
                ax = fig.add_subplot(111, projection="3d")
            else:
                fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure
        all_series = (*self.series, *self.overlays)
        for s in all_series:
            self._draw_series(ax, s)
        for attr, setter in (("title", ax.set_title), ("x_label", ax.set_xlabel), ("y_label", ax.set_ylabel)):
            if val := getattr(self, attr):
                setter(val)
        self._configure_axes(ax)
        if any(s.name for s in all_series):
            ax.legend(fontsize="small", loc="best")
        if save_to is not None:
            fig.savefig(str(save_to), dpi=dpi, bbox_inches="tight")
            if created:
                import matplotlib.pyplot as plt
                plt.close(fig)
        return fig, ax

    def to_png_bytes(self, *, dpi: Optional[int] = None, figsize=(7.0, 4.5)) -> bytes:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        dpi = env_variables.PLOT_PNG_DPI if dpi is None else dpi
        fig = Figure(figsize=figsize, dpi=dpi)
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111, projection="3d") if isinstance(self, Plot3D) else fig.add_subplot(111)
        self.render_matplotlib(ax=ax, dpi=dpi, figsize=figsize)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
        return buf.getvalue()

    def text(self) -> str:
        n_pts, n_ov = sum(len(s.x) for s in self.series), sum(len(s.x) for s in self.overlays)
        parts = [f"Plot({self.kind}", f"title={self.title!r}" if self.title else "",
                 f"series={len(self.series)}", f"points={n_pts}", f"overlays={n_ov}" if n_ov else ""]
        return ", ".join(p for p in parts if p) + ")"


@dataclass
class Plot3D(Plot):
    _payload_marker = "__plot3d__"

    z_label: str = ""
    elevation: float = field(default_factory=lambda: env_variables.PLOT3D_DEFAULT_ELEVATION)
    azimuth: float = field(default_factory=lambda: env_variables.PLOT3D_DEFAULT_AZIMUTH)

    def _draw_series(self, ax, s: PlotSeries) -> None:
        if not s.x:
            return
        zs = s.z if s.z is not None else [0.0] * len(s.x)
        kw: dict[str, Any] = {"label": s.name or None, **({"color": s.color} if s.color else {})}
        if s.kind in ("line", "trail"):
            ax.plot(s.x, s.y, zs, marker=(s.marker if s.kind == "trail" else None), **kw)
        else:
            ax.scatter(s.x, s.y, zs, s=max(8.0, s.size * s.size), marker=(s.marker or "o"), **kw)

    def _configure_axes(self, ax) -> None:
        ax.view_init(elev=self.elevation, azim=self.azimuth)
        if self.z_label:
            ax.set_zlabel(self.z_label)


@dataclass
class Graph(PresentationObject):
    _payload_marker = "__graph__"

    nodes: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)
    directed: bool = True
    title: str = ""
    layout: str = "dot"
    options: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def add_node(self, node_id: str, label: Optional[str] = None, **attrs) -> dict[str, Any]:
        node = {"id": str(node_id), "label": str(label if label is not None else node_id), **attrs}
        self.nodes.append(node)
        return node

    def add_edge(self, src: str, dst: str, label: str = "", **attrs) -> dict[str, Any]:
        edge = {"src": str(src), "dst": str(dst), "label": str(label), **attrs}
        self.edges.append(edge)
        return edge

    def to_dot(self) -> str:
        esc = lambda s: str(s).replace('"', '\\"')
        kind, arrow = ("digraph", "->") if self.directed else ("graph", "--")
        lines = [f'{kind} "{esc(self.title or "G")}" {{']
        for n in self.nodes:
            extra = [f'label="{esc(n.get("label", n["id"]))}"',
                     *(f'{k}="{esc(v)}"' for k, v in n.items() if k not in ("id", "label") and v is not None)]
            lines.append(f'  "{esc(n["id"])}" [{", ".join(extra)}];')
        for e in self.edges:
            lbl = esc(e.get("label", ""))
            lines.append(f'  "{esc(e["src"])}" {arrow} "{esc(e["dst"])}"' + (f' [label="{lbl}"]' if lbl else "") + ";")
        lines.append("}")
        return "\n".join(lines)

    def text(self) -> str:
        return f"Graph({self.title or 'untitled'}: {len(self.nodes)} nodes, {len(self.edges)} edges)"
