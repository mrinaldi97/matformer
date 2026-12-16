"""One export path for tables, text and logs: CSV, JSON, HTML or plain text.

Format choices and escaping live here; asking for a filename is a frontend concern and stays in
the backend (``Renderer.export_ask``).
"""
import csv
import html
import json
from pathlib import Path

TABLE_FORMATS = [("CSV", "*.csv"), ("JSON", "*.json"), ("HTML", "*.html"), ("Text", "*.txt")]
TEXT_FORMATS = [("Text", "*.txt"), ("JSON", "*.json"), ("HTML", "*.html")]
IMAGE_FORMATS = [("PNG", "*.png"), ("SVG", "*.svg"), ("PDF", "*.pdf")]
DATA_FORMATS = [("CSV", "*.csv"), ("JSON", "*.json"), ("JSONL", "*.jsonl")]
EXPORT_STYLES = ("default", "paper", "colorblind", "monochrome", "dark")

CM_PER_INCH = 2.54

DEFAULT_EXPORT_PREFS = {
    "dpi": 200,
    "width_cm": 19.0,
    "height_cm": 11.5,
    "font_size": 10,
    "default_style": "default",
    "show_legend": True,
    "hi_res": False,
}


def cm_to_in(cm: float) -> float:
    return float(cm) / CM_PER_INCH

STYLE_PRESETS = {
    "paper": {
        "bg": "#ffffff", "surface": "#ffffff", "text": "#111111", "muted": "#444444",
        "border": "#222222", "grid": "#dddddd",
        "colors": ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#332288", "#882255"],
        "linestyles": ["-"],
    },
    "colorblind": {
        "bg": "#ffffff", "surface": "#ffffff", "text": "#1a1a1a", "muted": "#555555",
        "border": "#333333", "grid": "#e5e5e5",
        "colors": ["#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77", "#CC6677", "#882255", "#AA4499"],
        "linestyles": ["-"],
    },
    "monochrome": {
        "bg": "#ffffff", "surface": "#ffffff", "text": "#111111", "muted": "#444444",
        "border": "#111111", "grid": "#dcdcdc",
        "colors": ["#111111", "#444444", "#777777", "#222222", "#555555", "#888888"],
        "linestyles": ["-", "--", "-.", ":"],
    },
    "dark": {
        "bg": "#181a1f", "surface": "#1e2128", "text": "#eceff4", "muted": "#a7b0be",
        "border": "#4b5263", "grid": "#2c313c",
        "colors": ["#56B4E9", "#FF8C42", "#4CC38A", "#E392C2", "#F2C94C", "#79A6F6", "#D98A6C", "#B085F5"],
        "linestyles": ["-"],
    },
}


def safe_filename(name, fallback="export"):
    cleaned = "".join(c if c.isalnum() or c in "._- " else "_" for c in str(name or fallback)).strip()
    return (cleaned or fallback)[:80]


def get_export_prefs(app_or_settings) -> dict:
    raw = app_or_settings.get("export_prefs") if isinstance(app_or_settings, dict) else (
        getattr(app_or_settings, "settings", None) or {}
    ).get("export_prefs")
    merged = dict(DEFAULT_EXPORT_PREFS)
    if isinstance(raw, dict):
        if "width_cm" not in raw and raw.get("width_in") is not None:
            merged["width_cm"] = round(float(raw["width_in"]) * CM_PER_INCH, 1)
        if "height_cm" not in raw and raw.get("height_in") is not None:
            merged["height_cm"] = round(float(raw["height_in"]) * CM_PER_INCH, 1)
        merged.update({k: v for k, v in raw.items() if k in merged and v is not None})
    merged["width_in"] = round(cm_to_in(merged["width_cm"]), 3)
    merged["height_in"] = round(cm_to_in(merged["height_cm"]), 3)
    return merged


def save_export_prefs(app, prefs: dict) -> dict:
    clean = dict(DEFAULT_EXPORT_PREFS)
    src = dict(prefs or {})
    if "width_cm" not in src and src.get("width_in") is not None:
        src["width_cm"] = float(src["width_in"]) * CM_PER_INCH
    if "height_cm" not in src and src.get("height_in") is not None:
        src["height_cm"] = float(src["height_in"]) * CM_PER_INCH
    for k in clean:
        if k in src and src[k] is not None:
            clean[k] = src[k]
    clean["dpi"] = max(72, min(600, int(clean["dpi"])))
    clean["width_cm"] = round(max(5.0, min(60.0, float(clean["width_cm"]))), 1)
    clean["height_cm"] = round(max(4.0, min(50.0, float(clean["height_cm"]))), 1)
    clean["font_size"] = max(6, min(28, int(clean["font_size"])))
    if clean["default_style"] not in EXPORT_STYLES:
        clean["default_style"] = "default"
    settings = getattr(app, "settings", None)
    if isinstance(settings, dict):
        settings["export_prefs"] = clean
        saver = getattr(app, "_save_settings", None)
        if callable(saver):
            saver()
    return {**clean, "width_in": round(cm_to_in(clean["width_cm"]), 3),
            "height_in": round(cm_to_in(clean["height_cm"]), 3)}


def _fmt(path):
    return Path(path).suffix.lower().lstrip(".") or "txt"


def _html_page(title, body):
    return ("<!doctype html>\n<html><head><meta charset='utf-8'><title>"
            + html.escape(title) + "</title><style>body{font-family:system-ui,sans-serif;"
            "margin:2rem;color:#1d1c1a}table{border-collapse:collapse;width:100%}"
            "th,td{border:1px solid #d9d7d2;padding:.35rem .5rem;text-align:left;"
            "font-size:.9rem}th{background:#f4f4f2}code{font-family:ui-monospace,monospace}"
            "</style></head><body>\n<h1>" + html.escape(title) + "</h1>\n" + body
            + "\n</body></html>\n")


def write_rows(path, rows, columns=None, title="Matformer export"):
    """Write rows (dicts) as CSV, JSON or an HTML table; text falls back to tab-separated."""
    rows = list(rows or [])
    columns = list(columns or (rows[0].keys() if rows else []))
    fmt = _fmt(path)
    if fmt == "csv":
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    elif fmt == "json":
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=2, ensure_ascii=False, default=str)
    elif fmt == "html":
        head = "".join(f"<th>{html.escape(str(c))}</th>" for c in columns)
        body = "".join(
            "<tr>" + "".join(f"<td>{html.escape(str(row.get(c, '')))}</td>" for c in columns)
            + "</tr>" for row in rows)
        Path(path).write_text(_html_page(title, f"<table><thead><tr>{head}</tr></thead>"
                                                f"<tbody>{body}</tbody></table>"), "utf-8")
    else:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("\t".join(columns) + "\n")
            for row in rows:
                handle.write("\t".join(str(row.get(c, "")) for c in columns) + "\n")


def write_text(path, text, title="Matformer export"):
    fmt = _fmt(path)
    if fmt == "json":
        Path(path).write_text(json.dumps({"title": title, "text": text}, indent=2,
                                         ensure_ascii=False), "utf-8")
    elif fmt == "html":
        Path(path).write_text(_html_page(title, f"<pre>{html.escape(text)}</pre>"), "utf-8")
    else:
        Path(path).write_text(text, "utf-8")


def write_timeseries(path, series_data, *, fmt=None, title="Matformer export", summary=None):
    chosen = (fmt or _fmt(path)).lower().lstrip(".")
    items = []
    if isinstance(series_data, dict):
        for (run, key), pts in sorted(series_data.items()):
            items.append({"label": f"{run} · {key}", "run": run, "metric": key, "points": list(pts or [])})
    else:
        for entry in series_data or ():
            items.append({
                "label": entry.get("label", ""),
                "run": entry.get("run", ""),
                "metric": entry.get("metric", ""),
                "points": list(entry.get("points") or []),
            })
    if chosen == "csv":
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["run", "metric", "step", "value"])
            for item in items:
                for pt in item["points"]:
                    if len(pt) >= 2:
                        writer.writerow([item["run"], item["metric"], pt[0], pt[1]])
    elif chosen == "jsonl":
        with open(path, "w", encoding="utf-8") as handle:
            for item in items:
                rec = {"type": "metric", "run": item["run"], "key": item["metric"],
                       "points": item["points"]}
                if summary and item["run"] in summary and item["metric"] in (summary[item["run"]] or {}):
                    rec["summary"] = summary[item["run"]][item["metric"]]
                handle.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    else:
        payload = {"title": title, "series": items}
        if summary:
            payload["summary"] = summary
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)


def _resolve_style(style: str, palette: dict = None) -> dict:
    if style in STYLE_PRESETS:
        return STYLE_PRESETS[style]
    pal = palette or {}
    if pal.get("name") == "dark":
        return STYLE_PRESETS["dark"]
    return {
        "bg": pal.get("surface", "#ffffff"),
        "surface": pal.get("surface", "#ffffff"),
        "text": pal.get("text", "#1d1c1a"),
        "muted": pal.get("muted", "#555555"),
        "border": pal.get("border", "#cccccc"),
        "grid": pal.get("zebra", "#e8e8e8"),
        "colors": STYLE_PRESETS["paper"]["colors"],
        "linestyles": ["-"],
    }


def render_plot_image(path, series_items, *, kind="line", title="", x_label="", y_label="",
                      logy=False, bins=30, style="default", palette=None, prefs=None,
                      show_legend=True, focus=None, smooth=0.0):
    import math
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matformer.utils.presentations.metrics import ema

    cfg = {**DEFAULT_EXPORT_PREFS, **(prefs or {})}
    st = _resolve_style(style or cfg.get("default_style", "default"), palette)
    colors = st["colors"]
    linestyles = st.get("linestyles") or ["-"]
    font_size = int(cfg.get("font_size", 10))
    dpi = int(cfg.get("dpi", 200))
    width_in = cm_to_in(cfg["width_cm"]) if "width_cm" in cfg else float(cfg.get("width_in", 7.5))
    height_in = cm_to_in(cfg["height_cm"]) if "height_cm" in cfg else float(cfg.get("height_in", 4.5))
    smooth_val = max(0.0, min(0.99, float(smooth or 0.0)))

    fig = Figure(figsize=(width_in, height_in), dpi=dpi, facecolor=st["bg"])
    ax = fig.add_subplot(111)
    ax.set_facecolor(st["surface"])
    ax.grid(True, color=st["grid"], linewidth=0.7, alpha=0.9)
    ax.tick_params(colors=st["muted"], labelsize=max(7, font_size - 1))
    for spine in ax.spines.values():
        spine.set_color(st["border"])
    if title:
        ax.set_title(title, fontsize=font_size + 1, color=st["text"])
    if x_label:
        ax.set_xlabel(x_label, fontsize=font_size, color=st["text"])
    if y_label:
        ax.set_ylabel(y_label, fontsize=font_size, color=st["text"])

    if kind == "histogram":
        vals = [float(y) for _lbl, _xs, ys, _r, _k in series_items for y in (ys or ())
                if y is not None and math.isfinite(float(y))]
        if vals:
            ax.hist(vals, bins=max(2, int(bins or 30)), color=colors[0], alpha=0.82)
        if not y_label:
            ax.set_ylabel("count", fontsize=font_size, color=st["text"])
    elif kind == "bar":
        bars = []
        for idx, (lbl, _xs, ys, _r, _k) in enumerate(series_items):
            if ys:
                bars.append((lbl, float(ys[-1]), colors[idx % len(colors)]))
        for idx, (lbl, val, col) in enumerate(bars[:40]):
            ax.bar(idx, val, color=col, width=0.72)
        if bars:
            ax.set_xticks(range(len(bars[:40])))
            ax.set_xticklabels([b[0][:24] for b in bars[:40]], fontsize=max(6, font_size - 2),
                               rotation=35, ha="right", color=st["muted"])
        ax.axhline(0, color=st["border"], linewidth=0.8)
    else:
        for idx, (lbl, xs, ys, run, _key) in enumerate(series_items):
            pts = [(float(x), float(y)) for x, y in zip(xs or (), ys or ())
                   if x is not None and y is not None and math.isfinite(float(x)) and math.isfinite(float(y))
                   and (not logy or float(y) > 0.0)]
            if not pts:
                continue
            cx, cy = [p[0] for p in pts], [p[1] for p in pts]
            if smooth_val > 0.0 and len(cy) > 1 and kind == "line":
                cy = ema(cy, smooth_val)
            col = colors[idx % len(colors)]
            ls = linestyles[(idx // len(colors)) % len(linestyles)] if len(linestyles) > 1 else "-"
            alpha = 1.0 if (not focus or not run or run == focus) else 0.25
            if kind == "scatter" or len(cx) == 1:
                ax.scatter(cx, cy, color=col, alpha=alpha, s=22, label=lbl)
            else:
                lw = 2.2 if (focus and run == focus) else 1.6
                ax.plot(cx, cy, color=col, linestyle=ls, alpha=alpha, linewidth=lw, label=lbl)
        if logy:
            ax.set_yscale("log")
        if show_legend:
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                leg = ax.legend(fontsize=max(7, font_size - 2), loc="best", framealpha=0.85,
                                facecolor=st["surface"], edgecolor=st["border"])
                for txt in leg.get_texts():
                    txt.set_color(st["text"])

    fig.tight_layout(pad=1.0)
    fmt = _fmt(path)
    save_kwargs = {"facecolor": fig.get_facecolor(), "bbox_inches": "tight"}
    if fmt == "png":
        save_kwargs["dpi"] = dpi
    fig.savefig(path, **save_kwargs)
    return path
