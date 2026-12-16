"""Output shaping, log cleaning, pagination, and payload-size guards for Matformer MCP.

Keeps LLM tool outputs compact, navigable, and safe against multi-megabyte RPC payloads
(e.g. runs.get, runs.summaries, jobs.list, or raw tqdm logs).
"""
from __future__ import annotations

import ast
import base64
import fnmatch
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

from matformer.utils.presentations.table import Table
from matformer.utils.presentations.viz_objects import Graph, Plot, PlotSeries

DEFAULT_MAX_OUTPUT_CHARS = 32_000

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_RANK_PREFIX_RE = re.compile(r"^\[rank\d+\]:\s*")
_LAMBDA_DEFAULT_RE = re.compile(r"^lambda\s*:\s*(.+?)\(\s*\)$")
_ERR_RE = re.compile(
    r"(Traceback \(most recent call last\)|^\s*File \".+\", line \d+|"
    r"\b[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Interrupt)\b|"
    r"\b(?:ERROR|FATAL|CRITICAL|Segmentation fault|SIGSEGV|OOM|CUDA out of memory)\b)",
    re.IGNORECASE,
)

_KEY_PARAM_PREFIXES = (
    "model/model_class", "model/type", "model/hidden_size", "model/num_hidden_layers",
    "model/vocab_size", "model/is_causal", "model/base_model",
    "training/optimizer", "training/lr", "training/final_lr", "training/batch_size",
    "training/accumulate_grad_batches", "training/max_epochs", "training/max_steps",
    "training/total_steps", "training/precision", "training/learning_signals",
    "training/learning_signal_selector", "training/virtual_only", "training/seed",
)


def pick_key_params(config: Any) -> dict[str, Any]:
    """Return a compact subset of high-signal hyperparameters from flattened RunDB config."""
    if not isinstance(config, dict):
        return {}
    out = {k: config[k] for k in _KEY_PARAM_PREFIXES if k in config}
    for k in sorted(config):
        if k.startswith(("data/", "plugin/")) and k.endswith(("/type", "/data_root", "/targets")):
            out.setdefault(k, config[k])
            if len(out) >= 28:
                break
    return out


def parse_ast_default(raw: Any) -> Any:
    """Turn MatformerRegistry's AST default string into clean YAML-friendly Python values."""
    if raw in (None, "", "None", "null"):
        return None
    text = str(raw).strip()
    m = _LAMBDA_DEFAULT_RE.match(text)
    if m:
        text = m.group(1).strip()
    try:
        val = ast.literal_eval(text)
        if isinstance(val, tuple):
            return list(val)
        return val
    except Exception:
        return text


def walk_path(obj: Any, path: str) -> Any:
    """Follow a slash-separated path (e.g. 'run/id' or 'metrics/train/loss')."""
    value = obj
    parts = [p for p in str(path).split("/") if p != ""]
    for idx, part in enumerate(parts):
        remaining = "/".join(parts[idx:])
        if isinstance(value, dict) and remaining in value:
            return value[remaining]
        if isinstance(value, list):
            value = value[int(part)]
        elif isinstance(value, dict):
            if part not in value:
                avail = list(value.keys())[:20]
                raise KeyError(f"Key '{part}' not found at '{path}' (sample keys: {avail})")
            value = value[part]
        else:
            raise KeyError(f"Cannot descend into {type(value).__name__} at '{part}'")
    return value


def _match_prefix(key: str, prefix: str) -> bool:
    if any(ch in prefix for ch in "*?["):
        return fnmatch.fnmatch(key, prefix)
    return key.startswith(prefix)


def project_result(
    data: Any,
    *,
    select: Optional[str] = None,
    prefix: Optional[str] = None,
    fields: Optional[list[str]] = None,
    limit: Optional[int] = None,
    offset: int = 0,
) -> Any:
    """Apply optional path selection, key-prefix filter, field projection, and slicing."""
    eff_fields = list(fields) if fields else None
    if select and "," in str(select) and "/" not in str(select):
        # Ergonomic fallback: select="accuracy,train_accuracy,margin" behaves like fields=[...]
        parsed_fields = [s.strip() for s in str(select).split(",") if s.strip()]
        eff_fields = (eff_fields or []) + parsed_fields
        out = data
    else:
        out = walk_path(data, select) if select else data
    if prefix and isinstance(out, dict):
        out = {k: v for k, v in out.items() if _match_prefix(str(k), prefix)}
    if isinstance(out, list):
        total = len(out)
        start = max(0, int(offset or 0))
        sliced = out[start : start + int(limit)] if limit is not None else out[start:]
        if eff_fields:
            fset = list(eff_fields)
            sliced = [{k: row.get(k) for k in fset if k in row} if isinstance(row, dict) else row
                      for row in sliced]
        if limit is not None or start > 0:
            return {"total": total, "offset": start, "shown": len(sliced), "items": sliced}
        return sliced
    if eff_fields and isinstance(out, dict):
        return {k: out[k] for k in eff_fields if k in out}
    return out


def clean_terminal_log(
    raw_text: str,
    *,
    tail_lines: Optional[int] = 120,
    errors_only: bool = False,
    grep: Optional[str] = None,
) -> dict[str, Any]:
    """Collapse tqdm carriage-return frames, strip ANSI codes, and optionally extract errors."""
    cleaned: list[str] = []
    for raw_line in (raw_text or "").splitlines():
        frame = raw_line.rsplit("\r", 1)[-1]
        frame = _ANSI_RE.sub("", frame).rstrip()
        if frame:
            cleaned.append(frame)

    total_lines = len(cleaned)
    selected = cleaned

    if errors_only:
        picked_idx: set[int] = set()
        in_tb = False
        tb_post = False
        for i, line in enumerate(cleaned):
            body = _RANK_PREFIX_RE.sub("", line)
            if "Traceback (most recent call last):" in body:
                in_tb = True
                tb_post = False
                picked_idx.add(i)
            elif in_tb:
                picked_idx.add(i)
                is_frame = (
                    body.startswith((" ", "\t", "File ", "During handling", "The above exception"))
                    or (bool(body.strip()) and set(body.strip()) <= {"^", "~"})
                )
                if body and not is_frame:
                    in_tb = False
                    tb_post = True
            elif tb_post and body.startswith((" ", "\t", "* ")):
                picked_idx.add(i)
            else:
                tb_post = False
                if _ERR_RE.search(body):
                    for j in range(max(0, i - 3), min(total_lines, i + 4)):
                        picked_idx.add(j)
        selected = [cleaned[i] for i in sorted(picked_idx)]

    if grep:
        pat = re.compile(grep, re.IGNORECASE)
        selected = [line for line in selected if pat.search(line)]

    matched_lines = len(selected)
    if tail_lines is not None and tail_lines > 0 and len(selected) > tail_lines:
        selected = selected[-int(tail_lines):]

    return {
        "total_lines": total_lines,
        "matched_lines": matched_lines,
        "shown_lines": len(selected),
        "truncated": matched_lines > len(selected),
        "text": "\n".join(selected),
    }


def is_stale_heartbeat(hb_payload: Any, *, max_age_sec: float = 600.0) -> tuple[bool, Optional[float]]:
    """Return (is_stale, age_seconds_or_None) for a runs.status / heartbeat payload."""
    if not isinstance(hb_payload, dict):
        return True, None
    inner = hb_payload.get("status") if isinstance(hb_payload.get("status"), dict) else hb_payload
    if isinstance(inner, dict) and isinstance(inner.get("heartbeat"), dict):
        inner = inner["heartbeat"]
    if not isinstance(inner, dict) or not inner:
        return True, None
    ts_raw = inner.get("at") or inner.get("ts")
    if not ts_raw:
        return True, None
    try:
        dt = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
        now = datetime.now(dt.tzinfo) if dt.tzinfo else datetime.now()
        age = max(0.0, (now - dt).total_seconds())
        return (age > max_age_sec), round(age, 1)
    except ValueError:
        return True, None


def summarize_task_runs(
    task_runs: list[dict[str, Any]],
    *,
    limit: int = 10,
    last_only: bool = False,
    prefix: Optional[str] = None,
    metric: Optional[str] = None,
    compact: bool = True,
    collapse: bool = True,
    max_summary_keys: int = 50,
) -> dict[str, Any]:
    """Bound and N-collapse task execution summaries (prevents 16k-row dumps)."""
    from matformer.utils.key_templates import collapse_summary_view

    total = len(task_runs)
    rows = task_runs[-1:] if (last_only and task_runs) else (
        task_runs[-int(limit):] if limit and limit > 0 else list(task_runs)
    )
    out = []
    for row in rows:
        item = dict(row)
        summary = item.get("summary")
        if isinstance(summary, dict):
            view = collapse_summary_view(
                summary,
                prefix=prefix,
                metric=metric,
                collapse=collapse,
                max_keys=(max_summary_keys if compact else 0),
            )
            item["summary"] = view["summary"]
            item["summary_total_keys"] = view["total_keys"]
            item["summary_collapsed"] = view["collapsed"]
            if view["truncated"]:
                item["summary_truncated"] = True
                item["summary_prefixes"] = view.get("prefixes")
                item["available_metrics"] = view.get("available_metrics")
                item["hint"] = view.get("hint")
        out.append(item)
    return {"total": total, "shown": len(out), "tasks": out}


def compact_control_result(
    raw_result: Any,
    *,
    prefix: Optional[str] = None,
    metric: Optional[str] = None,
    collapse: bool = True,
    max_keys: int = 40,
) -> Any:
    """Compact large summary dicts inside live Control `control_result.json` payloads."""
    if not isinstance(raw_result, dict):
        return raw_result
    out = dict(raw_result)
    inner = out.get("result")
    if isinstance(inner, dict) and isinstance(inner.get("summary"), dict):
        from matformer.utils.key_templates import collapse_summary_view
        view = collapse_summary_view(
            inner["summary"], prefix=prefix, metric=metric, collapse=collapse, max_keys=max_keys,
        )
        new_inner = dict(inner)
        new_inner["summary"] = view["summary"]
        new_inner["summary_total_keys"] = view["total_keys"]
        new_inner["summary_collapsed"] = view["collapsed"]
        if view["truncated"]:
            new_inner["summary_truncated"] = True
            new_inner["summary_prefixes"] = view.get("prefixes")
            new_inner["available_metrics"] = view.get("available_metrics")
            new_inner["hint"] = view.get("hint")
        out["result"] = new_inner
    return out


def group_metric_keys(keys: list[str], *, collapse: bool = True) -> dict[str, Any]:
    """Group metric keys by prefix, collapsing per-layer indices via key_templates."""
    from matformer.utils.key_templates import collapse_key

    groups: dict[str, list[str]] = {}
    for k in sorted(keys):
        head = k.split("/", 1)[0] if "/" in k else "_root"
        groups.setdefault(head, []).append(k)
    prefixes = {}
    for p, ks in sorted(groups.items()):
        if collapse:
            collapsed = sorted({collapse_key(k)[0] for k in ks})
            prefixes[p] = {
                "count": len(ks),
                "collapsed_count": len(collapsed),
                "templates": collapsed[:20],
            }
        else:
            prefixes[p] = {"count": len(ks), "sample": ks[:12]}
    return {"total_keys": len(keys), "prefixes": prefixes}


def guard_text_payload(raw: Any, max_chars: int = DEFAULT_MAX_OUTPUT_CHARS) -> tuple[str, Any, bool]:
    """Serialize `raw` to text; if over `max_chars`, return a structured overview instead.

    Returns (text, structured_or_None, was_truncated).
    """
    text = raw if isinstance(raw, str) else json.dumps(raw, indent=2, default=str, ensure_ascii=False)
    if max_chars <= 0 or len(text) <= max_chars:
        return text, (raw if isinstance(raw, dict) else None), False

    overview: dict[str, Any] = {
        "truncated": True,
        "total_chars": len(text),
        "max_chars": max_chars,
        "hint": (
            "Payload exceeded MCP max_chars guard. Narrow the call using `select` (slash path), "
            "`prefix`, `keys`, `fields`, `limit`/`offset`, `compact=true`, or pass `max_chars=0` "
            "(or a larger limit) only if you truly need the full payload."
        ),
    }
    if isinstance(raw, dict):
        key_sizes = {}
        for k, v in raw.items():
            s = len(json.dumps(v, default=str, ensure_ascii=False))
            extra = f" ({len(v)} items)" if isinstance(v, (list, dict)) else ""
            key_sizes[str(k)] = f"{s} chars{extra}"
        overview["type"] = "object"
        overview["keys"] = key_sizes
    elif isinstance(raw, list):
        overview["type"] = "array"
        overview["total_items"] = len(raw)
        if raw and isinstance(raw[0], dict):
            overview["sample_item_keys"] = list(raw[0].keys())
        overview["sample_first"] = raw[:2]
    else:
        overview["type"] = type(raw).__name__

    preview_budget = max(800, min(4000, max_chars // 4))
    overview["preview"] = text[:preview_budget] + "\n... [truncated]"
    out_text = json.dumps(overview, indent=2, default=str, ensure_ascii=False)
    return out_text, overview, True


_IMAGE_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
_MAX_IMAGE_FILE_BYTES = 4 * 1024 * 1024


def _plot_compact_meta(plot: Plot, *, rendered: bool) -> dict[str, Any]:
    out: dict[str, Any] = {
        "summary": plot.text(),
        "kind": plot.kind,
        "title": plot.title,
        "x_label": plot.x_label,
        "y_label": plot.y_label,
        "series": [{"name": s.name, "kind": s.kind, "points": len(s.x)} for s in plot.series],
    }
    if getattr(plot, "z_label", ""):
        out["z_label"] = getattr(plot, "z_label")
    if plot.overlays:
        out["overlays"] = [{"name": s.name, "kind": s.kind, "points": len(s.x)} for s in plot.overlays]
    if plot.bounds:
        out["bounds"] = plot.bounds
    if rendered:
        out["rendered_as_image"] = True
    return out


def _render_plot_block(plot: Plot) -> Optional[dict[str, Any]]:
    try:
        png = plot.to_png_bytes()
    except Exception:
        return None
    return {
        "type": "image",
        "data": base64.b64encode(png).decode("ascii"),
        "mimeType": "image/png",
    }


def _try_image_file_block(raw_path: Any, allowed_roots: Optional[Sequence[Path]]) -> Optional[dict[str, Any]]:
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    p = Path(raw_path).expanduser()
    mime = _IMAGE_MIME.get(p.suffix.lower())
    if not mime or not p.is_file():
        return None
    try:
        resolved = p.resolve()
        if allowed_roots:
            if not any(resolved.is_relative_to(r.resolve()) for r in allowed_roots):
                return None
        if resolved.stat().st_size > _MAX_IMAGE_FILE_BYTES:
            return None
        data = resolved.read_bytes()
    except OSError:
        return None
    return {
        "type": "image",
        "data": base64.b64encode(data).decode("ascii"),
        "mimeType": mime,
    }


def _format_table_text(tbl: Table, max_chars: int) -> str:
    full = tbl.text()
    if max_chars <= 0 or len(full) <= max_chars or len(tbl.rows) <= 5:
        return full
    # Binary search largest prefix of rows that fits within max_chars
    lo, hi = 1, len(tbl.rows)
    best = Table(tbl.columns, tbl.rows[:1], empty_text=tbl.empty_text).text()
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = Table(tbl.columns, tbl.rows[:mid], empty_text=tbl.empty_text).text()
        if len(cand) + 120 <= max_chars:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    shown = lo - 1
    return (
        f"{best}\n\n... (showing {shown} of {len(tbl.rows)} rows; "
        f"pass max_chars=0 for full table)"
    )


def _histogram_to_plot(raw: dict[str, Any]) -> Optional[Plot]:
    edges = raw.get("edges")
    counts = raw.get("counts")
    if not (isinstance(edges, list) and isinstance(counts, list) and len(edges) == len(counts) + 1 and counts):
        return None
    centers = [0.5 * (float(edges[i]) + float(edges[i + 1])) for i in range(len(counts))]
    p = Plot(
        kind="hist",
        title=str(raw.get("title") or "Histogram"),
        x_label=str(raw.get("x_label") or "value"),
        y_label=str(raw.get("y_label") or "count"),
    )
    p.series.append(PlotSeries(name=str(raw.get("mode") or "hist"), x=centers, y=[float(c) for c in counts], kind="bar"))
    return p


def format_tool_response(
    raw: Any,
    *,
    max_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    render_plots: bool = True,
    allowed_roots: Optional[Sequence[Path]] = None,
) -> tuple[list[dict[str, Any]], Optional[dict[str, Any]]]:
    """Convert a tool return value into MCP content blocks (text + optional PNG image blocks).

    Aware of Matformer's native `Table`, `Plot`, `Plot3D`, `Graph` wire payloads (from
    `matformer.utils.presentations.table` and `matformer.utils.presentations.viz_objects`), histogram dicts, and
    saved plot image paths (`runs.plot`).
    """
    images: list[dict[str, Any]] = []

    # 1. Native Table object or wire payload
    if isinstance(raw, Table) or Table.is_payload(raw):
        tbl = raw if isinstance(raw, Table) else Table.from_dict(raw)
        text = _format_table_text(tbl, max_chars)
        structured = tbl.asdict() if (max_chars <= 0 or len(tbl.rows) <= 200) else None
        return [{"type": "text", "text": text}], structured

    # 2. Native Graph object or wire payload
    if isinstance(raw, Graph) or Graph.is_payload(raw):
        graph = raw if isinstance(raw, Graph) else Graph.from_dict(raw)
        text, structured, _ = guard_text_payload(f"{graph.text()}\n\n{graph.to_dot()}", max_chars=max_chars)
        return [{"type": "text", "text": text}], structured

    # 3. Direct Plot / Plot3D object or wire payload
    if isinstance(raw, Plot) or Plot.is_payload(raw):
        plot = raw if isinstance(raw, Plot) else Plot.from_dict(raw)
        if render_plots:
            img = _render_plot_block(plot)
            if img is not None:
                images.append(img)
        payload = plot.asdict() if (max_chars <= 0 and not images) else _plot_compact_meta(plot, rendered=bool(images))
        text, structured, _ = guard_text_payload(payload, max_chars=max_chars)
        return [{"type": "text", "text": text}, *images], structured

    # 4. Dict wrapping a Plot/Plot3D, histogram, nested Table(s), or saved image file path
    shaped = raw
    if isinstance(raw, dict):
        shaped = dict(raw)
        nested_plot = shaped.get("plot")
        if isinstance(nested_plot, Plot) or Plot.is_payload(nested_plot):
            plot = nested_plot if isinstance(nested_plot, Plot) else Plot.from_dict(nested_plot)
            if render_plots:
                img = _render_plot_block(plot)
                if img is not None:
                    images.append(img)
            if images and max_chars > 0:
                shaped["plot"] = _plot_compact_meta(plot, rendered=True)
                omitted = [k for k in ("points", "coords", "ids", "labels") if k in shaped]
                for k in omitted:
                    shaped.pop(k, None)
                if omitted:
                    shaped["note"] = (
                        f"Omitted raw {omitted} arrays because the plot is attached as an image; "
                        "pass max_chars=0 or render_plots=false to inspect raw coordinates."
                    )
        elif render_plots and "edges" in shaped and "counts" in shaped:
            hplot = _histogram_to_plot(shaped)
            if hplot is not None:
                img = _render_plot_block(hplot)
                if img is not None:
                    images.append(img)
                    shaped["rendered_as_image"] = True

        if render_plots and not images and "path" in shaped:
            img = _try_image_file_block(shaped.get("path"), allowed_roots)
            if img is not None:
                images.append(img)
                shaped["rendered_as_image"] = True

        # Render nested Table wire payloads cleanly as text when compacting
        for k, v in list(shaped.items()):
            if isinstance(v, Table) or Table.is_payload(v):
                tbl = v if isinstance(v, Table) else Table.from_dict(v)
                shaped[k] = {"columns": tbl.columns, "row_count": len(tbl.rows), "table": tbl.text()}

        # Auto-collapse large flat metric 'summary' dicts (e.g. standalone task.run static_model_analysis)
        raw_sum = shaped.get("summary")
        if (
            max_chars > 0
            and isinstance(raw_sum, dict)
            and len(raw_sum) > 40
            and not shaped.get("summary_collapsed")
            and all(not isinstance(v, (dict, list)) for v in list(raw_sum.values())[:20])
        ):
            from matformer.utils.key_templates import collapse_summary_view
            view = collapse_summary_view(raw_sum, collapse=True, max_keys=45)
            shaped["summary"] = view["summary"]
            shaped["summary_total_keys"] = view["total_keys"]
            shaped["summary_collapsed"] = view["collapsed"]
            if view["truncated"]:
                shaped["summary_truncated"] = True
                shaped["summary_prefixes"] = view.get("prefixes")
                shaped["available_metrics"] = view.get("available_metrics")
                shaped["hint"] = (
                    (view.get("hint") or "")
                    + " Or pass max_chars=0 for the complete raw summary."
                ).strip()
            if isinstance(shaped.get("text"), str) and len(shaped["text"]) > 4000:
                shaped["text"] = (
                    f"[omitted {len(shaped['text'])}-char flat text dump; see collapsed `summary` above "
                    "or pass max_chars=0 for full raw output]"
                )

    text, structured, _ = guard_text_payload(shaped, max_chars=max_chars)
    return [{"type": "text", "text": text}, *images], structured
