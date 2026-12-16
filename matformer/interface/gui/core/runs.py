"""Shared verbs and pure logic for Runs & Compare (`runs.toml`) and Run Inspector (`run_detail.toml`).

No toolkit imports here: every handler mutates page state and speaks only through the abstract
renderer and server RPCs (`runs.list`, `runs.series`, `runs.config`, `runs.tasks`, `runs.records`,
`runs.status`, `runs.control`, `runs.export_jsonl`)."""
import fnmatch
import json
import math
from pathlib import Path

from . import exports
from .page import LOCALS, handler
from .panels import SPEC_FIELDS, Context, defaults, matches, panel_points

SERIES_DEBOUNCE_MS = 200
AUTO_TICK = 3
DEFAULT_MAX_POINTS = 400
RECORDS_PAGE_SIZE = 50
NOTES_FILE = Path.home() / ".matformer" / "run_notes.json"


# ── pure filtering, comparison and formatting helpers ────────────────────────────────────────
def filter_runs(runs, project=None, status=None, sweep=None, query="") -> list:
    proj = None if project in (None, "", "all projects") else str(project)
    stat = None if status in (None, "", "all", "all statuses") else str(status).lower()
    sw = None if sweep in (None, "", "all", "all sweeps") else str(sweep)
    needle = str(query or "").strip().lower()
    out = []
    for row in runs or ():
        if not isinstance(row, dict):
            continue
        if proj is not None and row.get("project") != proj:
            continue
        if stat is not None and str(row.get("status") or "").lower() != stat:
            continue
        if sw is not None and row.get("sweep") != sw and row.get("sweep_point") != sw:
            continue
        if needle:
            haystack = " ".join(str(row.get(k) or "")
                                for k in ("id", "run", "project", "sweep", "sweep_point", "status", "host")).lower()
            if needle not in haystack:
                continue
        out.append(row)
    return out


def _summary_from_points(points) -> dict:
    ys = [float(p[1]) for p in (points or ())
          if len(p) >= 2 and p[1] is not None and math.isfinite(float(p[1]))]
    xs = [float(p[0]) for p in (points or ())
          if len(p) >= 2 and p[0] is not None and math.isfinite(float(p[0]))]
    if not ys or not xs:
        return {}
    return {
        "last": ys[-1], "min": min(ys), "max": max(ys),
        "mean": sum(ys) / len(ys), "count": len(ys),
        "first_step": xs[0], "last_step": xs[-1],
    }


def metrics_comparison_rows(run_ids, summary=None, series=None, metric_filter="",
                            baseline=None) -> list:
    summary = summary or {}
    series = series or {}
    needle = str(metric_filter or "").strip().lower()
    use_glob = any(ch in needle for ch in "*?[")
    base_last = {}
    if baseline:
        for key, stats in (summary.get(baseline) or {}).items():
            if isinstance(stats, dict) and stats.get("last") is not None:
                base_last[key] = float(stats["last"])
    rows = []
    for rid in run_ids or ():
        run_sum = dict(summary.get(rid) or {})
        for (s_run, s_key), pts in series.items():
            if s_run == rid and s_key not in run_sum and pts:
                computed = _summary_from_points(pts)
                if computed:
                    run_sum[s_key] = computed
        for key in sorted(run_sum):
            if needle:
                if use_glob:
                    if not fnmatch.fnmatch(key.lower(), needle):
                        continue
                elif needle not in key.lower():
                    continue
            stats = run_sum[key] or {}
            last_val = stats.get("last")
            row = {
                "run": rid,
                "metric": key,
                "last": last_val,
                "min": stats.get("min"),
                "max": stats.get("max"),
                "mean": stats.get("mean"),
                "step": stats.get("last_step"),
                "count": stats.get("count"),
            }
            if baseline and key in base_last and last_val is not None:
                row["delta"] = round(float(last_val) - base_last[key], 6)
            rows.append(row)
    return rows


def config_diff_rows(run_a: str, cfg_a: dict, run_b: str, cfg_b: dict,
                     only_diff: bool = False) -> list:
    cfg_a = cfg_a or {}
    cfg_b = cfg_b or {}
    keys = sorted(set(cfg_a) | set(cfg_b))
    rows = []
    for key in keys:
        va = cfg_a.get(key)
        vb = cfg_b.get(key)
        diff = va != vb
        if only_diff and not diff:
            continue
        rows.append({
            "field": key,
            "changed": "≠" if diff else "",
            run_a: "" if va is None else str(va),
            run_b: "" if vb is None else str(vb),
            "_diff": diff,
        })
    rows.sort(key=lambda r: (0 if r["_diff"] else 1, r["field"]))
    for row in rows:
        row.pop("_diff", None)
    return rows


def build_auto_panels(keys, *, single_run: bool = False) -> list:
    ordered = sorted({str(k) for k in (keys or ()) if k})
    if not ordered:
        return []
    panels = []
    used = set()
    presets = (
        ("*loss*", "Loss", 1 if single_run else 2),
        ("*lr*,lr*", "Learning rate", 1),
        ("*grad*", "Gradient norm", 1),
        ("*acc*,*f1*,*perplexity*,*ppl*", "Evaluation", 1),
    )
    for glob, title, span in presets:
        matched = [k for k in ordered if matches(k, glob)]
        if matched:
            panels.append({**defaults(), "title": title, "metrics": glob, "span": span,
                           "smooth": 0.0, "visible": True})
            used.update(matched)
    if single_run:
        for key in ordered:
            if key not in used and len(panels) < 12:
                panels.append({**defaults(), "title": key, "metrics": key, "span": 1,
                               "smooth": 0.0, "visible": True})
    elif not panels:
        for key in ordered[:4]:
            panels.append({**defaults(), "title": key, "metrics": key, "span": 1,
                           "smooth": 0.0, "visible": True})
    return panels


def _auto_panels(page) -> None:
    """Populate `page.data['panels']` automatically from available metric keys if empty."""
    data = getattr(page, "data", None)
    if not isinstance(data, dict) or data.get("panels"):
        return
    keys = {k for (_r, k) in (data.get("series") or {})} | set(data.get("_known_keys") or ())
    if keys:
        data["panels"] = build_auto_panels(keys, single_run=bool(data.get("focus")))


def format_duration(seconds) -> str:
    if seconds is None:
        return "—"
    try:
        secs = max(0, int(round(float(seconds))))
    except (TypeError, ValueError):
        return "—"
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def format_kpi_strip(meta: dict, summary: dict, live_status: dict = None) -> str:
    meta = meta or {}
    summary = summary or {}
    live = (live_status or {}).get("status") if isinstance(live_status, dict) else None
    live = live if isinstance(live, dict) else {}

    status = str(meta.get("status") or "unknown")
    steps = live.get("step") if live.get("step") is not None else meta.get("steps")
    total = live.get("total") or meta.get("total_steps") or 0
    step_str = f"{steps}/{total}" if (steps is not None and total) else (
        str(steps) if steps is not None else "—")
    elapsed = format_duration(meta.get("elapsed"))

    loss_key = next((k for k in ("train/loss", "loss") if k in summary), None)
    if loss_key is None:
        loss_key = next((k for k in sorted(summary) if "loss" in k.lower()), None)
    loss_str = "—"
    if loss_key and summary.get(loss_key):
        st = summary[loss_key]
        if st.get("last") is not None and st.get("min") is not None:
            loss_str = f"{st['last']:.4g} (best {st['min']:.4g})"
    elif live.get("loss") is not None:
        loss_str = f"{float(live['loss']):.4g}"

    lr_val = live.get("lr")
    if lr_val is None:
        lr_key = next((k for k in sorted(summary) if k == "lr" or k.endswith("/lr")), None)
        if lr_key and summary.get(lr_key):
            lr_val = summary[lr_key].get("last")
    lr_str = f"{float(lr_val):.3e}" if isinstance(lr_val, (int, float)) else "—"

    return (f"Status: {status}   |   Steps: {step_str}   |   Elapsed: {elapsed}   |   "
            f"Loss: {loss_str}   |   LR: {lr_str}")


def _load_notes() -> dict:
    try:
        if NOTES_FILE.exists():
            data = json.loads(NOTES_FILE.read_text("utf-8"))
            if isinstance(data, dict):
                return data
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def _save_notes(notes: dict) -> None:
    try:
        NOTES_FILE.parent.mkdir(parents=True, exist_ok=True)
        NOTES_FILE.write_text(json.dumps(notes, indent=2, ensure_ascii=False), "utf-8")
    except OSError:
        pass


# ── shared page helpers ──────────────────────────────────────────────────────────────────────
def state(page):
    page.data.setdefault("runs", [])
    page.data.setdefault("meta", {})
    page.data.setdefault("series", {})
    page.data.setdefault("summary", {})
    page.data.setdefault("configs", {})
    page.data.setdefault("ticked", set())
    page.data.setdefault("_known_keys", set())
    page.data.setdefault("_series_version", 0)
    page.data.setdefault("panels", [])
    page.data.setdefault("focus", None)
    page.data.setdefault("baseline", None)
    page.data.setdefault("project", "all projects")
    page.data.setdefault("status_filter", "all")
    page.data.setdefault("sweep_filter", "all sweeps")
    page.data.setdefault("hires", False)
    page.data.setdefault("hparam_catalog", {})
    page.data.setdefault("hparam_predicates", {})
    page.data.setdefault("hparam_runs", [])
    page.data.setdefault("hparam_groups", {})
    return page.data


def get(page, name, default=None):
    fn = page.getters.get(name)
    return fn() if fn else default


def refresh(page):
    sources = ["runrows", "projects", "statuses", "sweeps", "metrics", "metrics_table",
               "panelrows", "wide", "marks"]
    existing = [s for s in sources if s in page.spec.get("source", {})]
    if existing:
        page.fetch(existing)


def bump(page):
    page.data["plot_state"] = int(page.data.get("plot_state") or 0) + 1
    page.paint("plot_state")


def series_points(page, run, key):
    points = (page.data.get("series") or {}).get((run, key)) or []
    return tuple(zip(*points)) if points else ([], [])


def panel_at(page, ctx):
    spec = ctx.get("panel")
    if spec is not None:
        return spec
    row = ctx.get("row") or {}
    if "index" in row:
        panels = page.data.get("panels") or []
        idx = int(row["index"])
        if 0 <= idx < len(panels):
            return panels[idx]
    return None


def _schedule_series_fetch(app, page, delay_ms=SERIES_DEBOUNCE_MS):
    data = state(page)
    prev = data.get("_series_job")
    if prev is not None:
        page.renderer.cancel(page.view, prev)
        data["_series_job"] = None
    data["_series_job"] = page.renderer.schedule(
        page.view, delay_ms, lambda: _do_fetch_series(app, page))


def _do_fetch_series(app, page):
    data = state(page)
    data["_series_job"] = None
    ticked = sorted(data["ticked"])
    if not ticked:
        data["series"] = {}
        data["summary"] = {}
        data["_known_keys"] = set()
        data["rendered_ticked"] = set()
        data["_fetching"] = False
        data["_series_version"] = int(data.get("_series_version") or 0) + 1
        refresh(page)
        bump(page)
        return
    if not app.server.up:
        return
    hires = bool(data.get("hires") or get(page, "hires", False))
    smooth = 0.0 if hires else max(0.0, min(0.99, float(get(page, "smooth", 0.0) or 0.0)))
    max_pts = 0 if hires else DEFAULT_MAX_POINTS
    x_axis = get(page, "xaxis", "step") or "step"
    seq = int(data.get("_series_seq") or 0) + 1
    data["_series_seq"] = seq
    data["_fetching"] = True
    if "marks" in page.spec.get("source", {}):
        page.fetch(["marks"])

    def _got(payload, req_seq=seq, expected_ticked=tuple(ticked)):
        if data.get("_series_seq") != req_seq:
            return
        data["_fetching"] = False
        if not payload or isinstance(payload, tuple):
            if isinstance(payload, tuple):
                app.toast(f"runs.series: {payload[1]}", error=True)
            if "marks" in page.spec.get("source", {}):
                page.fetch(["marks"])
            return
        new_series = {}
        for rid, metrics_map in (payload.get("series") or {}).items():
            for key, pts in (metrics_map or {}).items():
                if pts:
                    new_series[(rid, key)] = pts
        data["series"] = new_series
        data["summary"] = dict(payload.get("summary") or {})
        data["_known_keys"] = set(payload.get("keys") or [])
        data["rendered_ticked"] = set(expected_ticked)
        data["_fetched_smooth"] = float(payload.get("smooth", smooth) or 0.0)
        data["_fetched_xaxis"] = payload.get("x_axis", x_axis)
        data["_series_version"] = int(data.get("_series_version") or 0) + 1
        single = (page.page_id == "run_detail")
        if not data.get("panels") and not data.get("_auto_done"):
            auto = build_auto_panels(data["_known_keys"], single_run=single)
            if auto:
                data["_auto_done"] = True
                logy = bool(get(page, "logy", False))
                for spec in auto:
                    spec["logy"] = logy
                data["panels"] = auto
        if single:
            _refresh_detail_views(page)
        else:
            refresh(page)
        bump(page)

    app.server.call("runs.series",
                    {"runs": ticked, "max_points": max_pts,
                     "smooth": smooth, "x_axis": x_axis},
                    _got)


def _fetch_config_if_missing(app, page, rid):
    data = state(page)
    if not rid or rid in data["configs"] or not app.server.up:
        return
    app.server.call("runs.config", {"run": rid},
                    lambda cfg, r=rid: _got_config(page, r, cfg))


# ── local sources (registered into page.LOCALS) ──────────────────────────────────────────────
def _local_runs_rows(page):
    data = state(page)
    ticked = data["ticked"]
    focus, baseline = data.get("focus"), data.get("baseline")
    filtered = filter_runs(data["runs"], project=data.get("project"),
                           status=data.get("status_filter"),
                           sweep=data.get("sweep_filter"))
    rows = []
    for row in filtered:
        rid = row.get("id")
        mark = ("★" if rid == focus else "") + ("◆" if rid == baseline else "")
        rows.append({
            **row,
            "run": ("☑ " if rid in ticked else "☐ ") + str(row.get("run", "")),
            "mark": mark,
        })
    return rows


def _local_runs_projects(page):
    rows = page.data.get("runs") or []
    projects = sorted({r.get("project") for r in rows if r.get("project")})
    return [{"project": "all projects"}] + [{"project": p} for p in projects]


def _local_runs_statuses(page):
    rows = page.data.get("runs") or []
    seen = {str(r.get("status")) for r in rows if r.get("status")}
    base = ["running", "finished", "failed", "stopped"]
    ordered = [s for s in base if s in seen] + sorted(seen - set(base))
    if not ordered:
        ordered = base
    return [{"status": "all"}] + [{"status": s} for s in ordered]


def _local_runs_sweeps(page):
    rows = page.data.get("runs") or []
    proj = page.data.get("project")
    if proj not in (None, "", "all projects"):
        rows = [r for r in rows if r.get("project") == proj]
    sweeps = sorted({str(r.get("sweep")) for r in rows if r.get("sweep")})
    return [{"sweep": "all sweeps"}] + [{"sweep": s} for s in sweeps]


def _local_runs_metrics(page):
    data = state(page)
    keys = set(data.get("_known_keys") or set())
    keys.update(key for (_run, key) in (data.get("series") or {}))
    return [{"metric": key} for key in sorted(keys)]


def _local_runs_metrics_table(page):
    data = state(page)
    return metrics_comparison_rows(
        sorted(data["ticked"]),
        summary=data.get("summary"),
        series=data.get("series"),
        baseline=data.get("baseline"),
    )


def _local_runs_panels(page):
    return [{
        "index": index,
        "show": "☑" if spec.get("visible", True) else "☐",
        "title": spec.get("title") or spec.get("metrics", "panel"),
        "kind": spec.get("kind", "line"),
        "visible": spec.get("visible", True),
    } for index, spec in enumerate(page.data.get("panels") or [])]


def _local_runs_wide(page):
    data = state(page)
    summary = data.get("summary") or {}
    series = data.get("series") or {}
    configs = data.get("configs") or {}
    focus, baseline = data.get("focus"), data.get("baseline")
    filtered = filter_runs(data["runs"], project=data.get("project"),
                           status=data.get("status_filter"),
                           sweep=data.get("sweep_filter"))
    keys = sorted({k for run_s in summary.values() for k in (run_s or {})}
                  | {k for (_r, k) in series})
    base = {}
    if baseline:
        for key in keys:
            val = (summary.get(baseline) or {}).get(key, {}).get("last")
            if val is not None:
                base[key] = float(val)
    cfg_keys = sorted({field for cfg in configs.values() for field in (cfg or {})})
    columns = (["id", "run", "project", "sweep", "status", "steps", "started"]
               + [f"last {k}" for k in keys]
               + ([f"Δ {k}" for k in keys] if baseline else [])
               + cfg_keys)
    page.data["wide_columns_available"] = columns
    if not page.data.get("wide_columns"):
        page.data["wide_columns"] = columns[:10]
    rows = []
    for run in filtered:
        rid = run.get("id")
        if not rid:
            continue
        values = {
            "id": rid,
            "run": ("★ " if rid == focus else "") + str(run.get("run", "")),
            "project": run.get("project", ""),
            "sweep": run.get("sweep") or "",
            "status": run.get("status", ""),
            "steps": run.get("steps") or 0,
            "started": run.get("started", ""),
        }
        run_sum = summary.get(rid) or {}
        for key in keys:
            val = (run_sum.get(key) or {}).get("last")
            if val is None:
                pts = series.get((rid, key))
                val = pts[-1][1] if pts else None
            if val is not None:
                values[f"last {key}"] = val
                if key in base:
                    values[f"Δ {key}"] = round(float(val) - base[key], 6)
        for field, value in (configs.get(rid) or {}).items():
            values[field] = value
        rows.append(values)
    return rows


def _local_runs_marks(page):
    data = state(page)
    n = len(data["ticked"])
    parts = [f"{n} ticked"]
    if data.get("_fetching"):
        parts.append("loading…")
    if data.get("focus"):
        parts.append(f"focus: {data['focus']}")
    if data.get("baseline"):
        parts.append(f"base: {data['baseline']}")
    return "   ·   ".join(parts)


# ── local sources for Run Inspector (`run_detail.toml`) ──────────────────────────────────────
def _local_detail_choices(page):
    return [{"id": row["id"]} for row in (page.data.get("runs") or []) if row.get("id")]


def _local_detail_badge(page):
    meta = page.data.get("detail_meta") or {}
    if not meta:
        return "No run selected"
    status = meta.get("status") or "unknown"
    proj = meta.get("project") or ""
    host = meta.get("host") or ""
    extra = " · ".join(p for p in (proj, host) if p)
    return f"● {status}" + (f"   ({extra})" if extra else "")


def _local_detail_kpi(page):
    meta = page.data.get("detail_meta") or {}
    if not meta:
        return "Select a run to inspect metrics, hyperparameters, notes, and tasks."
    rid = page.data.get("detail_run_id")
    run_sum = (page.data.get("summary") or {}).get(rid) or {}
    return format_kpi_strip(meta, run_sum, page.data.get("detail_live"))


def _local_detail_params(page):
    params = page.data.get("_detail_params_dict")
    if params is None:
        raw = page.data.get("detail_params")
        if isinstance(raw, list):
            return raw
        params = raw if isinstance(raw, dict) else {}
    return [{"key": k, "value": "" if v is None else str(v)}
            for k, v in sorted(params.items())]


def _local_detail_tasks(page):
    raw = page.data.get("_detail_tasks_raw")
    if raw is None:
        raw = page.data.get("detail_tasks") or []
    rows = []
    for row in raw:
        if not isinstance(row, dict):
            continue
        if "_raw" in row:
            rows.append(row)
            continue
        rows.append({
            "id": row.get("id"),
            "task": row.get("task", ""),
            "phase": row.get("phase", ""),
            "step": row.get("step"),
            "epoch": row.get("epoch"),
            "elapsed": format_duration(row.get("elapsed")),
            "records": row.get("records", 0),
            "_raw": row,
        })
    return rows


def _local_detail_task_summary(page):
    selected = page.data.get("detail_selected_task")
    if isinstance(selected, dict):
        summary = selected.get("summary") or {}
        return [{"key": k, "value": "" if v is None else str(v)}
                for k, v in sorted(summary.items())]
    rows = []
    for task_row in (page.data.get("_detail_tasks_raw") or page.data.get("detail_tasks") or []):
        tname = task_row.get("task", "")
        step = task_row.get("step")
        for k, v in sorted((task_row.get("summary") or {}).items()):
            rows.append({"key": f"{tname}@{step} · {k}", "value": "" if v is None else str(v)})
    return rows


def _local_detail_records(page):
    rows = []
    for rec in (page.data.get("detail_records") or []):
        data_val = rec.get("data")
        preview = json.dumps(data_val, ensure_ascii=False, default=str) if isinstance(data_val, (dict, list)) else str(data_val)
        rows.append({
            "item": rec.get("item"),
            "task": rec.get("task", ""),
            "step": rec.get("step"),
            "data": preview[:300],
            "_full": data_val,
        })
    return rows


def _local_detail_records_info(page):
    offset = int(page.data.get("detail_records_offset") or 0)
    recs = page.data.get("detail_records") or []
    total = int(page.data.get("detail_records_total") or 0)
    if not total and not recs:
        return "0 records"
    hi = offset + len(recs)
    return f"showing {offset + 1}..{hi} of {total}" if recs else f"0 of {total}"


def _local_runs_hparam_keys(page):
    catalog = (state(page).get("hparam_catalog") or {})
    return [{"key": k} for k in sorted(catalog.keys())]


def _local_runs_hparam_group_keys(page):
    catalog = (state(page).get("hparam_catalog") or {})
    return [{"key": "(none)"}] + [{"key": k} for k in sorted(catalog.keys())]


def _local_runs_hparam_vals(page):
    data = state(page)
    key = get(page, "hparam_key", "") or data.get("_hparam_key_selected") or ""
    entries = (data.get("hparam_catalog") or {}).get(key) or []
    return [{"value": "" if item.get("value") is None else str(item.get("value")),
             "count": item.get("count", 0)} for item in entries]


def _local_runs_hparam_filters(page):
    preds = state(page).get("hparam_predicates") or {}
    return [{"key": k, "value": "" if v is None else str(v)} for k, v in sorted(preds.items())]


def _local_runs_hparam_runs(page):
    rows = state(page).get("hparam_runs") or []
    return list(rows)


def _local_runs_hparam_summary(page):
    data = state(page)
    rows = data.get("hparam_runs") or []
    preds = data.get("hparam_predicates") or {}
    groups = data.get("hparam_groups") or {}
    parts = [f"{len(rows)} matching run(s)"]
    if preds:
        parts.append(f"{len(preds)} filter(s)")
    if groups:
        parts.append(f"{len(groups)} group(s)")
    return "   ·   ".join(parts)


LOCALS.update({
    "runs.rows": _local_runs_rows,
    "runs.projects": _local_runs_projects,
    "runs.statuses": _local_runs_statuses,
    "runs.sweeps": _local_runs_sweeps,
    "runs.metrics": _local_runs_metrics,
    "runs.metrics_table": _local_runs_metrics_table,
    "runs.panels": _local_runs_panels,
    "runs.wide": _local_runs_wide,
    "runs.marks": _local_runs_marks,
    "runs.hparam_keys": _local_runs_hparam_keys,
    "runs.hparam_group_keys": _local_runs_hparam_group_keys,
    "runs.hparam_vals": _local_runs_hparam_vals,
    "runs.hparam_filters": _local_runs_hparam_filters,
    "runs.hparam_runs": _local_runs_hparam_runs,
    "runs.hparam_summary": _local_runs_hparam_summary,
    "run_detail.choices": _local_detail_choices,
    "run_detail.badge": _local_detail_badge,
    "run_detail.kpi": _local_detail_kpi,
    "run_detail.params": _local_detail_params,
    "run_detail.tasks": _local_detail_tasks,
    "run_detail.task_summary": _local_detail_task_summary,
    "run_detail.records": _local_detail_records,
    "run_detail.records_info": _local_detail_records_info,
})


# ── Runs & Compare handlers ──────────────────────────────────────────────────────────────────
def _wire_page_vars(app, page):
    data = state(page)
    if data.get("_checks_wired"):
        return
    data["_checks_wired"] = True
    logy = getattr(page, "vars", {}).get("logy")
    if logy is not None:
        logy.watch(lambda _v: runs_apply_globals(app, page, {}))
    hires = getattr(page, "vars", {}).get("hires")
    if hires is not None:
        hires.watch(lambda _v: runs_toggle_hires(app, page, {}))


@handler("runs_loaded")
def runs_loaded(app, page, ctx):
    rows = ctx.get("result") or []
    if isinstance(rows, tuple):
        rows = []
    data = state(page)
    data["runs"] = list(rows)
    data["meta"] = {row["id"]: row for row in rows if row.get("id")}
    pending_sw = data.pop("pending_sweep", None)
    pending_ids = data.pop("pending_compare_ids", None)
    if pending_sw:
        data["sweep_filter"] = pending_sw
        page.set_value("sweep_filter", pending_sw)
        matched = filter_runs(data["runs"], sweep=pending_sw)
        data["ticked"] = {r["id"] for r in matched if r.get("id") and not r.get("offline")}
        data["_auto_ticked"] = True
    elif pending_ids:
        data["sweep_filter"] = "all sweeps"
        page.set_value("sweep_filter", "all sweeps")
        data["ticked"] = {rid for rid in pending_ids if rid in data["meta"]}
        data["_auto_ticked"] = True
    else:
        data["ticked"] = {rid for rid in data["ticked"] if rid in data["meta"]}
    if not data["ticked"] and not data.get("_auto_ticked"):
        data["_auto_ticked"] = True
        active = [row for row in rows if not row.get("offline") and row.get("id")]
        running = [row for row in active if row.get("status") == "running"]
        chosen = (running + [r for r in active if r not in running])[:AUTO_TICK]
        for row in chosen:
            data["ticked"].add(row["id"])
    _wire_page_vars(app, page)
    refresh(page)
    for rid in sorted(data["ticked"]):
        _fetch_config_if_missing(app, page, rid)
    _schedule_series_fetch(app, page, delay_ms=50)


@handler("runs_refresh")
def runs_refresh(app, page, ctx):
    page.fetch(["runs"])


@handler("runs_fetch_series")
def runs_fetch_series(app, page, ctx):
    _schedule_series_fetch(app, page, delay_ms=SERIES_DEBOUNCE_MS)


@handler("runs_metric")
def runs_metric(app, page, ctx):
    """Defensive handler if live metric events arrive: merges cleanly in sorted order."""
    ev = ctx.get("event") or {}
    run, key, points = ev.get("run"), ev.get("key"), ev.get("points")
    data = state(page)
    if run not in data["ticked"] or not points or not key:
        return
    by_x = {float(x): float(y) for x, y in (data["series"].get((run, key)) or [])}
    for pair in points:
        if len(pair) >= 2 and pair[0] is not None and pair[1] is not None:
            fx, fy = float(pair[0]), float(pair[1])
            if math.isfinite(fx) and math.isfinite(fy):
                by_x[fx] = fy
    merged = [[x, by_x[x]] for x in sorted(by_x)]
    data["series"][(run, key)] = merged
    data["summary"].setdefault(run, {})[key] = _summary_from_points(merged)
    data["_known_keys"].add(key)
    data["_series_version"] = int(data.get("_series_version") or 0) + 1
    if data.get("rendered_ticked") is None:
        data["rendered_ticked"] = set(data["ticked"])
    else:
        data["rendered_ticked"].add(run)
    prev = data.get("_metric_bump_job")
    if prev is not None:
        page.renderer.cancel(page.view, prev)
    data["_metric_bump_job"] = page.renderer.schedule(
        page.view, 60, lambda: (data.__setitem__("_metric_bump_job", None), refresh(page), bump(page)))


@handler("runs_toggle_hires")
def runs_toggle_hires(app, page, ctx):
    data = state(page)
    hires = bool(get(page, "hires", False))
    if "hires" in ctx:
        hires = bool(ctx["hires"])
    data["hires"] = hires
    _schedule_series_fetch(app, page, delay_ms=20)


@handler("runs_fetch_hires_panel")
def runs_fetch_hires_panel(app, page, ctx):
    on_data = ctx.get("on_data")
    if not callable(on_data):
        return
    data = state(page)
    ticked = sorted(data.get("rendered_ticked") or data.get("ticked") or ())
    if not ticked or not app.server.up:
        return on_data(dict(data.get("series") or {}))
    spec = ctx.get("spec") or {}
    globs = spec.get("metrics") or "*"
    known = sorted(data.get("_known_keys") or {k for _r, k in (data.get("series") or {})})
    matched = [k for k in known if matches(k, globs)] if globs != "*" else None
    x_axis = get(page, "xaxis", "step") or "step"

    def _done(payload):
        if not payload or isinstance(payload, tuple):
            if isinstance(payload, tuple):
                app.toast(f"hi-res fetch failed: {payload[1]}", error=True)
            return
        smap = {}
        for rid, mmap in (payload.get("series") or {}).items():
            for key, pts in (mmap or {}).items():
                if pts:
                    smap[(rid, key)] = pts
        on_data(smap)

    app.server.call("runs.series",
                    {"runs": ticked, "keys": matched, "max_points": 0,
                     "smooth": 0.0, "x_axis": x_axis},
                    _done)


@handler("runs_toggle")
def runs_toggle(app, page, ctx):
    row = ctx.get("row") or {}
    rid = row.get("id")
    data = state(page)
    if not rid or row.get("offline"):
        return
    if rid in data["ticked"]:
        data["ticked"].discard(rid)
    else:
        data["ticked"].add(rid)
        _fetch_config_if_missing(app, page, rid)
    refresh(page)
    _schedule_series_fetch(app, page, delay_ms=SERIES_DEBOUNCE_MS)


@handler("runs_all")
def runs_all(app, page, ctx):
    data = state(page)
    query = get(page, "search", "")
    visible = filter_runs(data["runs"], project=data.get("project"),
                          status=data.get("status_filter"),
                          sweep=data.get("sweep_filter"), query=query)
    for row in visible:
        rid = row.get("id")
        if rid and not row.get("offline"):
            data["ticked"].add(rid)
            _fetch_config_if_missing(app, page, rid)
    refresh(page)
    _schedule_series_fetch(app, page, delay_ms=SERIES_DEBOUNCE_MS)


@handler("runs_none")
def runs_none(app, page, ctx):
    data = state(page)
    query = get(page, "search", "")
    visible = filter_runs(data["runs"], project=data.get("project"),
                          status=data.get("status_filter"),
                          sweep=data.get("sweep_filter"), query=query)
    for row in visible:
        rid = row.get("id")
        if rid:
            data["ticked"].discard(rid)
    refresh(page)
    _schedule_series_fetch(app, page, delay_ms=SERIES_DEBOUNCE_MS)


@handler("runs_recent")
def runs_recent(app, page, ctx):
    data = state(page)
    for row in filter_runs(data["runs"], project=data.get("project"),
                           status=data.get("status_filter"),
                           sweep=data.get("sweep_filter"))[:AUTO_TICK]:
        rid = row.get("id")
        if rid and not row.get("offline"):
            data["ticked"].add(rid)
            _fetch_config_if_missing(app, page, rid)
    refresh(page)
    _schedule_series_fetch(app, page, delay_ms=SERIES_DEBOUNCE_MS)


@handler("runs_filter_changed")
def runs_filter_changed(app, page, ctx):
    data = state(page)
    prev_sweep = data.get("sweep_filter", "all sweeps")
    data["project"] = get(page, "project", "all projects") or "all projects"
    data["status_filter"] = get(page, "status_filter", "all") or "all"
    new_sweep = get(page, "sweep_filter", "all sweeps") or "all sweeps"
    data["sweep_filter"] = new_sweep
    if new_sweep != prev_sweep and new_sweep not in ("", "all", "all sweeps"):
        matched = filter_runs(data["runs"], project=data.get("project"),
                              status=data.get("status_filter"), sweep=new_sweep)
        ids = [r["id"] for r in matched if r.get("id") and not r.get("offline")]
        if ids:
            data["ticked"] = set(ids)
            for rid in ids:
                _fetch_config_if_missing(app, page, rid)
            refresh(page)
            _schedule_series_fetch(app, page, delay_ms=30)
            return
    refresh(page)


@handler("runs_focus_sweep")
def runs_focus_sweep(app, page, ctx):
    data = state(page)
    row = (ctx or {}).get("row") or {}
    sw = (ctx or {}).get("sweep") or row.get("sweep") or row.get("sweep_point")
    if not sw:
        return app.toast("selected run is not part of a sweep", error=True)
    data["sweep_filter"] = sw
    page.set_value("sweep_filter", sw)
    matched = filter_runs(data["runs"], sweep=sw)
    ids = [r["id"] for r in matched if r.get("id") and not r.get("offline")]
    if ids:
        data["ticked"] = set(ids)
        for rid in ids:
            _fetch_config_if_missing(app, page, rid)
    refresh(page)
    _schedule_series_fetch(app, page, delay_ms=30)
    tabs = page.refs.get("runs_tabs")
    if tabs is not None:
        page.renderer.select_tab(tabs, 0)
    app.toast(f"focused sweep '{sw}' ({len(ids)} run(s))")


@handler("runs_compare_ids")
def runs_compare_ids(app, page, ctx):
    data = state(page)
    wanted = [r for r in ((ctx or {}).get("run_ids") or []) if r]
    sw = (ctx or {}).get("sweep")
    if sw:
        data["sweep_filter"] = sw
        page.set_value("sweep_filter", sw)
    elif wanted:
        data["sweep_filter"] = "all sweeps"
        page.set_value("sweep_filter", "all sweeps")
    if wanted:
        data["ticked"] = set(wanted)
        data["_auto_ticked"] = True
        for rid in wanted:
            _fetch_config_if_missing(app, page, rid)
    refresh(page)
    _schedule_series_fetch(app, page, delay_ms=30)
    tabs = page.refs.get("runs_tabs")
    if tabs is not None:
        page.renderer.select_tab(tabs, 0)


@handler("runs_project")
def runs_project(app, page, ctx):
    runs_filter_changed(app, page, ctx)


@handler("runs_focus")
def runs_focus(app, page, ctx):
    row = ctx.get("row") or {}
    rid = row.get("id")
    if rid:
        page.data["focus"] = rid
        refresh(page)
        bump(page)


@handler("runs_baseline")
def runs_baseline(app, page, ctx):
    row = ctx.get("row") or {}
    rid = row.get("id")
    if rid:
        page.data["baseline"] = rid
        refresh(page)
        bump(page)


@handler("runs_clear_marks")
def runs_clear_marks(app, page, ctx):
    page.data["focus"] = page.data["baseline"] = None
    refresh(page)
    bump(page)


@handler("runs_config")
def runs_config(app, page, ctx):
    row = ctx.get("row") or {}
    rid = row.get("id")
    if rid:
        _fetch_config_if_missing(app, page, rid)


def _got_config(page, run, cfg):
    if cfg and not isinstance(cfg, tuple):
        page.data.setdefault("configs", {})[run] = cfg
        refresh(page)


@handler("runs_apply_globals")
def runs_apply_globals(app, page, ctx):
    logy = bool(get(page, "logy", False))
    xaxis = get(page, "xaxis", "step") or "step"
    for spec in page.data.get("panels") or []:
        spec["logy"] = logy
        spec["xaxis"] = xaxis
    if xaxis != page.data.get("_fetched_xaxis", "step"):
        _schedule_series_fetch(app, page, delay_ms=SERIES_DEBOUNCE_MS)
    else:
        bump(page)


@handler("runs_apply_smooth")
def runs_apply_smooth(app, page, ctx):
    _schedule_series_fetch(app, page, delay_ms=SERIES_DEBOUNCE_MS)


@handler("runs_redraw")
def runs_redraw(app, page, ctx):
    bump(page)


@handler("runs_edit_panel")
def runs_edit_panel(app, page, ctx):
    spec = panel_at(page, ctx)
    data = state(page)
    known = sorted(set(data.get("_known_keys") or ()) | {k for _r, k in (data.get("series") or {})})
    globs = ["*", "train/*", "val/*", "eval/*", "lr*"]
    metric_opts = [m for m in known] + [g for g in globs if g not in known]
    fields = []
    for f in SPEC_FIELDS:
        item = dict(f)
        if item.get("name") == "metrics":
            item["kind"] = "choice"
            item["options"] = metric_opts
            item["searchable"] = True
            item["editable"] = True
            item["label"] = "Metric / glob"
            item["doc"] = "Pick a metric from the dropdown or type comma-separated globs (e.g. train/loss, eval/*)."
        fields.append(item)
    step = {"handler": "edit_spec", "title": "Edit plot" if spec else "Add plot",
            "list": "panels", "fields": fields, "refresh": ["panelrows"]}
    page.run([step], {**ctx, "spec": spec})


@handler("runs_toggle_panel")
def runs_toggle_panel(app, page, ctx):
    spec = panel_at(page, ctx)
    if spec is not None:
        spec["visible"] = not spec.get("visible", True)
        refresh(page)
        bump(page)


@handler("runs_show_all_panels")
def runs_show_all_panels(app, page, ctx):
    for spec in page.data.get("panels") or []:
        spec["visible"] = True
    refresh(page)
    bump(page)


@handler("runs_hide_all_panels")
def runs_hide_all_panels(app, page, ctx):
    for spec in page.data.get("panels") or []:
        spec["visible"] = False
    refresh(page)
    bump(page)


@handler("runs_dup_panel")
def runs_dup_panel(app, page, ctx):
    spec = panel_at(page, ctx)
    if spec is not None:
        page.data.setdefault("panels", []).append(dict(spec))
        refresh(page)
        bump(page)


@handler("runs_del_panel")
def runs_del_panel(app, page, ctx):
    spec = panel_at(page, ctx)
    panels = page.data.setdefault("panels", [])
    if spec in panels:
        panels.remove(spec)
        refresh(page)
        bump(page)


@handler("runs_move_panel")
def runs_move_panel(app, page, ctx):
    spec = panel_at(page, ctx)
    panels = page.data.setdefault("panels", [])
    if spec not in panels:
        return
    index = panels.index(spec)
    target = index + int((ctx.get("step") or {}).get("delta", 0))
    if 0 <= target < len(panels):
        panels[index], panels[target] = panels[target], panels[index]
        refresh(page)
        bump(page)


@handler("runs_plot_metric")
def runs_plot_metric(app, page, ctx):
    key = (ctx.get("row") or {}).get("metric")
    if not key:
        return
    panels = page.data.setdefault("panels", [])
    spec = next((p for p in panels if p.get("metrics") == key or p.get("title") == key), None)
    if spec is not None:
        spec["visible"] = True
    else:
        logy = bool(get(page, "logy", False))
        spec = {**defaults(), "title": key, "metrics": key, "logy": logy, "visible": True}
        panels.append(spec)
    refresh(page)
    bump(page)
    tabs = page.refs.get("runs_tabs") or page.refs.get("detail_tabs")
    if tabs is not None:
        page.renderer.select_tab(tabs, 0)
    grid = page.refs.get("grid") or page.refs.get("detail_grid")
    if grid is not None and hasattr(grid, "scroll_to_panel"):
        page.renderer.schedule(page.view, 30, lambda g=grid, s=spec: g.scroll_to_panel(s))


def _open_config_diff_window(app, page, run_a, run_b):
    data = state(page)
    configs = data.setdefault("configs", {})

    def _show():
        rows = config_diff_rows(run_a, configs.get(run_a) or {}, run_b, configs.get(run_b) or {})
        spec = {
            "title": f"Config diff · {run_a}  vs  {run_b}",
            "min_width": 820,
            "min_height": 520,
            "view": [
                {"type": "label", "text": f"Changed fields listed first ({sum(1 for r in rows if r['changed'])} differences of {len(rows)} fields)",
                 "tone": "muted", "layout": {"stretch": "x", "pad": [0, [0, 6]]}},
                {"type": "table", "columns": ["field", "changed", run_a, run_b],
                 "rows": rows, "empty": "No hyperparameters recorded",
                 "layout": {"stretch": "both", "grow": True}},
            ],
        }
        page.renderer.open_window(app, page, spec, {})

    missing = [r for r in (run_a, run_b) if r not in configs]
    if not missing or not app.server.up:
        return _show()
    pending = {"left": len(missing)}
    for rid in missing:
        def _done(cfg, r=rid):
            if cfg and not isinstance(cfg, tuple):
                configs[r] = cfg
            pending["left"] -= 1
            if pending["left"] <= 0:
                _show()
        app.server.call("runs.config", {"run": rid}, _done)


@handler("runs_compare_configs")
def runs_compare_configs(app, page, ctx):
    data = state(page)
    visible_ids = [r["id"] for r in filter_runs(
        data["runs"], project=data.get("project"), status=data.get("status_filter"))
        if r.get("id")]
    if len(visible_ids) < 2:
        return app.toast("need at least 2 runs to compare configs", error=True)
    focus, baseline = data.get("focus"), data.get("baseline")
    ticked = [rid for rid in visible_ids if rid in data["ticked"]]
    row_id = (ctx.get("row") or {}).get("id")
    if row_id and baseline and row_id != baseline:
        return _open_config_diff_window(app, page, row_id, baseline)
    if focus and baseline and focus != baseline:
        return _open_config_diff_window(app, page, focus, baseline)
    if len(ticked) == 2 and not (ctx.get("step") or {}).get("ask"):
        return _open_config_diff_window(app, page, ticked[0], ticked[1])
    default_a = row_id or (ticked[0] if ticked else visible_ids[0])
    default_b = next((r for r in (ticked[1:] + visible_ids) if r != default_a), visible_ids[1])
    dialog_spec = {
        "title": "Compare run configs",
        "accept": "Compare",
        "min_width": 440,
        "fields": [
            {"name": "run_a", "label": "Run A", "kind": "choice",
             "options": visible_ids, "default": default_a},
            {"name": "run_b", "label": "Run B", "kind": "choice",
             "options": visible_ids, "default": default_b},
        ],
        "do": [{"handler": "runs_compare_configs_go"}],
    }
    page.renderer.open_dialog(app, dialog_spec, {"_page": page})


@handler("runs_compare_configs_go")
def runs_compare_configs_go(app, page, ctx):
    answers = ctx.get("answers") or {}
    run_a, run_b = answers.get("run_a"), answers.get("run_b")
    target_page = getattr(page, "page", page)
    if not run_a or not run_b:
        return app.toast("select two runs to compare", error=True)
    if run_a == run_b:
        return app.toast("choose two different runs", error=True)
    _open_config_diff_window(app, target_page, run_a, run_b)


@handler("runs_export_csv")
def runs_export_csv(app, page, ctx):
    rows = []
    for (run, key), points in sorted((page.data.get("series") or {}).items()):
        rows.extend({"run": run, "metric": key, "step": x, "value": y} for x, y in points)
    if not rows:
        return app.toast("no metrics to export", error=True)
    path = page.renderer.export_ask("Export metrics", "metrics.csv", exports.TABLE_FORMATS)
    if path:
        exports.write_rows(path, rows, ["run", "metric", "step", "value"], "Matformer metrics")
        app.toast(f"saved {path}")


@handler("runs_export_metrics_table")
def runs_export_metrics_table(app, page, ctx):
    rows = _local_runs_metrics_table(page)
    if not rows:
        return app.toast("no metric summaries to export", error=True)
    cols = list(rows[0].keys())
    path = page.renderer.export_ask("Export metrics table", "metrics_summary.csv",
                                    exports.TABLE_FORMATS)
    if path:
        exports.write_rows(path, rows, cols, "Matformer metrics summary")
        app.toast(f"saved {path}")


def _do_export_jsonl(app, page, *, run=None, project=None):
    if not app.server.up:
        return app.toast("connect to a server first", error=True)
    stem = (run or project or "runs").replace("/", "_").replace(" ", "_")
    if stem == "all_projects":
        stem = "all_runs"
    path = page.renderer.export_ask("Export JSONL", f"{stem}.jsonl",
                                    [("JSON Lines", "*.jsonl"), ("All files", "*.*")])
    if not path:
        return
    params = {}
    if run:
        params["run"] = run
    elif project and project != "all projects":
        params["project"] = project
    app.status("Exporting JSONL on server…")
    app.begin_request(app.server_name, "runs.export_jsonl")

    def _done(result):
        err = result[1] if isinstance(result, tuple) else None
        app.end_request(app.server_name, "runs.export_jsonl", error=err)
        if err:
            app.status("export failed")
            return app.toast(f"JSONL export failed: {err}", error=True)
        chunks = (result or {}).get("chunks") or []
        try:
            with open(path, "w", encoding="utf-8") as handle:
                for chunk in chunks:
                    handle.write(chunk)
        except OSError as exc:
            return app.toast(f"write failed: {exc}", error=True)
        n_runs = result.get("runs", 0)
        n_lines = result.get("lines", 0)
        app.status(f"exported {n_runs} run(s) ({n_lines} lines)")
        app.toast(f"exported {n_runs} run(s) -> {path}")

    app.server.call("runs.export_jsonl", params, _done)


@handler("runs_export_jsonl")
def runs_export_jsonl(app, page, ctx):
    step = ctx.get("step") or {}
    if step.get("single"):
        rid = (ctx.get("row") or {}).get("id")
        if not rid:
            return app.toast("select a run first", error=True)
        return _do_export_jsonl(app, page, run=rid)
    project = page.data.get("project")
    _do_export_jsonl(app, page, project=project)


@handler("runs_export_progress")
def runs_export_progress(app, page, ctx):
    ev = ctx.get("event") or {}
    phase = ev.get("phase") or "exporting"
    done = ev.get("done", 0)
    total = ev.get("total", 0)
    run = ev.get("run")
    msg = f"Exporting JSONL ({phase}): {done}/{total}" + (f" · {run}" if run else "")
    if hasattr(app, "status"):
        app.status(msg)


def _open_unified_export(app, page, spec, parent=None):
    grid = page.refs.get("grid") or page.refs.get("detail_grid")
    if grid is not None and hasattr(grid, "open_export"):
        return grid.open_export(spec, parent=parent)
    if hasattr(page.renderer, "open_export"):
        return page.renderer.open_export(app, page.view, spec)
    return None


@handler("runs_export")
def runs_export(app, page, ctx):
    data = state(page)
    step = ctx.get("step") or {}
    panel_spec = ctx.get("panel")
    single_run = None
    if page.page_id == "run_detail":
        single_run = data.get("detail_run_id")
    elif step.get("single"):
        single_run = (ctx.get("row") or {}).get("id")

    visible_runs = [r["id"] for r in filter_runs(
        data["runs"], project=data.get("project"), status=data.get("status_filter")) if r.get("id")]
    if single_run:
        all_runs = [single_run]
        selected_runs = [single_run]
    else:
        all_runs = visible_runs or sorted(data["ticked"])
        selected_runs = sorted(data["ticked"]) or list(all_runs)

    all_metrics = sorted(set(data.get("_known_keys") or ()) | {k for _r, k in (data.get("series") or {})})
    if panel_spec:
        globs = panel_spec.get("metrics") or "*"
        selected_metrics = [k for k in all_metrics if matches(k, globs)] or list(all_metrics)
    else:
        selected_metrics = list(all_metrics)

    active_panel = panel_spec
    if active_panel is None:
        vis_panels = [p for p in (data.get("panels") or []) if p.get("visible", True) and p.get("kind", "line") != "table"]
        active_panel = dict(vis_panels[0]) if vis_panels else {**defaults(), "title": "Metrics", "metrics": "*"}

    x_axis = get(page, "xaxis", "step") or "step"
    title_default = active_panel.get("title") or active_panel.get("metrics") or (single_run or "runs")

    def _collect_items(smap, pspec):
        runs_set = sorted({r for r, _k in smap}) or selected_runs
        keys_set = sorted({k for _r, k in smap})
        ctx_obj = Context(
            runs=lambda: runs_set,
            series=lambda r, k: tuple(zip(*(smap.get((r, k)) or ()))) if smap.get((r, k)) else ([], []),
            keys=lambda: keys_set,
            config=lambda r: (data.get("configs") or {}).get(r, {}),
        )
        return panel_points(pspec, ctx_obj)

    page_smooth = max(0.0, min(0.99, float(get(page, "smooth", 0.0) or 0.0)))
    panel_smooth = max(0.0, min(0.99, float(active_panel.get("smooth", page_smooth) or page_smooth)))

    def _on_export_image(path, opts):
        palette = app.palette() if hasattr(app, "palette") else None
        pspec = dict(active_panel)
        eff_smooth = panel_smooth if opts.get("apply_smooth", panel_smooth > 0.0) else 0.0
        if opts.get("hi_res") and app.server.up and selected_runs:
            globs = pspec.get("metrics") or "*"
            want_keys = [k for k in all_metrics if matches(k, globs)] if globs != "*" else None

            def _got_hi(payload):
                if not payload or isinstance(payload, tuple):
                    err = payload[1] if isinstance(payload, tuple) else "empty response"
                    return app.toast(f"hi-res export failed: {err}", error=True)
                smap = {(rid, k): pts for rid, mmap in (payload.get("series") or {}).items()
                        for k, pts in (mmap or {}).items() if pts}
                items = _collect_items(smap, pspec)
                if not items:
                    return app.toast("no data to export", error=True)
                try:
                    exports.render_plot_image(
                        path, items, kind=pspec.get("kind", "line"),
                        title=opts.get("title", ""), x_label=opts.get("x_label", ""),
                        y_label=opts.get("y_label", ""), logy=bool(pspec.get("logy")),
                        bins=int(pspec.get("bins", 30) or 30),
                        style=opts.get("style", "default"), palette=palette,
                        prefs=opts.get("prefs"), show_legend=bool(opts.get("show_legend", True)),
                        focus=data.get("focus"), smooth=eff_smooth,
                    )
                    app.toast(f"saved {path}")
                except Exception as exc:
                    app.toast(f"image export failed: {exc}", error=True)

            app.server.call("runs.series",
                            {"runs": selected_runs, "keys": want_keys,
                             "max_points": 0, "smooth": 0.0, "x_axis": x_axis},
                            _got_hi)
            return

        custom_ctx = ctx.get("context")
        items = panel_points(pspec, custom_ctx) if custom_ctx is not None else _collect_items(
            data.get("series") or {}, pspec)
        if not items:
            return app.toast("no data to export", error=True)
        fetched_sm = float(data.get("_fetched_smooth") or 0.0)
        img_smooth = 0.0 if (fetched_sm > 0.0 and eff_smooth > 0.0) else eff_smooth
        try:
            exports.render_plot_image(
                path, items, kind=pspec.get("kind", "line"),
                title=opts.get("title", ""), x_label=opts.get("x_label", ""),
                y_label=opts.get("y_label", ""), logy=bool(pspec.get("logy")),
                bins=int(pspec.get("bins", 30) or 30),
                style=opts.get("style", "default"), palette=palette,
                prefs=opts.get("prefs"), show_legend=bool(opts.get("show_legend", True)),
                focus=data.get("focus"), smooth=img_smooth,
            )
            app.toast(f"saved {path}")
        except Exception as exc:
            app.toast(f"image export failed: {exc}", error=True)

    def _deliver_data_text(path, opts, text, title_label):
        dest = opts.get("destination", "local")
        if dest == "textarea":
            app.renderer.result_window(app, title_label, text)
            return
        if dest == "remote":
            if not app.server.up:
                return app.toast("not connected to server", error=True)
            app.server.call("fs.write", {"path": path, "text": text},
                            lambda r: app.toast(str(r[1]), error=True) if isinstance(r, tuple)
                            else app.toast(f"saved on {app.server_name}: {path}"))
            return
        from pathlib import Path as _P
        _P(path).write_text(text, encoding="utf-8")
        app.toast(f"saved {path}")

    def _emit_rows_or_ts(path, opts, writer_fn, title_label):
        dest = opts.get("destination", "local")
        if dest == "local":
            writer_fn(path)
            return app.toast(f"saved {path}")
        import tempfile
        with tempfile.NamedTemporaryFile(mode="w+", suffix=f".{opts.get('format', 'csv')}", delete=False) as tf:
            tmp_path = tf.name
        try:
            writer_fn(tmp_path)
            from pathlib import Path as _P
            text = _P(tmp_path).read_text(encoding="utf-8")
        finally:
            try:
                import os as _os
                _os.unlink(tmp_path)
            except OSError:
                pass
        _deliver_data_text(path, opts, text, title_label)

    def _on_export_data(path, opts):
        gran = opts.get("granularity", "raw")
        fmt = (opts.get("format") or "csv").lower()
        chosen_runs = list(opts.get("runs") or selected_runs)
        chosen_metrics = list(opts.get("metrics") or [])
        if gran == "params":
            rows = _local_detail_params(page)
            if not rows:
                return app.toast("no hyperparameters to export", error=True)
            return _emit_rows_or_ts(
                path, opts,
                lambda p: exports.write_rows(p, rows, ["key", "value"], f"Hyperparameters · {single_run or ''}"),
                f"Hyperparameters · {single_run or ''}",
            )
        if not chosen_runs:
            return app.toast("select at least one run to export", error=True)
        if gran == "summary":
            rows = metrics_comparison_rows(
                chosen_runs, summary=data.get("summary"), series=data.get("series"),
                baseline=data.get("baseline"))
            if chosen_metrics:
                mset = set(chosen_metrics)
                rows = [r for r in rows if r.get("metric") in mset]
            if not rows:
                return app.toast("no metric summaries to export", error=True)
            return _emit_rows_or_ts(
                path, opts,
                lambda p: exports.write_rows(p, rows, list(rows[0].keys()), "Matformer metrics summary"),
                "Matformer metrics summary",
            )
        if gran == "downsampled":
            mset = set(chosen_metrics)
            rset = set(chosen_runs)
            filtered = {(r, k): pts for (r, k), pts in (data.get("series") or {}).items()
                        if r in rset and (not mset or k in mset)}
            if not filtered:
                return app.toast("no plotted series to export", error=True)
            return _emit_rows_or_ts(
                path, opts,
                lambda p: exports.write_timeseries(p, filtered, fmt=fmt, title=title_default,
                                                   summary=data.get("summary")),
                f"Export · {title_default}",
            )
        # gran == "raw": full every-step fetch from server
        if not app.server.up:
            return app.toast("connect to a server first", error=True)
        if fmt == "jsonl" and (not chosen_metrics or set(chosen_metrics) == set(all_metrics)):
            params = {"run": chosen_runs if len(chosen_runs) > 1 else chosen_runs[0]}
            app.status("Exporting JSONL on server…")

            def _done_jsonl(res):
                if isinstance(res, tuple):
                    return app.toast(f"JSONL export failed: {res[1]}", error=True)
                chunks = (res or {}).get("chunks") or []
                try:
                    with open(path, "w", encoding="utf-8") as handle:
                        for chunk in chunks:
                            handle.write(chunk)
                except OSError as exc:
                    return app.toast(f"write failed: {exc}", error=True)
                app.toast(f"exported {res.get('runs', 0)} run(s) -> {path}")

            return app.server.call("runs.export_jsonl", params, _done_jsonl)

        app.status("Fetching full-resolution metrics…")

        def _done_raw(payload):
            if not payload or isinstance(payload, tuple):
                err = payload[1] if isinstance(payload, tuple) else "empty response"
                return app.toast(f"raw export failed: {err}", error=True)
            smap = {(rid, k): pts for rid, mmap in (payload.get("series") or {}).items()
                    for k, pts in (mmap or {}).items() if pts}
            if not smap:
                return app.toast("no raw metrics found for selection", error=True)
            exports.write_timeseries(path, smap, fmt=fmt, title=title_default,
                                     summary=payload.get("summary"))
            app.status(f"exported {len(smap)} series -> {path}")
            app.toast(f"saved {path}")

        app.server.call("runs.series",
                        {"runs": chosen_runs, "keys": chosen_metrics or None,
                         "max_points": 0, "smooth": 0.0, "x_axis": x_axis},
                        _done_raw)

    granularities = [
        ("raw", "Full every-step (raw)"),
        ("downsampled", "Downsampled (plotted)"),
        ("summary", "Summary table"),
    ]
    if page.page_id == "run_detail":
        granularities.append(("params", "Hyperparameters"))

    export_spec = {
        "title": f"Export · {title_default}",
        "modes": ("image", "data"),
        "initial_mode": "image" if panel_spec else "data",
        "image": {
            "title": str(active_panel.get("title") or active_panel.get("metrics") or ""),
            "x_label": x_axis,
            "y_label": str(active_panel.get("metrics") or ""),
            "default_filename": exports.safe_filename(title_default, "plot"),
            "allow_hires": True,
            "allow_smooth": True,
            "apply_smooth": panel_smooth > 0.0,
        },
        "data": {
            "runs": all_runs,
            "selected_runs": selected_runs,
            "metrics": all_metrics,
            "selected_metrics": selected_metrics,
            "granularities": granularities,
            "default_granularity": "raw",
            "formats": ["CSV", "JSON", "JSONL"],
            "default_format": "CSV",
            "default_filename": exports.safe_filename(title_default, "metrics"),
        },
        "on_export_image": _on_export_image,
        "on_export_data": _on_export_data,
    }
    _open_unified_export(app, page, export_spec, parent=ctx.get("parent"))


# ── Hyperparameter Run Explorer handlers ─────────────────────────────────────────────────────
def _refresh_hparam_views(page):
    for name in ("hparam_keys", "hparam_group_keys", "hparam_vals",
                 "hparam_filters", "hparam_runs", "hparam_summary"):
        if name in page.spec.get("source", {}):
            page.fetch([name])


@handler("runs_hparam_open")
def runs_hparam_open(app, page, ctx):
    data = state(page)
    if not app.server.up:
        _refresh_hparam_views(page)
        return
    project = data.get("project")
    params = {}
    if project and project != "all projects":
        params["project"] = project

    def _got(payload):
        if isinstance(payload, tuple) or not isinstance(payload, dict):
            return
        data["hparam_catalog"] = dict(payload.get("values") or {})
        keys = sorted(data["hparam_catalog"].keys())
        cur_key = get(page, "hparam_key", "")
        if cur_key not in data["hparam_catalog"] and keys:
            data["_hparam_key_selected"] = keys[0]
            if "hparam_key" in page.refs:
                page.set_value("hparam_key", keys[0])
        _refresh_hparam_views(page)
        runs_hparam_query(app, page, {})

    app.server.call("runs.hyperparams", params, _got)


@handler("runs_hparam_key_changed")
def runs_hparam_key_changed(app, page, ctx):
    data = state(page)
    key = ctx.get("picked") or get(page, "hparam_key", "") or ""
    data["_hparam_key_selected"] = key
    entries = (data.get("hparam_catalog") or {}).get(key) or []
    if "hparam_vals" in page.spec.get("source", {}):
        page.fetch(["hparam_vals"])
    if entries and "hparam_val" in page.refs:
        first_val = "" if entries[0].get("value") is None else str(entries[0].get("value"))
        page.set_value("hparam_val", first_val)


@handler("runs_hparam_add")
def runs_hparam_add(app, page, ctx):
    data = state(page)
    key = (get(page, "hparam_key", "") or "").strip()
    val_text = (get(page, "hparam_val", "") or "").strip()
    if not key:
        return app.toast("choose a hyperparameter key first", error=True)
    # Match parsed typed value from catalog when possible
    chosen = val_text
    for item in (data.get("hparam_catalog") or {}).get(key) or ():
        v = item.get("value")
        if str(v) == val_text or (v is None and val_text == ""):
            chosen = v
            break
    data.setdefault("hparam_predicates", {})[key] = chosen
    _refresh_hparam_views(page)
    runs_hparam_query(app, page, {})


@handler("runs_hparam_remove")
def runs_hparam_remove(app, page, ctx):
    row = ctx.get("row") or {}
    key = row.get("key")
    if key:
        state(page).setdefault("hparam_predicates", {}).pop(key, None)
        _refresh_hparam_views(page)
        runs_hparam_query(app, page, {})


@handler("runs_hparam_clear")
def runs_hparam_clear(app, page, ctx):
    state(page)["hparam_predicates"] = {}
    _refresh_hparam_views(page)
    runs_hparam_query(app, page, {})


@handler("runs_hparam_query")
def runs_hparam_query(app, page, ctx):
    data = state(page)
    if not app.server.up:
        return
    preds = dict(data.get("hparam_predicates") or {})
    group_by = (get(page, "hparam_group", "") or "").strip()
    if group_by in ("", "(none)"):
        group_by = None
    project = data.get("project")
    params = {"predicates": preds, "group_by": group_by}
    if project and project != "all projects":
        params["project"] = project

    def _got(payload):
        if isinstance(payload, tuple) or not isinstance(payload, dict):
            if isinstance(payload, tuple):
                app.toast(f"filter_params: {payload[1]}", error=True)
            return
        data["hparam_runs"] = list(payload.get("runs") or [])
        data["hparam_groups"] = dict(payload.get("groups") or {})
        _refresh_hparam_views(page)

    app.server.call("runs.filter_params", params, _got)


def _tick_and_show_plots(app, page, run_ids):
    data = state(page)
    ids = [rid for rid in run_ids if rid]
    if not ids:
        return app.toast("no matching runs to plot", error=True)
    data["ticked"] = set(ids)
    for rid in ids:
        _fetch_config_if_missing(app, page, rid)
    refresh(page)
    _schedule_series_fetch(app, page, delay_ms=20)
    tabs = page.refs.get("runs_tabs")
    if tabs is not None:
        page.renderer.select_tab(tabs, 0)
    app.toast(f"plotting {len(ids)} run(s)")


@handler("runs_hparam_plot")
def runs_hparam_plot(app, page, ctx):
    rows = state(page).get("hparam_runs") or []
    _tick_and_show_plots(app, page, [r.get("id") for r in rows if r.get("id")])


@handler("runs_hparam_compare_group")
def runs_hparam_compare_group(app, page, ctx):
    data = state(page)
    groups = data.get("hparam_groups") or {}
    row = ctx.get("row") or {}
    gname = row.get("group")
    if gname and gname in groups:
        return _tick_and_show_plots(app, page, groups[gname])
    if groups:
        all_grouped = [rid for rids in groups.values() for rid in rids]
        return _tick_and_show_plots(app, page, all_grouped)
    rows = data.get("hparam_runs") or []
    _tick_and_show_plots(app, page, [r.get("id") for r in rows if r.get("id")])


@handler("runs_search_same_hparam")
def runs_search_same_hparam(app, page, ctx):
    row = ctx.get("row") or {}
    key = row.get("key")
    if not key:
        return app.toast("select a hyperparameter first", error=True)
    params_dict = page.data.get("_detail_params_dict") or {}
    val = params_dict.get(key, row.get("value"))
    runs_page = getattr(app, "pages", {}).get("runs")
    if runs_page is None:
        return app.toast("Runs page is not available", error=True)
    r_data = state(runs_page)
    r_data["hparam_predicates"] = {key: val}
    app.select_page("runs")
    tabs = runs_page.refs.get("runs_tabs")
    if tabs is not None:
        runs_page.renderer.select_tab(tabs, 3)
    runs_hparam_open(app, runs_page, {})


@handler("runs_inspect")
def runs_inspect(app, page, ctx):
    row = ctx.get("row") or {}
    rid = row.get("id") or page.data.get("focus")
    if not rid:
        ticked = page.data.get("ticked") or set()
        if ticked:
            rid = next((r["id"] for r in (page.data.get("runs") or []) if r.get("id") in ticked), None)
    if not rid:
        return app.toast("select a run to inspect", error=True)
    if "run_detail" not in getattr(app, "pages", {}):
        page.data["focus"] = rid
        refresh(page)
        bump(page)
        return
    detail = app.pages["run_detail"]
    detail.data["pending_run_id"] = rid
    already = getattr(app, "current", None) == "run_detail"
    app.select_page("run_detail")
    if already or not getattr(getattr(app, "server", None), "up", False):
        run_detail_open(app, detail, {"run_id": rid})


# ── Run Inspector (`run_detail.toml`) handlers ───────────────────────────────────────────────
def _refresh_detail_views(page):
    for name in ("detail_choices", "detail_badge", "detail_kpi", "detail_params",
                 "detail_tasks", "detail_task_summary", "detail_records", "detail_records_info"):
        if name in page.spec.get("source", {}):
            page.fetch([name])


@handler("run_detail_runs_loaded")
def run_detail_runs_loaded(app, page, ctx):
    rows = ctx.get("result") or []
    if isinstance(rows, tuple):
        rows = []
    data = state(page)
    data["runs"] = list(rows)
    data["meta"] = {row["id"]: row for row in rows if row.get("id")}
    _wire_page_vars(app, page)
    if "detail_choices" in page.spec.get("source", {}):
        page.fetch(["detail_choices"])
    wanted = data.pop("pending_run_id", None) or data.get("detail_run_id")
    if wanted not in data["meta"]:
        wanted = rows[0]["id"] if rows and rows[0].get("id") else None
    if wanted:
        run_detail_open(app, page, {"run_id": wanted})
    else:
        _refresh_detail_views(page)


@handler("run_detail_open")
def run_detail_open(app, page, ctx):
    data = state(page)
    rid = ctx.get("run_id") or get(page, "detail_run")
    if not rid:
        return
    changed = (rid != data.get("detail_run_id"))
    data["detail_run_id"] = rid
    data["ticked"] = {rid}
    data["focus"] = rid
    if changed:
        data["panels"] = []
        data["_auto_done"] = False
        data["detail_selected_task"] = None
        data["detail_records"] = []
        data["detail_records_offset"] = 0
        data["detail_records_total"] = 0
        data["detail_live"] = None
    if rid in data["meta"]:
        data["detail_meta"] = data["meta"][rid]
    if "detail_run" in page.refs:
        page.set_value("detail_run", rid)
    notes = _load_notes()
    if "detail_notes" in page.refs:
        page.set_value("detail_notes", notes.get(rid, ""))
    _wire_page_vars(app, page)
    _refresh_detail_views(page)
    if not app.server.up:
        return
    _schedule_series_fetch(app, page, delay_ms=30)

    def _got_cfg(cfg, r=rid):
        if data.get("detail_run_id") != r or isinstance(cfg, tuple):
            return
        cfg_dict = cfg if isinstance(cfg, dict) else {}
        data["_detail_params_dict"] = cfg_dict
        data["configs"][r] = cfg_dict
        page.fetch(["detail_params"])

    def _got_tasks(tasks, r=rid):
        if data.get("detail_run_id") != r or isinstance(tasks, tuple):
            return
        raw_tasks = list(tasks or [])
        data["_detail_tasks_raw"] = raw_tasks
        data["detail_selected_task"] = raw_tasks[0] if raw_tasks else None
        page.fetch(["detail_tasks", "detail_task_summary"])
        if data["detail_selected_task"]:
            _fetch_detail_records(app, page, offset=0)
        else:
            data["detail_records"] = []
            data["detail_records_total"] = 0
            page.fetch(["detail_records", "detail_records_info"])

    def _got_status(st, r=rid):
        if data.get("detail_run_id") != r or isinstance(st, tuple):
            return
        data["detail_live"] = st
        page.fetch(["detail_kpi", "detail_badge"])

    app.server.call("runs.config", {"run": rid}, _got_cfg)
    app.server.call("runs.tasks", {"run": rid}, _got_tasks)
    app.server.call("runs.status", {"run": rid}, _got_status)


@handler("run_detail_select")
def run_detail_select(app, page, ctx):
    rid = ctx.get("picked") or get(page, "detail_run")
    if rid:
        run_detail_open(app, page, {"run_id": rid})


@handler("run_detail_refresh")
def run_detail_refresh(app, page, ctx):
    rid = page.data.get("detail_run_id")
    if rid:
        page.data["pending_run_id"] = rid
    page.fetch(["runs"])


@handler("run_detail_control")
def run_detail_control(app, page, ctx):
    rid = page.data.get("detail_run_id")
    cmd = (ctx.get("step") or {}).get("cmd")
    if not rid:
        return app.toast("no run selected", error=True)
    if not cmd:
        return
    meta = page.data.get("detail_meta") or {}
    if meta.get("status") not in ("running", "starting", "paused", None, ""):
        return app.toast(f"run is {meta.get('status')} (control commands require a live run)",
                         error=True)

    def _done(res):
        if isinstance(res, tuple):
            return app.toast(f"control {cmd}: {res[1]}", error=True)
        app.toast(f"sent '{cmd}' to {rid}")
        app.server.call("runs.status", {"run": rid},
                        lambda st: (not isinstance(st, tuple)) and (
                            page.data.__setitem__("detail_live", st),
                            page.fetch(["detail_kpi", "detail_badge"])))

    app.server.call("runs.control", {"run": rid, "cmd": cmd}, _done)


@handler("run_detail_save_note")
def run_detail_save_note(app, page, ctx):
    rid = page.data.get("detail_run_id")
    if not rid:
        return app.toast("no run selected", error=True)
    text = get(page, "detail_notes", "") or ""
    notes = _load_notes()
    notes[rid] = text
    _save_notes(notes)
    app.toast(f"note saved for {rid}")


@handler("run_detail_task_selected")
def run_detail_task_selected(app, page, ctx):
    row = ctx.get("row") or {}
    raw = row.get("_raw")
    if not raw:
        return
    page.data["detail_selected_task"] = raw
    page.data["detail_records_offset"] = 0
    page.fetch(["detail_task_summary"])
    _fetch_detail_records(app, page, offset=0)


def _fetch_detail_records(app, page, offset=0):
    rid = page.data.get("detail_run_id")
    task_row = page.data.get("detail_selected_task")
    if not rid or not task_row or not app.server.up:
        return
    offset = max(0, int(offset))
    total = int(task_row.get("records") or 0)
    page.data["detail_records_offset"] = offset
    page.data["detail_records_total"] = total
    if total == 0:
        page.data["detail_records"] = []
        page.fetch(["detail_records", "detail_records_info"])
        return

    def _got(recs, expected_rid=rid, expected_tid=task_row.get("id")):
        if page.data.get("detail_run_id") != expected_rid:
            return
        cur = page.data.get("detail_selected_task") or {}
        if cur.get("id") != expected_tid or isinstance(recs, tuple):
            return
        page.data["detail_records"] = list(recs or [])
        page.fetch(["detail_records", "detail_records_info"])

    app.server.call("runs.records",
                    {"run": rid, "task_run": task_row.get("id"),
                     "limit": RECORDS_PAGE_SIZE, "offset": offset},
                    _got)


@handler("run_detail_records_page")
def run_detail_records_page(app, page, ctx):
    delta = int((ctx.get("step") or {}).get("delta", 0))
    offset = int(page.data.get("detail_records_offset") or 0)
    total = int(page.data.get("detail_records_total") or 0)
    next_offset = max(0, offset + delta * RECORDS_PAGE_SIZE)
    if total and next_offset >= total:
        return
    _fetch_detail_records(app, page, offset=next_offset)


@handler("run_detail_inspect_record")
def run_detail_inspect_record(app, page, ctx):
    row = ctx.get("row") or {}
    payload = row.get("_full")
    if payload is None:
        return
    page.renderer.result_window(app, f"Record #{row.get('item')} · {row.get('task', '')}", payload)


@handler("run_detail_export_jsonl")
def run_detail_export_jsonl(app, page, ctx):
    rid = page.data.get("detail_run_id")
    if not rid:
        return app.toast("no run selected", error=True)
    _do_export_jsonl(app, page, run=rid)


@handler("run_detail_export_params")
def run_detail_export_params(app, page, ctx):
    rows = _local_detail_params(page)
    if not rows:
        return app.toast("no hyperparameters to export", error=True)
    rid = (page.data.get("detail_run_id") or "run").replace("/", "_")
    path = page.renderer.export_ask("Export hyperparameters", f"{rid}_params.csv",
                                    exports.TABLE_FORMATS)
    if path:
        exports.write_rows(path, rows, ["key", "value"], f"Hyperparameters · {rid}")
        app.toast(f"saved {path}")


# ── saved view helpers (kept for compatibility) ──────────────────────────────────────────────
def all_columns(page):
    return list(page.data.get("wide_columns_available") or [])


def view_state(page):
    return {"panels": page.data.get("panels") or [],
            "smooth": float(get(page, "smooth", 0.0) or 0),
            "logy": bool(get(page, "logy", False)),
            "xlink": bool(get(page, "xlink", True)),
            "cols": int(get(page, "cols", 2) or 2),
            "xaxis": get(page, "xaxis", "step"),
            "columns": page.data.get("wide_columns"),
            "focus": page.data.get("focus"), "baseline": page.data.get("baseline")}


def apply_view(page, saved):
    page.data["panels"] = saved.get("panels") or []
    page.data["wide_columns"] = saved.get("columns")
    page.data["focus"], page.data["baseline"] = saved.get("focus"), saved.get("baseline")
    refresh(page)
    bump(page)


def reset_view(page):
    page.data["panels"], page.data["focus"], page.data["baseline"] = [], None, None
    page.data["wide_columns"] = None
    refresh(page)
    bump(page)
