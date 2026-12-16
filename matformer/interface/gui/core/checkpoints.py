"""Frontend-independent handlers for the Checkpoint Manager page (ZERO tkinter imports)."""
from __future__ import annotations

from . import files as core_files
from . import runs as core_runs
from .page import handler


def _val(page, name, default=""):
    getter = page.getters.get(name)
    if getter is None:
        return default
    try:
        v = getter()
        return default if v is None else v
    except Exception:
        return default


def _selected_ckpt(page, ctx) -> dict | None:
    row = (ctx or {}).get("row")
    if isinstance(row, dict) and row.get("path"):
        return row
    sel = page.renderer.selected_rows(page.refs.get("ckpt_table"))
    if sel:
        return sel[0]
    info = page.data.get("ckpt_info") or {}
    return info.get("latest")


def filter_checkpoints(entries: list, *, project: str = "all", run_name: str = "all",
                       model: str = "all", sweep: str = "all",
                       version: str = "all", every_n: int = 0) -> list:
    out = []
    for item in entries or ():
        if project not in ("", "all", None) and item.get("project") != project:
            continue
        if run_name not in ("", "all", None) and item.get("run_name") != run_name:
            continue
        if model not in ("", "all", None) and item.get("model_name") != model:
            continue
        if sweep not in ("", "all", None):
            item_sw = item.get("sweep") or "(root)"
            if item_sw != sweep and item.get("sweep") != sweep:
                continue
        if version not in ("", "all", None):
            try:
                if int(item.get("version")) != int(version):
                    continue
            except (TypeError, ValueError):
                pass
        if every_n and int(every_n) > 0:
            try:
                if int(item.get("step", 0)) % int(every_n) != 0:
                    continue
            except (TypeError, ValueError):
                continue
        out.append(item)
    return out


def _render_filtered(page):
    info = page.data.get("ckpt_info") or {}
    all_rows = info.get("checkpoints") or []
    project = str(_val(page, "ckpt_project_filter", "all") or "all").strip()
    run_name = str(_val(page, "ckpt_run_filter", "all") or "all").strip()
    model = str(_val(page, "ckpt_model_filter", "all") or "all").strip()
    sweep = str(_val(page, "ckpt_sweep_filter", "all") or "all").strip()
    version = str(_val(page, "ckpt_version_filter", "all") or "all").strip()
    raw_n = str(_val(page, "ckpt_every_n", "") or "").strip()
    try:
        every_n = max(0, int(raw_n)) if raw_n else 0
    except ValueError:
        every_n = 0
    filtered = filter_checkpoints(
        all_rows, project=project, run_name=run_name,
        model=model, sweep=sweep, version=version, every_n=every_n,
    )
    table_rows = [
        {**r, "has_plugins": "yes" if r.get("has_plugins") else ""}
        for r in filtered
    ]
    page.renderer.set_rows(page.refs.get("ckpt_table"), table_rows, "No checkpoints match current filter.")
    lbl = page.refs.get("ckpt_summary")
    if lbl is not None:
        n_total = len(all_rows)
        n_shown = len(filtered)
        n_runs = len(info.get("runs") or [])
        text = f"{n_shown}/{n_total} checkpoints · {len(info.get('versions') or [])} version(s) · {n_runs} linked run(s)"
        page.renderer.set_text(lbl, text)


def populate_checkpoint_page(page, info: dict):
    page.data["ckpt_info"] = info
    if info.get("path"):
        page.set_value("ckpt_path", info["path"])
    projects = ["all"] + list(info.get("projects") or [])
    run_names = ["all"] + list(info.get("run_names") or [])
    models = ["all"] + list(info.get("models") or [])
    sweeps_raw = list(info.get("sweeps") or [])
    has_root = any(not c.get("sweep") for c in (info.get("checkpoints") or []))
    sweeps = ["all"] + (["(root)"] if (has_root and sweeps_raw) else []) + sweeps_raw
    versions = ["all"] + [str(v) for v in (info.get("versions") or [])]
    for wid, opts in (
        ("ckpt_project_filter", projects),
        ("ckpt_run_filter", run_names),
        ("ckpt_model_filter", models),
        ("ckpt_sweep_filter", sweeps),
        ("ckpt_version_filter", versions),
    ):
        w = page.refs.get(wid)
        if w is not None:
            page.renderer.set_options(w, opts, auto=False)
        page.set_value(wid, "all")
    latest = info.get("latest") or {}
    latest_loc = "/".join(p for p in (latest.get("project"), latest.get("run_name")) if p)
    latest_str = (
        f"{latest_loc + ' · ' if latest_loc else ''}{latest.get('filename', '—')} "
        f"(v{latest.get('version', '?')}, step {latest.get('step', '?')})"
        if latest else "—"
    )
    overview = [
        {"property": "Folder", "value": str(info.get("path") or "")},
        {"property": "Projects", "value": ", ".join(info.get("projects") or []) or "—"},
        {"property": "Runs", "value": ", ".join(info.get("run_names") or []) or "—"},
        {"property": "Models", "value": ", ".join(info.get("models") or []) or "—"},
        {"property": "Sweeps", "value": ", ".join(sweeps_raw) or "(no sweeps)"},
        {"property": "Versions", "value": ", ".join(str(v) for v in (info.get("versions") or [])) or "—"},
        {"property": "Checkpoints", "value": str(info.get("count", 0))},
        {"property": "Latest", "value": latest_str},
        {"property": "Linked RunDB runs", "value": str(len(info.get("runs") or []))},
    ]
    page.renderer.set_rows(page.refs.get("ckpt_info_table"), overview, "No overview available.")
    page.renderer.set_rows(
        page.refs.get("ckpt_resume_table"),
        list(reversed(info.get("resume_log") or [])),
        "No matformer_resume.csv entries recorded yet.",
    )
    page.renderer.set_rows(
        page.refs.get("ckpt_runs_table"),
        list(info.get("runs") or []),
        "No RunDB runs linked to this checkpoint folder yet.",
    )
    _render_filtered(page)


@handler("ckpt_inspect")
def ckpt_inspect(app, page, ctx):
    if not app.server.up:
        return app.toast("connect to a server first", error=True)
    path = str((ctx or {}).get("path") or _val(page, "ckpt_path", "") or "").strip()
    if not path:
        return app.toast("choose a checkpoint folder first", error=True)

    def _done(res):
        if isinstance(res, tuple):
            return app.renderer.show_error(app, "Not a Checkpoint Folder", str(res[1]))
        if isinstance(res, dict):
            populate_checkpoint_page(page, res)

    app.server.call("checkpoints.inspect", {"path": path}, _done)


@handler("ckpt_apply_filters")
def ckpt_apply_filters(app, page, ctx):
    _render_filtered(page)


@handler("ckpt_load")
def ckpt_load(app, page, ctx):
    row = _selected_ckpt(page, ctx)
    if not row or not row.get("path"):
        return app.toast("select a checkpoint first", error=True)
    if hasattr(app, "open_model"):
        app.open_model(row["path"])
    else:
        app.server.call("checkpoints.load", {"path": row["path"]}, lambda r: (
            app.toast(str(r[1]), error=True) if isinstance(r, tuple)
            else app.toast(f"loaded {row.get('filename') or row['path']}")
        ))


@handler("ckpt_inspect_config")
def ckpt_inspect_config(app, page, ctx):
    row = _selected_ckpt(page, ctx)
    if not row or not row.get("path"):
        return app.toast("select a checkpoint first", error=True)
    core_files.open_config_viewer(app, row["path"])


@handler("ckpt_open_in_training")
def ckpt_open_in_training(app, page, ctx):
    row = _selected_ckpt(page, ctx)
    if not row or not row.get("path"):
        return app.toast("select a checkpoint first", error=True)
    if "training" not in getattr(app, "pages", {}):
        return app.toast("Training page is unavailable", error=True)
    app.select_page("training")
    tpage = app.pages["training"]
    tpage.data.setdefault("options", {})["checkpoint"] = row["path"]
    if "summary" in tpage.spec.get("source", {}):
        tpage.fetch(["summary"])
    app.toast(f"checkpoint set for Training: {row.get('filename') or row['path']}")


@handler("ckpt_export_submit")
def ckpt_export_submit(app, page, ctx):
    if not app.server.up:
        return app.toast("connect to a server first", error=True)
    row = _selected_ckpt(page, ctx)
    if not row or not row.get("path"):
        return app.toast("select a checkpoint to export", error=True)
    ans = dict((ctx or {}).get("answers") or {})
    output = str(ans.get("output") or "").strip()
    if not output:
        return app.toast("output path is required", error=True)
    params = {
        "path": row["path"],
        "output": output,
        "weights_only": bool(ans.get("weights_only", False)),
        "strip_training_state": bool(ans.get("strip_training_state", True)),
    }

    def _done(res):
        if isinstance(res, tuple):
            return app.renderer.show_error(app, "Export failed", str(res[1]))
        msg = (res or {}).get("msg") if isinstance(res, dict) else "exported"
        app.toast(msg or "exported checkpoint")

    app.server.call("checkpoints.export", params, _done)


@handler("ckpt_resume_submit")
def ckpt_resume_submit(app, page, ctx):
    if not app.server.up:
        return app.toast("connect to a server first", error=True)
    row = _selected_ckpt(page, ctx)
    if not row or not row.get("path"):
        return app.toast("select a checkpoint to resume from", error=True)
    ans = dict((ctx or {}).get("answers") or {})
    params = {
        "path": row["path"],
        "config": ans.get("config") or None,
        "reset": ans.get("reset") or None,
        "overrides": ans.get("overrides") or None,
        "name": (ans.get("name") or "").strip() or None,
        "project": (ans.get("project") or "gui").strip() or "gui",
        "gpus": (ans.get("gpus") or "").strip() or None,
    }

    def _done(res):
        if isinstance(res, tuple):
            return app.renderer.show_error(app, "Cannot queue training", str(res[1]))
        msg = (res or {}).get("msg") if isinstance(res, dict) else "training queued"
        app.toast(msg or "training queued")
        if isinstance(res, dict) and res.get("blocked_by_session"):
            app.renderer.show_warning(app, "Training waiting on live session",
                                      res.get("warning") or "Unload the live model to start training.")

    app.server.call("checkpoints.resume_train", params, _done)


def _current_sweep_filter_params(page) -> dict:
    path = str(_val(page, "ckpt_path", "") or "").strip()
    project = str(_val(page, "ckpt_project_filter", "all") or "all").strip()
    run_name = str(_val(page, "ckpt_run_filter", "all") or "all").strip()
    model = str(_val(page, "ckpt_model_filter", "all") or "all").strip()
    sweep = str(_val(page, "ckpt_sweep_filter", "all") or "all").strip()
    version = str(_val(page, "ckpt_version_filter", "all") or "all").strip()
    raw_n = str(_val(page, "ckpt_every_n", "") or "").strip()
    out = {"path": path}
    if project not in ("", "all"):
        out["project"] = project
    if run_name not in ("", "all"):
        out["run_name"] = run_name
    if model not in ("", "all"):
        out["model_name"] = model
    if sweep not in ("", "all", "(root)"):
        out["sweep"] = sweep
    elif sweep == "(root)":
        out["sweep"] = ""
    if version not in ("", "all"):
        out["versions"] = version
    if raw_n:
        try:
            out["every_n_steps"] = max(0, int(raw_n))
        except ValueError:
            pass
    return out


@handler("ckpt_sweep_preview")
def ckpt_sweep_preview(app, page, ctx):
    if not app.server.up:
        return app.toast("connect to a server first", error=True)
    params = _current_sweep_filter_params(page)
    if not params.get("path"):
        return app.toast("open a checkpoint folder first", error=True)

    def _done(res):
        if isinstance(res, tuple):
            return app.renderer.show_error(app, "Sweep preview failed", str(res[1]))
        pts = (res or {}).get("points") or [] if isinstance(res, dict) else []
        rows = [{"index": p.get("index"), "name": p.get("name"), "describe": p.get("describe")} for p in pts]
        app.renderer.result_window(app, f"Checkpoint Sweep Preview ({len(rows)} checkpoints)", rows)

    app.server.call("checkpoints.sweep_preview", params, _done)


@handler("ckpt_sweep_submit")
def ckpt_sweep_submit(app, page, ctx):
    if not app.server.up:
        return app.toast("connect to a server first", error=True)
    path = str(_val(page, "ckpt_path", "") or "").strip()
    if not path:
        return app.toast("open a checkpoint folder first", error=True)
    ans = dict((ctx or {}).get("answers") or {})
    cur = _current_sweep_filter_params(page)
    sweep_val = (ans.get("sweep") or "").strip()
    if not sweep_val and "sweep" in cur:
        sweep_val = cur["sweep"]
    params = {
        "path": path,
        "task_type": (ans.get("task_type") or "static_model_analysis").strip(),
        "every_n_steps": int(ans.get("every_n_steps") or cur.get("every_n_steps") or 0),
        "versions": (ans.get("versions") or "").strip() or cur.get("versions") or None,
        "last": int(ans.get("last") or 0),
        "project_filter": cur.get("project"),
        "run_filter": cur.get("run_name"),
        "model_name": cur.get("model_name"),
        "sweep": sweep_val or None,
        "cfg": (ans.get("cfg") or "").strip() or None,
        "input": (ans.get("input") or "").strip() or None,
        "column": (ans.get("column") or "text").strip() or "text",
        "label": (ans.get("label") or "").strip() or None,
        "overrides": (ans.get("overrides") or "").strip() or None,
        "project": (ans.get("project") or "checkpoint_eval").strip() or "checkpoint_eval",
        "run_name": (ans.get("run_name") or "").strip() or None,
    }

    def _done(res):
        if isinstance(res, tuple):
            return app.renderer.show_error(app, "Sweep job failed", str(res[1]))
        msg = (res or {}).get("msg") if isinstance(res, dict) else "sweep job queued"
        app.toast(msg or "sweep job queued")
        if "jobs" in getattr(app, "pages", {}):
            app.select_page("jobs")

    app.server.call("checkpoints.sweep_run", params, _done)


def _open_runs_with(app, *, run_ids=None, sweep=None):
    if "runs" not in getattr(app, "pages", {}):
        return app.toast("Runs & Plots page is unavailable", error=True)
    rpage = app.pages["runs"]
    if sweep:
        rpage.data["pending_sweep"] = sweep
    elif run_ids:
        rpage.data["pending_compare_ids"] = list(run_ids)
    already = getattr(app, "current", None) == "runs"
    app.select_page("runs")
    if already:
        core_runs.runs_compare_ids(app, rpage, {"run_ids": run_ids or [], "sweep": sweep})


@handler("ckpt_open_runs")
def ckpt_open_runs(app, page, ctx):
    info = page.data.get("ckpt_info") or {}
    ids = [r.get("id") for r in (info.get("runs") or []) if r.get("id")]
    if not ids:
        return app.toast("no linked RunDB runs found for this folder", error=True)
    _open_runs_with(app, run_ids=ids)


@handler("ckpt_focus_run")
def ckpt_focus_run(app, page, ctx):
    row = (ctx or {}).get("row") or {}
    rid = row.get("id")
    if not rid:
        return app.toast("select a run first", error=True)
    _open_runs_with(app, run_ids=[rid])


@handler("ckpt_focus_run_sweep")
def ckpt_focus_run_sweep(app, page, ctx):
    row = (ctx or {}).get("row") or {}
    sw = row.get("sweep") or row.get("sweep_point")
    if not sw:
        return app.toast("selected run has no sweep tag", error=True)
    _open_runs_with(app, sweep=sw)


@handler("ckpt_inspect_run")
def ckpt_inspect_run(app, page, ctx):
    row = (ctx or {}).get("row") or {}
    rid = row.get("id")
    if not rid:
        return app.toast("select a run first", error=True)
    if "run_detail" not in getattr(app, "pages", {}):
        return _open_runs_with(app, run_ids=[rid])
    detail = app.pages["run_detail"]
    detail.data["pending_run_id"] = rid
    already = getattr(app, "current", None) == "run_detail"
    app.select_page("run_detail")
    if already or not getattr(getattr(app, "server", None), "up", False):
        core_runs.run_detail_open(app, detail, {"run_id": rid})
