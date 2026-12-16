"""Frontend-independent helpers for the Data & MDAT workbench (zero toolkit imports)."""
from __future__ import annotations

import json

from . import exports, expr
from .page import _report_failure


def _clean_args(raw: dict, keep=()) -> dict:
    keep_set = set(keep or ())
    out = {}
    for k, v in (raw or {}).items():
        if v is None:
            if k in keep_set:
                out[k] = v
            continue
        if isinstance(v, str) and not v.strip() and k not in keep_set:
            continue
        if isinstance(v, list) and not v and k not in keep_set:
            continue
        out[k] = v
    return out


def _first_line(payload) -> str:
    if isinstance(payload, dict):
        return expr.message(payload) or "done"
    text = str(payload or "").strip()
    return text.splitlines()[0] if text else "done"


def submit(app, host, ctx) -> None:
    page = getattr(host, "page", None) or host
    step = ctx.get("step") or {}
    answers = dict(ctx.get("answers") or {})
    extra = {**ctx, "answers": answers}
    eval_ctx = page.context(extra) if hasattr(page, "context") else extra

    cmd = expr.resolve(step.get("cmd_name"), eval_ctx)
    if not cmd:
        app.log("DSL", f"mdat.submit missing cmd_name: {step}")
        return
    args = _clean_args(expr.resolve(step.get("args") or {}, eval_ctx), step.get("keep"))

    if not app.server.up:
        note = f"{app.server.name} is disconnected; mdat.{cmd} was not sent"
        app.log("RPC", note)
        app.toast(note, error=True)
        return

    if answers.get("as_job"):
        open_container = bool(step.get("open_container", True))
        container = expr.resolve(step.get("container") or "{value.container}", eval_ctx) or ""
        if not container and not open_container:
            container = str(args.get("output_dir") or args.get("output") or "")
        app.begin_request(app.server_name, "mdat.start")

        def on_queued(payload):
            err = payload[1] if isinstance(payload, tuple) else None
            app.end_request(app.server_name, "mdat.start", err)
            if err:
                _report_failure(app, app.server_name, f"mdat.{cmd}", err, dialog=True)
                return
            run_id = payload.get("run") if isinstance(payload, dict) else str(payload)
            app.toast(f"{cmd}: queued as {run_id}")

        app.server.call(
            "mdat.start",
            {
                "container": container,
                "name": cmd,
                "open": open_container,
                "commands": [{"cmd": cmd, "args": args}],
            },
            on_queued,
        )
        return

    app.begin_request(app.server_name, "mdat.call")

    def on_done(payload):
        err = payload[1] if isinstance(payload, tuple) else None
        app.end_request(app.server_name, "mdat.call", err)
        if err:
            _report_failure(app, app.server_name, f"mdat.{cmd}", err, dialog=True)
            return
        app.log("RPC", f"mdat.{cmd} ok")
        into = step.get("into")
        if into and hasattr(page, "refs") and into in page.refs:
            target = page.refs[into]
            if step.get("replace", True):
                page.renderer.console_clear(target)
            page.renderer.console_put(target, str(payload) + "\n")
        if step.get("window"):
            title = expr.resolve(step["window"], {**eval_ctx, "result": payload})
            app.renderer.result_window(app, title, payload)
        toast_spec = step.get("toast", True)
        if toast_spec:
            msg = expr.resolve(toast_spec, {**eval_ctx, "result": payload}) if isinstance(toast_spec, str) else _first_line(payload)
            app.toast(msg)
        if step.get("open_path") and hasattr(page, "set_value"):
            target_path = expr.resolve(step["open_path"], eval_ctx)
            if target_path:
                page.set_value("container", target_path)
                page.run_action("open", {"path": target_path})
                return
        refresh = step.get("refresh")
        if refresh and hasattr(page, "fetch"):
            page.fetch(refresh if isinstance(refresh, list) else [refresh])

    app.server.call("mdat.call", {"cmd": cmd, "args": args}, on_done)


def step_offset(app, page, ctx) -> None:
    step = ctx.get("step") or {}
    key = step.get("key", "offset")
    size_id = step.get("size", "page_size")
    mode = step.get("mode", "next")
    source = step.get("refresh", "docs")

    try:
        page_size = max(1, int(float(page.getters[size_id]()))) if size_id in page.getters else 25
    except (TypeError, ValueError):
        page_size = 25
    try:
        current = max(0, int(page.data.get(key) or 0))
    except (TypeError, ValueError):
        current = 0

    if mode == "first":
        new_offset = 0
    elif mode == "prev":
        new_offset = max(0, current - page_size)
    elif mode == "next":
        new_offset = current + page_size
    elif mode == "jump":
        entry_id = step.get("from_entry", "jump")
        raw = page.getters[entry_id]() if entry_id in page.getters else 0
        try:
            new_offset = max(0, int(float(str(raw).strip() or 0)))
        except (TypeError, ValueError):
            app.toast("Offset must be a non-negative integer.", error=True)
            return
    else:
        new_offset = current

    page.data[key] = new_offset
    page.paint()
    page.fetch([source] if isinstance(source, str) else list(source))


def open_reader(app, page, ctx) -> None:
    """Open the currently displayed record from a reader widget in a dedicated full-size window."""
    step = ctx.get("step") or {}
    from_id = step.get("from", "doc")
    title = step.get("title", "Document reader")
    widget = page.refs.get(from_id)
    text = ""
    if widget is not None:
        if hasattr(page.renderer, "console_text"):
            text = page.renderer.console_text(widget)
        elif hasattr(widget, "text") and hasattr(widget.text, "get"):
            text = widget.text.get("1.0", "end-1c")
    text = (text or "").strip()
    if not text:
        app.toast("select a record first", error=True)
        return
    app.renderer.result_window(app, title, text)


def run_in_task(app, page, ctx) -> None:
    """Send a selected MDAT or Lazy dataset document straight into the active Task page prompt."""
    step = ctx.get("step") or {}
    row = dict(ctx.get("row") or {})
    mode = step.get("mode") or ("lazy" if "row" in row else "mdat")

    def _deliver(res):
        if isinstance(res, tuple):
            return app.toast(f"could not read document: {res[1]}", error=True)
        text = str(res or "").strip()
        if not text:
            return app.toast("selected record has no text", error=True)
        task_page = getattr(app, "active_task_page", None)
        if task_page is None:
            return app.toast("no task page available", error=True)
        pid = next((k for k, v in app.pages.items() if v is task_page), None)
        if pid:
            app.select_page(pid)
        prompt = task_page.refs.get("prompt")
        if prompt is not None:
            task_page.renderer.set_value(prompt, text)
        app.toast(f"loaded record ({len(text)} chars) into {task_page.spec['page'].get('title', 'Task')}")

    if mode == "lazy":
        g = page.getters
        args = {
            "path": g["lazy_path"]() if "lazy_path" in g else "",
            "row": int(row.get("row", 0)),
            "file_format": (g["lazy_format"]() if "lazy_format" in g else "auto") or "auto",
            "split": (g["lazy_split"]() if "lazy_split" in g else "train") or "train",
            "text_column": (g["lazy_text_col"]() if "lazy_text_col" in g else "text") or "text",
            "label_column": g["lazy_label_col"]() if "lazy_label_col" in g else "",
            "raw_text": True,
        }
        app.server.call("mdat.call", {"cmd": "lazy_doc", "args": args}, _deliver)
    else:
        ds = page.data.get("dataset") or (page.getters["ds_pick"]() if "ds_pick" in page.getters else "")
        key = row.get("key")
        if key is None:
            return app.toast("select a record first", error=True)
        app.server.call("mdat.call", {"cmd": "doc", "args": {"dataset": ds, "key": int(key), "raw_text": True}}, _deliver)


def open_full_doc(app, page, ctx) -> None:
    """Fetch the complete untruncated record from MDAT or Lazy dataset and open it in a copyable/exportable window."""
    step = ctx.get("step") or {}
    mode = step.get("mode", "mdat")
    row = dict(ctx.get("row") or {})
    if not row:
        tbl_id = "lazy_docs" if mode == "lazy" else "docs"
        row = dict((getattr(page, "rows_by_table", None) or {}).get(tbl_id) or {})
    if not row:
        return app.toast("select a record first", error=True)

    def _show(res):
        if isinstance(res, tuple):
            return app.toast(str(res[1]), error=True)
        ident = row.get("row") if mode == "lazy" else row.get("key")
        app.renderer.result_window(app, f"Full Record #{ident}", str(res or ""))

    if mode == "lazy":
        g = page.getters
        args = {
            "path": g["lazy_path"]() if "lazy_path" in g else "",
            "row": int(row.get("row", 0)),
            "file_format": (g["lazy_format"]() if "lazy_format" in g else "auto") or "auto",
            "split": (g["lazy_split"]() if "lazy_split" in g else "train") or "train",
            "text_column": (g["lazy_text_col"]() if "lazy_text_col" in g else "text") or "text",
            "label_column": g["lazy_label_col"]() if "lazy_label_col" in g else "",
            "full": True,
        }
        app.server.call("mdat.call", {"cmd": "lazy_doc", "args": args}, _show)
    else:
        ds = page.data.get("dataset") or (page.getters["ds_pick"]() if "ds_pick" in page.getters else "")
        app.server.call("mdat.call", {"cmd": "doc", "args": {"dataset": ds, "key": int(row.get("key", 0)), "full": True}}, _show)


# ── Interactive Generative Dataset Studio (pure Python, zero toolkit imports) ─

def _gen_merged_variables(page) -> dict:
    g = getattr(page, "getters", {})
    merged = {}
    if "gen_var_form" in g:
        form_vals = g["gen_var_form"]()
        if isinstance(form_vals, dict):
            for k, v in form_vals.items():
                if v is not None and v != "":
                    merged[k] = v
    raw_extra = (g["gen_vars"]() if "gen_vars" in g else "") or ""
    if isinstance(raw_extra, str) and raw_extra.strip():
        parsed = json.loads(raw_extra)
        if not isinstance(parsed, dict):
            raise ValueError("Extra variables must be a JSON object.")
        merged.update(parsed)
    return merged


def _gen_base_args(page) -> dict:
    g = getattr(page, "getters", {})
    engine = (g["gen_engine"]() if "gen_engine" in g else "prolog") or "prolog"
    program = g["gen_program"]() if "gen_program" in g else ""
    path = g["gen_path"]() if "gen_path" in g else ""
    entry = (g["gen_entry"]() if "gen_entry" in g else "generate") or "generate"
    seed_raw = (g["gen_seed"]() if "gen_seed" in g else "") or ""
    ext_raw = (g["gen_ext"]() if "gen_ext" in g else "") or ""
    text_col = (g["gen_text_col"]() if "gen_text_col" in g else "text") or "text"
    variables = _gen_merged_variables(page)
    args = {
        "engine": str(engine).strip() or "prolog",
        "entry": str(entry).strip() or "generate",
        "text_column": str(text_col).strip() or "text",
    }
    if isinstance(program, str) and program.strip():
        args["program"] = program
    elif isinstance(path, str) and path.strip():
        args["path"] = path.strip()
    if str(seed_raw).strip():
        args["seed"] = int(float(str(seed_raw).strip()))
    if variables:
        args["variables"] = variables
    if isinstance(ext_raw, str) and ext_raw.strip():
        args["external_data"] = ext_raw.strip()
    return args


def _set_gen_detail(page, text: str) -> None:
    target = getattr(page, "refs", {}).get("gen_detail")
    if target is not None:
        page.renderer.console_set(target, str(text or ""))


def gen_load(app, page, ctx) -> None:
    """Load a server program, picker selection, or live editor buffer and rebuild @var controls."""
    step = ctx.get("step") or {}
    mode = step.get("mode", "editor")
    g = page.getters
    args = {"engine": (g["gen_engine"]() if "gen_engine" in g else "prolog") or "prolog"}
    if mode == "path":
        picked = ctx.get("path") or ""
        if not str(picked).strip():
            return
        args["path"] = str(picked).strip()
    elif mode == "example":
        picked = ctx.get("picked") or (g["gen_example"]() if "gen_example" in g else "") or ""
        if not str(picked).strip():
            return
        args["path"] = str(picked).strip()
    elif mode == "file":
        picked = ctx.get("path") or (g["gen_path"]() if "gen_path" in g else "") or ""
        if not str(picked).strip():
            return app.toast("Choose a .pl or .py file on the server first.", error=True)
        args["path"] = str(picked).strip()
    else:
        prog = g["gen_program"]() if "gen_program" in g else ""
        if not str(prog).strip():
            return app.toast("Write a program or open one from the server first.", error=True)
        args["program"] = prog

    if not app.server.up:
        return app.toast(f"{app.server.name} is disconnected", error=True)

    app.begin_request(app.server_name, "mdat.call")

    def on_done(payload):
        err = payload[1] if isinstance(payload, tuple) else None
        app.end_request(app.server_name, "mdat.call", err)
        if err:
            _set_gen_detail(page, f"Parse error:\n{err}")
            return app.toast(str(err), error=True)
        if not isinstance(payload, dict):
            return
        if mode != "editor":
            page.set_value("gen_program", payload.get("program") or "")
            if payload.get("path"):
                page.set_value("gen_path", payload["path"])
        if payload.get("engine"):
            page.set_value("gen_engine", payload["engine"])
        if payload.get("entry"):
            page.set_value("gen_entry", payload["entry"])
        page.data["gen_schema"] = payload
        form_ref = page.refs.get("gen_var_form")
        if form_ref is not None and hasattr(form_ref, "refresh"):
            form_ref.refresh()
        n_vars = len(payload.get("fields") or [])
        title = payload.get("title") or payload.get("entry") or "program"
        lines = [title]
        if payload.get("description"):
            lines.append(payload["description"])
        lines.append(f"Parsed {n_vars} @var control(s).")
        warnings = payload.get("warnings") or []
        if warnings:
            lines.append("")
            lines.append("Dependencies / Warnings:")
            for w in warnings:
                lines.append(f"  ! {w}")
        page.data["gen_warnings"] = warnings
        _set_gen_detail(page, "\n".join(lines))
        if step.get("auto_sample", True):
            gen_run_sample(app, page, {"step": {}})

    app.server.call("mdat.call", {"cmd": "gen_inspect", "args": args}, on_done)


def gen_open_server(app, page, ctx) -> None:
    """Browse the connected server filesystem for any .pl or .py generative program."""
    chosen = page.renderer.pick(
        app, page.view, "", (".pl", ".py"), None, "Open generative program from server"
    )
    if chosen:
        gen_load(app, page, {"step": {"mode": "path", "auto_sample": True}, "path": chosen})


def gen_upload_local(app, page, ctx) -> None:
    """Pick a local .pl/.py file and upload it to $MATFORMER_ASSETS/programs/ on the connected server."""
    if not app.server.up:
        return app.toast(f"{app.server.name} is disconnected", error=True)
    local_path = page.renderer.import_ask(
        "Upload local generative program to server",
        [("Generative scripts", "*.pl *.py"), ("Prolog", "*.pl"), ("Python", "*.py")],
    )
    if not local_path:
        return
    try:
        with open(local_path, "r", encoding="utf-8") as fh:
            text = fh.read()
    except OSError as exc:
        return app.toast(f"failed to read local file: {exc}", error=True)
    import os
    fname = os.path.basename(local_path)
    target = page.renderer.ask(
        app,
        "Upload program to server",
        f"Server filename or path (bare filename saves to $MATFORMER_ASSETS/programs/{fname}):",
        page.view,
    ) or fname
    app.begin_request(app.server_name, "mdat.call")

    def on_done(payload):
        err = payload[1] if isinstance(payload, tuple) else None
        app.end_request(app.server_name, "mdat.call", err)
        if err:
            return _report_failure(app, app.server_name, "mdat.gen_save_program", err, dialog=True)
        saved_path = str(payload or "").split("->", 1)[-1].strip() if "->" in str(payload or "") else target
        app.toast(str(payload or f"uploaded {fname}"))
        if hasattr(page, "fetch"):
            page.fetch(["gen_programs"])
        gen_load(app, page, {"step": {"mode": "path", "auto_sample": True}, "path": saved_path})

    app.server.call("mdat.call", {"cmd": "gen_save_program", "args": {"path": target, "program": text}}, on_done)


def gen_save_quick(app, page, ctx) -> None:
    """Save editor buffer back to current server path, or open Save As dialog if unsaved."""
    path = (page.getters["gen_path"]() if "gen_path" in page.getters else "") or ""
    if not str(path).strip():
        spec = (page.spec.get("dialog") or {}).get("gen_save_program")
        if spec:
            page.renderer.open_dialog(app, spec, page.context())
        return
    gen_submit(app, page, {
        "step": {"cmd_name": "gen_save_program", "open_container": False, "refresh": ["gen_programs"]},
        "answers": {"path": str(path).strip()},
    })


def gen_launch_wizard(app, page, ctx) -> None:
    """Open a training / multiprobe wizard prefilled with the current generative program and @var options."""
    step = ctx.get("step") or {}
    wizard_id = step.get("wizard_id") or "train"
    try:
        base = _gen_base_args(page)
    except (ValueError, TypeError) as exc:
        return app.toast(str(exc), error=True)
    initial = {
        "data_kind": "generative",
        "data.engine": base.get("engine") or "prolog",
        "data.entry": base.get("entry") or "generate",
    }
    path = (page.getters["gen_path"]() if "gen_path" in page.getters else "") or ""
    if str(path).strip():
        initial["data.data_root"] = str(path).strip()
    elif base.get("program"):
        initial["data.program"] = base["program"]
    if base.get("seed") is not None:
        initial["data.seed"] = base["seed"]
    for k, v in (base.get("variables") or {}).items():
        initial[f"data.variables.{k}"] = v
    app.renderer.open_wizard(app, wizard_id, initial)


def gen_new_template(app, page, ctx) -> None:
    """Populate the program editor with a starter snippet declared in TOML and parse its @var controls."""
    step = ctx.get("step") or {}
    g = page.getters
    engine = ((g["gen_engine"]() if "gen_engine" in g else "prolog") or "prolog").strip().lower()
    snippet = step.get(f"template_{engine}") or step.get("template_prolog") or ""
    page.set_value("gen_program", snippet)
    page.set_value("gen_path", "")
    gen_load(app, page, {"step": {"mode": "editor", "auto_sample": True}})


def _gen_page_size(page) -> int:
    n_raw = (page.getters["gen_n"]() if "gen_n" in page.getters else "8") or "8"
    return max(1, int(float(str(n_raw).strip())))


def _normalize_sample_rows(payload) -> list[dict]:
    cols = (payload.get("columns") if isinstance(payload, dict) else None) or ["sample", "text", "fields"]
    out = []
    for row in expr.rows_of(payload):
        if isinstance(row, dict):
            out.append({c: row.get(c, "") for c in cols})
        elif isinstance(row, (list, tuple)):
            out.append({cols[i]: (row[i] if i < len(row) else "") for i in range(len(cols))})
    return out


def _paint_gen_page(page) -> None:
    history = page.data.get("gen_history") or []
    size = max(1, int(page.data.get("gen_page_size") or 8))
    page_idx = max(0, int(page.data.get("gen_page") or 0))
    total_pages = max(1, (len(history) + size - 1) // size)
    page_idx = min(page_idx, total_pages - 1)
    page.data["gen_page"] = page_idx
    start = page_idx * size
    chunk = history[start:start + size]
    page.data["gen_samples"] = {
        "__table__": True,
        "columns": ["sample", "text", "fields"],
        "rows": chunk,
    }
    end_idx = start + len(chunk) - 1 if chunk else start
    page.data["gen_page_label"] = (
        f"page {page_idx + 1}/{total_pages} · #{start}–#{end_idx} ({len(history)} sampled)"
        if chunk else "page 0/0"
    )
    if hasattr(page, "paint"):
        page.paint("gen_samples")
    else:
        for ref_id in ("gen_samples", "gen_page_label"):
            ref = page.refs.get(ref_id)
            if ref is not None and hasattr(ref, "refresh"):
                ref.refresh()
    warnings = page.data.get("gen_warnings") or []
    if chunk:
        detail = json.dumps(chunk[0], ensure_ascii=False, indent=2)
        if warnings:
            detail += "\n\n--- Dependency Warnings ---\n" + "\n".join(f"! {w}" for w in warnings)
        _set_gen_detail(page, detail)
    else:
        _set_gen_detail(page, "(no samples returned)")


def _gen_fetch_slice(app, page, start: int, count: int, *, append: bool) -> None:
    if not app.server.up:
        return app.toast(f"{app.server.name} is disconnected", error=True)
    try:
        args = _gen_base_args(page)
    except (ValueError, TypeError) as exc:
        _set_gen_detail(page, f"Invalid input:\n{exc}")
        return app.toast(str(exc), error=True)
    if "program" not in args and "path" not in args:
        return app.toast("Write rules in the editor or pick an example first.", error=True)
    args["n"] = count
    args["start"] = start

    app.begin_request(app.server_name, "mdat.call")

    def on_done(payload):
        err = payload[1] if isinstance(payload, tuple) else None
        app.end_request(app.server_name, "mdat.call", err)
        if err:
            _set_gen_detail(page, f"Generator error:\n{err}")
            return app.toast("generator error — see detail pane", error=True)
        new_rows = _normalize_sample_rows(payload)
        if append:
            history = list(page.data.get("gen_history") or [])
            if not new_rows:
                return app.toast("no more samples from generator")
            history.extend(new_rows)
            page.data["gen_history"] = history
            page.data["gen_page"] = max(0, (len(history) - 1) // count)
        else:
            page.data["gen_history"] = new_rows
            page.data["gen_page"] = 0
        page.data["gen_page_size"] = count
        _paint_gen_page(page)

    app.server.call("mdat.call", {"cmd": "gen_sample", "args": args}, on_done)


def gen_run_sample(app, page, ctx) -> None:
    """Reset interactive sample history and fetch the first page using current rules + @var controls."""
    try:
        count = _gen_page_size(page)
    except (ValueError, TypeError) as exc:
        _set_gen_detail(page, f"Invalid sample count:\n{exc}")
        return app.toast(str(exc), error=True)
    _gen_fetch_slice(app, page, start=0, count=count, append=False)


def gen_page_step(app, page, ctx) -> None:
    """Navigate previously sampled pages (<</<) or sample N more rows on Next (>)."""
    step = ctx.get("step") or {}
    mode = step.get("mode", "next")
    history = page.data.get("gen_history") or []
    try:
        size = _gen_page_size(page)
    except (ValueError, TypeError):
        size = int(page.data.get("gen_page_size") or 8)
    page.data["gen_page_size"] = size
    cur = int(page.data.get("gen_page") or 0)

    if mode == "first":
        if not history:
            return gen_run_sample(app, page, ctx)
        page.data["gen_page"] = 0
        return _paint_gen_page(page)
    if mode == "prev":
        if not history:
            return
        page.data["gen_page"] = max(0, cur - 1)
        return _paint_gen_page(page)
    if mode == "next":
        next_start = (cur + 1) * size
        if next_start < len(history):
            page.data["gen_page"] = cur + 1
            return _paint_gen_page(page)
        return _gen_fetch_slice(app, page, start=len(history), count=size, append=True)


def gen_check_packs(app, page, ctx) -> None:
    """Inspect installed SWI-Prolog packs and @pack/@env dependencies of the active program."""
    if not app.server.up:
        return app.toast(f"{app.server.name} is disconnected", error=True)
    g = page.getters
    args = {}
    prog = g["gen_program"]() if "gen_program" in g else ""
    path = g["gen_path"]() if "gen_path" in g else ""
    if isinstance(prog, str) and prog.strip():
        args["program"] = prog
    elif isinstance(path, str) and path.strip():
        args["path"] = path.strip()

    app.begin_request(app.server_name, "mdat.call")

    def on_done(payload):
        err = payload[1] if isinstance(payload, tuple) else None
        app.end_request(app.server_name, "mdat.call", err)
        if err:
            return _report_failure(app, app.server_name, "mdat.prolog_packs", err, dialog=True)
        app.renderer.result_window(app, "SWI-Prolog Packs & Environment", payload)

    app.server.call("mdat.call", {"cmd": "prolog_packs", "args": args}, on_done)


def gen_auto_sample(app, page, ctx) -> None:
    """Re-sample live when any auto-parsed control changes and Auto-sample is enabled."""
    g = getattr(page, "getters", {})
    if "gen_auto" in g and not g["gen_auto"]():
        return
    gen_run_sample(app, page, ctx)


def gen_show_sample(app, page, ctx) -> None:
    row = dict(ctx.get("row") or {})
    if not row:
        return
    _set_gen_detail(page, json.dumps(row, ensure_ascii=False, indent=2))


def gen_run_in_task(app, page, ctx) -> None:
    row = dict(ctx.get("row") or {})
    text = str(row.get("text") or "").strip()
    if not text:
        return app.toast("select a sample first", error=True)
    task_page = getattr(app, "active_task_page", None)
    if task_page is None:
        return app.toast("no task page available", error=True)
    pid = next((k for k, v in app.pages.items() if v is task_page), None)
    if pid:
        app.select_page(pid)
    prompt = task_page.refs.get("prompt")
    if prompt is not None:
        task_page.renderer.set_value(prompt, text)
    app.toast(f"loaded sample ({len(text)} chars) into {task_page.spec['page'].get('title', 'Task')}")


def gen_submit(app, host, ctx) -> None:
    """Submit gen_to_mdat, gen_export (server), or gen_save_program using live studio values."""
    page = getattr(host, "page", None) or host
    step = ctx.get("step") or {}
    cmd = step.get("cmd_name")
    answers = dict(ctx.get("answers") or {})
    try:
        if cmd == "gen_save_program":
            prog = page.getters["gen_program"]() if "gen_program" in page.getters else ""
            args = {"path": answers.get("path", ""), "program": prog}
        elif cmd == "prolog_pack_install":
            args = {k: v for k, v in answers.items()
                    if k != "as_job" and v is not None and not (isinstance(v, str) and not v.strip())}
        else:
            args = _gen_base_args(page)
            for k, v in answers.items():
                if k == "as_job":
                    continue
                if v is not None and not (isinstance(v, str) and not v.strip()):
                    args[k] = v
    except (ValueError, TypeError) as exc:
        return app.toast(str(exc), error=True)

    forward_step = dict(step, args=args)
    submit(app, host, {**ctx, "step": forward_step, "answers": answers})
    if cmd == "gen_save_program" and answers.get("path"):
        page.set_value("gen_path", answers["path"])
    if cmd == "prolog_pack_install":
        gen_load(app, page, {"step": {"mode": "editor", "auto_sample": True}})


def gen_export_local(app, host, ctx) -> None:
    """Generate JSONL/TXT on the server and save the result directly to the local filesystem."""
    page = getattr(host, "page", None) or host
    answers = dict(ctx.get("answers") or {})
    if not app.server.up:
        return app.toast(f"{app.server.name} is disconnected", error=True)
    try:
        args = _gen_base_args(page)
    except (ValueError, TypeError) as exc:
        return app.toast(str(exc), error=True)
    fmt = (answers.get("format") or "jsonl").strip().lower()
    args["num_samples"] = max(1, int(float(answers.get("num_samples") or 100)))
    args["format"] = fmt
    args["output"] = ""

    default_name = f"generated.{fmt}"
    formats = [("JSONL", "*.jsonl"), ("Text", "*.txt"), ("All files", "*.*")] if fmt == "jsonl" else exports.TEXT_FORMATS
    local_path = page.renderer.export_ask("Export generated dataset locally", default_name, formats)
    if not local_path:
        return

    app.begin_request(app.server_name, "mdat.call")

    def on_done(payload):
        err = payload[1] if isinstance(payload, tuple) else None
        app.end_request(app.server_name, "mdat.call", err)
        if err:
            return _report_failure(app, app.server_name, "mdat.gen_export", err, dialog=True)
        with open(local_path, "w", encoding="utf-8") as f:
            f.write(str(payload or ""))
        app.toast(f"saved {args['num_samples']} samples -> {local_path}")

    app.server.call("mdat.call", {"cmd": "gen_export", "args": args}, on_done)
