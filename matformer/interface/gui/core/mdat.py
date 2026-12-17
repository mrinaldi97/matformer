"""Data & MDAT workbench and Generative Dataset Studio handlers (Layer 2 — pure Python)."""
from __future__ import annotations

import json
import os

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
        if (isinstance(v, str) and not v.strip() or isinstance(v, list) and not v) and k not in keep_set:
            continue
        out[k] = v
    return out


def _first_line(payload) -> str:
    if isinstance(payload, dict):
        return expr.message(payload) or "done"
    text = str(payload or "").strip()
    return text.splitlines()[0] if text else "done"


def _mdat_rpc(app, rpc_method: str, params: dict, label: str, on_ok, *, on_err=None, dialog: bool = True) -> None:
    if not app.server.up:
        note = f"{app.server.name} is disconnected"
        app.log("RPC", f"{note}; {label} was not sent")
        app.toast(note, error=True)
        return
    app.begin_request(app.server_name, rpc_method)

    def _done(payload):
        err = payload[1] if isinstance(payload, tuple) else None
        app.end_request(app.server_name, rpc_method, err)
        if err:
            if callable(on_err):
                on_err(err)
            else:
                _report_failure(app, app.server_name, label, err, dialog=dialog)
            return
        on_ok(payload)

    app.server.call(rpc_method, params, _done)


def _send_text_to_task(app, text: str, kind: str = "record") -> None:
    task_page = getattr(app, "active_task_page", None)
    if task_page is None:
        return app.toast("no task page available", error=True)
    pid = next((k for k, v in app.pages.items() if v is task_page), None)
    if pid:
        app.select_page(pid)
    prompt = task_page.refs.get("prompt")
    if prompt is not None:
        task_page.renderer.set_value(prompt, text)
    app.toast(f"loaded {kind} ({len(text)} chars) into {task_page.spec['page'].get('title', 'Task')}")


def _lazy_doc_args(page, row: dict, **extra) -> dict:
    g = page.getters
    return {
        "path": g["lazy_path"]() if "lazy_path" in g else "",
        "row": int(row.get("row", 0)),
        "file_format": (g["lazy_format"]() if "lazy_format" in g else "auto") or "auto",
        "split": (g["lazy_split"]() if "lazy_split" in g else "train") or "train",
        "text_column": (g["lazy_text_col"]() if "lazy_text_col" in g else "text") or "text",
        "label_column": g["lazy_label_col"]() if "lazy_label_col" in g else "",
        **extra,
    }


def submit(app, host, ctx) -> None:
    page = getattr(host, "page", None) or host
    step = ctx.get("step") or {}
    answers = dict(ctx.get("answers") or {})
    eval_ctx = page.context({**ctx, "answers": answers}) if hasattr(page, "context") else {**ctx, "answers": answers}
    cmd = expr.resolve(step.get("cmd_name"), eval_ctx)
    if not cmd:
        app.log("DSL", f"mdat.submit missing cmd_name: {step}")
        return
    args = _clean_args(expr.resolve(step.get("args") or {}, eval_ctx), step.get("keep"))

    if answers.get("as_job"):
        open_container = bool(step.get("open_container", True))
        container = expr.resolve(step.get("container") or "{value.container}", eval_ctx) or ""
        if not container and not open_container:
            container = str(args.get("output_dir") or args.get("output") or "")
        _mdat_rpc(
            app, "mdat.start",
            {"container": container, "name": cmd, "open": open_container, "commands": [{"cmd": cmd, "args": args}]},
            f"mdat.{cmd}",
            lambda payload: app.toast(f"{cmd}: queued as {payload.get('run') if isinstance(payload, dict) else payload}"),
        )
        return

    def on_done(payload):
        app.log("RPC", f"mdat.{cmd} ok")
        into = step.get("into")
        if into and hasattr(page, "refs") and into in page.refs:
            target = page.refs[into]
            if step.get("replace", True):
                page.renderer.console_clear(target)
            page.renderer.console_put(target, str(payload) + "\n")
        if step.get("window"):
            app.renderer.result_window(app, expr.resolve(step["window"], {**eval_ctx, "result": payload}), payload)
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

    _mdat_rpc(app, "mdat.call", {"cmd": cmd, "args": args}, f"mdat.{cmd}", on_done)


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
            return app.toast("Offset must be a non-negative integer.", error=True)
    else:
        new_offset = current

    page.data[key] = new_offset
    page.paint()
    page.fetch([source] if isinstance(source, str) else list(source))


def open_reader(app, page, ctx) -> None:
    step = ctx.get("step") or {}
    widget = page.refs.get(step.get("from", "doc"))
    text = ""
    if widget is not None:
        if hasattr(page.renderer, "console_text"):
            text = page.renderer.console_text(widget)
        elif hasattr(widget, "text") and hasattr(widget.text, "get"):
            text = widget.text.get("1.0", "end-1c")
    text = (text or "").strip()
    if not text:
        return app.toast("select a record first", error=True)
    app.renderer.result_window(app, step.get("title", "Document reader"), text)


def run_in_task(app, page, ctx) -> None:
    step = ctx.get("step") or {}
    row = dict(ctx.get("row") or {})
    mode = step.get("mode") or ("lazy" if "row" in row else "mdat")

    def _deliver(res):
        if isinstance(res, tuple):
            return app.toast(f"could not read document: {res[1]}", error=True)
        text = str(res or "").strip()
        if not text:
            return app.toast("selected record has no text", error=True)
        _send_text_to_task(app, text, "record")

    if mode == "lazy":
        app.server.call("mdat.call", {"cmd": "lazy_doc", "args": _lazy_doc_args(page, row, raw_text=True)}, _deliver)
    else:
        ds = page.data.get("dataset") or (page.getters["ds_pick"]() if "ds_pick" in page.getters else "")
        key = row.get("key")
        if key is None:
            return app.toast("select a record first", error=True)
        app.server.call("mdat.call", {"cmd": "doc", "args": {"dataset": ds, "key": int(key), "raw_text": True}}, _deliver)


def open_full_doc(app, page, ctx) -> None:
    step = ctx.get("step") or {}
    mode = step.get("mode", "mdat")
    row = dict(ctx.get("row") or {})
    if not row:
        row = dict((getattr(page, "rows_by_table", None) or {}).get("lazy_docs" if mode == "lazy" else "docs") or {})
    if not row:
        return app.toast("select a record first", error=True)

    def _show(res):
        if isinstance(res, tuple):
            return app.toast(str(res[1]), error=True)
        ident = row.get("row") if mode == "lazy" else row.get("key")
        app.renderer.result_window(app, f"Full Record #{ident}", str(res or ""))

    if mode == "lazy":
        app.server.call("mdat.call", {"cmd": "lazy_doc", "args": _lazy_doc_args(page, row, full=True)}, _show)
    else:
        ds = page.data.get("dataset") or (page.getters["ds_pick"]() if "ds_pick" in page.getters else "")
        app.server.call("mdat.call", {"cmd": "doc", "args": {"dataset": ds, "key": int(row.get("key", 0)), "full": True}}, _show)


# ── Generative Dataset Studio ────────────────────────────────────────────────────────────────

def _gen_merged_variables(page) -> dict:
    g = getattr(page, "getters", {})
    merged = {}
    if "gen_var_form" in g:
        form_vals = g["gen_var_form"]()
        if isinstance(form_vals, dict):
            merged.update({k: v for k, v in form_vals.items() if v is not None and v != ""})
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
    args = {"engine": str(engine).strip() or "prolog", "entry": str(entry).strip() or "generate",
            "text_column": str(text_col).strip() or "text"}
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
    step = ctx.get("step") or {}
    mode = step.get("mode", "editor")
    g = page.getters
    args = {"engine": (g["gen_engine"]() if "gen_engine" in g else "prolog") or "prolog"}
    if mode == "path":
        picked = str(ctx.get("path") or "").strip()
        if not picked:
            return
        args["path"] = picked
    elif mode == "example":
        picked = str(ctx.get("picked") or (g["gen_example"]() if "gen_example" in g else "") or "").strip()
        if not picked:
            return
        args["path"] = picked
    elif mode == "file":
        picked = str(ctx.get("path") or (g["gen_path"]() if "gen_path" in g else "") or "").strip()
        if not picked:
            return app.toast("Choose a .pl or .py file on the server first.", error=True)
        args["path"] = picked
    else:
        prog = g["gen_program"]() if "gen_program" in g else ""
        if not str(prog).strip():
            return app.toast("Write a program or open one from the server first.", error=True)
        args["program"] = prog

    def on_done(payload):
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
        lines = [payload.get("title") or payload.get("entry") or "program"]
        if payload.get("description"):
            lines.append(payload["description"])
        lines.append(f"Parsed {len(payload.get('fields') or [])} @var control(s).")
        warnings = payload.get("warnings") or []
        if warnings:
            lines.extend(["", "Dependencies / Warnings:", *(f"  ! {w}" for w in warnings)])
        page.data["gen_warnings"] = warnings
        _set_gen_detail(page, "\n".join(lines))
        if step.get("auto_sample", True):
            gen_run_sample(app, page, {"step": {}})

    _mdat_rpc(
        app, "mdat.call", {"cmd": "gen_inspect", "args": args}, "mdat.gen_inspect", on_done,
        on_err=lambda err: (_set_gen_detail(page, f"Parse error:\n{err}"), app.toast(str(err), error=True)),
    )


def gen_open_server(app, page, ctx) -> None:
    chosen = page.renderer.pick(app, page.view, "", (".pl", ".py"), None, "Open generative program from server")
    if chosen:
        gen_load(app, page, {"step": {"mode": "path", "auto_sample": True}, "path": chosen})


def gen_upload_local(app, page, ctx) -> None:
    if not app.server.up:
        return app.toast(f"{app.server.name} is disconnected", error=True)
    local_path = page.renderer.import_ask(
        "Upload local generative program to server",
        [("Generative scripts", "*.pl *.py"), ("Prolog", "*.pl"), ("Python", "*.py")],
    )
    if not local_path:
        return
    try:
        text = open(local_path, "r", encoding="utf-8").read()
    except OSError as exc:
        return app.toast(f"failed to read local file: {exc}", error=True)
    fname = os.path.basename(local_path)
    target = page.renderer.ask(
        app, "Upload program to server",
        f"Server filename or path (bare filename saves to $MATFORMER_ASSETS/programs/{fname}):",
        page.view,
    ) or fname

    def on_done(payload):
        saved_path = str(payload or "").split("->", 1)[-1].strip() if "->" in str(payload or "") else target
        app.toast(str(payload or f"uploaded {fname}"))
        if hasattr(page, "fetch"):
            page.fetch(["gen_programs"])
        gen_load(app, page, {"step": {"mode": "path", "auto_sample": True}, "path": saved_path})

    _mdat_rpc(app, "mdat.call", {"cmd": "gen_save_program", "args": {"path": target, "program": text}}, "mdat.gen_save_program", on_done)


def gen_save_quick(app, page, ctx) -> None:
    path = str((page.getters["gen_path"]() if "gen_path" in page.getters else "") or "").strip()
    if not path:
        spec = (page.spec.get("dialog") or {}).get("gen_save_program")
        if spec:
            page.renderer.open_dialog(app, spec, page.context())
        return
    gen_submit(app, page, {
        "step": {"cmd_name": "gen_save_program", "open_container": False, "refresh": ["gen_programs"]},
        "answers": {"path": path},
    })


def gen_launch_wizard(app, page, ctx) -> None:
    wizard_id = (ctx.get("step") or {}).get("wizard_id") or "train"
    try:
        base = _gen_base_args(page)
    except (ValueError, TypeError) as exc:
        return app.toast(str(exc), error=True)
    initial = {"data_kind": "generative", "data.engine": base.get("engine") or "prolog",
               "data.entry": base.get("entry") or "generate"}
    path = str((page.getters["gen_path"]() if "gen_path" in page.getters else "") or "").strip()
    if path:
        initial["data.data_root"] = path
    elif base.get("program"):
        initial["data.program"] = base["program"]
    if base.get("seed") is not None:
        initial["data.seed"] = base["seed"]
    for k, v in (base.get("variables") or {}).items():
        initial[f"data.variables.{k}"] = v
    app.renderer.open_wizard(app, wizard_id, initial)


def gen_new_template(app, page, ctx) -> None:
    step = ctx.get("step") or {}
    engine = str((page.getters["gen_engine"]() if "gen_engine" in page.getters else "prolog") or "prolog").strip().lower()
    page.set_value("gen_program", step.get(f"template_{engine}") or step.get("template_prolog") or "")
    page.set_value("gen_path", "")
    gen_load(app, page, {"step": {"mode": "editor", "auto_sample": True}})


def _gen_page_size(page) -> int:
    return max(1, int(float(str((page.getters["gen_n"]() if "gen_n" in page.getters else "8") or "8").strip())))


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
    total_pages = max(1, (len(history) + size - 1) // size)
    page_idx = min(max(0, int(page.data.get("gen_page") or 0)), total_pages - 1)
    page.data["gen_page"] = page_idx
    start = page_idx * size
    chunk = history[start:start + size]
    page.data["gen_samples"] = {"__table__": True, "columns": ["sample", "text", "fields"], "rows": chunk}
    page.data["gen_page_label"] = (
        f"page {page_idx + 1}/{total_pages} · #{start}–#{start + len(chunk) - 1} ({len(history)} sampled)"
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
    try:
        args = _gen_base_args(page)
    except (ValueError, TypeError) as exc:
        _set_gen_detail(page, f"Invalid input:\n{exc}")
        return app.toast(str(exc), error=True)
    if "program" not in args and "path" not in args:
        return app.toast("Write rules in the editor or pick an example first.", error=True)
    args.update({"n": count, "start": start})

    def on_done(payload):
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

    _mdat_rpc(
        app, "mdat.call", {"cmd": "gen_sample", "args": args}, "mdat.gen_sample", on_done,
        on_err=lambda err: (_set_gen_detail(page, f"Generator error:\n{err}"), app.toast("generator error — see detail pane", error=True)),
    )


def gen_run_sample(app, page, ctx) -> None:
    try:
        count = _gen_page_size(page)
    except (ValueError, TypeError) as exc:
        _set_gen_detail(page, f"Invalid sample count:\n{exc}")
        return app.toast(str(exc), error=True)
    _gen_fetch_slice(app, page, start=0, count=count, append=False)


def gen_page_step(app, page, ctx) -> None:
    mode = (ctx.get("step") or {}).get("mode", "next")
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
        if history:
            page.data["gen_page"] = max(0, cur - 1)
            _paint_gen_page(page)
        return
    if mode == "next":
        if (cur + 1) * size < len(history):
            page.data["gen_page"] = cur + 1
            return _paint_gen_page(page)
        return _gen_fetch_slice(app, page, start=len(history), count=size, append=True)


def gen_check_packs(app, page, ctx) -> None:
    g = page.getters
    args = {}
    prog = g["gen_program"]() if "gen_program" in g else ""
    path = g["gen_path"]() if "gen_path" in g else ""
    if isinstance(prog, str) and prog.strip():
        args["program"] = prog
    elif isinstance(path, str) and path.strip():
        args["path"] = path.strip()
    _mdat_rpc(
        app, "mdat.call", {"cmd": "prolog_packs", "args": args}, "mdat.prolog_packs",
        lambda payload: app.renderer.result_window(app, "SWI-Prolog Packs & Environment", payload),
    )


def gen_auto_sample(app, page, ctx) -> None:
    g = getattr(page, "getters", {})
    if "gen_auto" in g and not g["gen_auto"]():
        return
    gen_run_sample(app, page, ctx)


def gen_show_sample(app, page, ctx) -> None:
    row = dict(ctx.get("row") or {})
    if row:
        _set_gen_detail(page, json.dumps(row, ensure_ascii=False, indent=2))


def gen_run_in_task(app, page, ctx) -> None:
    text = str((ctx.get("row") or {}).get("text") or "").strip()
    if not text:
        return app.toast("select a sample first", error=True)
    _send_text_to_task(app, text, "sample")


def gen_submit(app, host, ctx) -> None:
    page = getattr(host, "page", None) or host
    step = ctx.get("step") or {}
    cmd = step.get("cmd_name")
    answers = dict(ctx.get("answers") or {})
    try:
        if cmd == "gen_save_program":
            args = {"path": answers.get("path", ""), "program": page.getters["gen_program"]() if "gen_program" in page.getters else ""}
        elif cmd == "prolog_pack_install":
            args = _clean_args({k: v for k, v in answers.items() if k != "as_job"})
        else:
            args = {**_gen_base_args(page), **_clean_args({k: v for k, v in answers.items() if k != "as_job"})}
    except (ValueError, TypeError) as exc:
        return app.toast(str(exc), error=True)
    submit(app, host, {**ctx, "step": dict(step, args=args), "answers": answers})
    if cmd == "gen_save_program" and answers.get("path"):
        page.set_value("gen_path", answers["path"])
    if cmd == "prolog_pack_install":
        gen_load(app, page, {"step": {"mode": "editor", "auto_sample": True}})


def gen_export_local(app, host, ctx) -> None:
    page = getattr(host, "page", None) or host
    answers = dict(ctx.get("answers") or {})
    try:
        args = _gen_base_args(page)
    except (ValueError, TypeError) as exc:
        return app.toast(str(exc), error=True)
    fmt = (answers.get("format") or "jsonl").strip().lower()
    args.update({"num_samples": max(1, int(float(answers.get("num_samples") or 100))), "format": fmt, "output": ""})
    formats = [("JSONL", "*.jsonl"), ("Text", "*.txt"), ("All files", "*.*")] if fmt == "jsonl" else exports.TEXT_FORMATS
    local_path = page.renderer.export_ask("Export generated dataset locally", f"generated.{fmt}", formats)
    if not local_path:
        return

    def on_done(payload):
        with open(local_path, "w", encoding="utf-8") as f:
            f.write(str(payload or ""))
        app.toast(f"saved {args['num_samples']} samples -> {local_path}")

    _mdat_rpc(app, "mdat.call", {"cmd": "gen_export", "args": args}, "mdat.gen_export", on_done)
