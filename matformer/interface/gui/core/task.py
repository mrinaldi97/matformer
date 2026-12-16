"""Task page verbs: send a prompt, stream tokens, show a run summary, export the token table. The
transcript component named in the page spec owns the drawing; these verbs own the conversation
with the server and the page data, so a second frontend reuses them unchanged."""
from . import exports
from .page import handler
from .prompts import record_prompt_history
from .store import notify_live_visualizers


def _plain_token(text: str) -> str:
    return str(text or "").replace("Ġ", " ").replace("▁", " ").replace("Ċ", "\n")


def build_transcript_segments(cells: list, payload: dict, task_type: str = "",
                              show_boundaries: bool = False) -> list[dict]:
    """Frontend-independent transcript layout: converts task cells + payload into a flat list of
    generic styled spans (`text`, `tag`, `cell`, `index`, `chip`, `subtle`) so ANY renderer
    (Tk, web, TUI) draws cells without knowing task names or presentation rules."""
    spans: list[dict] = []
    if not cells:
        return spans
    show = str((payload or {}).get("presentation") or "probs")
    tokens = (payload or {}).get("tokens")
    positions = (payload or {}).get("positions")

    if tokens and positions and task_type == "masking":
        by_pos = {int(c.get("position", -1)): (i, c) for i, c in enumerate(cells)}
        vocab = bool(payload.get("vocab_head"))
        all_probs = bool(payload.get("all_token_probs"))
        for pos, tok in enumerate(tokens):
            if show_boundaries and pos > 0:
                spans.append({"text": "│", "tag": "sep"})
            hit = by_pos.get(pos)
            text = _plain_token(tok)
            if hit is None:
                spans.append({"text": text})
                continue
            cidx, cell = hit
            is_masked = bool(cell.get("masked", True))
            if is_masked:
                label = _plain_token(cell["label"]) if vocab else text
                if vocab and text.startswith(" ") and not label.startswith(" "):
                    label = " " + label
                spans.append({"text": label, "cell": cell, "index": cidx, "chip": True, "subtle": False})
            else:
                spans.append({"text": text, "cell": cell, "index": cidx, "chip": False, "subtle": all_probs})
        spans.append({"text": "\n"})
        shown_cells = [c for c in cells if c.get("masked", True)] if all_probs else cells
        lines = []
        for cell in shown_cells:
            line = f"  {_plain_token(cell['tok'])}  ->  {_plain_token(cell['label'])}"
            if show != "argmax":
                line += f"  {cell['p']:.1%}"
            rivals = cell.get("top") or []
            if show == "full" and len(rivals) > 1:
                line += "   " + "  ".join(f"{_plain_token(n)} {q:.1%}" for n, q in rivals[1:])
            elif show == "probs" and len(rivals) > 1:
                line += "   (" + ", ".join(f"{_plain_token(n)} {q:.0%}" for n, q in rivals[1:3]) + ")"
            lines.append(line)
        if lines:
            spans.append({"text": "\n".join(lines) + "\n"})
        if all_probs:
            spans.append({"text": f"  All {len(cells)} tokens scored: hover or click any token for predictions.\n", "tag": "meta"})
        return spans

    if payload.get("token_level") and task_type == "evaluation":
        for idx, cell in enumerate(cells):
            if show_boundaries and idx > 0:
                spans.append({"text": "│", "tag": "sep"})
            spans.append({"text": str(cell["tok"]), "cell": cell, "index": idx, "chip": False, "subtle": False})
            lbl = f"  {cell['label']}" + (f" {cell['p']:.0%}" if show != "argmax" else "") + "   "
            spans.append({"text": lbl, "tag": "meta"})
        spans.append({"text": "\n"})
        return spans

    is_cont = (task_type == "generation")
    for idx, cell in enumerate(cells):
        if show_boundaries and idx > 0:
            spans.append({"text": "│", "tag": "sep"})
        tok_txt = _plain_token(cell["tok"]) if is_cont else (
            cell["tok"] + ("" if str(cell["tok"]).endswith((" ", "\n")) else " ")
        )
        spans.append({
            "text": tok_txt,
            "cell": cell,
            "index": idx,
            "chip": (show != "argmax") if is_cont else True,
            "subtle": (show == "argmax") if is_cont else False,
        })
    spans.append({"text": "\n"})
    if is_cont and show == "full":
        for cell in cells:
            rivals = cell.get("top") or []
            alt = "  ".join(f"{_plain_token(n)} {q:.1%}" for n, q in rivals[:5])
            spans.append({"text": f"  {_plain_token(cell['tok'])!r}  ->  {alt}\n", "tag": "meta"})
    return spans


def _stream(page):
    return page.refs.get("stream")


@handler("send")
def send(app, page, ctx):
    stream, box = _stream(page), page.refs.get("prompt")
    if stream is None or box is None:
        return
    getter = page.getters.get("prompt")
    text = str(getter() if getter else "").strip()
    if not text or stream.busy:
        return
    paused_getter = page.getters.get("start_paused")
    start_paused = bool(paused_getter()) if paused_getter is not None else False
    task_type = page.spec["page"].get("task_type") or ""
    record_prompt_history(text, task=task_type, model=getattr(app, "_model_source", "") or "")
    page.renderer.clear_value(box)
    stream.begin(text)
    params = {"text": text}
    if start_paused and task_type == "generation":
        params["start_paused"] = True
        app.server.call("task.feed", params, stream.answer)
        app.status("generation started paused (step 0 — use Step +1 / Step +5 / Resume)")
        return
    if task_type == "masking" and hasattr(stream, "all_token_probs"):
        params["all_token_probs"] = bool(stream.all_token_probs.get())
    app.server.call("task.feed", params, stream.answer)
    notify_live_visualizers(app, text=text)


@handler("task_step")
def task_step(app, page, ctx):
    """Generate N tokens step-by-step (default 1), pausing so user can inspect/intervene."""
    stream, box = _stream(page), page.refs.get("prompt")
    getter = page.getters.get("prompt")
    prompt = str(getter() if getter else "").strip() if box is not None else ""
    step_spec = (ctx or {}).get("step") or {}
    n_tokens = int(step_spec.get("n_tokens", 1))
    params = {"n_tokens": n_tokens}
    if prompt:
        params["prompt"] = prompt
        record_prompt_history(prompt, task=page.spec["page"].get("task_type") or "", model=getattr(app, "_model_source", "") or "")
        if box is not None:
            page.renderer.clear_value(box)
        if stream is not None:
            app.renderer.console_put(page.refs.get("transcript"), f"\n> {prompt}\n", "you")

    def _done(res):
        if isinstance(res, tuple):
            return app.toast(f"step failed: {res[1]}", error=True)
        if not isinstance(res, dict):
            return
        chunk = res.get("new_text") if "new_text" in res else (res.get("text") or "")
        if chunk:
            app.renderer.console_put(page.refs.get("transcript"), chunk)
        if stream is not None and res.get("cells"):
            stream.fill_table(res["cells"])
            if res.get("finished"):
                stream.render_cells(res["cells"], res)
        step_n = int(res.get("step", 0))
        done = bool(res.get("finished"))
        if done:
            app.renderer.console_put(page.refs.get("transcript"), f"\n  step {step_n} (finished)\n\n", "status")
        app.status(f"generation step {step_n}" + (" (finished)" if done else " (paused — ready for intervention)"))
        gid = res.get("generation_id")
        if gid and step_n > 0:
            notify_live_visualizers(app, generation_id=gid)

    app.server.call("task.step", params, _done)


@handler("task_pause")
def task_pause(app, page, ctx):
    def _done(res):
        if isinstance(res, tuple):
            return app.toast(str(res[1]), error=True)
        step_n = int((res or {}).get("step", 0)) if isinstance(res, dict) else 0
        app.status(f"generation paused at step {step_n}")
        app.toast(f"generation paused (step {step_n})")

    app.server.call("task.pause", None, _done)


@handler("task_resume")
def task_resume(app, page, ctx):
    stream = _stream(page)
    if stream is not None and hasattr(stream, "begin_resume"):
        stream.begin_resume()

    def _done(res):
        if stream is not None and hasattr(stream, "release"):
            stream.release()
        if isinstance(res, tuple):
            return app.toast(str(res[1]), error=True)
        if isinstance(res, dict):
            if not res.get("streamed"):
                chunk = res.get("new_text") if "new_text" in res else (res.get("text") or "")
                if chunk:
                    app.renderer.console_put(page.refs.get("transcript"), chunk)
            if stream is not None and res.get("cells"):
                stream.fill_table(res["cells"])
                if res.get("finished") and res.get("presentation") != "argmax":
                    stream.render_cells(res["cells"], res)
            step_n = int(res.get("step", 0))
            done = bool(res.get("finished"))
            if done:
                app.renderer.console_put(page.refs.get("transcript"), f"\n  step {step_n} (finished)\n\n", "status")
            elif res.get("reason") == "paused":
                app.renderer.console_put(page.refs.get("transcript"), f"\n  (paused at step {step_n})\n", "meta")
            app.status(f"generation step {step_n}" + (" (finished)" if done else " (paused)"))
            gid = res.get("generation_id")
            if gid and step_n > 0:
                notify_live_visualizers(app, generation_id=gid)

    app.server.call("task.resume", {"stream": True}, _done)


@handler("task_quick_steer")
def task_quick_steer(app, page, ctx):
    answers = dict((ctx or {}).get("answers") or {})
    if not answers:
        panel = page.refs.get("steering_panel")
        if panel is not None and hasattr(panel, "open_quick_steer"):
            panel.open_quick_steer()
        return
    socket = str(answers.get("socket") or "").strip()
    if not socket:
        return app.toast("target socket is required", error=True)
    raw_dir = str(answers.get("direction") or "").strip()
    store_path = str(answers.get("vector_store") or "").strip()
    vec_name = str(answers.get("vector_name") or "").strip()
    params = {
        "socket": socket,
        "alpha": float(answers.get("alpha") if answers.get("alpha") not in (None, "") else 1.0),
        "positions": str(answers.get("positions") or "all").strip() or "all",
        "name": str(answers.get("name") or "").strip() or None,
    }
    if raw_dir:
        params["direction"] = raw_dir
    elif store_path and vec_name:
        params["vector"] = {
            "filename": store_path,
            "backend": "lmdb",
            "databank": str(answers.get("vector_databank") or "vectors").strip() or "vectors",
            "name": vec_name,
        }
    else:
        return app.toast("paste a JSON vector or specify a vector store + name", error=True)

    def _done(res):
        if isinstance(res, tuple):
            return app.toast(str(res[1]), error=True)
        app.toast(f"steering mounted on {socket}")
        page.fetch(["state"])

    app.server.call("steer.apply", params, _done)


@handler("clear_task")
def clear_task(app, page, ctx):
    stream = _stream(page)
    if stream is not None and hasattr(stream, "clear_view"):
        stream.clear_view()
    else:
        app.renderer.console_clear(page.refs.get("transcript"))

    def _done(payload):
        if isinstance(payload, tuple):
            return
        text = str((payload or {}).get("text") or "").strip()
        if text:
            app.renderer.console_put(page.refs.get("transcript"), f"  {text}\n", "meta")

    app.server.call("task.clear", None, _done)


@handler("show_context")
def show_context(app, page, ctx):
    def _done(payload):
        if isinstance(payload, tuple):
            return app.toast(str(payload[1]), error=True)
        text = str((payload or {}).get("text") or "(empty context)").strip()
        app.renderer.console_put(page.refs.get("transcript"), f"  context: {text}\n", "meta")

    app.server.call("task.context", None, _done)


@handler("task_progress")
def task_progress(app, page, ctx):
    stream = _stream(page)
    if stream is not None and hasattr(stream, "on_progress"):
        stream.on_progress(ctx.get("event") or {})


@handler("stop")
def stop(app, page, ctx):
    stream = _stream(page)
    if stream is not None:
        stream.stop()


@handler("stream_token")
def stream_token(app, page, ctx):
    stream = _stream(page)
    if stream is not None:
        stream.token(ctx.get("event") or {})


@handler("task_state")
def task_state(app, page, ctx):
    stream = _stream(page)
    if stream is not None:
        stream.task_state(ctx.get("event") or {})


@handler("state_answer")
def state_answer(app, page, ctx):
    stream = _stream(page)
    if stream is not None and isinstance(ctx.get("result"), dict):
        if getattr(app, "pages", {}).get(getattr(app, "current", None)) is page:
            stream.switched = False
        stream.task_state(ctx["result"])


@handler("run_summary")
def run_summary(app, page, ctx):
    stream = _stream(page)
    if stream is not None:
        stream.run_summary(ctx.get("result"))


@handler("run_task")
def run_task(app, page, ctx):
    stream = _stream(page)
    if stream is not None:
        if hasattr(stream, "start_progress"):
            stream.start_progress("Running task…")
        app.renderer.console_put(page.refs.get("transcript"),
                                 "running the task over its dataset…\n", "meta")

    def _done(payload):
        if stream is not None and hasattr(stream, "_hide_progress"):
            stream._hide_progress()
        if isinstance(payload, tuple):
            return app.toast(str(payload[1]), error=True)
        if stream is not None:
            stream.run_summary(payload)

    app.server.call("task.run", None, _done)


@handler("sync")
def sync(app, page, ctx):
    """Ask the server what the session looks like; the answer drives the rest."""
    stream = _stream(page)
    if stream is not None:
        stream.switched = False
    page.fetch(["state"])


@handler("apply_params")
def apply_params(app, page, ctx):
    """Every field the panel holds, sent as it stands: one `task.set` per parameter."""
    fields = page.refs.get("param_fields")
    values = fields.values() if fields is not None else {}
    for name, value in values.items():
        app.server.call("task.set", {"path": name, "value": value})
    app.toast("task parameters applied")


@handler("model_info")
def model_info(app, page, ctx):
    stream = _stream(page)
    if stream is not None:
        stream.model_info()


@handler("table_detail")
def table_detail(app, page, ctx):
    """The Table tab and the strip are two views of one answer: a row knows its position."""
    stream = _stream(page)
    row = ctx.get("row") or {}
    if stream is not None and "index" in row:
        stream.cell_detail(int(row["index"]))


@handler("export_tokens")
def export_tokens(app, page, ctx):
    stream = _stream(page)
    rows = stream.export_tokens() if stream is not None else []
    if not rows:
        return app.toast("no token detail to export", error=True)
    task = page.spec["page"].get("task_type", "task")
    path = page.renderer.export_ask("Export generated tokens", f"{task}-tokens.csv",
                                    exports.TABLE_FORMATS)
    if path:
        exports.write_rows(path, rows, title=f"{page.spec['page'].get('title')} token detail")
        app.toast(f"saved {path}")


@handler("export_analysis")
def export_analysis(app, page, ctx):
    analysis = page.refs.get("analysis")
    if analysis is not None and hasattr(analysis, "export"):
        analysis.export()


@handler("save_summary")
def save_summary(app, page, ctx):
    analysis = page.refs.get("analysis")
    if analysis is not None and hasattr(analysis, "save_summary"):
        analysis.save_summary()