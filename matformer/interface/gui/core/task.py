"""Task page controller and verbs (Layer 2 — pure Python, zero Tk imports)."""
from __future__ import annotations

from . import exports
from .page import handler
from .prompts import record_prompt_history
from .store import notify_live_visualizers

_ANALYSIS_TASKS = frozenset({"static_model_analysis", "activation_analysis"})


def _plain_token(text: str) -> str:
    return (str(text or "").replace("\u0120", " ").replace("Ġ", " ").replace("▁", " ")
            .replace("Ċ", "\n").replace("ĉ", "\t"))


def _prob_bar(probability, width: int = 18) -> str:
    try:
        filled = max(0, min(width, int(round(float(probability) * width))))
    except (TypeError, ValueError):
        return ""
    return "▰" * filled + "▱" * (width - filled)


def build_transcript_segments(cells: list, payload: dict, task_type: str = "",
                              show_boundaries: bool = False) -> list[dict]:
    """Convert task cells + payload into renderer-agnostic styled spans."""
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


def _cells_to_rows(cells: list[dict], *, prob_fmt: str = ".0%", top_slice=slice(1, 5), key_name: str = "index") -> list[dict]:
    return [
        {
            key_name: cell.get("index", idx),
            "token": cell.get("tok", ""),
            "prediction": cell.get("label", ""),
            "probability": cell.get("p", 0.0),
            "candidates": "  ".join(
                f"{name} {q:{prob_fmt}}" for name, q in (cell.get("top") or [])[top_slice]
            ),
        }
        for idx, cell in enumerate(cells or ())
    ]


class TaskSessionController:
    """Owns domain session state for a task page and drives its generic `RichStreamView`."""

    def __init__(self, app, page):
        self.app = app
        self.page = page
        self.has_model = False
        self.info_done = False
        self._analysis_defaulted = False
        self._switching_to = None
        self._last_backend_task = None
        self._altering_plugins: list[dict] = []
        self._edited_params: list[str] = []

    @property
    def task_type(self) -> str:
        return str(self.page.spec["page"].get("task_type") or "")

    @property
    def stream(self):
        return self.page.refs.get("stream")

    @property
    def inspector(self):
        return self.page.refs.get("inspector")

    def _notify_inspector_feed_done(self):
        insp = self.inspector
        if insp is not None and hasattr(insp, "on_feed_done"):
            insp.on_feed_done()

    def activated(self):
        self._switching_to = None
        stream = self.stream
        if self.task_type in _ANALYSIS_TASKS and not self._analysis_defaulted and stream is not None:
            self._analysis_defaulted = True
            stream.select_tab(int(stream.node.get("analysis_index", 2)))
        if self.has_model and self._last_backend_task and self._last_backend_task != self.task_type:
            self.assume_task({"loaded": True, "task": self._last_backend_task})

    def task_state(self, state: dict):
        stream = self.stream
        self.has_model = bool(state.get("loaded"))
        self._edited_params = list(state.get("edited_params") or [])
        if self.task_type in _ANALYSIS_TASKS and not self._analysis_defaulted and stream is not None:
            self._analysis_defaulted = True
            stream.select_tab(int(stream.node.get("analysis_index", 2)))
        if not self.has_model:
            self.page.set_subtitle("no model loaded")
            if stream is not None:
                stream.set_busy(False)
            self._altering_plugins = []
            self._update_banner()
            insp = self.inspector
            if insp is not None:
                if hasattr(insp, "set_plugins"):
                    insp.set_plugins([])
                if hasattr(insp, "sync_panels"):
                    insp.sync_panels()
            return
        self._last_backend_task = state.get("task")
        self.page.set_subtitle(
            f"{state.get('source')}   ·   active task: {state.get('task')}"
            + (f"   ·   sweep: {state['sweep']}" if state.get("sweep") else "")
            + (f"   ·   {state['sweeps']}-run sweep declared"
               if state.get("sweeps", 0) > 1 and not state.get("sweep") else "")
            + ("" if state.get("task") == self.task_type else f"   (switching to {self.task_type}…)")
        )
        if not self.info_done:
            self.info_done = True
            self.model_info()
        self._update_banner()
        self.check_plugins()
        self.assume_task(state)

    def assume_task(self, state: dict):
        if not self.task_type or not state.get("loaded", True):
            return
        if state.get("task") == self.task_type:
            self._switching_to = None
            if not self.page.data.get("fields"):
                self.page.fetch(["fields"])
            return
        if getattr(self.app, "pages", {}).get(getattr(self.app, "current", None)) is not self.page:
            return
        if self._switching_to == self.task_type:
            return
        self._switching_to = self.task_type

        def _done(res):
            self._switching_to = None
            if isinstance(res, tuple):
                self.app.toast(f"switch task to {self.task_type} failed: {res[1]}", error=True)
                return
            self._last_backend_task = self.task_type
            self.page.fetch(["state", "fields"])

        self.app.server.call("task.use", {"name": self.task_type}, _done)

    def _update_banner(self):
        stream = self.stream
        if stream is None:
            return
        parts = []
        if self._altering_plugins:
            kinds = ", ".join(sorted({str(r.get("kind")) for r in self._altering_plugins}))
            parts.append(f"{len(self._altering_plugins)} active plugin(s): {kinds}")
        if self._edited_params:
            preview = ", ".join(self._edited_params[:3])
            if len(self._edited_params) > 3:
                preview += f" (+{len(self._edited_params) - 3} more)"
            parts.append(f"{len(self._edited_params)} edited parameter(s): {preview}")
        stream.set_banner(f"⚠  {'; '.join(parts)}  |  model outputs may be modified" if parts else "")

    def check_plugins(self):
        if not self.has_model:
            return

        def _got(payload):
            rows = (payload or {}).get("plugins") or [] if not isinstance(payload, tuple) else []
            self._altering_plugins = [
                row for row in rows
                if row.get("origin", "runtime") == "runtime"
                and bool(row.get("active", True))
                and row.get("state", "active") == "active"
                and not str(row.get("kind", "")).startswith("activation_store")
                and row.get("kind") != "activation_cache"
            ]
            self._update_banner()
            insp = self.inspector
            if insp is not None:
                if hasattr(insp, "set_plugins"):
                    insp.set_plugins(rows)
                if hasattr(insp, "sync_panels"):
                    insp.sync_panels()

        self.app.server.call("plugin.list", None, _got)

    def model_info(self):
        console = self.page.refs.get("model_info")
        if console is None:
            return

        def _got(payload):
            if payload and not isinstance(payload, tuple):
                self.app.renderer.console_clear(console)
                self.app.renderer.console_put(console, payload.get("text", ""))

        self.app.server.call("task.info", None, _got)

    def stop(self):
        stream = self.stream
        if stream is None or not stream.busy:
            return
        self.app.server.call("task.stop", None, lambda _r: None)
        stream.arm_release_timeout(4000, "stopped")

    def on_token(self, data: dict):
        stream = self.stream
        if stream is None or not stream.busy:
            return
        if stream.live == self.app.server_var.get() and data.get("task", self.task_type) == self.task_type:
            stream.put(data.get("t", ""))

    def on_progress(self, event: dict):
        stream = self.stream
        if stream is None or not isinstance(event, dict):
            return
        if event.get("task") and self.task_type and event["task"] != self.task_type:
            return
        stream.update_progress(
            done=event.get("done", 0),
            total=event.get("total"),
            rows=event.get("rows", 0),
            percent=event.get("percent"),
            finished=bool(event.get("finished")),
        )

    def render_cells(self, cells: list[dict], payload: dict):
        stream = self.stream
        if stream is None:
            return
        task = self.task_type
        stream.render_spans(
            cells,
            lambda show_b: build_transcript_segments(cells, payload or {}, task_type=task, show_boundaries=show_b),
            on_click=self.cell_detail,
            on_menu=self.cell_menu,
        )

    def answer(self, payload):
        stream = self.stream
        if stream is None:
            return
        stream.release()
        if not payload or isinstance(payload, tuple):
            stream.stream_mark = None
            return
        summary = payload.get("summary")
        if isinstance(summary, dict) and summary:
            stream.replace_stream()
            if payload.get("rendered"):
                stream.put(payload["rendered"] + "\n", "meta")
            if payload.get("status"):
                stream.put(f"  {payload['status']}\n\n", "status")
            stream.show_summary(summary, title=f"{self.task_type} (live)")
            self._notify_inspector_feed_done()
            return
        cells = payload.get("cells")
        if payload.get("presentation") == "table":
            stream.replace_stream()
            if cells:
                stream.fill_table(_cells_to_rows(cells))
                stream.put(f"  {len(cells)} row(s) in the Table tab\n", "meta")
            elif payload.get("rendered"):
                stream.put(payload["rendered"] + "\n")
            if payload.get("status"):
                stream.put(f"  {payload['status']}\n\n", "status")
            self._notify_inspector_feed_done()
            return
        whole = (self.task_type == "evaluation" and payload.get("token_level") is False)
        clean = ((self.task_type == "generation" and payload.get("presentation") == "argmax") or whole) \
            and payload.get("rendered")
        if cells and not clean:
            stream.fill_table(_cells_to_rows(cells))
            self.render_cells(cells, payload)
        elif clean:
            stream.replace_stream()
            stream.put(payload["rendered"] + "\n")
            if cells:
                stream.fill_table(_cells_to_rows(cells))
        elif payload.get("rendered"):
            stream.replace_stream()
            stream.put(payload["rendered"] + "\n")
        if payload.get("reason") == "paused":
            stream.stream_mark = None
            if payload.get("status"):
                stream.put(f"\n  {payload['status']}\n", "meta")
            self._notify_inspector_feed_done()
            return
        if payload.get("reason") == "stopped":
            stream.stream_mark = None
        if payload.get("used_chat_template") and self.page.vars.get("show_prompt") \
                and self.page.vars["show_prompt"].get() and payload.get("chat_prompt"):
            stream.put("  [chat template] " + payload["chat_prompt"].replace("\n", "⏎") + "\n", "meta")
        if payload.get("status"):
            stream.put(f"  {payload['status']}\n\n", "status")
        if payload.get("reason") == "stopped":
            stream.put("  (stopped)\n", "meta")
        self._notify_inspector_feed_done()

    def run_summary(self, payload):
        stream = self.stream
        if stream is None:
            return
        stream.hide_progress()
        if not payload or isinstance(payload, tuple):
            return
        summary = payload.get("summary")
        if isinstance(summary, dict) and summary:
            stream.show_summary(summary, title=f"{self.task_type} run")
        stream.put((payload.get("text") or "(no summary)") + "\n\n", "status")
        self._notify_inspector_feed_done()

    def cell_detail(self, index: int):
        stream = self.stream
        if stream is None or index < 0 or index >= len(stream.cells):
            return
        cell = stream.cells[index]
        set_body, _top = stream.open_detail_dialog(
            f"{cell['tok']}   ->   {cell['label']}",
            f"«{cell['tok']}»",
            extra_actions=[("Top-k of every token", self.show_details)],
        )

        def _got(payload):
            if not payload or isinstance(payload, tuple):
                set_body("", payload or "no distribution stored")
                return
            data = payload.get("stats") or {}
            stats_text = "  ".join(f"{k}: {v}" for k, v in data.items())
            table = payload.get("distribution")
            if table and table.get("__table__"):
                table = dict(table, columns=list(table["columns"]) + [""],
                             rows=[dict(row, **{"": _prob_bar(row.get("prob"))}) for row in table["rows"]])
            set_body(stats_text, table)

        self.app.server.call("task.probs", {"index": cell.get("index", index), "top": 50}, _got)

    def show_details(self):
        title = f"{self.page.spec['page'].get('title', '')} - token detail"
        self.page.run([{"rpc": "task.details", "window": title}], {})

    def cell_menu(self, event, index: int):
        stream = self.stream
        if stream is None or index < 0 or index >= len(stream.cells):
            return
        cell = stream.cells[index]
        stream.open_popup_menu([
            {"label": f"Distribution of «{cell['tok']}»", "command": lambda i=index: self.cell_detail(i)},
            {"label": "Top-k of every token", "command": self.show_details},
            {"label": "Copy token", "command": lambda: self.app.copy(cell["tok"])},
            {"sep": True},
            {"label": "Keep more candidates…", "command": self.detail_knobs},
        ], getattr(event, "x_root", None), getattr(event, "y_root", None))

    def detail_knobs(self):
        stream = self.stream
        if stream is None:
            return
        items = [
            {
                "label": label,
                "command": lambda v=value: self.page.run([
                    {"rpc": "task.set", "params": {"path": "topk_present", "value": v},
                     "toast": f"topk_present = {v}", "refresh": ["fields"]}
                ]),
            }
            for label, value in (
                ("off - fastest", 0), ("top 5", 5), ("top 25", 25),
                ("every class / whole vocabulary", -1),
            )
        ]
        stream.open_popup_menu(items)


def _ctrl(app, page) -> TaskSessionController:
    ctrl = getattr(page, "_task_ctrl", None)
    if ctrl is None:
        ctrl = TaskSessionController(app, page)
        page._task_ctrl = ctrl
    return ctrl


def _stream(page):
    return page.refs.get("stream")


@handler("task_activated")
def task_activated(app, page, ctx):
    _ctrl(app, page).activated()


@handler("send")
def send(app, page, ctx):
    stream, box = _stream(page), page.refs.get("prompt")
    if stream is None or box is None:
        return
    getter = page.getters.get("prompt")
    text = str(getter() if getter else "").strip()
    if not text or stream.busy:
        return
    ctrl = _ctrl(app, page)
    paused_getter = page.getters.get("start_paused")
    start_paused = bool(paused_getter()) if paused_getter is not None else False
    task_type = ctrl.task_type
    record_prompt_history(text, task=task_type, model=getattr(app, "_model_source", "") or "")
    page.renderer.clear_value(box)
    stream.begin(text)
    if hasattr(app, "server_var"):
        stream.live = app.server_var.get()
    params = {"text": text}
    if start_paused and task_type == "generation":
        params["start_paused"] = True
        app.server.call("task.feed", params, ctrl.answer)
        app.status("generation started paused (step 0 — use Step +1 / Step +5 / Resume)")
        return
    if task_type == "masking":
        params["all_token_probs"] = stream.toggle_value("all_token_probs", False)
    app.server.call("task.feed", params, ctrl.answer)
    notify_live_visualizers(app, text=text)


@handler("task_step")
def task_step(app, page, ctx):
    stream, box = _stream(page), page.refs.get("prompt")
    ctrl = _ctrl(app, page)
    getter = page.getters.get("prompt")
    prompt = str(getter() if getter else "").strip() if box is not None else ""
    step_spec = (ctx or {}).get("step") or {}
    params = {"n_tokens": int(step_spec.get("n_tokens", 1))}
    if prompt:
        params["prompt"] = prompt
        record_prompt_history(prompt, task=ctrl.task_type, model=getattr(app, "_model_source", "") or "")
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
            stream.fill_table(_cells_to_rows(res["cells"]))
            if res.get("finished"):
                ctrl.render_cells(res["cells"], res)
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
    ctrl = _ctrl(app, page)
    if stream is not None:
        stream.begin_resume(run_tag=app.server_var.get())

    def _done(res):
        if stream is not None:
            stream.release()
        if isinstance(res, tuple):
            return app.toast(str(res[1]), error=True)
        if isinstance(res, dict):
            if not res.get("streamed"):
                chunk = res.get("new_text") if "new_text" in res else (res.get("text") or "")
                if chunk:
                    app.renderer.console_put(page.refs.get("transcript"), chunk)
            if stream is not None and res.get("cells"):
                stream.fill_table(_cells_to_rows(res["cells"]))
                if res.get("finished") and res.get("presentation") != "argmax":
                    ctrl.render_cells(res["cells"], res)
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
    if stream is not None:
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
    _ctrl(app, page).on_progress(ctx.get("event") or {})


@handler("stop")
def stop(app, page, ctx):
    _ctrl(app, page).stop()


@handler("stream_token")
def stream_token(app, page, ctx):
    _ctrl(app, page).on_token(ctx.get("event") or {})


@handler("task_state")
def task_state(app, page, ctx):
    _ctrl(app, page).task_state(ctx.get("event") or {})


@handler("state_answer")
def state_answer(app, page, ctx):
    stream = _stream(page)
    if stream is not None and isinstance(ctx.get("result"), dict):
        if getattr(app, "pages", {}).get(getattr(app, "current", None)) is page:
            stream.switched = False
        if hasattr(stream, "task_state"):
            stream.task_state(ctx["result"])
        else:
            _ctrl(app, page).task_state(ctx["result"])


@handler("run_task")
def run_task(app, page, ctx):
    stream = _stream(page)
    ctrl = _ctrl(app, page)
    if stream is not None:
        stream.start_progress("Running task…")
        app.renderer.console_put(page.refs.get("transcript"), "running the task over its dataset…\n", "meta")

    def _done(payload):
        if stream is not None:
            stream.hide_progress()
        if isinstance(payload, tuple):
            return app.toast(str(payload[1]), error=True)
        ctrl.run_summary(payload)

    app.server.call("task.run", None, _done)


@handler("sync")
def sync(app, page, ctx):
    _ctrl(app, page)._switching_to = None
    page.fetch(["state"])


@handler("apply_params")
def apply_params(app, page, ctx):
    fields = page.refs.get("param_fields")
    values = fields.values() if fields is not None else {}
    for name, value in values.items():
        app.server.call("task.set", {"path": name, "value": value})
    app.toast("task parameters applied")


@handler("model_info")
def model_info(app, page, ctx):
    _ctrl(app, page).model_info()


@handler("table_detail")
def table_detail(app, page, ctx):
    row = ctx.get("row") or {}
    if "index" in row:
        _ctrl(app, page).cell_detail(int(row["index"]))


@handler("export_tokens")
def export_tokens(app, page, ctx):
    stream = _stream(page)
    rows = _cells_to_rows(getattr(stream, "cells", []), prob_fmt=".4g", top_slice=slice(1, None), key_name="position")
    if not rows:
        return app.toast("no token detail to export", error=True)
    task = page.spec["page"].get("task_type", "task")
    path = page.renderer.export_ask("Export generated tokens", f"{task}-tokens.csv", exports.TABLE_FORMATS)
    if path:
        exports.write_rows(path, rows, title=f"{page.spec['page'].get('title')} token detail")
        app.toast(f"saved {path}")


@handler("run_dataset_submit")
def run_dataset_submit(app, page, ctx):
    answers = dict((ctx or {}).get("answers") or {})
    ctrl = _ctrl(app, page)
    task = ctrl.task_type
    path = (answers.get("input") or "").strip()
    if not path and task != "static_model_analysis":
        return app.toast("choose a dataset file or MDAT folder", error=True)
    params = {
        "input": path or None,
        "column": (answers.get("column") or "text").strip() or "text",
        "label": (answers.get("label") or "").strip() or None,
        "dataset": (answers.get("dataset") or "").strip() or None,
        "per_token_stats": bool(answers.get("per_token_stats", False)),
    }
    for key in ("limit", "batch_size"):
        if answers.get(key) not in (None, ""):
            params[key] = int(answers[key])
    stream = _stream(page)
    if stream is not None:
        stream.start_progress(f"Running {task} on dataset…")

    def _done(payload):
        if stream is not None:
            stream.hide_progress()
        if isinstance(payload, tuple):
            return app.toast(str(payload[1]), error=True)
        ctrl.run_summary(payload)

    app.server.call("task.run_dataset", params, _done)


@handler("refresh_model_tab")
def refresh_model_tab(app, page, ctx):
    ctrl = _ctrl(app, page)
    ctrl.model_info()
    ctrl.check_plugins()
    page.fetch(["mounted_plugins"])


@handler("chat_menu_provider")
def chat_menu_provider(app, page, ctx):
    populate = (ctx or {}).get("populate")
    node = (ctx or {}).get("node") or {}
    if not callable(populate):
        return

    def _change(payload):
        app.server.call(
            "task.chat", payload,
            lambda r: (r and not isinstance(r, tuple)) and app.toast("chat settings updated"),
        )

    def _prompt(kind):
        title = "System prompt" if kind == "system" else "Chat template"
        question = "System prompt:" if kind == "system" else "Template (on/off, or inline Jinja/.jinja path):"
        value = page.renderer.ask(app, title, question, page.view)
        if value is None:
            return
        method = "task.system" if kind == "system" else "task.template"
        app.server.call(
            method, {"text": value},
            lambda r: (r and not isinstance(r, tuple) and _stream(page) is not None
                       and _stream(page).put(str(r.get("text", "")) + "\n", "meta")),
        )

    def _got(state):
        if not state or isinstance(state, tuple):
            return
        if not bool(state.get("available")):
            populate({"enabled": False, "items": [{"label": "no chat template for this model", "disabled": True}]})
            return
        use = bool(state.get("use"))
        items = [
            {"label": f"{'✓ ' if use else '   '}Use chat template", "command": lambda: _change({"use": not use})},
            {"label": "System prompt…", "command": lambda: _prompt("system")},
            {"label": "Chat template…", "command": lambda: _prompt("template")},
            {"sep": True},
            {"kind": "check", "label": "Show templated prompt", "var": node.get("var", "show_prompt")},
        ]
        features = state.get("features") or []
        if features:
            items.append({"sep": True})
            options = dict(state.get("options") or {})
            for feature in features:
                items.append({
                    "kind": "check",
                    "label": f"Template: {feature}",
                    "checked": bool(options.get(feature, True)),
                    "command": lambda checked, f=feature, o=options: _change({"options": {**o, f: checked}}),
                })
        populate({"enabled": True, "items": items})

    app.server.call("task.chat", None, _got)
