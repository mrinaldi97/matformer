"""The page runtime: sources, actions, events and dialogs, independent of any toolkit.

A page is data. This module reads that data and moves it: it asks the backend for widgets, pulls
sources, runs steps, and repaints views. The backend only draws and reports events back.
"""
import copy
import json

from . import expr, exports
from .render import Var

PRIMARY = ["pick", "ask", "wizard", "dialog", "window_view", "confirm", "rpc", "cmd", "export", "export_text", "handler", "python", "clear",
           "select_tab", "tab_refresh", "nav", "set_server", "open", "copy", "copy_row", "set",
           "push", "pull", "move", "file", "call", "refresh", "toast"]

ACTIONS = {}
HANDLERS = {}


def handler(name):
    """Register a named imperative action. The spec says `handler = "send"`; each backend
    implements the name it can, so no module path leaks into the TOML."""
    def register(fn):
        HANDLERS[name] = fn
        return fn
    return register


def action(name):
    def register(fn):
        ACTIONS[name] = fn
        return fn
    return register


# ── local sources (this machine: no server involved) ─────────────────────────────────────────
def local_catalog(_page):
    from matformer.logging.run_db import Catalog
    return Catalog().all()


def local_registry(_page):
    from matformer.matformer_registry import registry
    return registry.get_registry_info(relative_filepath=True)


def registry_categories(_page):
    from matformer.matformer_registry import registry
    info = registry.get_registry_info(relative_filepath=True)
    return [{"category": name, "default": cat.get("default_variant"),
             "variants": len(cat.get("variants") or {})} for name, cat in sorted(info.items())]


def registry_detail(page):
    from matformer.matformer_registry import registry
    name = (page.row or {}).get("category")
    if not name:
        return []
    info = registry.get_registry_info(relative_filepath=True)
    rows = []
    for variant, node in sorted((info.get(name) or {}).get("variants", {}).items()):
        definition = node.get("definition") or {}
        rows.append({"variant": variant, "entry": f"definition · {definition.get('pkgname', '')}",
                     "detail": definition.get("filepath") or ""})
        for impl, spec in sorted((node.get("implementations") or {}).items(),
                                 key=lambda kv: -kv[1].get("priority", 0)):
            test = spec.get("test") or ""
            status = {"passed": "● ok", "failed": "● unavailable"}.get(test, test)
            rows.append({"variant": variant,
                         "entry": f"{impl}   ·   prio {spec.get('priority', 0)}"
                                  + (f"   ·   {status}" if status and status != "not tested" else ""),
                         "detail": (spec.get("filepath") or "")
                                   + (f"   requires: {', '.join(spec['requires'])}"
                                      if spec.get("requires") else "")
                                   + (f"   constraints: {spec['constraints']}"
                                      if spec.get("constraints") else "")})
    return rows


def local_servers(page):
    app = page.app
    specs_by_name = {s.get("name"): s for s in (getattr(app, "server_specs", None) or [])}
    current = getattr(app, "server_name", "")
    details = getattr(app, "_conn_details", {}) or {}
    rows = []
    for n, s in app.servers.items():
        spec = specs_by_name.get(n) or {}
        ssh = spec.get("ssh") or {}
        kind = "ssh" if ssh else ("local" if spec.get("local_instance") or n == "local" else "direct")
        target = f"{ssh['host']}:{ssh.get('remote_port', 8765)}" if ssh else (spec.get("url") or s.url)
        info = details.get(n) or {}
        if s.up:
            state = "● connected"
        elif not s.paused.is_set():
            stage = info.get("stage") or "connecting…"
            state = f"◐ {stage}"
        elif info.get("state") == "failed":
            err = (info.get("error") or "").splitlines()[0][:60]
            state = f"✗ failed: {err}" if err else "✗ failed"
        else:
            state = "○ disconnected"
        disp = app._display_server_name(n) if hasattr(app, "_display_server_name") else n
        rows.append({
            "active": "★" if n == current else "",
            "name": disp,
            "kind": kind,
            "target": target,
            "url": s.url if s.up else ("" if ssh else s.url),
            "state": state,
            "server": n,
        })
    return rows


def train_config_rows(page):
    from .train import config_rows
    return config_rows(page)


def train_override_rows(page):
    from .train import override_rows
    return override_rows(page)


def train_summary(page):
    from .train import summary
    return summary(page)


def store_banks(page):
    return [{"databank": name} for name in (page.data.get("banks") or [])]


def runs_rows(page):
    """The run table as the page shows it: tick glyph and focus/baseline marks on top of the row."""
    ticked = page.data.get("ticked") or set()
    focus, baseline = page.data.get("focus"), page.data.get("baseline")
    project = page.data.get("project")
    rows = []
    for row in page.data.get("runs") or []:
        if project not in (None, "", "all projects") and row.get("project") != project:
            continue
        rid = row.get("id")
        mark = ("★" if rid == focus else "") + ("◆" if rid == baseline else "")
        rows.append({**row,
                     "run": ("☑ " if rid in ticked else "☐ ") + str(row.get("run", "")),
                     "mark": mark})
    return rows


def runs_projects(page):
    rows = page.data.get("runs") or []
    return [{"project": p} for p in sorted({r.get("project") for r in rows if r.get("project")})]


def runs_metrics(page):
    keys = {key for (_run, key) in (page.data.get("series") or {})}
    return [{"metric": key} for key in sorted(keys)]


def runs_panels(page):
    return [{"index": index, "title": spec.get("title") or spec.get("metrics", "panel"),
             "kind": spec.get("kind", "line"), "visible": spec.get("visible", True)}
            for index, spec in enumerate(page.data.get("panels") or [])]


def _last(series, run, key):
    points = series.get((run, key))
    return points[-1][1] if points else None


def runs_wide(page):
    series = page.data.get("series") or {}
    meta = page.data.get("meta") or {}
    configs = page.data.get("configs") or {}
    focus, baseline = page.data.get("focus"), page.data.get("baseline")
    keys = sorted({key for (_run, key) in series})
    base = {key: _last(series, baseline, key) for key in keys} if baseline else {}
    columns = ["run", "project", "steps", "server", "started"] + [f"last {k}" for k in keys] \
        + ([f"Δ last {k}" for k in keys] if baseline else []) \
        + sorted({field for cfg in configs.values() for field in cfg})
    page.data["wide_columns_available"] = columns
    if not page.data.get("wide_columns"):
        page.data["wide_columns"] = columns[:8]
    rows = []
    for rid, run in meta.items():
        values = {"run": ("★ " if rid == focus else "") + str(run.get("run", "")),
                  "project": run.get("project", ""), "steps": run.get("steps") or 0,
                  "server": run.get("server", ""), "started": run.get("started", "")}
        for key in keys:
            value = _last(series, rid, key)
            if value is not None:
                values[f"last {key}"] = value
                if key in base:
                    values[f"Δ last {key}"] = round(value - base[key], 6)
        for field, value in (configs.get(rid) or {}).items():
            values[field] = value
        rows.append(values)
    return rows


def runs_marks(page):
    return f"focus: {page.data.get('focus') or '—'}   baseline: {page.data.get('baseline') or '—'}"


def local_server_summary(page):
    from .nav import local_server_summary as _summary
    return _summary(page)


def _server_version_rows(page):
    from .server import server_version_rows
    return server_version_rows(page)


def _prompts_saved_rows(page):
    from .prompts import saved_prompts_rows
    return saved_prompts_rows(page)


def _prompts_history_rows(page):
    from .prompts import history_prompts_rows
    return history_prompts_rows(page)


def _prompts_categories_rows(page):
    from .prompts import prompt_categories_rows
    return prompt_categories_rows(page)


LOCALS = {"catalog": local_catalog, "registry": local_registry, "servers": local_servers,
          "server_summary": local_server_summary,
          "server.version": _server_version_rows,
          "prompts.saved": _prompts_saved_rows,
          "prompts.history": _prompts_history_rows,
          "prompts.categories": _prompts_categories_rows,
          "registry.categories": registry_categories, "registry.detail": registry_detail,
          "train.configs": train_config_rows, "train.overrides": train_override_rows,
          "train.summary": train_summary,
          "store.banks": store_banks,
          "runs.rows": runs_rows, "runs.projects": runs_projects, "runs.metrics": runs_metrics,
          "runs.panels": runs_panels, "runs.wide": runs_wide, "runs.marks": runs_marks}


_DIALOG_METHODS = {
    "task.load", "train.start", "train.probe", "wizard.submit", "mdat.call", "mdat.start",
    "plugin.attach", "plugin.load", "steer.apply", "vectors.contrastive", "vectors.save",
    "vectors.export", "vectors.import", "config.save", "config.new", "param.edit",
    "param.project_out", "param.freeze_many", "collect.start", "collect.vectorize",
}


def _report_failure(app, server_name, method, error, *, dialog: bool = False):
    """One failed command: log the error, fetch the server's traceback, and show an error dialog
    for user-initiated critical actions so failures are never silently missed."""
    app.log("RPC", f"{method} failed: {error}")
    if hasattr(app, "record_error"):
        app.record_error(server_name, method, str(error))
    if method == "rpc.failures":
        return
    server = app.server_of(server_name) if server_name else app.server
    show_dialog = dialog or method in _DIALOG_METHODS

    def got(payload):
        text = payload.get("text") if isinstance(payload, dict) else None
        if text:
            app.log("TRACEBACK", f"{method}\n{text}")
        if show_dialog and hasattr(app, "renderer") and hasattr(app.renderer, "show_error"):
            app.renderer.show_error(app, f"{method} failed", str(error), detail=text)

    try:
        server.call("rpc.failures", {"index": 0}, got)
    except Exception:
        if show_dialog and hasattr(app, "renderer") and hasattr(app.renderer, "show_error"):
            app.renderer.show_error(app, f"{method} failed", str(error))


def _handle_rpc_answer(host, method, payload, step, ctx, server=None):
    error = payload[1] if isinstance(payload, tuple) else None
    server_name = server or host.app.server_name
    host.app.end_request(server_name, method, error)
    if error:
        _report_failure(host.app, server_name, method, error,
                        dialog=(method in _DIALOG_METHODS or bool(step.get("error_dialog"))))
    else:
        host.app.log("RPC", f"{method} ok")
    if step.get("on_answer"):
        fn = HANDLERS.get(step["on_answer"])
        if fn:
            fn(host.app, host, {**ctx, "result": payload, "method": method})
        if not step.get("then"):
            return
    if step.get("into"):
        view = host.refs.get(step["into"])
        if view is not None:
            if isinstance(payload, tuple) and not step.get("on_error"):
                line = _answer_line(step, method, payload, ctx)
            elif isinstance(payload, tuple):
                line = expr.resolve(step["on_error"], {**ctx, "result": payload[1]})
            else:
                line = _answer_line(step, method, payload, ctx)
            if step.get("replace"):
                host.renderer.console_clear(view)
            host.renderer.console_put(view, line + "\n",
                                      "err" if isinstance(payload, tuple) else step.get("tag"))
    if step.get("as") and not isinstance(payload, tuple) and hasattr(host, "got"):
        host.got(step["as"], payload)
    if step.get("window") and not isinstance(payload, tuple):
        shown = payload
        if step.get("at") and isinstance(payload, dict):
            shown = payload.get(step["at"])
        host.renderer.result_window(host.app,
                                    expr.resolve(step["window"], {**ctx, "result": payload}),
                                    shown)
    if step.get("on_answer") and not isinstance(payload, tuple):
        fn = HANDLERS.get(step["on_answer"])
        if fn is not None:
            fn(host.app, host, {**ctx, "result": payload})
    host.after_steps(payload, step, ctx)


class DeclarativePage:
    """A page built from a spec. Its whole surface is sources, views, actions and events."""

    def __init__(self, app, renderer, parent, spec):
        self.app, self.renderer, self.spec = app, renderer, spec
        self.page_id = spec["page"]["id"]
        self.view = renderer.make_page(self, parent, spec["page"])
        self.data, self.refs, self.getters, self.vars = {}, {}, {}, {}
        self.row, self.row_index, self.enablers = {}, 0, []
        self.rows_by_table = {}
        self._timer = None
        self._want_row = None
        self._build_actions()
        for name, value in (spec["page"].get("var") or {}).items():
            self.vars[name] = Var(value)
        self.build(self.view.body, spec["view"])
        self._wire()
        if spec["page"].get("open_dialog"):
            self.renderer.schedule(self.view, 80,
                                   lambda: self.run_steps([spec["page"]["open_dialog"]], {}))

    # ── construction ───────────────────────────────────────────────────────────
    def build(self, parent, nodes):
        return self.renderer.build(self, parent, nodes)

    def _build_actions(self):
        nodes = []
        for item in self.spec["page"].get("actions", []):
            node = dict(item)
            node.setdefault("layout", {"side": "left", "pad": [3, 0]})
            nodes.append(node)
        self.build(self.view.actions, nodes)

    def click_context(self, node):
        view = self.refs.get(node.get("from_table") or getattr(self, "table_of", None))
        return view.row_context() if hasattr(view, "row_context") else {"row": {}}

    def remember(self, table_id, row):
        self.rows_by_table[table_id] = row or {}
        self.row, self.row_index = row or {}, 0
        for widget, spec, source in self.enablers:
            ctx = self.context({"row": self.rows_by_table.get(source or getattr(self, "table_of", None), {})})
            self.renderer.set_enabled(widget, bool(expr.resolve(spec, ctx)))

    def fetch_and_paint(self, names):
        self.fetch(names if isinstance(names, list) else [names])

    def context(self, extra=None):
        ctx = {"data": self.data, "var": {k: v.get() for k, v in self.vars.items()},
               "value": {name: getter() for name, getter in self.getters.items()},
               "count": {name: len(expr.rows_of(payload)) for name, payload in self.data.items()},
               "row": self.row, "index": self.row_index,
               "server": self.app.server_name, "app": self.app,
               "page_title": self.spec["page"].get("title", ""),
               "task": self.spec["page"].get("task_type", "")}
        if extra:
            ctx.update(extra)
        return ctx

    def selected(self, row=None):
        self.row = row or {}
        self.row_index = self.rows_of_table().index(row) if row in self.rows_of_table() else 0
        for widget, spec, _source in self.enablers:
            self.renderer.set_enabled(widget, bool(expr.resolve(spec, self.context())))

    def rows_of_table(self):
        view = self.refs.get(getattr(self, "table_of", None))
        return getattr(view, "rows", []) if view is not None else []

    def ref(self, node):
        return self.refs.get(node) if isinstance(node, str) else node

    # ── dataflow ──────────────────────────────────────────────────────────────
    def fetch(self, names=None, extra=None):
        wanted = names or list(self.spec["source"])
        for name in wanted:
            source = self.spec["source"].get(name)
            if not source or (names is None and source.get("after")):
                continue
            self.fetch_one(name, source, extra)

    def fetch_one(self, name, source, extra=None):
        context = self.context(extra)
        if source.get("when_model") and not getattr(self.app, "_model_loaded", False):
            if source.get("keep_on_skip"):
                return
            return self.got(name, [])
        if not expr.test(source.get("when"), context):
            if source.get("keep_on_skip"):
                return
            return self.got(name, [])
        if "local" in source:
            fn = LOCALS.get(source["local"])
            if fn:
                self.got(name, fn(self))
        elif "var" in source:
            self.got(name, context["var"].get(source["var"]))
        elif "rpc" in source or "cmd" in source:
            if expr.resolve(source["every_server"], context) if source.get("every_server") else False:
                return self.fetch_all_servers(name, source, context)
            method, params = expr.transport(source, context, expr.via_of(self))
            server = self._server_for(source, context)
            if server is None:
                return
            if source.get("loading"):
                self.show_loading(name, source["loading"])
            server.call(method, params, lambda payload, n=name: self.got(n, payload))

    def _server_for(self, source, context):
        if source.get("server"):
            name = expr.resolve(source["server"], context)
            return self.app.servers.get(name) or self.app.server
        return self.app.server

    def fetch_all_servers(self, name, source, context):
        self._set_hint(source, expr.resolve(source.get("reading", ""), context))
        collected = []
        for server_name, server in self.app.servers.items():
            if not server.up:
                continue
            method, params = expr.transport(source, context, expr.via_of(self))
            server.call(method, params,
                        lambda payload, n=name, s=server_name:
                        self.merge(n, source, payload, s, collected))

    def merge(self, name, source, payload, server_name, collected):
        column = source.get("server_col", "server")
        if payload and not isinstance(payload, tuple):
            for row in expr.rows_of(payload):
                collected.append({**row, column: row.get(column) or server_name})
        self.got(name, list(collected))

    def _set_hint(self, source, text):
        target = source.get("hint")
        if target and target in self.refs:
            self.renderer.set_text(self.refs[target], text)

    def show_loading(self, name, text):
        for view in self.refs.values():
            if getattr(view, "node", {}).get("source") == name:
                self.renderer.loading(view, text)

    def got(self, name, payload):
        if isinstance(payload, tuple):
            msg = str(payload[1] if len(payload) > 1 else "")
            if "no model loaded" in msg.lower():
                self.data[name] = []
                self.paint(name)
                return
            self.app.toast(f"{name}: {msg}", error=True)
            return
        at = self.spec["source"].get(name, {}).get("at")
        if at and isinstance(payload, dict):
            payload = payload.get(at)
        self.data[name] = payload
        self.paint(name)
        hook = self.spec["source"].get(name, {}).get("on_answer")
        if hook:
            if isinstance(hook, list):
                self.run(hook, {"result": payload, "source": name})
            else:
                fn = HANDLERS.get(hook)
                if fn:
                    fn(self.app, self, {"result": payload, "source": name})
        template = self.spec["source"].get(name, {}).get("subtitle")
        if template:
            self.view.set_subtitle(expr.resolve(template, self.context()))
        for follower, source in self.spec["source"].items():
            if source.get("after") == name:
                self.fetch_one(follower, source)

    def rpc_answer(self, method, payload, step, ctx, server=None):
        _handle_rpc_answer(self, method, payload, step, ctx, server=server)

    def paint(self, name=None):
        for view_id, view in list(self.refs.items()):
            node = getattr(view, "node", None)
            if node is None or not hasattr(view, "refresh"):
                continue
            bound_to = node.get("source") or node.get("fields_source") or node.get("values_source")
            if name is None or bound_to == name:
                view.refresh()
        template = self.spec["page"].get("subtitle_of")
        if template and (name is None or name in str(template)):
            self.view.set_subtitle(expr.resolve(template, self.context()))

    # ── actions ───────────────────────────────────────────────────────────────
    def run(self, steps, extra=None):
        if not steps:
            return
        self.run_steps(steps if isinstance(steps, list) else [steps], extra or {})

    def run_steps(self, steps, extra):
        for step in steps:
            self.run_one(step, extra)

    def run_one(self, step, extra):
        if not step:
            return
        ctx = self.context(extra)
        if not expr.test(step.get("when"), ctx):
            return
        for verb in PRIMARY:
            if verb in step and verb in ACTIONS:
                ACTIONS[verb](self, step, ctx)
                return
        self.app.log("DSL", f"unknown action in {self.page_id}: {step}")

    def after_steps(self, payload, node, extra):
        if isinstance(payload, tuple):
            return self.app.toast(str(payload[1]), error=True)
        if node.get("toast"):
            self.app.toast(str(payload) if not isinstance(payload, dict) else
                           expr.message(payload) or "done")
        self.fetch(node.get("refresh") or None)

    # ── lifecycle ─────────────────────────────────────────────────────────────
    def _wire(self):
        on = self.spec["on"]
        self.on_open = on.get("open")
        self.on_server = on.get("server")
        self.events = on.get("event") or {}
        self.watches = on.get("watch") or {}

    def _forward(self, name, *args):
        """A backend component that owns part of the page (a plotting workspace, a browser) gets the
        lifecycle events it would have had as a hand-written page."""
        found = False
        for view in self.refs.values():
            fn = getattr(view, name, None)
            if callable(fn):
                fn(*args)
                found = True
        return found

    def __getattr__(self, name):
        """Unknown verbs (catalog_reload, focus_run, ...) are answered by a backend component if it
        has them. Keeps the shell talking to one page object."""
        if name.startswith("_"):
            raise AttributeError(name)
        for view in self.__dict__.get("refs", {}).values():
            fn = getattr(view, name, None)
            if callable(fn):
                return fn
        raise AttributeError(name)

    def activated(self):
        if self.__dict__.get("_stale_server"):
            self._stale_server = False
            return self.server_changed()
        self.fetch(self.spec["page"].get("on_open"))
        self.run(self.on_open, {})
        self._arm_poll()
        self._forward("activated")

    def mark_server_stale(self):
        """The server changed while this page was hidden: reload lazily when it is shown."""
        self._stale_server = True
        self.data.pop("_server", None)
        if self._timer:
            self.renderer.cancel(self.view, self._timer)
            self._timer = None

    def server_changed(self):
        self.data.pop("_server", None)
        self.fetch(self.spec["page"].get("on_open"))
        self.run(self.on_server or self.on_open, {})
        self._arm_poll()
        self._forward("server_changed")

    def on_event(self, server, name, data):
        rule = self.events.get(name) if isinstance(self.events, dict) else None
        steps = rule
        if isinstance(rule, dict):
            watch = rule.get("upsert")
            if watch:
                view = self.refs.get(watch.get("into"))
                if hasattr(view, "upsert"):
                    view.upsert(data, watch, server)
            steps = rule.get("do")
        if steps:
            self.run(steps, {"event": data, "event_server": server})
        self._forward("on_event", server, name, data)

    def _arm_poll(self):
        every = self.spec["page"].get("poll")
        if self._timer:
            self.renderer.cancel(self.view, self._timer)
            self._timer = None
        if every:
            self._timer = self.renderer.schedule(self.view, int(every * 1000), self._tick)

    def _tick(self):
        if not self.renderer.alive(self.view):
            return
        self.fetch(self.spec["page"].get("poll_sources") or None)
        self._timer = self.renderer.schedule(
            self.view, int(self.spec["page"].get("poll", 1) * 1000), self._tick)

    def focus_job(self, job_id, server=None):
        if not self._forward("focus_job", job_id, server):
            self.focus_row(job_id, "id")

    def focus_run(self, run_id):
        if not self._forward("focus_run", run_id):
            self.focus_row(run_id, "id")

    def show_failures(self):
        self.fetch(["failures"])

    def refresh(self):
        self.fetch()

    def run_action(self, name, extra=None):
        action = self.spec.get("action", {}).get(name)
        if action is None:
            return False
        self.run(action.get("do", []), extra)
        return True

    def task_action(self, name):
        if self.run_action(name):
            return True
        for widget in self.refs.values():
            method = getattr(widget, name, None)
            if callable(method):
                return method()
        return None

    def set_value(self, view_id, text):
        view = self.refs.get(view_id)
        if view is not None:
            self.renderer.set_value(view, text)

    def set_subtitle(self, text):
        self.view.set_subtitle(text)

    def set_server(self, name):
        self.renderer.set_page_server(self.view, name)
        self._forward("set_server", name)

    def focus_row(self, value, column=None):
        self._want_row = (column, value)
        self.fetch()
        self._select_pending()

    def _select_pending(self):
        if not self._want_row:
            return
        column, value = self._want_row
        for view in self.refs.values():
            if hasattr(view, "select_row") and view.select_row(column or "id", value):
                self._want_row = None
                return


# ── actions ──────────────────────────────────────────────────────────────────────────────────
def _answer_line(step, method, payload, context):
    if isinstance(payload, tuple):
        return f"{method}  {payload[1]}"
    if step.get("each"):
        return _each_line(step["each"], payload, context)
    if step.get("line"):
        return expr.resolve(step["line"], {**context, "result": payload})
    if isinstance(payload, (dict, list)):
        return f"{method}  {json.dumps(payload, default=str)[: step.get('limit', 4000)]}"
    return f"{method}  {payload}"


def _each_line(spec, payload, context):
    rows = expr.rows_of(payload)
    if not rows:
        return expr.resolve(spec.get("empty", "nothing to report"),
                            {**context, "result": payload}) + "\n"
    item = spec["item"]
    lines = []
    for row in rows:
        inner = {**context, "row": row, "result": payload, "data": row}
        lines.append(expr._substitute(item, inner))
    return spec.get("join", "\n").join(lines) + "\n"


@action("rpc")
def _a_rpc(page, step, ctx):
    method, params = expr.transport(step, ctx, expr.via_of(page))
    method = expr.resolve(method, ctx) if isinstance(method, str) else method
    if not method:
        return page.app.log("DSL", f"rpc step with no method: {step}")
    server = page.app.server
    if step.get("server"):
        server = page.app.server_of(expr.resolve(step["server"], ctx)) or server
    brief = json.dumps(params, default=str)[:300] if params else ""
    if not server.up:
        note = f"{server.name} is disconnected; {method} was not sent"
        page.app.log("RPC", note)
        return page.app.toast(note, error=True)
    page.app.begin_request(server.name, method)
    if brief:
        page.app.log("RPC", f"{server.name} {method} {brief}")
    server.call(method, params,
                lambda payload: page.rpc_answer(method, payload, step, ctx, server.name))


ACTIONS["cmd"] = _a_rpc


@action("call")
def _a_call(page, step, ctx):
    target = page.app if step["call"].startswith("do_") or hasattr(page.app, step["call"]) else page
    name = step["call"]
    fn = getattr(target, name, None) or getattr(page.app, name, None)
    if fn is None:
        return page.app.log("DSL", f"no such action target: {name}")
    args = expr.resolve(step.get("args", []), ctx)
    fn(*args) if isinstance(args, list) else fn(**args)


@action("nav")
def _a_nav(page, step, ctx):
    page.app.select_page(expr.resolve(step["nav"], ctx))


@action("set_server")
def _a_set_server(page, step, ctx):
    name = expr.resolve(step["set_server"], ctx)
    if name in page.app.servers:
        page.app.set_server_name(name)


@action("clear")
def _a_clear(page, step, ctx):
    view = page.refs.get(step["clear"])
    if view is not None:
        page.renderer.console_clear(view)
        if step.get("value"):
            page.renderer.console_put(view, expr.resolve(step["value"], ctx), step.get("tag"))


@action("copy")
def _a_copy(page, step, ctx):
    page.app.copy(expr.resolve(step["copy"], ctx))


@action("copy_row")
def _a_copy_row(page, step, ctx):
    row = ctx.get("row") or {}
    page.app.copy("\n".join(f"{key}: {value}" for key, value in row.items()))


@action("toast")
def _a_toast(page, step, ctx):
    page.app.toast(expr.resolve(step["toast"], ctx), error=bool(step.get("error")))


@action("refresh")
def _a_refresh(page, step, ctx):
    page.fetch(step["refresh"] if isinstance(step["refresh"], list) else None)


@action("step")
def _a_step(page, step, ctx):
    """Move a numeric datum by a delta, clamped at zero. Pagers are the reason: `next page` is a
    page-size step, not a Python expression."""
    for key, delta in step["step"].items():
        try:
            delta = int(float(expr.resolve(delta, ctx)))
        except (TypeError, ValueError):
            delta = 0
        try:
            current = int(page.data.get(key) or 0)
        except (TypeError, ValueError):
            current = 0
        page.data[key] = max(0, current + delta)
    page.paint()


@action("set")
def _a_set(page, step, ctx):
    for key, value in step["set"].items():
        got = expr.resolve(value, ctx)
        if key in page.vars:
            page.vars[key].set(got)
        page.data[key] = got
    page.paint()


def _list_of(page, name):
    page.data.setdefault(name, [])
    return page.data[name]


@action("push")
def _a_push(page, step, ctx):
    """Append a value to a page list. `unique` skips a value already there: configs, panels and
    saved views all need the same small operation."""
    spec = step["push"]
    items = _list_of(page, spec["into"])
    value = expr.resolve(spec.get("value"), ctx)
    if value in (None, ""):
        return
    if spec.get("unique") and value in items:
        return
    items.append(value)
    page.paint()


@action("pull")
def _a_pull(page, step, ctx):
    """Remove a value from a page list; `all = true` empties it."""
    spec = step["pull"]
    items = _list_of(page, spec["from"])
    if spec.get("all"):
        items.clear()
        return page.paint()
    value = expr.resolve(spec.get("value"), ctx)
    while value in items:
        items.remove(value)
    page.paint()


@action("move")
def _a_move(page, step, ctx):
    """Reorder a page list by one place, clamped at the ends."""
    spec = step["move"]
    items = _list_of(page, spec["from"])
    value = expr.resolve(spec.get("value"), ctx)
    if value not in items:
        return
    index = items.index(value)
    target = index + int(expr.resolve(spec.get("delta", 0), ctx) or 0)
    if 0 <= target < len(items):
        items[index], items[target] = items[target], items[index]
    page.paint()


@action("open")
def _a_open(page, step, ctx):
    kind, path = step["open"], expr.resolve(step.get("path", "{row.item}"), ctx)
    if not path or not expr.test(step.get("when"), ctx):
        return
    target = {"model": page.app.open_model, "config": page.app.open_config,
              "dataset": page.app.open_dataset, "run": page.app.show_run,
              "file": page.app.open_file}.get(kind)
    if target is None and kind == "job":
        target = page.app._open_job
    if target:
        target(path)


@action("pick")
def _a_pick(page, step, ctx):
    spec = step["pick"] if isinstance(step["pick"], dict) else {"title": step["pick"]}
    chosen = page.renderer.pick(page.app, page.view, spec.get("root", ""),
                                tuple(spec.get("exts") or ()), None,
                                expr.resolve(spec.get("title", "Browse files on the server"), ctx))
    page.data[spec.get("into", "picked")] = \
        (chosen or "").strip() if isinstance(chosen, str) else chosen


@action("ask")
def _a_ask(page, step, ctx):
    spec = step["ask"] if isinstance(step["ask"], dict) else {"question": step["ask"]}
    answer = page.renderer.ask(page.app, expr.resolve(spec.get("title", "Input"), ctx),
                               expr.resolve(spec.get("question", ""), ctx), page.view)
    page.data[spec.get("into", "answer")] = (answer or "").strip() if answer else None


@action("tab_refresh")
def _a_tab_refresh(page, step, ctx):
    tab = getattr(page, "active_tab", None) or {}
    if tab.get("fetch"):
        page.fetch(tab["fetch"])


@action("select_tab")
def _a_select_tab(page, step, ctx):
    spec = step["select_tab"]
    view = page.refs.get(spec if isinstance(spec, str) else spec.get("view"))
    if view is None:
        return
    index = spec.get("index", "end") if isinstance(spec, dict) else "end"
    page.renderer.select_tab(view, index)


@action("dialog")
def _a_dialog(page, step, ctx):
    spec = step["dialog"]
    if isinstance(spec, str):
        spec = getattr(page, "spec", {}).get("dialog", {}).get(spec)
        if spec is None:
            return page.app.log("DSL", f"no dialog named '{step['dialog']}'")
    page.renderer.open_dialog(page.app, spec, {**ctx, "_page": page})


@action("wizard")
def _a_wizard(page, step, ctx):
    """Open a wizard by id. What a wizard asks, validates and submits is the server's; a frontend
    only draws the steps, so adding one is a definition, not a page."""
    spec = step["wizard"] if isinstance(step["wizard"], dict) else {"id": step["wizard"]}
    wizard_id = expr.resolve(spec.get("id"), ctx)
    if not wizard_id or (isinstance(wizard_id, str) and ("{" in wizard_id or not wizard_id.strip())):
        return
    initial = expr.resolve(spec.get("initial") or {}, ctx)
    page.renderer.open_wizard(page.app, wizard_id, initial or None)


@handler("open_job_target")
def open_job_target(app, page, ctx):
    """Double-clicking a job opens Runs only when it has an associated run/plot; otherwise
    opens its output store or inspects job details."""
    row = (ctx or {}).get("row") or getattr(page, "row", None) or {}
    jid = row.get("id")
    if not jid:
        return
    kind = str(row.get("kind") or "").lower()
    if kind in ("train", "training") or row.get("has_run"):
        app.show_run(jid)
        return
    out_store = row.get("output_store") or row.get("store")
    if out_store and kind in ("collect", "vectorize"):
        target = "steering" if kind == "vectorize" else "activations"
        app.select_page(target)
        return
    server = app.server_of(row.get("server")) if hasattr(app, "server_of") else app.server
    if server and server.up:
        server.call("jobs.get", {"id": jid},
                    lambda res: not isinstance(res, tuple) and app.renderer.result_window(app, f"Job — {jid}", res))


def _export(page, step, ctx, rows=None, text=None):
    formats = exports.TABLE_FORMATS if rows is not None else exports.TEXT_FORMATS
    default = "export.csv" if rows is not None else "export.txt"
    path = page.renderer.export_ask(expr.resolve(step.get("title", "Export"), ctx),
                                    expr.resolve(step.get("filename", default), ctx), formats)
    if not path:
        return
    if rows is not None:
        columns = step.get("columns") or (list(rows[0]) if rows else [])
        exports.write_rows(path, rows, columns,
                           expr.resolve(step.get("heading", "Matformer export"), ctx))
    else:
        exports.write_text(path, text, expr.resolve(step.get("heading", "Matformer export"), ctx))
    page.app.toast(f"saved {path}")


@action("export")
def _a_export(page, step, ctx):
    view = page.refs.get(step.get("from"))
    _export(page, step, ctx,
            rows=getattr(view, "rows", None) or expr.resolve(step.get("rows"), ctx) or [])


@action("export_text")
def _a_export_text(page, step, ctx):
    view = page.refs.get(step.get("from"))
    _export(page, step, ctx, text=page.renderer.console_text(view))


@action("window_view")
def _a_window_view(page, step, ctx):
    page.renderer.open_window(page.app, page, step["window_view"], ctx)


@action("confirm")
def _a_confirm(page, step, ctx):
    if page.renderer.confirm(page.app, expr.resolve(step["confirm"], ctx), page.view):
        page.run(step.get("do", []), ctx)


@action("handler")
def _a_handler(page, step, ctx):
    fn = HANDLERS.get(step["handler"])
    if fn is None:
        return page.app.log("DSL", f"no handler named '{step['handler']}'")
    fn(page.app, page, {**ctx, "step": step})


@action("python")
def _a_python(page, step, ctx):
    """The escape hatch, on purpose: import "module:function" and call it with (app, page, ctx).
    The step itself is in ctx["step"] so a hook can read its own parameters."""
    import importlib
    module_name, _, attribute = step["python"].rpartition(":")
    target = getattr(importlib.import_module(module_name), attribute)
    target(page.app, page, {**ctx, "step": step})


class PageHost:
    """Runs page actions from a dialog, which has no page of its own."""

    def __init__(self, app, spec, window, page=None):
        self.app, self.spec, self.window = app, spec, window
        self.renderer = app.renderer
        self.page = page
        self.data = page.data if page is not None else {}
        self.vars = page.vars if page is not None else {}
        self.refs = page.refs if page is not None else {}
        self.getters = page.getters if page is not None else {}
        self.page_id = page.page_id if page is not None else "dialog"

    def value(self, name, default=None):
        if self.page is not None and hasattr(self.page, "value"):
            return self.page.value(name, default)
        return default

    def set_value(self, name, value):
        if self.page is not None and hasattr(self.page, "set_value"):
            return self.page.set_value(name, value)

    def rpc_answer(self, method, payload, step, ctx, server=None):
        _handle_rpc_answer(self, method, payload, step, ctx, server=server)

    def context(self, extra=None):
        ctx = {"data": self.data, "var": {}, "value": {}, "row": {},
               "count": {name: len(expr.rows_of(payload)) for name, payload in self.data.items()},
               "spec": self.spec, "server": self.app.server_name}
        if extra:
            ctx.update(extra)
        return ctx

    def run(self, steps, extra=None):
        self.run_steps(steps if isinstance(steps, list) else [steps], extra or {})

    def run_steps(self, steps, extra):
        for step in steps:
            self.run_one(step, extra)

    def run_one(self, step, extra):
        ctx = self.context(extra)
        if not expr.test(step.get("when"), ctx):
            return
        for verb in PRIMARY:
            if verb in step and verb in ACTIONS:
                ACTIONS[verb](self, step, ctx)
                return
        self.app.log("DSL", f"unknown dialog action: {step}")

    def after_steps(self, payload, node, extra):
        if isinstance(payload, tuple):
            return self.app.toast(str(payload[1]), error=True)
        if node.get("toast"):
            self.app.toast(expr.message(payload) if isinstance(payload, dict) else str(payload))
        if node.get("refresh") and self.page is not None:
            self.page.fetch(node["refresh"] if isinstance(node["refresh"], list) else None)

    def fetch(self, names=None, extra=None):
        if self.page is not None:
            self.page.fetch(names, extra)

    def paint(self, name=None):
        if self.page is not None:
            self.page.paint(name)


class AppHost:
    """Runs declarative steps for a surface that is not a page: the menu bar, the toolbar, the
    dock. Same verbs, same templates, same handlers as a page."""

    def __init__(self, app):
        self.app, self.renderer = app, app.renderer
        self.data, self.vars, self.getters = {}, {}, {}
        self.refs = {"log": getattr(app, "log_console", None)}
        self.row, self.row_index = {}, 0
        self.page_id = "shell"

    def rpc_answer(self, method, payload, step, ctx, server=None):
        _handle_rpc_answer(self, method, payload, step, ctx, server=server)

    def context(self, extra=None):
        ctx = {"data": self.data, "var": {}, "value": {}, "row": {},
               "count": {name: len(expr.rows_of(payload)) for name, payload in self.data.items()},
               "server": self.app.server_name, "app": self.app}
        if extra:
            ctx.update(extra)
        return ctx

    def run(self, steps, extra=None):
        self.run_steps(steps if isinstance(steps, list) else [steps], extra or {})

    def run_steps(self, steps, extra):
        for step in steps:
            self.run_one(step, extra)

    def run_one(self, step, extra):
        ctx = self.context(extra)
        if not expr.test(step.get("when"), ctx):
            return
        for verb in PRIMARY:
            if verb in step and verb in ACTIONS:
                ACTIONS[verb](self, step, ctx)
                return
        self.app.log("DSL", f"unknown shell action: {step}")

    def after_steps(self, payload, node, extra):
        if isinstance(payload, tuple):
            return self.app.toast(str(payload[1]), error=True)
        if node.get("toast"):
            self.app.toast(expr.message(payload) if isinstance(payload, dict) else str(payload))

    def fetch(self, names=None, extra=None):
        pass

    def paint(self, _name=None):
        pass


def _target_server(app, ctx):
    name = (ctx.get("row") or {}).get("server") or ctx.get("event_server")
    return app.servers.get(name) or app.server


@handler("connect_server")
def connect_server(app, page, ctx):
    srv = _target_server(app, ctx)
    if hasattr(app, "do_connect"):
        app.do_connect(srv.name)
    else:
        srv.connect()
        app.toast(f"{srv.name}: dialing")


@handler("disconnect_server")
def disconnect_server(app, page, ctx):
    srv = _target_server(app, ctx)
    if hasattr(app, "do_disconnect"):
        app.do_disconnect(srv.name)
    else:
        srv.disconnect()
        app.toast(f"{srv.name}: disconnected")


@handler("reconnect_server")
def reconnect_server(app, page, ctx):
    srv = _target_server(app, ctx)
    if hasattr(app, "do_disconnect") and hasattr(app, "do_connect"):
        app.do_disconnect(srv.name)
        app.do_connect(srv.name)
    else:
        srv.disconnect()
        srv.connect()


@handler("force_kill_row_server")
def force_kill_row_server(app, page, ctx):
    srv = _target_server(app, ctx)
    if hasattr(app, "do_force_kill_server"):
        app.do_force_kill_server(srv.name)
    elif hasattr(app, "do_stop_server"):
        app.do_stop_server(srv.name, force=True)


@handler("toggle_server")
def toggle_server(app, page, ctx):
    srv = _target_server(app, ctx)
    (disconnect_server if srv.up else connect_server)(app, page, ctx)
    if hasattr(app, "after"):
        app.after(400, lambda: page.fetch(["servers"]))


@handler("make_current")
def make_current(app, page, ctx):
    srv = _target_server(app, ctx)
    if hasattr(app, "set_server_name"):
        app.set_server_name(srv.name)
    else:
        app.server_var.set(srv.name)
        app._server_changed()


@handler("toggle_record")
def toggle_record(app, page, ctx):
    app.traffic.set(bool(ctx.get("checked")))


@handler("forget_run")
def forget_run(app, page, ctx):
    from matformer.logging.run_db import Catalog
    row = ctx.get("row") or {}
    Catalog().forget(row.get("server"), row.get("id"))
    page.fetch(["catalog"])
    runs = app.pages.get("runs")
    if runs is not None and hasattr(runs, "catalog_reload"):
        runs.catalog_reload()


from . import runs as _runs  # noqa: E402,F401  (registers the shared run verbs)
from . import train as _train  # noqa: E402,F401  (registers the training verbs)
from . import schema as _schema  # noqa: E402,F401  (registers the method-dialog verbs)
from . import store as _store  # noqa: E402,F401  (registers the store and vector verbs)
from . import config as _config  # noqa: E402,F401  (registers the config-editor verbs)
from . import task as _task  # noqa: E402,F401  (registers the task verbs)
from . import files as _files  # noqa: E402,F401  (registers the file verbs)
from . import wizard as _wizard  # noqa: E402,F401  (registers the wizard verbs)
from . import store_manager as _store_manager  # noqa: E402,F401  (registers the store-manager verbs)
from . import interp as _interp  # noqa: E402,F401  (registers clustering, live, top-activating & geometry verbs)
from . import nav as _nav  # noqa: E402,F401  (registers navigation / section hub verbs)
from . import checkpoints as _checkpoints  # noqa: E402,F401  (registers checkpoint-manager verbs)
from . import server as _server  # noqa: E402,F401  (registers server version & sync verbs)
from . import prompts as _prompts  # noqa: E402,F401  (registers prompt history & library verbs)
