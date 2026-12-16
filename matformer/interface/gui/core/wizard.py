"""Wizard state and negotiation. A wizard is a definition the server owns: this module walks its
steps, applies the condition language, validates what is required and asks for the plan. The
renderer only draws what it finds here, so a Tk, curses or web dialog share the whole mechanism.
"""
from datetime import datetime
import json
import re

from . import expr
from .page import handler


def options(field):
    out = []
    for option in field.get("options") or []:
        if isinstance(option, dict):
            out.append((option.get("value"), option.get("label", str(option.get("value"))),
                        option.get("doc", "")))
        else:
            out.append((option, str(option), ""))
    return out


def visible(step, answers):
    return [field for field in step.get("fields", []) if expr.test(field.get("when"), answers)]


def split(step, answers):
    fields = visible(step, answers)
    return ([f for f in fields if not f.get("advanced")],
            [f for f in fields if f.get("advanced")])


def missing(step, answers):
    out = []
    for field in visible(step, answers):
        req = bool(field.get("required"))
        if not req and field.get("required_when"):
            req = expr.test(field.get("required_when"), answers)
        if req and answers.get(field["name"]) in (None, ""):
            out.append(field.get("label", field["name"]))
    return out


class WizardSession:
    """The wizard's whole lifecycle. `on_update(session)` fires whenever a step or the summary
    changes; the renderer reads the attributes and redraws."""

    def __init__(self, app, wizard_id, initial=None, on_update=None):
        self.app, self.id = app, wizard_id
        self.answers = dict(initial or {})
        self.context, self.schema, self.steps = {}, {}, []
        self.title, self.description, self.plan = wizard_id, "", None
        self.index, self.summary, self.busy = 0, False, False
        self.submitted = False
        self.error = ""
        self.missing_fields = []
        self.on_update = on_update or (lambda session: None)
        self._generation = 0

    @property
    def server(self):
        return self.app.server

    @property
    def step(self):
        return self.steps[self.index] if self.steps and not self.summary else None

    def open(self):
        self.busy = True
        self.error = ""
        self.missing_fields = []
        if not self.server.up:
            self.busy = False
            self.error = f"server '{self.server.name}' is not connected"
            return self.on_update(self)
        self.on_update(self)
        self.server.call("wizard.context", None, self._context)

    def _context(self, context):
        if context and not isinstance(context, tuple):
            self.context = context
        self.fetch()

    def fetch(self, keep=None):
        self._generation += 1
        generation, self.busy = self._generation, True
        self.error = ""
        self.missing_fields = []
        if not self.server.up:
            self.busy = False
            self.error = f"server '{self.server.name}' is not connected"
            return self.on_update(self)
        self.server.call("wizard.schema", {"id": self.id, "answers": self.answers},
                         lambda payload: self._schema(payload, generation, keep))

    def _schema(self, payload, generation, keep):
        if generation != self._generation:
            return
        self.busy = False
        if not payload or isinstance(payload, tuple):
            msg = payload[1] if isinstance(payload, tuple) and len(payload) > 1 else "failed to load wizard step"
            self.error = str(msg)
            return self.on_update(self)
        self.schema = payload
        self.steps = payload.get("steps") or []
        for step in self.steps:
            for field in step.get("fields", []):
                if field.get("prefill") and self.answers.get(field["name"]) in (None, ""):
                    value = self.context.get(field["prefill"])
                    if value not in (None, ""):
                        self.answers[field["name"]] = value
        self.title = payload.get("title", self.id)
        self.description = payload.get("description", "")
        for name, value in (payload.get("values") or {}).items():
            if name not in self.answers and value is not None:
                self.answers[name] = value
        if keep:
            self.index = next((i for i, step in enumerate(self.steps) if step["id"] == keep), 0)
        self.index = max(0, min(self.index, max(0, len(self.steps) - 1)))
        self.on_update(self)

    def next(self):
        if self.busy:
            return
        self.error = ""
        self.missing_fields = []
        if self.summary:
            return self.plan_now()
        problems = missing(self.step, self.answers) if self.step else []
        if problems:
            self.missing_fields = list(problems)
            self.error = "Missing required fields: " + ", ".join(problems)
            return self.on_update(self)
        if self.index < len(self.steps) - 1:
            self.index += 1
            self.fetch(keep=self.steps[self.index]["id"])
            return
        self.plan_now()

    def back(self):
        self.error = ""
        self.missing_fields = []
        if self.summary:
            self.summary, self.plan = False, None
            return self.on_update(self)
        if self.index == 0:
            return
        self.index -= 1
        self.fetch(keep=self.steps[self.index]["id"])

    def jump(self, index):
        if self.summary or not (0 <= index < len(self.steps)):
            return
        self.error = ""
        self.missing_fields = []
        self.index = index
        self.fetch(keep=self.steps[index]["id"])

    def plan_now(self):
        self.error = ""
        self.missing_fields = []
        self.server.call("wizard.plan", {"id": self.id, "answers": self.answers}, self._planned)

    def _planned(self, plan):
        if isinstance(plan, tuple):
            msg = plan[1] if len(plan) > 1 else "wizard.plan failed"
            self.error = str(msg)
            self.app.toast(self.error, error=True)
            return self.on_update(self)
        if not plan:
            return
        errors = plan.get("errors") or []
        if errors:
            self.error = "; ".join(errors)
            return self.on_update(self)
        self.summary, self.plan = True, plan
        self.on_update(self)

    def submit(self):
        if self.busy or self.submitted:
            return
        self.busy = True
        self.error = ""
        self.on_update(self)
        self.server.call("wizard.submit", {"id": self.id, "answers": self.answers}, self._submitted)

    def _submitted(self, answer):
        self.busy = False
        if isinstance(answer, tuple):
            msg = str(answer[1] if len(answer) > 1 else "wizard.submit failed")
            tb = answer[2] if len(answer) > 2 else None
            self.error = msg
            if hasattr(self.app, "record_error"):
                self.app.record_error("wizard.submit", msg, tb)
            self.app.toast(f"wizard.submit: {msg}", error=True)
            if hasattr(self.app, "renderer") and hasattr(self.app.renderer, "show_error"):
                self.app.renderer.show_error(self.app, "Wizard failed", msg, detail=tb)
            return self.on_update(self)
        if not answer:
            return
        self.submitted = True
        detail = answer.get("run") or answer.get("msg") or answer.get("config") or ""
        self.app.toast(f"{answer.get('kind')}: {detail}")
        if answer.get("run") and hasattr(self.app, "select_page"):
            self.app.select_page("jobs")
            jobs_page = getattr(self.app, "pages", {}).get("jobs")
            if jobs_page is not None:
                jobs_page.refresh()
        self.on_update(self)

    def summary_text(self):
        plan = self.plan or {}
        text = plan.get("yaml") or ""
        if not text and plan.get("commands"):
            text = "\n".join(f"mdat> {one['cmd']} "
                             f"{json.dumps(one.get('args') or {}, default=str)}"
                             for one in plan["commands"])
        return text

    def default_yaml_filename(self) -> str:
        plan = self.plan or {}
        raw = str(plan.get("name") or self.answers.get("name") or self.id or "config")
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw).strip("-") or "config"
        return f"{slug}.yaml"

    def save_yaml(self, path: str = None, open_editor: bool = False, on_done=None):
        yaml_text = (self.plan or {}).get("yaml") or ""
        if not yaml_text:
            self.app.toast("no YAML produced by this wizard", error=True)
            return
        if not self.server.up:
            self.app.toast(f"server '{self.server.name}' is not connected", error=True)
            return

        def finish(saved_path: str):
            self.app.toast(f"saved {saved_path}")
            if open_editor and hasattr(self.app, "open_config"):
                self.app.open_config(saved_path)
            if callable(on_done):
                on_done(saved_path)

        def write_via_fs(target_path: str):
            def wrote(res):
                if isinstance(res, tuple):
                    self.app.toast(f"save failed: {res[1]}", error=True)
                    return
                actual = target_path
                if isinstance(res, dict):
                    if res.get("path"):
                        actual = str(res["path"])
                    elif isinstance(res.get("msg"), str) and res["msg"].startswith("saved "):
                        actual = res["msg"][6:].strip()
                finish(actual)

            self.server.call("fs.write", {"path": target_path, "text": yaml_text}, wrote)

        def pick_server_path_and_write():
            if path:
                return write_via_fs(path)
            stem = self.default_yaml_filename().removesuffix(".yaml")
            stamped = f"{stem}-{datetime.now():%Y%m%d-%H%M%S}.yaml"

            def got_roots(roots):
                base = None
                if isinstance(roots, list):
                    for item in roots:
                        candidate = item.get("path") if isinstance(item, dict) else item
                        if candidate and str(candidate).strip() not in ("/", ""):
                            base = str(candidate).rstrip("/")
                            break
                target = f"{base}/configs/wizards/{stamped}" if base else f"~/matformer_configs/wizards/{stamped}"
                write_via_fs(target)

            self.server.call("fs.roots", None, got_roots)

        def tried_wizard_save(res):
            if isinstance(res, tuple):
                msg = str(res[1] if len(res) > 1 else "").lower()
                if "unknown" in msg or "not found" in msg or "no method" in msg or "has no" in msg:
                    return pick_server_path_and_write()
                self.app.toast(f"save failed: {res[1]}", error=True)
                return
            saved_path = (res or {}).get("path") if isinstance(res, dict) else None
            if saved_path:
                finish(str(saved_path))
            else:
                pick_server_path_and_write()

        params = {"id": self.id, "answers": self.answers}
        if path:
            params["path"] = path
        self.server.call("wizard.save_yaml", params, tried_wizard_save)


@handler("reopen_job_wizard")
def reopen_job_wizard(app, page, ctx):
    row = (ctx or {}).get("row") or getattr(page, "row", None) or {}
    wizard_id = row.get("wizard_id")
    if not wizard_id:
        app.toast("selected job has no saved wizard state", error=True)
        return
    answers = row.get("wizard_answers")
    if isinstance(answers, str):
        try:
            answers = json.loads(answers)
        except json.JSONDecodeError:
            answers = None
    server = row.get("server")
    if server and hasattr(app, "set_server_name") and server != getattr(app, "server_name", None):
        app.set_server_name(server)
    app.renderer.open_wizard(app, wizard_id, dict(answers) if isinstance(answers, dict) else None)