"""Server method descriptions -> dialog specs. The server owns the signatures; this module maps
them to the shared field language, so an operation that grows an argument needs no GUI change and
every frontend renders the same dialog."""
from matformer.utils.schema import is_path_name

from .page import handler

HIDDEN = {"cmd"}


def field_of(arg):
    name = arg["name"]
    kind = {"bool": "bool", "choice": "choice", "int": "int", "float": "float"}.get(
        arg.get("kind"), "text")
    if kind == "text" and is_path_name(name):
        kind = "path"
    field = {"name": name, "label": name.replace("_", " ").capitalize(), "kind": kind}
    if arg.get("default") is not None:
        field["default"] = arg["default"]
    if kind == "choice":
        field["options"] = arg.get("options") or []
    return field


def dialog_spec(name, method, preset=None, background=False):
    """One operation as a form. `preset` seeds the fields from the selected row."""
    preset = preset or {}
    fields = []
    for arg in method.get("args") or []:
        if arg["name"] in HIDDEN:
            continue
        field = field_of(arg)
        if field["name"] in preset and preset[field["name"]] not in (None, ""):
            field["default"] = preset[field["name"]]
        fields.append(field)
    return {"title": f"MDAT · {name.replace('_', ' ')}", "accept": "Run", "min_width": 560,
            "check": "run as a job (log, progress, abort)" if background else None,
            "check_key": "background",
            "fields": fields,
            "do": [{"handler": "method_submit", "method": name, "background": background}]}


@handler("method_dialog")
def method_dialog(app, page, ctx):
    step = ctx.get("step") or {}
    name = step.get("method")
    methods = {m["name"]: m for m in (page.data.get("methods") or []) if isinstance(m, dict)}
    method = methods.get(name)
    if method is None:
        return app.toast(f"the server does not expose mdat.{name}", error=True)
    preset = {}
    row = ctx.get("row") or {}
    if row.get("name"):
        preset["dataset"] = row["name"]
    background = name in (page.spec.get("methods", {}).get("background") or [])
    page.renderer.open_dialog(app, dialog_spec(name, method, preset, background),
                              {"_page": page})


@handler("method_submit")
def method_submit(app, host, ctx):
    page = getattr(host, "page", None)
    if page is None:
        return
    step = ctx.get("step") or {}
    name = step.get("method")
    answers = dict(ctx.get("answers") or {})
    if answers.pop("background", False):
        container = answers.pop("container", None)
        if not container and "container" in page.getters:
            container = page.getters["container"]()
        app.server.call("mdat.start",
                        {"container": container, "name": name,
                         "commands": [{"cmd": name, "args": answers}]},
                        lambda answer: _queued(app, page, name, answer))
        return
    app.server.call("mdat.call", {"cmd": name, "args": answers}, lambda payload: None)
    changed = page.spec.get("methods", {}).get("changes") or []
    if name in changed:
        page.fetch(["datasets", "views", "strategies"])


def _queued(app, page, name, answer):
    if answer and not isinstance(answer, tuple):
        app.toast(f"{name}: queued as {answer['run']}")
        app.toggle_dock(force=True)