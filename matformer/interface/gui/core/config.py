"""Config editor verbs. The parsing and writing are server commands; these handlers move the answer
to the editor component and ask the renderer for the interactions that are UI (a picker, a confirm,
a dialog). The editor component is named in the page spec and implemented per backend."""
from .page import handler


def _sheets(page):
    return page.refs.get("sheets")


def _open(page, path):
    sheets = _sheets(page)
    if sheets is None or not path:
        return False
    sheets.dsl_set_path(path)
    page.data["config_path"] = path
    page.set_subtitle(f"reading {path}…")

    def _loaded(payload):
        if isinstance(payload, tuple):
            page.set_subtitle(f"failed to open {path}")
            page.app.toast(str(payload[1]), error=True)
            return
        sheets.show(payload)
        if isinstance(payload, dict) and payload.get("warnings"):
            page.app.toast("; ".join(str(w) for w in payload["warnings"]), error=True)

    page.app.server.call("config.read", {"path": path}, _loaded)
    return True


@handler("config_open")
def config_open(app, page, ctx):
    chosen = ctx.get("path") or page.renderer.pick(
        app, page.view, "", (".yaml", ".yml"), None, "Open a config")
    _open(page, chosen)


@handler("config_save")
def config_save(app, page, ctx):
    sheets = _sheets(page)
    path = page.data.get("config_path") or (sheets.dsl_path() if sheets else "")
    if sheets is None or not path:
        return app.toast("no config open", error=True)
    if sheets.dsl_current() == "file":
        app.server.call("config.write", {"path": path, "text": sheets.dsl_raw()},
                        lambda answer: _saved(app, page, answer, path))
        return
    changes = sheets.dsl_overrides()
    if not changes:
        return app.toast("nothing changed to save")
    app.server.call("config.save", {"path": path, "overrides": changes},
                    lambda answer: _saved(app, page, answer, path))


def _saved(app, page, answer, path):
    if isinstance(answer, tuple):
        return app.toast(str(answer[1]), error=True)
    app.toast(str((answer or {}).get("msg", answer)))
    config_reload(app, page, {"path": path})


@handler("config_save_as")
def config_save_as(app, page, ctx):
    sheets = _sheets(page)
    source = page.data.get("config_path") or (sheets.dsl_path() if sheets else "")
    if sheets is None or not source:
        return app.toast("no config open", error=True)
    target = page.renderer.ask(app, "Save config as", "New path:", page.view)
    if not target:
        return
    inherit = page.renderer.confirm(app,
                                    "Keep the current file as an inherited base?", page.view)
    method = "config.derive" if inherit else "config.save"
    key = "source" if inherit else "path"
    app.server.call(method, {key: source, "target": target, "overrides": sheets.dsl_overrides()},
                    lambda answer: _saved(app, page, answer, target))


@handler("config_train")
def config_train(app, page, ctx):
    sheets = _sheets(page)
    path = page.data.get("config_path") or (sheets.dsl_path() if sheets else "")
    if path:
        app.start_training(path, overrides=sheets.dsl_overrides())


def _is_dirty(sheets) -> bool:
    if sheets is None:
        return False
    if hasattr(sheets, "dsl_is_dirty") and callable(sheets.dsl_is_dirty):
        if sheets.dsl_is_dirty():
            return True
    try:
        return bool(sheets.dsl_overrides())
    except Exception:
        return False


def _close_sheets(page, sheets):
    page.data["config_path"] = ""
    if sheets is not None:
        if hasattr(sheets, "dsl_close") and callable(sheets.dsl_close):
            sheets.dsl_close()
        else:
            sheets.dsl_set_path("")
            if hasattr(sheets, "show"):
                sheets.show({"sections": []})
    if "config_path" in getattr(page, "refs", {}):
        page.set_value("config_path", "")
    page.set_subtitle("no config open")


@handler("config_close")
def config_close(app, page, ctx):
    sheets = _sheets(page)
    path = page.data.get("config_path") or (sheets.dsl_path() if sheets else "")
    if not path:
        return
    if _is_dirty(sheets):
        msg = f"Save changes to {path} before closing?"
        confirm_save = getattr(page.renderer, "confirm_save", None)
        if callable(confirm_save):
            choice = confirm_save(app, msg, page.view)
        else:
            choice = page.renderer.confirm(app, msg, page.view)
        if choice is None:
            return
        if choice is True:
            def _after_save(answer):
                if isinstance(answer, tuple):
                    return app.toast(str(answer[1]), error=True)
                app.toast(str((answer or {}).get("msg", "saved")))
                _close_sheets(page, sheets)

            if sheets.dsl_current() == "file":
                app.server.call("config.write", {"path": path, "text": sheets.dsl_raw()}, _after_save)
            else:
                changes = sheets.dsl_overrides()
                if changes:
                    app.server.call("config.save", {"path": path, "overrides": changes}, _after_save)
                else:
                    _close_sheets(page, sheets)
            return
    _close_sheets(page, sheets)


@handler("config_remove_section")
def config_remove_section(app, page, ctx):
    sheets = _sheets(page)
    path = page.data.get("config_path") or (sheets.dsl_path() if sheets else "")
    tab = sheets.dsl_current() if sheets is not None else ""
    if tab in ("welcome", "file", "") or not path:
        return
    if not page.renderer.confirm(app, f"Remove section '{tab}' from {path}?", page.view):
        return
    section, _, name = tab.partition(".")
    app.server.call("config.delete_section",
                    {"path": path, "section": section, "name": name or None},
                    lambda answer: _saved(app, page, answer, path))


def _named_dialog(page, name, extra=None):
    spec = (getattr(page, "spec", {}) or {}).get("dialog", {}).get(name)
    if spec is None:
        return

    def done(answers):
        path = (answers or {}).get("path") or page.data.get("config_path")
        if name == "new" and path and not path.lower().endswith((".yaml", ".yml")):
            path = f"{path}.yaml"
        if path:
            page.data["config_path"] = path
        config_reload(page.app, page, {"path": path})

    page.renderer.open_dialog(page.app, spec, {"_page": page, **(extra or {})}, on_done=done)


@handler("config_add_entry")
def config_add_entry(app, page, ctx):
    sheets = _sheets(page)
    path = page.data.get("config_path") or (sheets.dsl_path() if sheets else "")
    if not path:
        return app.toast("no config open", error=True)

    def got(sections_info):
        if isinstance(sections_info, tuple) or not sections_info:
            return _named_dialog(page, "add_entry")
        if sheets is not None and hasattr(sheets, "open_add_entry"):
            def submit(section, variant, name):
                params = {"path": path, "section": section, "name": name}
                if variant:
                    params["variant"] = variant
                app.server.call("config.add_entry", params,
                                lambda ans: _saved(app, page, ans, path))
            sheets.open_add_entry(sections_info, submit)
            return
        _named_dialog(page, "add_entry")

    app.server.call("config.sections", None, got)


@handler("config_new")
def config_new(app, page, ctx):
    def got_home(payload):
        folder = (payload or {}).get("path", "") if isinstance(payload, dict) else ""
        default_path = f"{folder.rstrip('/')}/new_config.yaml" if folder else "new_config.yaml"
        _named_dialog(page, "new", {"default_path": default_path})

    app.server.call("config.home", None, got_home)


@handler("config_explore_data")
def config_explore_data(app, page, ctx):
    sec = (ctx or {}).get("section") or {}
    label = (ctx or {}).get("label") or sec.get("section", "data")
    path = (ctx or {}).get("path") or page.data.get("config_path") or ""

    def _got(res):
        if isinstance(res, tuple):
            return app.toast(str(res[1]), error=True)
        title = f"Dataset — {label}" + (f" ({res.get('variant')})" if res.get("variant") else "")
        page.renderer.result_window(app, title, res.get("samples", res))

    app.server.call("config.explore_data", {"path": path, "entry": sec.get("name"), "n": 10}, _got)


@handler("config_edit_custom_layers")
def config_edit_custom_layers(app, page, ctx):
    import json as _json
    from matformer.utils.key_templates import parse_layer_spec

    entry = (ctx or {}).get("entry")
    field_value = (ctx or {}).get("field_value")
    set_override = (ctx or {}).get("set_override")
    extra_overrides = (ctx or {}).get("extra_overrides") or {}
    if not entry or not callable(field_value):
        return
    fields = entry["section"]["fields"]
    layer_fields = [f for f in fields if f["name"].startswith("default_layer.")]
    if not layer_fields:
        return app.toast("no default_layer fields in this model", error=True)
    base_vals = {f["name"][len("default_layer."):]: field_value(entry, f["name"]) for f in layer_fields}
    raw_rules = extra_overrides.get("model.custom_layers")
    if raw_rules is None:
        raw_rules = field_value(entry, "custom_layers")
    if isinstance(raw_rules, str):
        try:
            raw_rules = _json.loads(raw_rules) if raw_rules.strip() else {}
        except ValueError:
            raw_rules = {}
    if not isinstance(raw_rules, dict):
        raw_rules = {}

    def _on_apply(rules):
        if callable(set_override):
            set_override(entry, "model.custom_layers", "custom_layers", rules)
        app.toast(f"custom_layers updated ({len(rules)} rule(s)); click Save to write")

    def _fetch_mixer(val, cb):
        if app.server.up:
            app.server.call(
                "config.variant_schema", {"category": "sequence_mixer", "variant": str(val)},
                lambda res: cb(res.get("fields") or []) if isinstance(res, dict) else None,
            )

    page.renderer.open_pattern_overrides(app, {
        "title": "Edit custom layers",
        "list_title": "Layer rules",
        "item_noun": "layer",
        "item_count": field_value(entry, "num_hidden_layers") or 12,
        "strip_prefix": "default_layer.",
        "selector_presets": ("0", "even", "odd", "every_2", "every_4", "every_4_offset_3", "0_4", "4_8", "range_0_6"),
        "selector_hint": "Valid: 0, even, odd, every_N, every_N_offset_K, S_E, range_S_E",
        "override_hint": "Tick fields to override from default_layer:",
        "match_pattern": lambda pat, n: sorted(parse_layer_spec(str(pat or "").strip(), n)),
        "fields": layer_fields,
        "base_values": base_vals,
        "initial_rules": raw_rules,
        "dynamic_subform": {
            "trigger": "sequence_mixer",
            "target_prefix": "sequence_mixer_config.",
            "target_group": "sequence_mixer_config",
            "fetch_fields": _fetch_mixer,
        },
        "on_apply": _on_apply,
    })
