"""Generic filesystem verbs. The file manager and any page can offer them from TOML; the server
does the work (fs.*), the renderer asks the questions (confirm, ask)."""
import yaml

from . import expr
from .page import action, handler


def _join(base, name):
    return (base.rstrip("/") or "") + "/" + name


def _target_server(app, server_name=None):
    if server_name and hasattr(app, "servers") and server_name in app.servers:
        return app.servers[server_name]
    return getattr(app, "server", None)


_PROP_ORDER = (
    ("name", "Name"),
    ("path", "Path"),
    ("kind", "Kind"),
    ("size_human", "Size"),
    ("modified", "Modified"),
    ("owner", "Owner"),
    ("permissions", "Permissions"),
    ("items", "Items"),
    ("mdat", "MDAT"),
    ("symlink_target", "Symlink target"),
)


def properties_rows(info: dict) -> list[dict]:
    if not isinstance(info, dict):
        return []
    rows = []
    seen = set()
    for key, label in _PROP_ORDER:
        if key not in info or info[key] in (None, ""):
            continue
        val = info[key]
        if key == "size_human" and isinstance(info.get("size"), int):
            val = f"{val} ({info['size']:,} B)"
            seen.add("size")
        rows.append({"property": label, "value": str(val)})
        seen.add(key)
    for key, val in info.items():
        if key in seen or val in (None, ""):
            continue
        rows.append({"property": str(key).replace("_", " ").capitalize(), "value": str(val)})
    return rows


def _is_scalar(val) -> bool:
    return val is None or isinstance(val, (str, int, float, bool))


def _fmt_scalar(val) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    return str(val)


def config_tree_nodes(data) -> list[dict]:
    if data is None:
        return []
    if isinstance(data, dict):
        nodes = []
        for k, v in data.items():
            key = str(k)
            if isinstance(v, dict):
                n = len(v)
                summary = "{}" if n == 0 else f"{{{n} {'key' if n == 1 else 'keys'}}}"
                nodes.append({"key": key, "value": summary, "children": config_tree_nodes(v)})
            elif isinstance(v, list):
                if not v:
                    nodes.append({"key": key, "value": "[]", "children": []})
                elif all(_is_scalar(x) for x in v):
                    inline = "[" + ", ".join(_fmt_scalar(x) for x in v) + "]"
                    if len(v) <= 6 and len(inline) <= 72:
                        nodes.append({"key": key, "value": inline, "children": []})
                    else:
                        nodes.append({
                            "key": key,
                            "value": f"[{len(v)} items]",
                            "children": [{"key": f"[{i}]", "value": _fmt_scalar(x), "children": []}
                                         for i, x in enumerate(v)],
                        })
                else:
                    children = []
                    for i, x in enumerate(v):
                        if isinstance(x, dict):
                            n = len(x)
                            children.append({
                                "key": f"[{i}]",
                                "value": "{}" if n == 0 else f"{{{n} {'key' if n == 1 else 'keys'}}}",
                                "children": config_tree_nodes(x),
                            })
                        elif isinstance(x, list):
                            children.append({
                                "key": f"[{i}]",
                                "value": f"[{len(x)} items]",
                                "children": config_tree_nodes(x),
                            })
                        else:
                            children.append({"key": f"[{i}]", "value": _fmt_scalar(x), "children": []})
                    nodes.append({"key": key, "value": f"[{len(v)} items]", "children": children})
            else:
                nodes.append({"key": key, "value": _fmt_scalar(v), "children": []})
        return nodes
    if isinstance(data, list):
        return config_tree_nodes({f"[{i}]": v for i, v in enumerate(data)})
    return [{"key": "value", "value": _fmt_scalar(data), "children": []}]


def open_properties_dialog(app, path: str, server=None):
    srv = _target_server(app, server)
    if srv is None or not srv.up:
        return app.toast("not connected to server", error=True)
    name = path.rsplit("/", 1)[-1] or path

    def _got(res):
        if isinstance(res, tuple):
            return app.toast(str(res[1]), error=True)
        app.renderer.properties_window(app, f"Properties: {name}", properties_rows(res or {}))

    srv.call("fs.info", {"path": path}, _got)


def open_config_viewer(app, path: str, server=None):
    srv = _target_server(app, server)
    if srv is None or not srv.up:
        return app.toast("not connected to server", error=True)
    sname = srv.name
    name = path.rsplit("/", 1)[-1] or path
    is_yaml_file = path.lower().endswith((".yaml", ".yml"))

    def _got(res):
        if isinstance(res, tuple):
            return app.renderer.show_error(app, f"Cannot inspect {name}", str(res[1]))
        payload = res if isinstance(res, dict) else {"text": str(res or "")}
        yaml_text = str(payload.get("text") or "")
        cfg = payload.get("config")
        if cfg is None and yaml_text and not payload.get("parse_error"):
            try:
                parsed = yaml.safe_load(yaml_text)
                if isinstance(parsed, (dict, list)):
                    cfg = parsed
            except Exception:
                cfg = None
        if payload.get("parse_error"):
            nodes = [{"key": "YAML parse error", "value": str(payload["parse_error"]), "children": []}]
        else:
            nodes = config_tree_nodes(cfg)
        editable = bool(payload.get("editable", is_yaml_file))
        kind = payload.get("kind") or ""
        title_prefix = "Plugin Config" if kind == "plugin_config" else "Config"
        has_yaml = bool(yaml_text and yaml_text != "(no config in checkpoint)")
        stem = name.rsplit(".", 1)[0] if "." in name else name
        default_file = name if is_yaml_file else f"{stem}.yaml"
        actions = []
        if editable:
            def _edit(dlg):
                try:
                    dlg.destroy()
                except Exception:
                    pass
                if hasattr(app, "open_config"):
                    app.open_config(path, server=sname)
            actions.append({"label": "Edit in Config editor…", "variant": "primary", "command": _edit})
        elif has_yaml:
            def _edit_extracted(dlg):
                def _ask_and_open(home_res):
                    folder = (home_res or {}).get("path", "") if isinstance(home_res, dict) else ""
                    suggested = f"{folder.rstrip('/')}/{default_file}" if folder else default_file
                    target = app.renderer.ask(
                        app,
                        "Edit in Config editor",
                        f"Save extracted YAML on {sname} as:",
                        dlg,
                    )
                    if not target:
                        return
                    target = target.strip()
                    if not target.lower().endswith((".yaml", ".yml")):
                        target += ".yaml"
                    if "/" not in target and folder:
                        target = f"{folder.rstrip('/')}/{target}"

                    def _wrote(wres):
                        if isinstance(wres, tuple):
                            app.renderer.show_error(app, "Save failed", str(wres[1]))
                            return
                        try:
                            dlg.destroy()
                        except Exception:
                            pass
                        if hasattr(app, "open_config"):
                            app.open_config(target, server=sname)

                    srv.call("fs.write", {"path": target, "text": yaml_text}, _wrote)

                srv.call("config.home", None, _ask_and_open)
            actions.append({"label": "Edit in Config editor…", "variant": "primary", "command": _edit_extracted})
        if has_yaml:
            def _save_yaml(_dlg):
                dest = app.renderer.export_ask(
                    f"Save YAML — {name}",
                    default_file,
                    [("YAML", "*.yaml"), ("YAML", "*.yml")],
                )
                if not dest:
                    return
                if not dest.lower().endswith((".yaml", ".yml")):
                    dest += ".yaml"
                with open(dest, "w", encoding="utf-8") as fh:
                    fh.write(yaml_text)
                app.toast(f"saved {dest}")
            actions.append({"label": "Save YAML…", "variant": "ghost", "command": _save_yaml})

        subtitle = f"{sname}: {payload.get('path') or path}"
        app.renderer.tree_table_window(
            app,
            f"{title_prefix}: {name}",
            nodes,
            columns=("Key", "Value"),
            actions=actions,
            subtitle=subtitle,
            empty="(no configuration entries)",
        )

    srv.call("fs.preview", {"path": path}, _got)


def open_dataset_preview(app, path: str, server=None, lines: int = 1, title_prefix: str = "First row"):
    srv = _target_server(app, server)
    if srv is None or not srv.up:
        return app.toast("not connected to server", error=True)
    name = path.rsplit("/", 1)[-1] or path

    def _got(res):
        if isinstance(res, tuple):
            return app.renderer.show_error(app, f"Cannot preview {name}", str(res[1]))
        if isinstance(res, dict) and res.get("__table__"):
            rows = res.get("rows") or []
            if lines == 1 and rows:
                first = rows[0]
                kv = [{"property": str(k), "value": str(v)} for k, v in first.items()]
                return app.renderer.properties_window(app, f"{title_prefix}: {name}", kv)
            return app.renderer.result_window(app, f"{title_prefix}: {name}", res)
        text = res.get("text") if isinstance(res, dict) else res
        app.renderer.result_window(app, f"{title_prefix}: {name}", text)

    srv.call("fs.preview", {"path": path, "lines": int(lines)}, _got)


@action("file")
def _a_file(page, step, ctx):
    spec = step["file"]
    op = spec.get("op")
    path = expr.resolve(spec.get("path"), ctx) if spec.get("path") else None
    path = path or ctx.get("path") or ""
    parent = path.rsplit("/", 1)[0] or "/"
    name = path.rsplit("/", 1)[-1]
    if op == "rename":
        new = page.renderer.ask(page.app, "Rename", "New name:", page.view)
        if new and new != name:
            page.app.server.call("fs.rename", {"path": path, "to": _join(parent, new)},
                                 lambda _r: _reload(page))
    elif op == "delete":
        if page.renderer.confirm(page.app, f"Delete {name} from the server?", page.view):
            page.app.server.call("fs.delete", {"path": path}, lambda _r: _reload(page))
    elif op == "mkdir":
        asked = page.renderer.ask(page.app, "New folder", "Name:", page.view)
        if asked:
            page.app.server.call("fs.mkdir", {"path": _join(ctx.get("path") or "", asked)},
                                 lambda _r: _reload(page))
    elif op == "fav":
        page.app.server.call("fav.add", {"kind": spec.get("kind", "models"), "item": path},
                             lambda _r: page.app.toast(f"added to {spec.get('kind')}: {path}"))


def _reload(page):
    for view in page.refs.values():
        fn = getattr(view, "refresh_fs", None)
        if callable(fn):
            fn()
            return


@handler("file_refresh")
def file_refresh(app, page, ctx):
    _reload(page)


@handler("file_properties")
def file_properties(app, page, ctx):
    path = (ctx or {}).get("path") or ""
    if path:
        open_properties_dialog(app, path, server=(ctx or {}).get("server"))


@handler("file_inspect_config")
def file_inspect_config(app, page, ctx):
    path = (ctx or {}).get("path") or ""
    if path:
        open_config_viewer(app, path, server=(ctx or {}).get("server"))


def _mount_plugins_from_path(app, path: str, *, is_folder: bool = False, server=None):
    srv = _target_server(app, server)
    err_title = "Cannot mount plugin folder" if is_folder else "Cannot load plugin"
    if srv is None or not srv.up:
        return app.renderer.show_error(app, err_title, "Server is not connected.")
    name = path.rsplit("/", 1)[-1] or path
    if hasattr(app, "begin_request"):
        app.begin_request(srv.name, "plugin.load")

    def _done(res):
        err = res[1] if isinstance(res, tuple) else None
        tb = res[2] if isinstance(res, tuple) and len(res) > 2 else None
        if hasattr(app, "end_request"):
            app.end_request(srv.name, "plugin.load", error=err)
        if err:
            app.renderer.show_error(app, err_title, str(err), detail=tb)
            return
        mounted = (res or {}).get("mounted") or [] if isinstance(res, dict) else []
        if not mounted:
            msg = (f"Folder '{name}' contains no saved Matformer plugins."
                   if is_folder else f"'{name}' is not a saved Matformer plugin.")
            app.renderer.show_error(app, err_title, msg)
            return
        app.toast(f"mounted {len(mounted)} plugin(s) from {name}")
        internals = getattr(app, "pages", {}).get("internals")
        if internals is not None and hasattr(internals, "refresh"):
            internals.refresh()

    srv.call("plugin.load", {"path": path}, _done)


@handler("file_load_plugin")
def file_load_plugin(app, page, ctx):
    path = (ctx or {}).get("path") or ""
    if path:
        _mount_plugins_from_path(app, path, is_folder=False, server=(ctx or {}).get("server"))


@handler("file_mount_plugin_folder")
def file_mount_plugin_folder(app, page, ctx):
    path = (ctx or {}).get("path") or ""
    if path:
        _mount_plugins_from_path(app, path, is_folder=True, server=(ctx or {}).get("server"))


def _notify_plugin_change(app, page=None):
    if page is not None:
        slot = page.refs.get("plugin_panels")
        if slot is not None and hasattr(slot, "sync_panels"):
            slot.sync_panels()
    for p in getattr(app, "pages", {}).values():
        stream = getattr(p, "refs", {}).get("stream")
        if stream is not None and hasattr(stream, "check_plugins"):
            stream.check_plugins()


@handler("plugin_sync_panels")
def plugin_sync_panels(app, page, ctx):
    _notify_plugin_change(app, page)


@handler("plugin_properties")
def plugin_properties(app, page, ctx):
    """Inspect a plugin's saved/runtime properties & config using the shared tree-table viewer."""
    row = (ctx or {}).get("row") or {}
    pid = str(row.get("id") or "").strip()
    if not pid:
        return app.toast("select a plugin first", error=True)
    srv = _target_server(app, (ctx or {}).get("server"))
    if srv is None or not srv.up:
        return app.toast("not connected to server", error=True)

    def _got(res):
        if isinstance(res, tuple):
            return app.renderer.show_error(app, f"Plugin Properties — {pid}", str(res[1]))
        props = (res or {}).get("properties") if isinstance(res, dict) else res
        nodes = config_tree_nodes(props if isinstance(props, (dict, list)) else {})
        subtitle = f"{srv.name}  ·  {row.get('kind') or ''}  ·  {row.get('state') or ''}"
        app.renderer.tree_table_window(
            app,
            f"Plugin Properties: {pid}",
            nodes,
            columns=("Property", "Value"),
            subtitle=subtitle,
            empty="(no properties)",
        )

    srv.call("plugin.properties", {"id": pid}, _got)


def _do_import_plugin_source(app, page, raw_path: str, *, server=None, navigate: bool = False):
    path = str(raw_path or "").strip()
    if not path:
        return app.toast("enter a plugin folder, file path, or loader:// URI first", error=True)
    srv = _target_server(app, server)
    if srv is None or not srv.up:
        return app.renderer.show_error(app, "Cannot import plugins", "Server is not connected.")
    if hasattr(app, "begin_request"):
        app.begin_request(srv.name, "plugin.import_source")

    def _done(res):
        err = res[1] if isinstance(res, tuple) else None
        tb = res[2] if isinstance(res, tuple) and len(res) > 2 else None
        if hasattr(app, "end_request"):
            app.end_request(srv.name, "plugin.import_source", error=err)
        if err:
            return app.renderer.show_error(app, "Cannot import plugins", str(err), detail=tb)
        msg = (res or {}).get("msg") if isinstance(res, dict) else "plugins imported"
        app.toast(msg or "plugins imported")
        if navigate:
            if srv.name in getattr(app, "servers", {}) and hasattr(app, "server_var"):
                if app.server_var.get() != srv.name:
                    app.server_var.set(srv.name)
            if hasattr(app, "select_page"):
                app.select_page("internals")
        internals = getattr(app, "pages", {}).get("internals")
        if internals is not None and hasattr(internals, "fetch"):
            internals.fetch(["plugins", "sockets"])
        elif page is not None and hasattr(page, "fetch"):
            page.fetch(["plugins", "sockets"])
        _notify_plugin_change(app, internals or page)

    srv.call("plugin.import_source", {"path": path}, _done)


@handler("plugin_import_source")
def plugin_import_source(app, page, ctx):
    getter = (getattr(page, "getters", {}) or {}).get("plugin_source_uri")
    path = (ctx or {}).get("path") or (getter() if getter else "")
    _do_import_plugin_source(app, page, path, server=(ctx or {}).get("server"))


@handler("plugin_browse_source")
def plugin_browse_source(app, page, ctx):
    step = (ctx or {}).get("step") or {}
    mode = str(step.get("mode") or "any")
    title = step.get("title") or (
        "Select plugin folder or file on server" if mode == "any" else "Select plugin file on server"
    )
    exts = (".pt", ".safetensors") if mode == "file" else ()
    chosen = page.renderer.pick(app, page.view, "", exts, None, title)
    if not chosen:
        return
    if hasattr(page, "set_value"):
        page.set_value("plugin_source_uri", chosen)
    _do_import_plugin_source(app, page, chosen, server=(ctx or {}).get("server"))


@handler("file_import_plugins")
def file_import_plugins(app, page, ctx):
    path = (ctx or {}).get("path") or ""
    if path:
        _do_import_plugin_source(app, page, path, server=(ctx or {}).get("server"), navigate=True)


@handler("plugin_open_panel")
def plugin_open_panel(app, page, ctx):
    row = (ctx or {}).get("row") or {}
    panel_id = str(row.get("panel_id") or "").strip()
    tabs = page.refs.get("internals_tabs")
    if tabs is not None:
        try:
            page.renderer.select_tab(tabs, 2)
        except Exception:
            pass
    slot = page.refs.get("plugin_panels")
    if slot is not None:
        if panel_id and hasattr(slot, "open_panel"):
            slot.open_panel(panel_id)
        elif hasattr(slot, "sync_panels"):
            slot.sync_panels()


def _selected_plugin_rows(page, ctx) -> list:
    rows = (ctx or {}).get("rows")
    if isinstance(rows, list) and rows:
        return [r for r in rows if isinstance(r, dict) and r.get("id")]
    tbl = getattr(page, "refs", {}).get("plugins_table")
    if tbl is not None and hasattr(page.renderer, "selected_rows"):
        got = page.renderer.selected_rows(tbl)
        if got:
            return [r for r in got if isinstance(r, dict) and r.get("id")]
    row = (ctx or {}).get("row")
    if isinstance(row, dict) and row.get("id"):
        return [row]
    return []


def _run_plugin_batch(app, page, ctx, rpc_name: str, *, filter_key: str = None):
    rows = _selected_plugin_rows(page, ctx)
    if filter_key:
        rows = [r for r in rows if r.get(filter_key)]
    ids = [str(r["id"]) for r in rows if r.get("id")]
    if not ids:
        return app.toast("select at least one eligible plugin first", error=True)
    srv = _target_server(app, (ctx or {}).get("server"))
    if srv is None or not srv.up:
        return app.toast("not connected to server", error=True)
    params = {"ids": ids} if len(ids) > 1 else {"id": ids[0]}
    if hasattr(app, "begin_request"):
        app.begin_request(srv.name, rpc_name)

    def _done(res):
        err = res[1] if isinstance(res, tuple) else None
        if hasattr(app, "end_request"):
            app.end_request(srv.name, rpc_name, error=err)
        if err:
            return app.toast(str(err), error=True)
        msg = (res or {}).get("msg") if isinstance(res, dict) else f"updated {len(ids)} plugin(s)"
        app.toast(msg or f"updated {len(ids)} plugin(s)")
        if page is not None and hasattr(page, "fetch"):
            page.fetch(["plugins", "sockets", "params"])
        _notify_plugin_change(app, page)

    srv.call(rpc_name, params, _done)


@handler("plugin_batch_enable")
def plugin_batch_enable(app, page, ctx):
    _run_plugin_batch(app, page, ctx, "plugin.enable", filter_key="can_enable")


@handler("plugin_batch_disable")
def plugin_batch_disable(app, page, ctx):
    _run_plugin_batch(app, page, ctx, "plugin.disable", filter_key="can_disable")


@handler("plugin_batch_remove")
def plugin_batch_remove(app, page, ctx):
    _run_plugin_batch(app, page, ctx, "plugin.detach")


@handler("file_open_checkpoints")
def file_open_checkpoints(app, page, ctx):
    path = (ctx or {}).get("path") or ""
    if not path:
        return
    srv = _target_server(app, (ctx or {}).get("server"))
    if srv is None or not srv.up:
        return app.renderer.show_error(app, "Not a Checkpoint Folder", "Server is not connected.")

    def _done(res):
        if isinstance(res, tuple):
            return app.renderer.show_error(app, "Not a Checkpoint Folder", str(res[1]))
        if not isinstance(res, dict) or not res.get("is_checkpoint_dir"):
            return app.renderer.show_error(
                app, "Not a Checkpoint Folder",
                f"'{path}' is not a recognized Matformer checkpoint folder.",
            )
        if "checkpoints" not in getattr(app, "pages", {}):
            return app.toast("Checkpoints page is unavailable", error=True)
        from . import checkpoints as core_ckpts
        if srv.name in getattr(app, "servers", {}) and hasattr(app, "server_var"):
            app.server_var.set(srv.name)
        app.select_page("checkpoints")
        core_ckpts.populate_checkpoint_page(app.pages["checkpoints"], res)

    srv.call("checkpoints.inspect", {"path": path}, _done)


@handler("file_open_activations")
def file_open_activations(app, page, ctx):
    path = (ctx or {}).get("path") or ""
    if path and hasattr(app, "open_store"):
        app.open_store(path, "activations")


@handler("file_open_vectors")
def file_open_vectors(app, page, ctx):
    path = (ctx or {}).get("path") or ""
    if path and hasattr(app, "open_store"):
        app.open_store(path, "steering")


@handler("file_open_store_manager")
def file_open_store_manager(app, page, ctx):
    path = (ctx or {}).get("path") or ""
    if path and hasattr(app, "open_store"):
        app.open_store(path, "store_manager")


@handler("file_open_lazy")
def file_open_lazy(app, page, ctx):
    path = (ctx or {}).get("path") or ""
    if path and hasattr(app, "open_lazy_dataset"):
        app.open_lazy_dataset(path)


@handler("file_open_generative")
def file_open_generative(app, page, ctx):
    path = (ctx or {}).get("path") or ""
    if path and hasattr(app, "open_generative"):
        app.open_generative(path)


@handler("open_sync_files")
def open_sync_files(app, page, ctx):
    if hasattr(app, "do_sync_files"):
        app.do_sync_files(initial_path=(ctx or {}).get("path") or "")


@handler("sync_assets")
def sync_assets(app, page, ctx):
    """Open the declarative TOML asset-sync dialog (from app.toml [dialog.sync_assets])."""
    base = (getattr(app, "cfg", None) or {}).get("dialog", {}).get("sync_assets")
    if not base:
        return app.toast("sync_assets dialog not declared in app.toml", error=True)
    names = list(getattr(app, "servers", {}).keys())
    runner = getattr(app, "server_name", names[0] if names else "")
    peer_name = next((n for n in names if n != runner), runner)
    peer_spec = next((s for s in (getattr(app, "server_specs", None) or []) if s.get("name") == peer_name), {})
    ssh = peer_spec.get("ssh") or {}

    fields = []
    for f in base.get("fields") or []:
        item = dict(f)
        if item.get("name") == "runner_server":
            item["options"] = names
            item["default"] = runner
        elif item.get("name") == "peer_server":
            item["options"] = names
            item["default"] = peer_name
        elif item.get("name") == "remote_host" and ssh.get("host"):
            item["default"] = ssh["host"]
        elif item.get("name") == "remote_assets" and (ssh.get("assets") or peer_spec.get("assets")):
            item["default"] = ssh.get("assets") or peer_spec.get("assets")
        elif item.get("name") == "ssh_key" and ssh.get("key"):
            item["default"] = ssh["key"]
        fields.append(item)
    spec = {**base, "fields": fields}
    app.renderer.open_dialog(app, spec, {"server": runner})


@handler("sync_assets_submit")
def sync_assets_submit(app, page, ctx):
    answers = dict((ctx or {}).get("answers") or {})
    runner_name = (answers.get("runner_server") or getattr(app, "server_name", "")).strip()
    srv = getattr(app, "servers", {}).get(runner_name)
    if srv is None or not srv.up:
        return app.toast(f"server '{runner_name}' is not connected", error=True)
    peer_name = (answers.get("peer_server") or "").strip()
    peer_spec = next((s for s in (getattr(app, "server_specs", None) or []) if s.get("name") == peer_name), {})
    ssh = peer_spec.get("ssh") or {}
    host = (answers.get("remote_host") or ssh.get("host") or "").strip()
    remote_assets = (answers.get("remote_assets") or ssh.get("assets") or peer_spec.get("assets") or "").strip()
    if not host or not remote_assets:
        return app.toast("remote SSH host and remote assets folder are required", error=True)
    raw_items = str(answers.get("items") or "").strip()
    items = [s.strip() for s in raw_items.split(",") if s.strip()]
    cats = answers.get("categories") or []
    if isinstance(cats, str):
        cats = [c.strip() for c in cats.split(",") if c.strip()]
    params = {
        "remote_host": host,
        "remote_assets": remote_assets,
        "direction": answers.get("direction") or "push",
        "categories": list(cats) if not items else None,
        "items": items or None,
        "ssh_key": (answers.get("ssh_key") or ssh.get("key") or "").strip() or None,
        "dry_run": bool(answers.get("dry_run", False)),
        "delete": bool(answers.get("delete", False)),
        "as_job": True,
    }

    def _done(res):
        if isinstance(res, tuple):
            app.toast(f"asset sync failed: {res[1]}", error=True)
        else:
            jid = res.get("id") if isinstance(res, dict) else ""
            app.toast(f"asset sync job queued on {srv.name}" + (f" ({jid})" if jid else ""))

    srv.call("fs.sync_assets", params, _done)
