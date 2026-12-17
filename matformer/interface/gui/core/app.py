"""Frontend-independent application controller (Layer 2 — zero tkinter).

Owns fleet/server lifecycle, model load/unload/state RPCs, catalog synchronization, job watch/abort,
cross-page domain routing, preference persistence, and domain utilities so any GUI frontend
(Tk, web, ncurses) stays completely domain-agnostic.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable

from matformer.interface.gui.core import i18n, spec as specmod
from matformer.interface.gui.core.page import handler
from matformer.interface.server import abort as remote_abort, fleet as fleet_mod
from matformer.interface.server.client import Server
from matformer.interface.server.fleet import (
    DEFAULT_ASSETS_PATH,
    DEFAULT_INSTALL_PATH,
    DEFAULT_REPO_URL,
    build_sync_steps as build_sync_commands,
    clean_saved_servers,
    connect_server,
    kill_server,
    list_servers,
    load_gui_preferences,
    respawn_server,
    save_gui_preferences,
    save_servers,
    server_status,
    spawn_server,
)

LOCAL_INSTANCE_KEY = "local_instance"
HIDDEN_TASKS = {"sandbox_train"}


def local_task_types() -> list[str]:
    try:
        from matformer.matformer_registry import registry
        return sorted(registry.get_registry_info(category="task")["task"]["variants"])
    except Exception:
        return list(specmod.app_cfg().get("tasks", {}).get("fallback", []))


def collapse_items(items: list[str]) -> list[str]:
    if not items:
        return []
    from matformer.utils.key_templates import collapse_template
    return sorted(collapse_template(items))


def write_remote_text(app, remote_path: str, text: str) -> None:
    if not getattr(app, "server", None) or not app.server.up:
        app.toast(i18n.t("common.connect_first"), error=True)
        return
    path = (remote_path or "").strip()
    if not path:
        return
    sname = app.server_name
    app.server.call(
        "fs.write",
        {"path": path, "text": text},
        lambda r: app.toast(str(r[1]), error=True)
        if isinstance(r, tuple)
        else app.toast(f"saved on {sname}: {path}"),
    )


def friendly_activity(method: str) -> str:
    return {
        "task.load": "Loading model…",
        "task.feed": "Running model…",
        "task.run": "Running task…",
        "task.annotate": "Annotating…",
        "train.start": "Submitting training…",
        "train.probe": "Probing memory…",
        "wizard.submit": "Submitting wizard…",
        "wizard.schema": "Reading wizard…",
        "mdat.call": "Querying MDAT…",
        "mdat.start": "Starting MDAT job…",
        "config.read": "Reading config…",
        "config.save": "Saving config…",
        "vectors.contrastive": "Extracting steering vector…",
        "vectors.embed": "Embedding texts…",
        "plugin.load": "Loading plugin…",
        "plugin.attach": "Mounting plugin…",
        "plugin.enable": "Enabling plugin…",
        "plugin.disable": "Disabling plugin…",
        "plugin.detach": "Removing plugin…",
        "plugin.import_source": "Importing plugins…",
        "plugin.properties": "Inspecting plugin…",
    }.get(method, f"{method}…")


class AppController:
    """Domain & server orchestration attached to any frontend shell."""

    def __init__(self, shell: Any):
        self.shell = shell

    def make_server(self, spec: dict, index: int = 0) -> Server:
        url = spec.get("url")
        if not url:
            url = f"127.0.0.1:{21000 + index}" if spec.get("ssh") else "127.0.0.1:8765"
        resolver = None
        if spec.get("ssh"):
            spec_copy = dict(spec)

            def resolver(cancel=None, on_status=None, force_start=False, _s=spec_copy):
                conn = connect_server(_s, force_start=force_start, cancel=cancel, on_status=on_status)
                return conn["host"], int(conn["port"])

        srv = Server(
            spec["name"],
            url,
            self.shell.events,
            key=spec.get("key"),
            trace=self.shell._trace,
            resolver=resolver,
        )
        srv.paused.set()
        return srv

    def abort_connection(self, name: str) -> None:
        try:
            remote_abort(name)
        except Exception:
            pass

    def on_server_connected(self, server_name: str) -> None:
        srv = self.shell.servers.get(server_name)
        if srv is None:
            return
        srv.call("jobs.watch")
        srv.call("task.state", None, lambda st, n=server_name: self.shell._model_state(st, server_name=n))

    def refresh_model_state(self, server_name: str) -> None:
        srv = self.shell.servers.get(server_name)
        if srv is not None and srv.up:
            srv.call("task.state", None, lambda st, n=server_name: self.shell._model_state(st, server_name=n))

    def load_model(self, model_path: str, task: str) -> None:
        sh = self.shell
        if not sh.server.up:
            sh.toast(f"{sh.server_name} is not connected — press Connect first", error=True)
            return
        model_path = (model_path or "").strip()
        if not model_path:
            sh.toast("enter a checkpoint path or hf:// model id", error=True)
            return
        sh.set_model_entry(model_path)
        if sh._model_loaded:
            sh.status(f"unloading {sh._model_source} and loading {model_path}…")
        else:
            sh.status(f"loading {model_path}…")
        sh.log("MODEL", f"{'replacing ' + sh._model_source + ' -> ' if sh._model_loaded else 'loading '}{model_path}")
        sh.begin_request(sh.server_name, "task.load")

        def done(res):
            err = res[1] if isinstance(res, tuple) else None
            tb = res[2] if isinstance(res, tuple) and len(res) > 2 else None
            sh.end_request(sh.server_name, "task.load", error=err)
            if err:
                sh.toast(f"load failed: {err}", error=True)
                sh.renderer.show_error(sh, "Cannot load model", str(err), detail=tb)
                return
            sh.toast(f"loaded {model_path}")
            self.refresh_model_state(sh.server_name)
            page = sh.pages.get(sh.current)
            if page is not None and hasattr(page, "refresh"):
                page.refresh()

        sh.server.call("task.load", {"model": model_path, "task": task}, done)

    def broadcast_task_state(self, server_name: str | None = None) -> None:
        """Refresh `task.state` from the server and broadcast it to every docked & detached page."""
        sh = self.shell
        sname = server_name or sh.server_name
        srv = sh.servers.get(sname)
        if srv is None or not srv.up:
            return

        def _got(st):
            if isinstance(st, dict) and hasattr(sh, "on_event"):
                sh.on_event(sname, "task_state", st)

        srv.call("task.state", None, _got)

    def unload_model(self) -> None:
        sh = self.shell
        if not sh.server.up:
            return
        sh.status("unloading model and freeing GPU memory…")

        def done(res):
            sh._model_state({"loaded": False, "source": ""})
            sh.toast(str((res or {}).get("msg", res) if isinstance(res, dict) else res))

        sh.server.call("task.unload", None, done)

    def abort_job(self, server_name: str, job_id: str) -> None:
        srv = self.shell.servers.get(server_name)
        if srv is not None and job_id:
            srv.call("train.abort", {"id": job_id})

    def stop_server_rpc(self, srv, target_name: str, on_stopped: Callable[[], None]) -> None:
        sh = self.shell

        def _done(res):
            if isinstance(res, tuple):
                sh.toast(f"stop failed: {res[1]}", error=True)
            else:
                sh.toast(f"server '{target_name}' stopping…")
                on_stopped()

        srv.call("sys.stop", None, _done)

    def restart_server_rpc(self, srv, sname: str, on_restarting: Callable[[], None]) -> None:
        sh = self.shell

        def _done(res):
            if isinstance(res, tuple):
                sh.toast(f"restart failed: {res[1]}", error=True)
            else:
                sh.toast(f"server '{sname}' restarting…")
                self.abort_connection(sname)
                on_restarting()

        srv.call("sys.restart", None, _done)

    def kill_server_async(self, target_name: str, spec: dict | None, *, force: bool = False) -> None:
        sh = self.shell

        def _worker():
            try:
                target = (
                    spec
                    if (spec and spec.get("ssh"))
                    else ("local" if target_name in (LOCAL_INSTANCE_KEY, "local") else (spec or target_name))
                )
                res = kill_server(target, force=force)
                if res.get("warning"):
                    sh.note(target_name, res["warning"], error=True)
                elif res.get("already_stopped"):
                    sh.note(target_name, f"server '{target_name}' is not running", error=True)
                else:
                    pids = res.get("killed_pids") or []
                    pid_txt = f" (pids={pids})" if pids else ""
                    sh.note(target_name, f"terminated '{target_name}' via {res.get('method')}{pid_txt}")
                    sh.schedule_ui(lambda m=f"terminated '{target_name}' ({res.get('method')})": sh.toast(m))
            except Exception as exc:
                sh.note(target_name, f"kill failed: {exc}", error=True)

        threading.Thread(target=_worker, daemon=True).start()

    def probe_local_async(self, on_result: Callable[[dict], None], on_error: Callable[[str], None]) -> None:
        def _worker():
            try:
                st = server_status("local", timeout=1.0)
                self.shell.schedule_ui(lambda s=st: on_result(s))
            except Exception as exc:
                self.shell.schedule_ui(lambda e=str(exc): on_error(e))

        threading.Thread(target=_worker, daemon=True).start()

    def launch_local_async(
        self,
        action: str,
        py: str,
        assets: str,
        exclude_ports: set[int],
        on_done: Callable[..., None],
    ) -> None:
        def _worker():
            try:
                if action == "respawn":
                    res = respawn_server("local", force=True, python=py, assets=assets)
                else:
                    res = spawn_server(
                        "local",
                        python=py,
                        assets=assets,
                        force_respawn=False,
                        exclude_ports=exclude_ports,
                    )
                if res.get("blocked"):
                    self.shell.schedule_ui(
                        lambda: on_done(False, f"blocked local server detected (pid {res.get('pid')})")
                    )
                    return
                h = res.get("host") or "127.0.0.1"
                p = int(res["port"])
                label = f"Local server relaunched: {p}" if action == "respawn" else f"Local server: {p}"
                self.shell.schedule_ui(lambda: on_done(True, host=h, port=p, msg=label))
            except Exception as problem:
                self.shell.schedule_ui(lambda e=str(problem): on_done(False, f"cannot start local server: {e}"))

        threading.Thread(target=_worker, daemon=True).start()

    def sync_catalog(self) -> None:
        from matformer.logging.run_db import Catalog

        sh = self.shell
        state = {"waiting": 0, "done": 0}

        def finish():
            state["done"] += 1
            if state["done"] < state["waiting"]:
                return
            rows = Catalog().as_rows()
            for srv in sh.servers.values():
                if srv.up:
                    srv.call("catalog.upsert", {"rows": rows})
            sh.toast(i18n.t("shell.catalog_synced", count=len(rows)))
            if "runs" in sh.pages:
                sh.pages["runs"].catalog_reload()

        for name, srv in sh.servers.items():
            if srv.up:
                state["waiting"] += 1

                def _got(rows, n=name):
                    if rows and not isinstance(rows, tuple):
                        Catalog().replace_server(n, rows)
                    finish()

                srv.call("runs.list", None, _got)
        if not state["waiting"]:
            sh.toast(i18n.t("shell.no_server_connected"), error=True)

    # ── cross-page domain routing ────────────────────────────────────────────
    def open_file(self, path: str, server: str | None = None) -> None:
        sh = self.shell
        low = path.lower()
        kinds = sh.cfg.get("files", {})
        if low.endswith(tuple(kinds.get("config", (".yaml", ".yml")))):
            from matformer.interface.gui.core.files import open_config_viewer
            open_config_viewer(sh, path, server=server)
        elif low.endswith(tuple(kinds.get("stores", (".lmdb", ".duckdb", ".db")))):
            sh.open_store(path, "store_manager", server)
        elif low.endswith(tuple(kinds.get("weights", ()))) or "://" in path:
            sh.open_model(path, server)
        elif low.endswith(tuple(kinds.get("generative", (".pl",)))):
            sh.open_generative(path, server)
        elif low.endswith(tuple(kinds.get("data", ()))):
            sh.open_lazy_dataset(path, server)
        else:
            sh.open_properties(path, server)

    def build_local_instance_spec(self, host: str | None = None, port: int | None = None, assets: str = "") -> dict:
        base = fleet_mod.default_local_server()
        url = f"{host}:{int(port)}" if (host and port) else base["url"]
        spec = {
            **base,
            "name": LOCAL_INSTANCE_KEY,
            "url": url,
            "local_instance": True,
        }
        if assets:
            spec["assets"] = str(Path(assets).expanduser())
        return spec


@handler("sync_task_state")
def _h_sync_task_state(app, page, ctx):
    if hasattr(app, "ctrl"):
        app.ctrl.broadcast_task_state()


def run_command_steps(steps, *, on_step=None, on_line=None, cancel=None):
    return fleet_mod.run_steps(steps, on_step=on_step, on_line=on_line, cancel=cancel)


def open_documentation(app=None) -> str:
    import webbrowser
    from matformer.interface.gui.core.nav import docs_target
    url = docs_target()
    opened = webbrowser.open(url)
    if app is not None and hasattr(app, "toast"):
        app.toast(f"opened documentation: {url}" if opened else f"documentation URL: {url}")
    return url


def open_local_setup(app, default_python: str = "", default_assets: str = "", on_result=None):
    import os
    import sys
    from matformer.interface.gui.core.nav import resolve_python_path
    repo = Path(__file__).resolve().parents[4]
    venv_py = repo / ".venv" / "bin" / "python"
    py_guess = default_python or (str(venv_py) if venv_py.exists() else sys.executable)
    assets_guess = default_assets or os.environ.get("MATFORMER_ASSETS") or str(Path.home() / "matformer_assets")
    dspec = dict((specmod.app_cfg().get("dialog") or {}).get("local_setup") or {})
    result_box = {"data": None}

    def _on_action(_action, answers, _top):
        py = resolve_python_path(str(answers.get("local_python") or ""))
        raw_assets = str(answers.get("local_assets") or "").strip()
        assets = str(Path(raw_assets).expanduser()) if raw_assets else ""
        if not py:
            app.renderer.show_warning(app, "Missing Python", "Select a Python executable or venv.")
            return False
        if not assets:
            app.renderer.show_warning(app, "Missing folder", "Select an assets folder.")
            return False
        result_box["data"] = {"local_python": py, "local_assets": assets}
        if callable(on_result):
            on_result(result_box["data"])
        return True

    dlg = app.renderer.open_dialog(
        app, dspec,
        {"row": {"local_python": py_guess, "local_assets": assets_guess}, "_on_action": _on_action},
    )
    dlg._result_box = result_box
    return dlg


def open_server_picker(app, parent=None, on_pick=None, switch_active: bool = True):
    def _rows():
        rows = []
        for spec in app.server_specs:
            name = spec["name"]
            srv = app.servers.get(name)
            ssh = spec.get("ssh") or {}
            rows.append({
                "name": name,
                "target": ssh.get("host") or spec.get("url", ""),
                "role": spec.get("role") or ("cluster" if spec.get("cluster") else "standard"),
                "state": "connected" if (srv and srv.up) else "disconnected",
            })
        return rows

    def _add_new(picker_dlg):
        def _saved(spec, connect):
            if picker_dlg.winfo_exists():
                picker_dlg.refresh()
                if connect and spec:
                    if callable(on_pick):
                        on_pick(spec["name"])
                    picker_dlg.destroy()
        open_server_setup(app, on_save=_saved)

    def _picked(row):
        name = row["name"]
        if switch_active:
            app.set_server_name(name)
        app.do_connect(name)
        if callable(on_pick):
            on_pick(name)

    return app.renderer.open_item_picker(
        app, parent=parent,
        title="Connect to a server",
        columns=["name", "target", "role", "state"],
        rows_fn=_rows,
        accept_label="Connect",
        empty="No servers configured.",
        extra_button=("Configure new…", _add_new),
        on_pick=_picked,
    )


def _server_setup_seed(current: dict | None) -> dict:
    spec = dict(current or {})
    if not spec:
        return {
            "remote_port": 8765, "ssh_port": 22, "auth_mode": "ssh_default",
            "setup_mode": "manual", "root": "~/matformer", "python": "python3",
            "install_path": DEFAULT_INSTALL_PATH, "install_method": "rsync",
            "git_url": DEFAULT_REPO_URL, "venv_mode": "create", "auto_python": "python3",
            "pip_install": True, "extras": ["full"], "start": True,
            "role": "standard", "assets": DEFAULT_ASSETS_PATH,
        }
    ssh = spec.get("ssh") or {}
    seed = {
        "name": spec.get("name", ""),
        "api_key": spec.get("key", ""),
        "role": spec.get("role") or ("cluster" if spec.get("cluster") else "standard"),
        "install_path": DEFAULT_INSTALL_PATH,
        "install_method": "rsync",
        "git_url": DEFAULT_REPO_URL,
        "venv_mode": "create",
        "auto_python": "python3",
        "pip_install": True,
        "extras": ["full"],
        "start": True,
        "ssh_port": 22,
        "root": "~/matformer",
        "python": "python3",
    }
    if ssh:
        seed.update({
            "address": ssh.get("host", ""),
            "remote_port": int(ssh.get("remote_port", 8765)),
            "ssh_port": int(ssh.get("port", 22)),
            "auth_mode": ssh.get("auth_mode") or ("ssh_key" if ssh.get("key") else "ssh_default"),
            "key_path": ssh.get("key", ""),
            "user": ssh.get("user", fleet_mod.parse_address(ssh.get("host", ""))[0]),
            "ssh_command": ssh.get("ssh_command", ""),
            "setup_mode": "auto" if ssh.get("auto_install") or ssh.get("setup_mode") == "auto" else "manual",
            "root": ssh.get("root") or "~/matformer",
            "python": ssh.get("python") or "python3",
            "install_path": ssh.get("install_path") or ssh.get("root") or DEFAULT_INSTALL_PATH,
            "install_method": ssh.get("install_method") or "rsync",
            "git_url": ssh.get("git_url") or DEFAULT_REPO_URL,
            "venv_mode": ssh.get("venv_mode") or (
                "create" if ssh.get("auto_install") and str(ssh.get("python") or "").endswith("/.venv/bin/python")
                else ("existing" if ssh.get("auto_install") else "create")
            ),
            "auto_python": ssh.get("python") or "python3",
            "pip_install": bool(ssh.get("pip_install", True)),
            "extras": fleet_mod.normalize_install_extras(ssh.get("extras")),
            "start": bool(ssh.get("start", True)),
            "assets": ssh.get("assets") or spec.get("assets") or DEFAULT_ASSETS_PATH,
        })
    else:
        _user, host, port = fleet_mod.parse_address(spec.get("url", "127.0.0.1:8765"), 8765)
        seed.update({
            "auth_mode": "direct",
            "address": host,
            "remote_port": int(port),
            "assets": spec.get("assets") or DEFAULT_ASSETS_PATH,
        })
    return seed


def _build_server_spec(answers: dict, current: dict | None, *, allow_temp_name: bool = False) -> dict:
    current = dict(current or {})
    name = str(answers.get("name") or "").strip() or ("remote" if allow_temp_name else "")
    setup_mode = str(answers.get("setup_mode") or "manual")
    venv_mode = str(answers.get("venv_mode") or "create")
    python = (
        str(answers.get("auto_python") or "").strip()
        if (setup_mode == "auto" and venv_mode == "existing")
        else str(answers.get("python") or "").strip()
    )
    extras = list(answers.get("extras") or [])
    if "full" in extras:
        extras = ["full"]
    return fleet_mod.build_server_spec(
        name=name,
        address=str(answers.get("address") or "").strip(),
        remote_port=int(answers.get("remote_port") or 8765),
        auth_mode=str(answers.get("auth_mode") or "ssh_default"),
        ssh_port=int(answers.get("ssh_port") or 22),
        key_path=str(answers.get("key_path") or "").strip(),
        user=str(answers.get("user") or "").strip(),
        ssh_command=str(answers.get("ssh_command") or "").strip(),
        root=str(answers.get("root") or "~/matformer").strip(),
        python=python or "python3",
        assets=str(answers.get("assets") or DEFAULT_ASSETS_PATH).strip() or DEFAULT_ASSETS_PATH,
        role=str(answers.get("role") or "standard"),
        api_key=str(answers.get("api_key") or "").strip(),
        setup_mode=setup_mode,
        install_path=str(answers.get("install_path") or DEFAULT_INSTALL_PATH).strip() or DEFAULT_INSTALL_PATH,
        install_method=str(answers.get("install_method") or "rsync"),
        git_url=str(answers.get("git_url") or DEFAULT_REPO_URL).strip() or DEFAULT_REPO_URL,
        venv_mode=venv_mode,
        pip_install=bool(answers.get("pip_install", True)),
        extras=extras,
        start=bool(answers.get("start", True)),
        existing_url=current.get("url", "") if current.get("ssh") else "",
    )


def open_server_setup(app, current: dict | None = None, on_save=None):
    import copy
    old_name = (current or {}).get("name") or None
    dspec = copy.deepcopy((specmod.app_cfg().get("dialog") or {}).get("server_setup") or {})
    dep_groups = fleet_mod.optional_dependency_groups()
    ssh_dir = Path.home() / ".ssh"
    for field in dspec.get("fields", []):
        if field.get("name") == "extras":
            field["options"] = [
                {"value": g["name"], "label": g["name"], "doc": (g.get("description") or "").strip()[:78]}
                for g in dep_groups
            ]
        elif field.get("name") == "key_path" and ssh_dir.is_dir():
            field["initialdir"] = str(ssh_dir)

    state = {"result": None, "connect_after": False}

    def _on_action(action, answers, _top):
        if action == "install":
            try:
                spec = _build_server_spec(answers, current, allow_temp_name=True)
                steps = fleet_mod.build_install_steps(spec)
            except Exception as exc:
                app.renderer.show_warning(app, "Cannot install", str(exc))
                return False
            host = (spec.get("ssh") or {}).get("host", "remote")

            def _done(ok: bool, err: str):
                app.toast(f"installed Matformer on {host}" if ok else f"install failed: {err}", error=not ok)

            app.renderer.run_remote_commands(app, f"Install Matformer on {host}", steps, on_finish=_done)
            return True
        try:
            spec = _build_server_spec(answers, current, allow_temp_name=False)
        except Exception as exc:
            app.renderer.show_warning(app, "Invalid server configuration", str(exc))
            return False
        connect = (action == "save_connect")
        state["result"] = spec
        state["connect_after"] = connect
        if hasattr(app, "save_server_spec"):
            app.save_server_spec(spec, old_name=old_name, connect=connect)
        if callable(on_save):
            on_save(spec, connect)
        return True

    dlg = app.renderer.open_dialog(
        app, dspec,
        {
            "title": "Edit server" if old_name else "Configure server",
            "row": _server_setup_seed(current),
            "_on_action": _on_action,
        },
    )
    dlg._setup_state = state
    return dlg


# Re-export fleet helpers for setup/preferences dialogs so Layer 3 never imports server.fleet
servers_mod = fleet_mod
__all__ = [
    "AppController",
    "DEFAULT_ASSETS_PATH",
    "DEFAULT_INSTALL_PATH",
    "DEFAULT_REPO_URL",
    "HIDDEN_TASKS",
    "LOCAL_INSTANCE_KEY",
    "build_sync_commands",
    "clean_saved_servers",
    "collapse_items",
    "friendly_activity",
    "list_servers",
    "load_gui_preferences",
    "local_task_types",
    "open_documentation",
    "open_local_setup",
    "open_server_picker",
    "open_server_setup",
    "run_command_steps",
    "save_gui_preferences",
    "save_servers",
    "servers_mod",
    "write_remote_text",
]
