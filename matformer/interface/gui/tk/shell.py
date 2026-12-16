# matformer/interface/gui/main.py
"""Matformer Console — the desktop shell.   python -m matformer.interface.gui

Design system: theme.py (tokens, tiers, focus). Pages, menus, toolbar, themes, servers come from
config/app.toml; the Tasks group is generated from the local registry. One global server selector
(the toolbar pill) is shared by every page — the server you picked anywhere is the server
everywhere. The bottom dock (Jobs + Log) starts collapsed, shows a badge, opens itself when a job
starts or fails, and toggles with Ctrl+J. Every server callback is guarded: tracebacks go to the
Log, one-line red toasts to the status bar, and the UI never dies."""
import json
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time
import tomllib
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, ttk

os.environ.setdefault("MATFORMER_SERVER", "0")      # the GUI does not host a server

from matformer.interface.gui.core import nav as navmod
from matformer.interface.gui.core import spec as specmod
from matformer.interface.gui.core.page import AppHost, DeclarativePage, HANDLERS
from matformer.interface.gui.tk import theme
from matformer.interface.gui.tk.explorer import pick
from matformer.interface.gui.tk.theme import ICONS, icon, installed_themes
from matformer.interface.gui.tk.render import TkRenderer
from matformer.interface.gui.tk.server_setup import ServerSetupDialog
from matformer.interface.gui.tk.splash import ActionHub, LocalSetupDialog, ServerPickerDialog, open_documentation
from matformer.interface.gui.tk.widgets import Console, TableList, dismiss as widgets_dismiss, fit_dialog, popup
from matformer.interface.server import abort as remote_abort
from matformer.interface.server.client import Server
from matformer.interface.server.fleet import (
    clean_saved_servers as _clean_saved_servers,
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

ROOT = Path(__file__).resolve().parent.parent
HIDDEN_TASKS = {"sandbox_train"}
LOCAL_INSTANCE_KEY = "local_instance"


def local_task_types():
    try:
        from matformer.matformer_registry import registry
        return sorted(registry.get_registry_info(category="task")["task"]["variants"])
    except Exception:
        return list(specmod.app_cfg().get("tasks", {}).get("fallback", []))


# Every page is a spec in toml/pages; there is no hand-written page map any more.


def _mnemonic(label):
    return (label.replace("&", ""), label.index("&") - 1) if "&" in label else (label, None)


def _tk_accel(spec):
    mods = {"ctrl": "Control", "shift": "Shift", "alt": "Alt"}
    keys = {"/": "slash", ",": "comma", "+": "plus", "-": "minus", "escape": "Escape"}
    parts = []
    for p in spec.split("+"):
        low = p.lower()
        parts.append(mods.get(low) or keys.get(low) or (low if len(p) == 1 else p))
    return "<" + "-".join(parts) + ">"


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.cfg = tomllib.loads((ROOT / "toml" / "app.toml").read_text("utf-8"))
        self.settings = self._load_settings()
        self.title("Matformer Console")
        self.geometry(self.settings.get("geometry", "1440x880"))
        self.theme_name = self.settings.get("theme", self.cfg["default_theme"])
        self.appearance = {"family": "", "ui": 9, "mono": 9, "icon_theme": "auto",
                           **self.cfg.get("appearance", {}), **self.settings.get("appearance", {})}
        self._palette = theme.palette_of(self.cfg, self.theme_name)
        ICONS.set_theme(self.appearance.get("icon_theme", "auto"))
        self.events, self.paintables = queue.Queue(), []
        self.fm_mode = "icons"
        self._toast_job = None
        self.traffic_recording = False
        self._model_loaded = False
        self._model_source = ""
        self._server_models = {}
        self._model_bar_override = None     # None = auto by page, True/False = user forced
        self._local_instance_port = None
        servers = list_servers() or list(self.cfg["server"])
        self.server_var = tk.StringVar(value=servers[0]["name"])
        self.server_specs = servers
        self.servers = {}
        for index, spec in enumerate(servers):
            self.servers[spec["name"]] = self._make_server(spec, index=index)
        self.server_names = list(self.servers)
        self.set_theme(self.theme_name, save=False)
        self.renderer = TkRenderer(self)
        self.log_console = None
        self.shell = AppHost(self)
        self._global_shortcuts_bound = False
        self._build_pages()
        self._build_shell()
        self.report_callback_exception = self._callback_error
        self.bind_all("<Control-k>", lambda _e: self.do_command_palette())
        self.bind_all("<Control-Shift-L>", lambda _e: self.do_toggle_dock())
        self._poll()

    # ── settings / theme ───────────────────────────────────────────────────────
    def _load_settings(self):
        return load_gui_preferences()

    def _save_settings(self):
        try:
            data = {k: v for k, v in self.settings.items() if k != "servers"}
            data.update({"geometry": self.geometry(), "theme": self.theme_name,
                         "appearance": self.appearance})
            self.settings = data
            save_gui_preferences(data)
            save_servers(self.server_specs)
        except OSError:
            pass

    def palette(self):
        return self._palette

    def register_paintable(self, widget):
        self.paintables.append(widget)

    def set_theme(self, name, save=True):
        self.theme_name = name
        self._palette = theme.palette_of(self.cfg, name)
        theme.apply(self, name, self._palette, self.appearance)
        for w in self.paintables:
            if isinstance(w, tk.Text):
                theme.text_colors(w, self._palette)
            elif hasattr(w, "repaint"):
                try:
                    w.repaint(self._palette)
                except tk.TclError:
                    pass
        for menu in getattr(self, "_menus", []):
            try:
                menu.configure(**theme.menu_colors(self._palette))
            except tk.TclError:
                pass
        self._paint_pills()
        if save:
            self._save_settings()

    def set_appearance(self, **changes):
        self.appearance.update({k: v for k, v in changes.items() if v is not None})
        ICONS.set_theme(self.appearance.get("icon_theme", "auto"))
        self.set_theme(self.theme_name)
        self._save_settings()
        self.toast("appearance updated")

    def do_theme(self):
        names = list(self.cfg["themes"])
        self.set_theme(names[(names.index(self.theme_name) + 1) % len(names)])

    # ── global server ──────────────────────────────────────────────────────────
    def _make_server(self, spec: dict, index: int = 0) -> Server:
        url = spec.get("url")
        if not url:
            url = f"127.0.0.1:{21000 + index}" if spec.get("ssh") else "127.0.0.1:8765"
        resolver = None
        if spec.get("ssh"):
            spec_copy = dict(spec)

            def resolver(cancel=None, on_status=None, force_start=False, _s=spec_copy):
                conn = connect_server(_s, force_start=force_start, cancel=cancel, on_status=on_status)
                return conn["host"], int(conn["port"])

        srv = Server(spec["name"], url, self.events, key=spec.get("key"), trace=self._trace, resolver=resolver)
        srv.paused.set()  # NEVER autoconnect on startup; user explicitly connects
        return srv

    @property
    def server_name(self):
        return self.server_var.get()

    def set_server_name(self, name):
        if name in self.servers:
            self.server_var.set(name)
            self._server_changed()

    @property
    def server(self):
        return self.servers[self.server_var.get()]

    def server_of(self, name=None):
        return self.servers[name or self.server_var.get()]

    # ── pages (Tasks group from the local registry) ────────────────────────────
    def _build_pages(self):
        task_cfg = self.cfg.get("tasks", {})
        desc_tpl = task_cfg.get("description_template", "Run interactive {title} sessions on the loaded model.")
        task_descs = task_cfg.get("descriptions") or {}
        task_pages = []
        for t in local_task_types():
            if t in HIDDEN_TASKS:
                continue
            title = t.replace("_", " ").capitalize()
            desc = task_descs.get(t) or desc_tpl.format(title=title, task=t)
            task_pages.append({"id": f"task:{t}", "group": "Tasks", "title": title,
                               "kind": "task", "task_type": t, "description": desc})
        others = [p for p in self.cfg["pages"] if p.get("kind") != "task"]
        welcome = [p for p in others if p["id"] == "welcome"]
        launch = [p for p in others if p["id"] == "wizards"]
        rest = [p for p in others if p["id"] not in ("welcome", "wizards")]
        self.page_specs = welcome + launch + task_pages + rest

    # ── shell ──────────────────────────────────────────────────────────────────
    def _build_shell(self):
        self.menubar = ttk.Frame(self, style="MenuBar.TFrame")
        self.menubar.pack(fill="x", side="top")
        self._build_menus()

        tb = ttk.Frame(self)
        tb.pack(fill="x", padx=8, pady=(4, 0))
        for item in self.cfg.get("toolbar", []):
            steps = item.get("do", [])
            ttk.Button(tb, text=item["text"], style="Ghost.TButton",
                       command=lambda s=steps: self.shell.run(s)).pack(side="left", padx=1)
        ttk.Separator(tb, orient="vertical").pack(side="left", fill="y", padx=8)
        pill = ttk.Frame(tb)
        pill.pack(side="left")
        ttk.Label(pill, text="Server:", style="Muted.TLabel").pack(side="left", padx=(0, 4))
        self.pill_dot = tk.Canvas(pill, width=10, height=10, highlightthickness=0, bd=0,
                                  bg=self.palette()["bg"])
        self.pill_dot.pack(side="left", padx=(0, 3))
        self.pill_label_var = tk.StringVar(value=self._display_server_name(self.server_var.get()))
        self.pill = ttk.Menubutton(pill, textvariable=self.pill_label_var, style="Ghost.TButton", width=18)
        self.pill_menu = tk.Menu(self.pill, tearoff=0, **theme.menu_colors(self.palette()))
        self.pill["menu"] = self.pill_menu
        self.pill.pack(side="left")
        self.pill.bind("<Button-1>", lambda _e: self._rebuild_server_menu(), add="+")
        self.server_var.trace_add("write", lambda *_: self._sync_pill_label())
        self._rebuild_server_menu()
        self.conn_status = ttk.Label(pill, text="disconnected", style="Muted.TLabel")
        self.conn_status.pack(side="left", padx=(6, 4))
        self.conn_btn = ttk.Button(pill, text="Connect", style="Accent.TButton", width=10,
                                   command=self.do_toggle_connect)
        self.conn_btn.pack(side="left", padx=(0, 4))
        for w in (pill, self.pill, self.pill_dot):
            w.bind("<Button-3>", lambda e: self._pill_menu(e, self.server_var.get()))
        self.model_bar_btn = ttk.Button(tb, text="Model bar", style="Ghost.TButton",
                                        command=self.do_toggle_model_bar)
        self.model_bar_btn.pack(side="right", padx=(4, 0))
        self.dock_open = False

        # Connection-drop / dialing warning banner (hidden when connected or intentionally disconnected)
        self.disconnect_banner = ttk.Frame(self)
        self.disconnect_label = ttk.Label(self.disconnect_banner, text="", style="Warn.TLabel")
        self.disconnect_label.pack(side="left", padx=8, pady=3)
        ttk.Button(self.disconnect_banner, text="Abort", style="Danger.TButton",
                   command=self.do_disconnect).pack(side="right", padx=(4, 8), pady=2)
        ttk.Button(self.disconnect_banner, text="Reconnect", style="Accent.TButton",
                   command=self.do_connect).pack(side="right", padx=4, pady=2)
        self._conn_details = {}

        # Global Model Bar: shared across Tasks, Model Inspector, Steering & Activations
        self.model_bar = ttk.Frame(self)
        ttk.Label(self.model_bar, text="Model:", style="Head.TLabel").pack(side="left", padx=(0, 4))
        self.model_var = tk.StringVar(value="")
        self.model_entry = ttk.Entry(self.model_bar, textvariable=self.model_var)
        self.model_entry.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.model_entry.bind("<Return>", lambda _e: self.do_load_model())
        ttk.Button(self.model_bar, text="...", width=3, command=self._pick_model_path).pack(side="left", padx=(0, 6))
        self.model_action_btn = ttk.Button(self.model_bar, text="Load model", style="Accent.TButton",
                                           width=12, command=self._model_bar_action)
        self.model_action_btn.pack(side="left", padx=(0, 4))
        self.unload_btn = ttk.Button(self.model_bar, text="Unload", style="Danger.TButton", width=8,
                                     command=self.do_unload_model, state="disabled")
        self.unload_btn.pack(side="left", padx=(0, 6))
        self.model_chip = ttk.Label(self.model_bar, text="no model loaded", style="Muted.TLabel")
        self.model_chip.pack(side="left", padx=(4, 6))
        ttk.Button(self.model_bar, text="Inspector", style="Ghost.TButton",
                   command=lambda: self.select_page("internals")).pack(side="right")
        self._model_bar_visible = False

        # Pack bottom status/link bar BEFORE outer PanedWindow so the dock always sits above it
        status = ttk.Frame(self)
        status.pack(side="bottom", fill="x", padx=8, pady=(2, 3))
        self.status_bar = status
        self.activity_bar = ttk.Progressbar(status, mode="indeterminate", length=76)
        self._activity_running = False
        self.status_label = ttk.Label(status, text="ready", style="Muted.TLabel")
        self.status_label.pack(side="left")
        self._error_count = 0
        self.error_badge = ttk.Button(status, text="", style="Danger.TButton",
                                      command=self._open_errors)
        # Right-aligned live link telemetry: connected servers only + TX/RX throughput + UP/DN/SYNC dots
        self._link_frame = ttk.Frame(status)
        self._link_frame.pack(side="right")
        self.jobs_badge = ttk.Button(self._link_frame, text="Jobs", style="Ghost.TButton",
                                     command=self._open_jobs_dock)
        self.jobs_badge.pack(side="left", padx=(0, 8))
        self.connected_lbl = ttk.Label(self._link_frame, text="offline", style="Muted.TLabel")
        self.connected_lbl.pack(side="left", padx=(0, 8))
        self.link_speed_lbl = ttk.Label(self._link_frame, text="↑ 0 B/s  ↓ 0 B/s", style="Muted.TLabel")
        self.link_speed_lbl.pack(side="left", padx=(0, 8))
        self._link_dots = {}
        for key, caption in (("tx", "↑"), ("rx", "↓"), ("sync", "sync")):
            c = tk.Canvas(self._link_frame, width=10, height=10, highlightthickness=0, bd=0,
                          bg=self.palette()["bg"])
            c.pack(side="left", padx=(4, 2))
            lbl = ttk.Label(self._link_frame, text=caption, style="Muted.TLabel")
            lbl.pack(side="left", padx=(0, 2))
            self._link_dots[key] = (c, lbl)
        self._link_sample = {}      # server_name -> (monotonic_t, tx_bytes, rx_bytes)
        self._link_last_draw = 0.0
        self._link_rates = (0.0, 0.0)

        outer = ttk.PanedWindow(self, orient="vertical")
        outer.pack(side="top", fill="both", expand=True, padx=4, pady=4)
        self.outer = outer
        self.main_pane = ttk.PanedWindow(outer, orient="horizontal")
        outer.add(self.main_pane, weight=1)

        nav_holder = ttk.Frame(self.main_pane)
        self.main_pane.add(nav_holder, weight=0)
        self.nav = ttk.Treeview(nav_holder, show="tree", selectmode="browse")
        self.nav.pack(fill="both", expand=True)
        self.nav.column("#0", width=170)
        self.nav.bind("<<TreeviewSelect>>", self._on_nav)
        self.nav.bind("<Double-1>", self._on_nav_double)
        self.nav.bind("<Button-3>", self._on_nav_menu)

        self.stack = ttk.Frame(self.main_pane)
        self.main_pane.add(self.stack, weight=1)
        self.pages = {}
        for spec in self.page_specs:
            # A page is declarative when a spec of its own exists; the task pages all share one
            # spec and differ only in the title and the task the registry gave them.
            declared = specmod.spec_for(spec["id"]) or specmod.spec_for(spec["kind"])
            if declared is None or declared["page"].get("kind") == "python":
                raise RuntimeError(f"no declarative spec for page {spec['id']}")
            declared = specmod.with_nav(declared, spec)
            page = DeclarativePage(self, self.renderer, self.stack, declared)
            self.pages[spec["id"]] = page
        self.section_hub = ActionHub(self, self.stack, on_action=lambda steps, ctx: self.shell.run(steps, ctx))
        self._nav_sections = {}

        def _insert_nav_nodes(parent_iid, nodes, depth=0):
            for node in nodes:
                if node["kind"] == "page":
                    self.nav.insert(parent_iid, "end", iid=node["id"], text=node["title"])
                else:
                    sec_iid = f"section:{node['key']}"
                    self.nav.insert(parent_iid, "end", iid=sec_iid, text=node["title"], open=False)
                    self._nav_sections[node["key"]] = node
                    _insert_nav_nodes(sec_iid, node.get("children") or [], depth + 1)

        _insert_nav_nodes("", navmod.build_nav_tree(self.page_specs, self.cfg.get("sections")))
        for page in self.pages.values():
            if hasattr(page, "set_server"):
                page.set_server(self.server_var.get())

        self.dock_holder = ttk.Frame(outer, height=200)
        self.dock_holder.pack_propagate(False)
        self.dock = ttk.Notebook(self.dock_holder)
        self.dock.pack(fill="both", expand=True)
        self.jobs = TableList(self, self.dock, status_col="status", height=4)
        self.jobs.headings(["server", "id", "name", "project", "status", "step", "progress"])
        self.jobs.tree.bind("<Button-3>", self._jobs_menu)
        self.jobs.tree.bind("<Double-1>", lambda e: self._open_job(self.jobs.selected()))
        self.jobs.fill([], "no jobs on any server")
        self.dock.add(self.jobs, text="Jobs")
        self.log_tab = ttk.Frame(self.dock)
        log_bar = ttk.Frame(self.log_tab)
        log_bar.pack(fill="x", padx=4, pady=(2, 2))
        self._log_pause_btn = ttk.Button(log_bar, text="Pause log", style="Ghost.TButton",
                                         command=self._toggle_log_pause)
        self._log_pause_btn.pack(side="left", padx=(0, 4))
        ttk.Button(log_bar, text="Clear", style="Ghost.TButton",
                   command=lambda: self.log_console.clear()).pack(side="left", padx=(0, 4))
        self._log_pause_lbl = ttk.Label(log_bar, text="", style="Muted.TLabel")
        self._log_pause_lbl.pack(side="left", padx=4)
        self.log_console = Console(self, self.log_tab, height=6)
        self.log_console._on_pause_change = self._on_log_pause_change
        self.log_console.pack(fill="both", expand=True)
        self.dock.add(self.log_tab, text="Log")
        self.shell.refs["log"] = self.log_console
        self.traffic = Traffic(self, self.dock)
        self.dock.add(self.traffic, text="Console")
        self._dock_job_count = 0

        self.current = None
        self.show_welcome()
        self.toggle_dock(force=False)
        self.bind_all("<Button-1>", lambda e: widgets_dismiss(), add="+")

    def _display_server_name(self, name: str) -> str:
        if name == LOCAL_INSTANCE_KEY and self._local_instance_port:
            return f"Local server: {self._local_instance_port}"
        return str(name or "")

    def _sync_pill_label(self):
        if hasattr(self, "pill_label_var"):
            self.pill_label_var.set(self._display_server_name(self.server_var.get()))

    def _rebuild_server_menu(self):
        if not hasattr(self, "pill_menu"):
            return
        try:
            if not self.pill_menu.winfo_exists():
                return
        except tk.TclError:
            return
        self.pill_menu.configure(**theme.menu_colors(self.palette()))
        self.pill_menu.delete(0, "end")
        current = self.server_var.get()
        ui_size = int(self.appearance.get("ui", 9) or 9)
        ui_family = self.appearance.get("family") or "TkDefaultFont"
        bold_font = (ui_family, ui_size, "bold")
        has_local = LOCAL_INSTANCE_KEY in self.servers and self._local_instance_port is not None
        if has_local:
            mark = "● " if self.servers[LOCAL_INSTANCE_KEY].up else "○ "
            chk = "✓ " if current == LOCAL_INSTANCE_KEY else "   "
            self.pill_menu.add_command(
                label=f"{chk}{mark}Local server: {self._local_instance_port}",
                font=bold_font,
                command=lambda: self.set_server_name(LOCAL_INSTANCE_KEY),
            )
            if any(n != LOCAL_INSTANCE_KEY for n in self.server_names):
                self.pill_menu.add_separator()
        for name in self.server_names:
            if name == LOCAL_INSTANCE_KEY:
                continue
            srv = self.servers.get(name)
            mark = "● " if (srv and srv.up) else "○ "
            chk = "✓ " if current == name else "   "
            self.pill_menu.add_command(
                label=f"{chk}{mark}{name}",
                command=lambda n=name: self.set_server_name(n),
            )
        self._sync_pill_label()

    def _refresh_server_tables(self):
        for pid in ("server", "local"):
            pg = getattr(self, "pages", {}).get(pid)
            if pg is not None and "servers" in getattr(pg, "spec", {}).get("source", {}):
                pg.fetch(["servers"])

    def _paint_pills(self):
        self._rebuild_server_menu()
        self._refresh_server_tables()
        p = self.palette()
        if hasattr(self, "connected_lbl"):
            connected = [self._display_server_name(name) for name, srv in self.servers.items() if srv.up]
            if connected:
                self.connected_lbl.configure(
                    text="● " + " · ".join(connected), foreground=p["ok"])
            else:
                self.connected_lbl.configure(text="offline", foreground=p["faint"])
        cur = self.servers.get(self.server_var.get())
        if cur is not None and hasattr(self, "pill_dot"):
            self.pill_dot.configure(bg=p["bg"])
            self.pill_dot.delete("all")
            sname = self.server_var.get()
            dialing = (not cur.up) and (not cur.paused.is_set())
            color = p["ok"] if cur.up else (p["warn"] if dialing else p["faint"])
            self.pill_dot.create_oval(1, 1, 9, 9, fill=color, outline="")
            if hasattr(self, "conn_status"):
                detail = getattr(self, "_conn_details", {}).get(sname, {})
                if cur.up:
                    state_txt = "connected"
                    fg = p["ok"]
                elif dialing:
                    att = detail.get("attempts") or 0
                    stage = detail.get("stage") or ""
                    err = detail.get("error") or ""
                    if stage:
                        state_txt = stage
                    elif att > 1:
                        state_txt = f"reconnecting (#{att})…"
                    else:
                        state_txt = "connecting…"
                    fg = p["err"] if err else p["warn"]
                else:
                    err = detail.get("error") or ""
                    state_txt = "disconnected" if not err else "failed"
                    fg = p["err"] if err else p["muted"]
                self.conn_status.configure(text=state_txt, foreground=fg)
            if hasattr(self, "conn_btn"):
                if cur.up:
                    self.conn_btn.configure(text="Disconnect", style="Ghost.TButton")
                elif dialing:
                    self.conn_btn.configure(text="Abort", style="Danger.TButton")
                else:
                    self.conn_btn.configure(text="Connect", style="Accent.TButton")
        self._update_link_bar(force=True)
        self._update_window_title()

    def _update_window_title(self):
        sname = self.server_var.get()
        cur = self.servers.get(sname)
        state = "connected" if (cur and cur.up) else "offline"
        suffix = f" · {self._model_source}" if self._model_loaded and self._model_source else ""
        self.title(f"Matformer Console — {self._display_server_name(sname)} ({state}){suffix}")

    def _toggle_log_pause(self):
        if self.log_console is not None:
            self.log_console.toggle_pause()

    def _on_log_pause_change(self, paused: bool, buffered: int):
        if hasattr(self, "_log_pause_btn"):
            self._log_pause_btn.configure(text="Resume log" if paused else "Pause log")
        if hasattr(self, "_log_pause_lbl"):
            self._log_pause_lbl.configure(
                text=f"paused ({buffered} buffered)" if paused else "")

    def _update_model_bar_visibility(self):
        if not hasattr(self, "model_bar"):
            return
        cur = self.current or ""
        auto_show = cur.startswith("task:") or cur in ("internals", "steering", "activations")
        want = auto_show if self._model_bar_override is None else bool(self._model_bar_override)
        if want and not self._model_bar_visible:
            self.model_bar.pack(fill="x", padx=8, pady=(4, 0), before=self.outer)
            self._model_bar_visible = True
        elif not want and self._model_bar_visible:
            self.model_bar.pack_forget()
            self._model_bar_visible = False

    def _show_disconnect_banner(self, show: bool, message: str = ""):
        if not hasattr(self, "disconnect_banner"):
            return
        if show:
            self.disconnect_label.configure(text=message)
            if not self.disconnect_banner.winfo_ismapped():
                self.disconnect_banner.pack(fill="x", padx=8, pady=(4, 0), before=self.outer)
        elif self.disconnect_banner.winfo_ismapped():
            self.disconnect_banner.pack_forget()

    def _docked(self):
        """PanedWindow.panes() answers with paths, not widgets: compare those, or the dock can
        never be forgotten and never be re-added."""
        return str(self.dock_holder) in {str(pane) for pane in self.outer.panes()}

    def toggle_dock(self, force=None, height=None):
        """The dock is a pane of the vertical PanedWindow: it is added back at the bottom (never
        packed, which used to drop it above the pages) and sized by its sash."""
        self.dock_open = force if force is not None else not self.dock_open
        if not self.dock_open:
            if self._docked():
                self.outer.forget(self.dock_holder)
            return
        if not self._docked():
            self.outer.add(self.dock_holder, weight=0)
        self.update_idletasks()
        wanted = height or self.settings.get("dock_height", 210)
        self.settings["dock_height"] = wanted
        try:
            self.outer.sashpos(len(self.outer.panes()) - 2,
                               max(80, self.outer.winfo_height() - wanted))
            self._sash_set = True
        except tk.TclError:
            pass                                # sash not drawable yet: the next pump will set it

    def _pill_menu(self, e, name):
        srv = self.servers[name]
        dialing = (not srv.up) and (not srv.paused.is_set())
        m = tk.Menu(self, tearoff=0, **theme.menu_colors(self.palette()))
        if srv.up:
            m.add_command(label="Disconnect", command=lambda n=name: self.do_disconnect(n))
        elif dialing:
            m.add_command(label="Abort connection", command=lambda n=name: self.do_disconnect(n))
        else:
            m.add_command(label="Connect", command=lambda n=name: self.do_connect(n))
        m.add_command(label="Server panel", command=lambda: self.select_page("server"))
        m.add_command(label="Show Log & RPC traffic", command=self.reveal_log)
        popup(m, e.x_root, e.y_root)

    def _server_changed(self):
        sname = self.server_var.get()
        self._paint_pills()
        srv = self.servers.get(sname)
        detail = getattr(self, "_conn_details", {}).get(sname, {})
        dialing = srv is not None and (not srv.up) and (not srv.paused.is_set())
        if dialing:
            stage = detail.get("stage") or (f"reconnecting (#{detail.get('attempts') or 1})…")
            err = f": {detail['error']}" if detail.get("error") else ""
            self._show_disconnect_banner(True, f"{sname}: {stage}{err}")
        elif detail.get("state") == "failed" and detail.get("error"):
            self._show_disconnect_banner(True, f"Connection to '{sname}' failed: {detail['error']}")
        else:
            self._show_disconnect_banner(False)
        for key, page in self.pages.items():
            if hasattr(page, "set_server"):
                page.set_server(sname)
            if key == self.current and hasattr(page, "server_changed"):
                page.server_changed()
            elif hasattr(page, "mark_server_stale"):
                page.mark_server_stale()
            elif hasattr(page, "server_changed"):
                page.server_changed()
        cached = self._server_models.get(sname)
        if self.server.up:
            if cached is not None:
                self._model_state(cached, server_name=sname)
            else:
                self._model_state({"loaded": False, "source": ""}, server_name=sname)
            self.server.call("task.state", None,
                             lambda st, n=sname: self._model_state(st, server_name=n))
            page = self.pages.get(self.current)
            page and page.activated()
        else:
            self._model_state({"loaded": False, "source": ""}, server_name=sname)

    def _model_state(self, state, server_name=None):
        if not state or isinstance(state, tuple):
            return
        sname = server_name or self.server_var.get()
        self._server_models[sname] = dict(state)
        if sname != self.server_var.get():
            return
        loaded = bool(state.get("loaded"))
        source = state.get("source") or ""
        task_name = state.get("task") or ""
        self._model_loaded = loaded
        self._model_source = source
        if source and self.model_var.get() != source:
            self.model_var.set(source)
        chip_txt = (
            f"[{sname}] {source}" + (f" ({task_name})" if task_name else "")
            if loaded else f"[{sname}] no model loaded"
        )
        self.model_chip.configure(
            text=chip_txt,
            foreground=self.palette()["ok"] if loaded else self.palette()["muted"],
        )
        self.unload_btn.configure(state="normal" if loaded else "disabled")
        self.model_action_btn.configure(
            text="Switch model" if loaded else "Load model",
            style="Accent.TButton",
        )
        self._update_window_title()

    def _menu_button(self, title):
        """One top-level menu as a Menubutton + popup.

        Tk's own menu bar (`root.configure(menu=...)`) crashes Tk on this X server with
        `X Error: BadValue, ConfigureWindow`, so the bar is ordinary widgets. Accelerators,
        mnemonics and the popup contract are unchanged; the popups are themed like before.
        """
        label, under = _mnemonic(title)
        button = ttk.Menubutton(self.menubar, text=label, style="Menu.TMenubutton")
        menu = tk.Menu(button, tearoff=0, **theme.menu_colors(self.palette()))
        button["menu"] = menu
        button.pack(side="left", padx=(0, 2))
        self._menus.append(menu)
        letter = label[under] if under is not None else None
        if letter:
            def open_menu(_event, b=button, m=menu):
                m.tk_popup(b.winfo_rootx(), b.winfo_rooty() + b.winfo_height())
                return "break"
            try:
                self.bind_all(f"<Alt-KeyPress-{letter.lower()}>", open_menu)
            except tk.TclError:
                pass
        return menu

    def _page_menu_scope(self):
        cur = getattr(self, "current", None) or ""
        if cur.startswith("task:"):
            return "task"
        return cur

    def _build_menus(self):
        for child in self.menubar.winfo_children():
            child.destroy()
        self._menus = []
        base_menus = list(self.cfg.get("menu", []))
        scope = self._page_menu_scope()
        extra_menus = list((self.cfg.get("page_menus") or {}).get(scope, []))
        # Insert contextual page menus right before Help (last menu)
        if extra_menus and base_menus:
            combined = base_menus[:-1] + extra_menus + [base_menus[-1]]
        else:
            combined = base_menus + extra_menus
        bind_global = not getattr(self, "_global_shortcuts_bound", False)
        for entry in combined:
            menu = self._menu_button(entry["title"])
            for item in entry.get("items", []):
                if item == "-" or item.get("sep"):
                    menu.add_separator()
                    continue
                label, under = _mnemonic(item["label"])
                steps = item.get("do", [])
                shortcut = item.get("shortcut", "")
                menu.add_command(label=label, underline=under, accelerator=shortcut,
                                 command=lambda s=steps: self.shell.run(s))
                if shortcut and (bind_global or entry in extra_menus):
                    try:
                        self.bind_all(_tk_accel(shortcut),
                                      lambda e, s=steps: self.shell.run(s))
                    except tk.TclError:
                        pass
        self._global_shortcuts_bound = True

    # ── navigation / dispatch ──────────────────────────────────────────────────
    def _hide_all_views(self):
        if hasattr(self, "section_hub"):
            self.section_hub.place_forget()
        for page in self.pages.values():
            if hasattr(page, "view"):
                self.renderer.hide_page(page)
            else:
                page.place_forget()

    def _refresh_welcome(self):
        welcome_page = self.pages.get("welcome")
        if welcome_page is not None:
            welcome_page.fetch(["server_summary"])

    def show_welcome(self):
        if "welcome" in self.pages:
            self.select_page("welcome")
            self._refresh_welcome()

    def show_section(self, section_key):
        node = self._nav_sections.get(section_key)
        if node is None or not hasattr(self, "section_hub"):
            return
        self._hide_all_views()
        spec = navmod.section_hub_spec(node, self.cfg.get("sections"))
        self.section_hub.set_spec(spec)
        self.section_hub.place(relx=0, rely=0, relwidth=1, relheight=1)
        sec_iid = f"section:{section_key}"
        if self.nav.exists(sec_iid):
            self.nav.selection_set(sec_iid)
            self.nav.see(sec_iid)
        self.current = sec_iid
        self._update_model_bar_visibility()
        self._build_menus()

    def select_page(self, page_id):
        if page_id in self.pages:
            parent = self.nav.parent(page_id)
            while parent:
                self.nav.item(parent, open=True)
                parent = self.nav.parent(parent)
            self.nav.selection_set(page_id)
            self.nav.see(page_id)

    def _on_nav_double(self, event):
        row_id = self.nav.identify_row(event.y)
        if row_id and row_id.startswith("section:"):
            self.show_section(row_id.split(":", 1)[1])

    def _on_nav(self, _e):
        sel = self.nav.selection()
        if not sel or sel[0] not in self.pages:
            return
        self._hide_all_views()
        page = self.pages[sel[0]]
        if hasattr(page, "view"):
            self.renderer.show_page(page)
        else:
            page.place(relx=0, rely=0, relwidth=1, relheight=1)
        self.current = sel[0]
        self._update_model_bar_visibility()
        self._build_menus()
        try:
            if self.server.up or sel[0] in ("welcome", "local", "server", "wizards"):
                page.activated()
        except Exception as problem:
            self._page_error(problem)

    def _on_nav_menu(self, event):
        row_id = self.nav.identify_row(event.y)
        if not row_id or row_id not in self.pages:
            return
        spec_entry = next((p for p in self.page_specs if p["id"] == row_id), {"title": row_id})
        m = tk.Menu(self, tearoff=0, **theme.menu_colors(self.palette()))
        m.add_command(label=f"Open {spec_entry.get('title', row_id)}",
                      command=lambda pid=row_id: self.select_page(pid))
        m.add_command(label="Detach in new window",
                      command=lambda pid=row_id: self.do_detach_window(pid))
        m.tk_popup(event.x_root, event.y_root)

    def _page_error(self, problem):
        self.log("GUI", traceback.format_exc())
        self.toast(f"{type(problem).__name__}: {problem}", error=True)

    def _callback_error(self, kind, value, trace):
        """A widget callback raised: keep the message and the full traceback in the Log instead of
        letting Tk print to a terminal nobody may be looking at. The app keeps running."""
        text = "".join(traceback.format_exception(kind, value, trace))
        self.log("GUI", text)
        try:
            self.toast(f"{kind.__name__}: {value}", error=True)
        except tk.TclError:
            pass

# ── shell verbs (menus and toolbar name these, never a method) ─────────────
    def do_quit(self):
        self.destroy()

    def do_connect(self, name=None, *, force_start: bool = False):
        target_name = name or self.server_var.get()
        srv = self.servers.get(target_name)
        if srv is None:
            return
        self._conn_details[target_name] = {"stage": "connecting…", "error": "", "attempts": 0, "state": "connecting"}
        if target_name == self.server_var.get():
            self._show_disconnect_banner(True, f"{target_name}: connecting… (click Abort to cancel)")
        srv.connect(force_start=force_start)
        self._paint_pills()
        self.status(f"connecting to {target_name}…")

    def do_disconnect(self, name=None):
        target_name = name or self.server_var.get()
        srv = self.servers.get(target_name)
        if srv is None:
            return
        was_dialing = (not srv.up) and (not srv.paused.is_set())
        try:
            remote_abort(target_name)
        except Exception:
            pass
        srv.disconnect()
        self._conn_details[target_name] = {"stage": "", "error": "", "attempts": 0, "state": "disconnected"}
        if target_name == self.server_var.get():
            self._show_disconnect_banner(False)
        self._paint_pills()
        verb = "aborted connection to" if was_dialing else "disconnected from"
        self.log(target_name, f"{verb} {target_name}")
        self.toast(f"{verb} {target_name}")

    def do_toggle_connect(self):
        srv = self.server
        if srv.up or not srv.paused.is_set():
            self.do_disconnect()
        else:
            self.do_connect()

    def do_toggle_model_bar(self):
        self._model_bar_override = not self._model_bar_visible
        self._update_model_bar_visibility()

    def _pick_model_path(self):
        p = self.browse("", tuple(self.cfg.get("files", {}).get("weights", ())))
        if p:
            self.model_var.set(p)

    def _model_bar_action(self):
        self.do_load_model()

    def do_load_model(self, path=None, task=None):
        if not self.server.up:
            return self.toast(f"{self.server_name} is not connected — press Connect first", error=True)
        model_path = (path if path is not None else self.model_var.get()).strip()
        if not model_path:
            return self.toast("enter a checkpoint path or hf:// model id", error=True)
        self.model_var.set(model_path)
        active_task = task or (self.current.split(":", 1)[1] if (self.current or "").startswith("task:") else "generation")
        if self._model_loaded:
            self.status(f"unloading {self._model_source} and loading {model_path}…")
        else:
            self.status(f"loading {model_path}…")
        self.log("MODEL", f"{'replacing ' + self._model_source + ' -> ' if self._model_loaded else 'loading '}{model_path}")
        self.begin_request(self.server_name, "task.load")

        def done(res):
            err = res[1] if isinstance(res, tuple) else None
            tb = res[2] if isinstance(res, tuple) and len(res) > 2 else None
            self.end_request(self.server_name, "task.load", error=err)
            if err:
                self.toast(f"load failed: {err}", error=True)
                self.renderer.show_error(self, "Cannot load model", str(err), detail=tb)
                return
            self.toast(f"loaded {model_path}")
            sname = self.server_name
            self.server.call("task.state", None, lambda st, n=sname: self._model_state(st, server_name=n))
            page = self.pages.get(self.current)
            if page is not None and hasattr(page, "refresh"):
                page.refresh()

        self.server.call("task.load", {"model": model_path, "task": active_task}, done)

    def do_preferences(self):
        PrefsDialog(self)

    def do_settings(self):
        self.do_preferences()

    def do_welcome(self):
        self.show_welcome()

    def do_welcome_launch_local(self):
        self.do_start_local_server(ask_if_missing=True, on_ready=lambda: self.select_page("wizards"))

    def do_welcome_connect_server(self):
        ServerPickerDialog(self, parent=self, on_pick=lambda _name: self.select_page("wizards"))

    def do_welcome_configure_server(self):
        dlg = ServerSetupDialog(self, app=self)
        self.wait_window(dlg)
        self._refresh_welcome()
        if dlg.result and dlg.connect_after:
            self.select_page("wizards")

    def do_configure_server(self):
        ServerSetupDialog(self, app=self)

    def do_open_docs(self):
        open_documentation(self)

    def save_server_spec(self, spec: dict, old_name: str = None, connect: bool = False):
        name = spec["name"]
        specs = list(self.server_specs)
        replaced = False
        for i, existing in enumerate(specs):
            if existing["name"] in (old_name, name):
                specs[i] = spec
                replaced = True
                break
        if not replaced:
            specs.append(spec)
        self.server_specs = specs
        if old_name and old_name != name and old_name in self.servers:
            old_srv = self.servers.pop(old_name)
            remote_abort(old_name)
            old_srv.shutdown()
        if name in self.servers:
            old_srv = self.servers[name]
            remote_abort(name)
            old_srv.shutdown()
        srv = self._make_server(spec, index=len(self.servers))
        self.servers[name] = srv
        self.server_names = [LOCAL_INSTANCE_KEY] + [n for n in self.servers if n != LOCAL_INSTANCE_KEY] \
            if LOCAL_INSTANCE_KEY in self.servers else list(self.servers)
        self._rebuild_server_menu()
        self._save_settings()
        self._refresh_welcome()
        local_page = getattr(self, "pages", {}).get("local")
        if local_page is not None:
            local_page.fetch(["servers"])
        if connect:
            self.server_var.set(name)
            self._server_changed()
            self.do_connect(name)
        else:
            self._paint_pills()
            self.toast(f"saved server '{name}'")

    def delete_server_spec(self, name: str):
        self.server_specs = [s for s in self.server_specs if s["name"] != name]
        srv = self.servers.pop(name, None)
        remote_abort(name)
        if srv is not None:
            srv.shutdown()
        self.server_names = [LOCAL_INSTANCE_KEY] + [n for n in self.servers if n != LOCAL_INSTANCE_KEY] \
            if LOCAL_INSTANCE_KEY in self.servers else list(self.servers)
        self._rebuild_server_menu()
        if self.server_var.get() == name and self.server_names:
            self.server_var.set(self.server_names[0])
            self._server_changed()
        self._save_settings()
        self._refresh_welcome()
        local_page = getattr(self, "pages", {}).get("local")
        if local_page is not None:
            local_page.fetch(["servers"])

    def do_refresh_page(self):
        if self.current and self.current in self.pages:
            self.pages[self.current].activated()

    def do_open_config(self):
        p = self.browse("", tuple(self.cfg["files"]["config"]))
        if p:
            self.open_config(p)

    def do_open_file(self):
        p = self.browse()
        if p:
            self.open_file(p)

    def do_open_dataset(self):
        p = self.browse("", ())
        if p:
            self.open_dataset(p)

    def do_export_console(self):
        self.traffic.export()

    def do_console(self):
        self.toggle_dock(force=True)
        self.dock.select(self.traffic)

    def do_show_failures(self):
        self.pages["commands"].show_failures()

    def do_toggle_theme(self):
        self.do_theme()

    def do_unload_model(self):
        if not self.server.up:
            return
        self.status("unloading model and freeing GPU memory…")
        def done(res):
            self._model_state({"loaded": False, "source": ""})
            self.toast(str((res or {}).get("msg", res) if isinstance(res, dict) else res))
        self.server.call("task.unload", None, done)

    def _ask_existing_local_server(self, st: dict) -> str:
        """Modal guard when a local Matformer server is already running or blocked.

        Returns one of: 'connect', 'respawn', or 'cancel'.
        """
        choice = {"value": "cancel"}
        dlg = tk.Toplevel(self)
        is_blocked = bool(st.get("blocked"))
        dlg.title("Blocked local server" if is_blocked else "Local server already running")
        dlg.transient(self)
        dlg.grab_set()
        dlg.configure(bg=self.palette()["bg"])

        host = st.get("host") or "127.0.0.1"
        port = st.get("port") or "?"
        pid = st.get("pid") or "?"
        if is_blocked:
            msg = (
                f"An unresponsive Matformer server process was detected on {host} "
                f"at port {port} (PID {pid}).\n\n"
                "Do you want to terminate it and relaunch a fresh local server?"
            )
        else:
            msg = (
                f"There is already a Matformer server running on {host} "
                f"at port {port} (PID {pid}).\n\n"
                "Choose whether to connect to the running server or terminate and relaunch it."
            )

        body = ttk.Frame(dlg, padding=14)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text=dlg.title(), style="Head.TLabel").pack(anchor="w", pady=(0, 6))
        ttk.Label(body, text=msg, wraplength=440, justify="left").pack(anchor="w", pady=(0, 12))

        btns = ttk.Frame(body)
        btns.pack(fill="x")

        def _pick(val: str):
            choice["value"] = val
            dlg.destroy()

        if not is_blocked:
            ttk.Button(btns, text="Connect", style="Accent.TButton",
                       command=lambda: _pick("connect")).pack(side="right", padx=(6, 0))
        ttk.Button(btns, text="Terminate & Relaunch", style="Danger.TButton",
                   command=lambda: _pick("respawn")).pack(side="right", padx=(6, 0))
        ttk.Button(btns, text="Cancel", style="Ghost.TButton",
                   command=lambda: _pick("cancel")).pack(side="right")

        dlg.bind("<Escape>", lambda _e: _pick("cancel"))
        dlg.protocol("WM_DELETE_WINDOW", lambda: _pick("cancel"))
        fit_dialog(dlg, 480, 0)
        self.wait_window(dlg)
        return choice["value"]

    def _attach_local_instance(self, host: str, port: int, assets: str = ""):
        self._local_instance_port = int(port)
        spec = {
            "name": LOCAL_INSTANCE_KEY,
            "url": f"{host}:{int(port)}",
            "role": "standard",
            "local_instance": True,
        }
        if assets:
            spec["assets"] = str(Path(assets).expanduser())
        self.save_server_spec(spec, old_name=LOCAL_INSTANCE_KEY, connect=True)

    def _active_local_ports(self) -> set[int]:
        ports: set[int] = set()
        for name, srv in self.servers.items():
            if name == LOCAL_INSTANCE_KEY:
                continue
            if srv.up and srv.host in ("127.0.0.1", "localhost", "::1") and srv.port:
                ports.add(int(srv.port))
        return ports

    def do_start_local_server(self, ask_if_missing: bool = False, on_ready=None):
        """Probe/spawn a local server asynchronously so the Tk UI never freezes."""
        if getattr(self, "_local_spawning", False):
            self.toast("local server launch already in progress…")
            return False
        self._local_spawning = True
        saved_py = self.settings.get("local_python") or os.environ.get("MATFORMER_LOCAL_PYTHON") or ""
        saved_assets = self.settings.get("local_assets") or ""
        exclude_ports = self._active_local_ports()
        self.status("checking local server…")

        def _finish(ok: bool, err: str = "", host: str = "127.0.0.1", port: int = 0, msg: str = ""):
            self._local_spawning = False
            if not self.winfo_exists():
                return
            if not ok:
                self.status("ready")
                if err:
                    self.toast(err, error=True)
                return
            self._attach_local_instance(host, int(port), assets=self.settings.get("local_assets") or saved_assets)
            self.status("ready")
            if msg:
                self.toast(msg)
            if callable(on_ready):
                on_ready()

        def _ensure_setup() -> tuple[bool, str, str]:
            py = self.settings.get("local_python") or os.environ.get("MATFORMER_LOCAL_PYTHON") or ""
            assets = self.settings.get("local_assets") or ""
            if ask_if_missing and (not py or not assets):
                dlg = LocalSetupDialog(self, py, assets)
                self.wait_window(dlg)
                if not dlg.result:
                    return False, py, assets
                self.settings.update(dlg.result)
                self._save_settings()
                py = self.settings.get("local_python") or ""
                assets = self.settings.get("local_assets") or ""
            return True, py, assets

        def _launch_bg(action: str, py: str, assets: str):
            verb = "Relaunching" if action == "respawn" else "Launching"
            self.status(f"{verb.lower()} local server…")
            self.toast(f"{verb} local server…")

            def _worker():
                try:
                    if action == "respawn":
                        res = respawn_server("local", force=True, python=py, assets=assets)
                    else:
                        res = spawn_server(
                            "local", python=py, assets=assets,
                            force_respawn=False, exclude_ports=exclude_ports,
                        )
                    if res.get("blocked"):
                        self.after(0, lambda: _finish(False, f"blocked local server detected (pid {res.get('pid')})"))
                        return
                    h = res.get("host") or "127.0.0.1"
                    p = int(res["port"])
                    label = f"Local server relaunched: {p}" if action == "respawn" else f"Local server: {p}"
                    self.after(0, lambda: _finish(True, host=h, port=p, msg=label))
                except Exception as problem:
                    self.after(0, lambda e=str(problem): _finish(False, f"cannot start local server: {e}"))

            threading.Thread(target=_worker, daemon=True).start()

        def _after_probe(st: dict):
            if not self.winfo_exists():
                self._local_spawning = False
                return
            if st["state"] in ("running", "blocked"):
                action = self._ask_existing_local_server(st)
                if action == "cancel":
                    return _finish(False)
                if action == "connect":
                    return _finish(
                        True,
                        host=st.get("host") or "127.0.0.1",
                        port=int(st["port"]),
                        msg=f"Connected to local server: {st['port']}",
                    )
                if action == "respawn":
                    ok_setup, py, assets = _ensure_setup()
                    if not ok_setup:
                        return _finish(False)
                    return _launch_bg("respawn", py, assets)
            ok_setup, py, assets = _ensure_setup()
            if not ok_setup:
                return _finish(False)
            _launch_bg("spawn", py, assets)

        def _probe_worker():
            try:
                st = server_status("local", timeout=1.0)
                self.after(0, lambda s=st: _after_probe(s))
            except Exception as exc:
                self.after(0, lambda e=str(exc): _finish(False, f"local server check failed: {e}"))

        threading.Thread(target=_probe_worker, daemon=True).start()
        return True

    def do_start_server(self):
        spec = next((s for s in self.server_specs if s["name"] == self.server_name), {})
        if self.server.up:
            self.toast(f"server '{self.server_name}' is already running")
            return
        if spec.get("ssh"):
            self.do_connect(self.server_name, force_start=True)
            return
        self.do_start_local_server()

    def do_stop_server(self, name: str = None, *, force: bool = False):
        target_name = name or self.server_name
        srv = self.servers.get(target_name)
        if srv is None:
            return
        spec = next((s for s in self.server_specs if s["name"] == target_name), None)
        if not force and srv.up:
            def _done(res):
                if isinstance(res, tuple):
                    self.toast(f"stop failed: {res[1]}", error=True)
                else:
                    self.toast(f"server '{target_name}' stopping…")
                    self.do_disconnect(target_name)
            srv.call("sys.stop", None, _done)
            return

        label = "force-killing (SIGKILL)" if force else "stopping"
        self.toast(f"{label} '{target_name}'…")
        if force:
            self.do_disconnect(target_name)

        def _kill_bg():
            try:
                target = spec if (spec and spec.get("ssh")) else (
                    "local" if target_name in (LOCAL_INSTANCE_KEY, "local") else (spec or target_name)
                )
                res = kill_server(target, force=force)
                if res.get("warning"):
                    self.note(target_name, res["warning"], error=True)
                elif res.get("already_stopped"):
                    self.note(target_name, f"server '{target_name}' is not running", error=True)
                else:
                    pids = res.get("killed_pids") or []
                    pid_txt = f" (pids={pids})" if pids else ""
                    self.note(target_name, f"terminated '{target_name}' via {res.get('method')}{pid_txt}")
                    self.after(0, lambda m=f"terminated '{target_name}' ({res.get('method')})": self.toast(m))
            except Exception as exc:
                self.note(target_name, f"kill failed: {exc}", error=True)

        threading.Thread(target=_kill_bg, daemon=True).start()

    def do_force_kill_server(self, name: str = None):
        self.do_stop_server(name=name, force=True)

    def do_restart_server(self):
        srv = self.server
        spec = next((s for s in self.server_specs if s["name"] == srv.name), {})
        if srv.up:
            sname = srv.name
            def _done(res):
                if isinstance(res, tuple):
                    self.toast(f"restart failed: {res[1]}", error=True)
                else:
                    self.toast(f"server '{sname}' restarting…")
                    remote_abort(sname)
                    srv.disconnect()
                    self._paint_pills()
                    self.after(1500, lambda n=sname: self.do_connect(n, force_start=True))
            srv.call("sys.restart", None, _done)
            return
        if spec.get("ssh"):
            self.do_connect(srv.name, force_start=True)
        else:
            self.do_start_local_server()

    def do_detach_window(self, page_id=None, title=None):
        """Open any declarative workbench (Tasks, Activations, Vectors, Inspector, Runs, etc.)
        in an independent floating Toplevel window without leaving the current page."""
        target = page_id or self.current or "activations"
        spec_entry = next((p for p in self.page_specs if p["id"] == target), {"id": target, "title": target, "kind": target})
        declared = specmod.spec_for(target) or specmod.spec_for(spec_entry.get("kind", ""))
        if declared is None:
            self.toast(f"cannot detach '{target}'", error=True)
            return None
        declared = specmod.with_nav(declared, spec_entry)
        win = tk.Toplevel(self)
        win_title = title or f"{declared['page'].get('title', target)} — {self.server_name}"
        win.title(win_title)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        dw, dh = min(1120, int(sw * 0.82)), min(720, int(sh * 0.80))
        win.geometry(f"{dw}x{dh}")
        win.minsize(min(640, int(sw * 0.60)), min(420, int(sh * 0.52)))
        win.configure(bg=self.palette()["bg"])
        page = DeclarativePage(self, self.renderer, win, declared)
        if hasattr(page, "view"):
            page.view.pack(fill="both", expand=True)
        if hasattr(page, "set_server"):
            page.set_server(self.server_name)
        self._detached_windows = getattr(self, "_detached_windows", [])
        self._detached_windows.append((win, page))

        def _cleanup(_e=None):
            self._detached_windows = [(w, p) for w, p in self._detached_windows if w is not win]

        win.bind("<Destroy>", _cleanup, add="+")
        if self.server.up:
            try:
                page.activated()
            except Exception as problem:
                self._page_error(problem)
        return win

    def do_detach_activations(self):
        return self.do_detach_window("activations", title=f"Activation Visualization — {self.server_name}")

    def do_detach_vectors(self):
        return self.do_detach_window("steering", title=f"Vectors & Steering — {self.server_name}")

    def do_detach_inspector(self):
        return self.do_detach_window("internals", title=f"Model Inspector — {self.server_name}")

    def do_detach_runs(self):
        return self.do_detach_window("runs", title=f"Runs & Plots — {self.server_name}")

    def do_sync_catalog(self):
        """Merge every connected server's runs into the local sqlite catalog, and push the merged
        view back: offline laptops keep seeing all runs, servers keep knowing about each other."""
        from matformer.logging.run_db import Catalog
        state = {"waiting": 0, "done": 0}

        def finish():
            state["done"] += 1
            if state["done"] < state["waiting"]:
                return
            rows = Catalog().as_rows()
            for srv in self.servers.values():
                if srv.up:
                    srv.call("catalog.upsert", {"rows": rows})
            self.toast(f"run catalog synced ({len(rows)} runs)")
            self.pages["runs"].catalog_reload()

        for name, srv in self.servers.items():
            if srv.up:
                state["waiting"] += 1
                srv.call("runs.list", None,
                         lambda rows, n=name: rows and not isinstance(rows, tuple)
                         and (Catalog().replace_server(n, rows), finish()))
        if not state["waiting"]:
            self.toast("no server connected", error=True)

    def do_command_palette(self):
        CommandPalette(self)

    def do_about(self):
        from tkinter import messagebox
        messagebox.showinfo("Matformer Console", "Matformer Console")

    def do_toggle_dock(self):
        self.toggle_dock()

    @property
    def active_task_page(self):
        """The page the Task menu acts on: a task page is one whose spec names a task type."""
        def is_task(page):
            return bool(getattr(page, "spec", {}).get("page", {}).get("task_type"))
        cur = self.pages.get(self.current)
        if cur is not None and is_task(cur):
            return cur
        return next((p for p in self.pages.values() if is_task(p)), None)

    # ── cross-page actions ─────────────────────────────────────────────────────
    def open_file(self, path, server=None):
        low = path.lower()
        kinds = self.cfg.get("files", {})
        if low.endswith(tuple(kinds.get("config", (".yaml", ".yml")))):
            from matformer.interface.gui.core.files import open_config_viewer
            open_config_viewer(self, path, server=server)
        elif low.endswith(tuple(kinds.get("stores", (".lmdb", ".duckdb", ".db")))):
            self.open_store(path, "store_manager", server)
        elif low.endswith(tuple(kinds.get("weights", ()))) or "://" in path:
            self.open_model(path, server)
        elif low.endswith(tuple(kinds.get("generative", (".pl",)))):
            self.open_generative(path, server)
        elif low.endswith(tuple(kinds.get("data", ()))):
            self.open_lazy_dataset(path, server)
        else:
            self.open_properties(path, server)

    def open_properties(self, path, server=None):
        from matformer.interface.gui.core.files import open_properties_dialog
        open_properties_dialog(self, path, server=server)

    def do_sync_files(self, initial_path=""):
        from matformer.interface.gui.tk.explorer import RsyncDialog
        RsyncDialog(self, self, initial_path=initial_path)

    def open_lazy_dataset(self, path, server=None):
        if server in self.servers:
            self.server_var.set(server)
        self.select_page("mdat")
        page = self.pages["mdat"]
        page.set_value("lazy_path", path)
        page.data["lazy_loaded"] = True
        page.data["lazy_offset"] = 0
        tabs = page.refs.get("data_tabs")
        if tabs is not None:
            self.renderer.select_tab(tabs, 1)
        page.fetch(["lazy_docs", "lazy_info"])

    def open_store(self, path, page_id="activations", server=None):
        if server in self.servers:
            self.server_var.set(server)
        if page_id not in self.pages:
            return
        self.select_page(page_id)
        page = self.pages[page_id]
        if page_id == "store_manager":
            page.set_value("sm_path", path)
            page.run([{"handler": "sm_inspect"}], {})
            return
        page.set_value("store_filename", path)
        page.run([{"handler": "store_open"}], {})

    def open_generative(self, path, server=None):
        if server in self.servers:
            self.server_var.set(server)
        if "generative" not in self.pages:
            return
        self.select_page("generative")
        page = self.pages["generative"]
        page.run_action("open", {"path": path})

    def open_config(self, path, server=None):
        if server in self.servers:
            self.server_var.set(server)
        self.select_page("config")
        page = self.pages["config"]
        if not page.run_action("open", {"path": path}):
            page.fetch()

    def open_model(self, path, server=None):
        if server in self.servers:
            self.server_var.set(server)
        page = self.active_task_page
        if page is not None:
            self.select_page(next(pid for pid, p in self.pages.items() if p is page))
        self.do_load_model(path)

    def open_dataset(self, path, server=None):
        if server in self.servers:
            self.server_var.set(server)
        self.select_page("mdat")
        page = self.pages["mdat"]
        page.set_value("container", path)
        page.run_action("open", {"path": path})

    def annotate_file(self, path, server=None):
        if server in self.servers:
            self.server_var.set(server)
        self.renderer.open_wizard(self, "annotate", {"input": path})

    def start_training(self, config_path, server=None, overrides=None):
        if server in self.servers:
            self.server_var.set(server)
        self.select_page("training")
        page = self.pages["training"]
        page.set_value("config_path", config_path)
        if overrides is not None:
            page.data["overrides"] = overrides
        page.run_action("add_config")
        page.run_action("queue")

    def show_run(self, run_id):
        self.select_page("runs")
        self.pages["runs"].focus_run(run_id)

    def browse(self, root="", exts=()):
        return pick(self, self, root, tuple(exts), self.server_var.get())

    def copy(self, path):
        self.clipboard_clear()
        self.clipboard_append(str(path))
        self.toast(f"copied: {path}")

    def status(self, msg):
        self.status_label.configure(text=msg, foreground=self.palette()["text"])

    def toast(self, msg, error=False):
        full = str(msg or "").strip()
        if not full:
            return
        if not hasattr(self, "status_label"):
            return self.log("GUI", full)
        p = self.palette()
        first = (full.splitlines() or [full])[0]
        short = first[:180] + (" …(full text in the Log)" if len(full) > 180 or "\n" in full else "")
        self.status_label.configure(text=short, foreground=p["err"] if error else p["text"])
        if self._toast_job:
            self.after_cancel(self._toast_job)
            self._toast_job = None
        if error:
            self.log("ERROR", full)
            self.record_error(self.server_name, "error", full)
            self._toast_job = self.after(10000, lambda: self.status_label.configure(
                text="ready", foreground=p["muted"]))
        else:
            self._toast_job = self.after(8000, lambda: self.status_label.configure(
                text="ready", foreground=p["muted"]))

    def reveal_log(self):
        """Errors are not transient: the dock opens on the Log tab so the cause stays readable."""
        self.toggle_dock(force=True)
        self.dock.select(getattr(self, "log_tab", self.log_console))

    def record_error(self, server, method, error):
        self._error_count = getattr(self, "_error_count", 0) + 1
        if hasattr(self, "error_badge"):
            n = self._error_count
            self.error_badge.configure(text=f"{n} error" if n == 1 else f"{n} errors")
            if not self.error_badge.winfo_ismapped():
                self.error_badge.pack(side="left", padx=(10, 0))

    def _open_errors(self):
        self._error_count = 0
        if hasattr(self, "error_badge") and self.error_badge.winfo_ismapped():
            self.error_badge.pack_forget()
        self.reveal_log()

    def _friendly_activity(self, method: str) -> str:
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

    @staticmethod
    def _fmt_rate(bps: float) -> str:
        if bps < 1024:
            return f"{int(bps)} B/s"
        if bps < 1024 * 1024:
            return f"{bps / 1024:.1f} KB/s"
        return f"{bps / (1024 * 1024):.1f} MB/s"

    def _update_link_bar(self, force: bool = False):
        if not hasattr(self, "_link_dots"):
            return
        now = time.monotonic()
        if not force and (now - self._link_last_draw) < 0.25:
            return
        self._link_last_draw = now
        p = self.palette()
        sname = self.server_var.get()
        srv = self.servers.get(sname)
        snap = srv.traffic_snapshot() if srv is not None and hasattr(srv, "traffic_snapshot") else None
        if snap is None:
            return
        prev = self._link_sample.get(sname)
        if prev is None or (now - prev[0]) >= 0.45:
            if prev is not None and (now - prev[0]) > 0.05:
                dt = now - prev[0]
                tx_rate = max(0.0, (snap["tx_bytes"] - prev[1]) / dt)
                rx_rate = max(0.0, (snap["rx_bytes"] - prev[2]) / dt)
                self._link_rates = (tx_rate, rx_rate)
            else:
                self._link_rates = (0.0, 0.0)
            self._link_sample[sname] = (now, snap["tx_bytes"], snap["rx_bytes"])

        up = snap["up"]
        paused = snap["paused"]
        inflight = snap["inflight"]
        queued = snap["queued"]
        tx_active = (now - snap["tx_last"]) < 0.85
        rx_active = (now - snap["rx_last"]) < 0.85
        recent_err = (now - snap["last_error_at"]) < 2.0

        if not up:
            tx_c = rx_c = sync_c = p["err"] if (not paused or recent_err) else p["faint"]
            speed_txt = "↑ 0 B/s  ↓ 0 B/s"
        else:
            tx_c = p["err"] if recent_err else (p["warn"] if queued > 0 else (p["ok"] if tx_active else p["faint"]))
            rx_c = p["ok"] if rx_active else (p["warn"] if inflight > 0 else p["faint"])
            sync_c = p["warn"] if (inflight > 0 or queued > 0) else p["ok"]
            speed_txt = f"↑ {self._fmt_rate(self._link_rates[0])}  ↓ {self._fmt_rate(self._link_rates[1])}"

        self.link_speed_lbl.configure(
            text=speed_txt,
            foreground=p["text"] if (up and (self._link_rates[0] > 0 or self._link_rates[1] > 0)) else p["muted"],
        )
        for key, color in (("tx", tx_c), ("rx", rx_c), ("sync", sync_c)):
            canvas, _lbl = self._link_dots[key]
            canvas.configure(bg=p["bg"])
            canvas.delete("all")
            canvas.create_oval(1, 1, 9, 9, fill=color, outline="")

    def _update_activity(self):
        """Keep the bottom activity strip honest: show live in-flight server work + elapsed seconds."""
        if not hasattr(self, "activity_bar") or not hasattr(self, "status_label"):
            return
        busy = []
        for sname, srv in self.servers.items():
            for method, elapsed in srv.inflight_snapshot():
                if method in ("jobs.log", "rpc.failures"):
                    continue
                busy.append((sname, method, elapsed))
        if busy:
            busy.sort(key=lambda item: -item[2])
            sname, method, elapsed = busy[0]
            label = self._friendly_activity(method)
            extra = f" (+{len(busy) - 1})" if len(busy) > 1 else ""
            secs = f" ({int(elapsed)}s)" if elapsed >= 1.0 else ""
            if not self._activity_running:
                self.activity_bar.pack(side="left", padx=(0, 8), before=self.status_label)
                self.activity_bar.start(14)
                self._activity_running = True
            self.status_label.configure(
                text=f"{sname}: {label}{secs}{extra}", foreground=self.palette()["accent"])
        elif self._activity_running:
            self.activity_bar.stop()
            self.activity_bar.pack_forget()
            self._activity_running = False
            if not self._toast_job:
                self.status_label.configure(text="ready", foreground=self.palette()["muted"])

    def begin_request(self, server, method):
        """A user action left for the server: say so until the answer comes back."""
        self._inflight = getattr(self, "_inflight", 0) + 1
        self._update_activity()
        self.log("RPC", f"{server} → {method}")

    def end_request(self, server, method, error=None):
        self._inflight = max(0, getattr(self, "_inflight", 0) - 1)
        self._update_activity()
        if error:
            self.status_label.configure(text=f"{server}: {method} failed",
                                        foreground=self.palette()["err"])
            return
        if hasattr(self, "status_label") and not self._inflight and not self._activity_running:
            self.status_label.configure(text="ready", foreground=self.palette()["muted"])

    # ── server traffic ─────────────────────────────────────────────────────────
    def note(self, server, text, error=False):
        """Report something from a worker thread. Tk may only be touched by the main thread, so
        this goes through the event queue and is delivered by the pump."""
        self.events.put((server, "__error__" if error else "__note__", text))

    def _poll(self):
        if not self.winfo_exists():
            return
        try:
            while True:
                sname, kind, data = self.events.get_nowait()
                if kind == "__result__":
                    rid, result = data
                    srv = self.servers.get(sname)
                    cb = srv.pending.pop(rid, None) if srv else None
                    if cb:
                        try:
                            cb(result)
                        except Exception:
                            self._page_error(Exception(traceback.format_exc()))
                elif kind == "__conn_status__":
                    info = dict(data or {})
                    state = info.get("state", "")
                    err = info.get("error", "")
                    att = int(info.get("attempts") or 0)
                    stage = info.get("stage", "")
                    url = info.get("url", "")
                    self._conn_details[sname] = {"stage": stage, "error": err, "attempts": att, "state": state}
                    self._paint_pills()
                    if sname == self.server_var.get():
                        if state == "connected" or (state == "disconnected" and not err):
                            self._show_disconnect_banner(False)
                        elif state == "failed":
                            self._show_disconnect_banner(True, f"Connection to '{sname}' failed: {err}")
                        elif state in ("connecting", "reconnecting"):
                            if stage:
                                self._show_disconnect_banner(True, f"{sname}: {stage}")
                            elif err:
                                self._show_disconnect_banner(
                                    True, f"Reconnecting to '{sname}' ({url}, attempt #{att}): {err}")
                            elif att > 1:
                                self._show_disconnect_banner(
                                    True, f"Reconnecting to '{sname}' ({url}, attempt #{att})…")
                elif kind == "__state__":
                    if data:
                        self._conn_details[sname] = {"stage": "", "error": "", "attempts": 0, "state": "connected"}
                    self._paint_pills()
                    self.log(sname, "connected" if data else "disconnected")
                    if data:
                        if sname == self.server_var.get():
                            self._show_disconnect_banner(False)
                        self.servers[sname].call("jobs.watch")
                        self.servers[sname].call(
                            "task.state", None,
                            lambda st, n=sname: self._model_state(st, server_name=n))
                        if sname == self.server_var.get():
                            cur = self.pages.get(self.current)
                            if cur is not None:
                                cur.activated()
                        jobs_page = self.pages.get("jobs")
                        if jobs_page is not None:
                            jobs_page.refresh()
                    elif sname == self.server_var.get() and not self.servers[sname].paused.is_set():
                        err = (self._conn_details.get(sname) or {}).get("error") or ""
                        suffix = f": {err}" if err else ""
                        self._show_disconnect_banner(True, f"Connection to '{sname}' lost{suffix}. Reconnecting…")
                elif kind == "__note__":
                    self.log(sname, data)
                elif kind == "__error__":
                    self.toast(f"{sname}: {data}", error=True)
                elif kind == "__dead__":
                    for rid, cb in data.items():
                        try:
                            cb(("error", "connection lost"))
                        except Exception:
                            self.log("GUI", traceback.format_exc())
                else:
                    self.on_event(sname, kind, data)
        except queue.Empty:
            pass
        finally:
            if self.dock_open and not getattr(self, "_sash_set", False) and self.outer.winfo_height() > 120:
                try:
                    self.outer.sashpos(len(self.outer.panes()) - 2,
                                       self.outer.winfo_height() - self.settings.get("dock_height", 210))
                    self._sash_set = True
                except tk.TclError:
                    pass
            if self.traffic.recording:
                self.traffic.flush()
            self._update_activity()
            self._update_link_bar()
            self.after(60, self._poll)

    def _trace(self, server, line):
        """Called by the client threads for every command and answer: cheap, Tk-free, dropped
        unless the Console tab is recording."""
        self.traffic.record(server, line)

    def _open_jobs_dock(self):
        if self.dock_open and self.dock.select() == str(self.jobs):
            self.toggle_dock(force=False)
        else:
            self.toggle_dock(force=True)
            self.dock.select(self.jobs)

    def _update_jobs_badge(self):
        if not hasattr(self, "jobs_badge"):
            return
        rows = getattr(self.jobs, "rows", None) or []
        active = sum(1 for r in rows if r.get("status") in ("queued", "starting", "running", "cancelling"))
        failed = sum(1 for r in rows if r.get("status") == "failed")
        if active and failed:
            text = f"Jobs ({active} active, {failed} failed)"
        elif active:
            text = f"Jobs ({active} active)"
        elif failed:
            text = f"Jobs ({failed} failed)"
        else:
            text = "Jobs"
        self.jobs_badge.configure(text=text)

    def on_event(self, server, name, data):
        if name == "job":
            self.jobs.upsert("id", {"server": server, **data})
            self.log("JOB", f"{server}: {data.get('id')} {data.get('status')}"
                            + (f" step={data.get('step')}" if data.get("step") else ""))
            self._update_jobs_badge()
            status = data.get("status")
            if status in ("starting", "failed", "done"):
                label = f"{server}: job {data.get('id')} {status}"
                if hasattr(self, "status_label"):
                    p = self.palette()
                    self.status_label.configure(
                        text=label,
                        foreground=p["err"] if status == "failed" else p["text"],
                    )
        elif name == "task_state":
            self.log("SERVER", f"{server}: model {data.get('source') or 'unloaded'}"
                               f" task {data.get('task')}")
            self._model_state(data, server_name=server)
            for page in list(self.pages.values()) + [p for _w, p in getattr(self, "_detached_windows", [])]:
                if hasattr(page, "task_state"):
                    page.task_state(data)
        elif name == "error":
            self.toast(f"{server}: {data}", error=True)
        for page in list(self.pages.values()) + [p for _w, p in getattr(self, "_detached_windows", [])]:
            if hasattr(page, "on_event"):
                try:
                    page.on_event(server, name, data)
                except Exception:
                    self.log("GUI", traceback.format_exc())

    def log(self, source, msg):
        if self.log_console is not None:
            self.log_console.put(f"{time.strftime('%H:%M:%S')}  [{source}] {msg}\n")

    def _jobs_menu(self, e):
        row = self.jobs.selected()
        if not row:
            return
        m = tk.Menu(self, tearoff=0, **theme.menu_colors(self.palette()))
        m.add_command(label="Open in Jobs", command=lambda: self._open_job(row))
        m.add_command(label="Abort job",
                      command=lambda: self.servers[row["server"]].call("train.abort", {"id": row["id"]}))
        m.add_command(label="Copy id", command=lambda: self.copy(row["id"]))
        popup(m, e.x_root, e.y_root)

    def _open_job(self, row):
        if not row:
            return
        self.select_page("jobs")
        self.pages["jobs"].focus_job(row.get("id"), row.get("server"))

    def destroy(self):
        self._save_settings()
        for s in self.servers.values():
            s.shutdown()
        super().destroy()


class CommandPalette(tk.Toplevel):
    """Every server command, searchable, runnable: the power-user back door."""

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title("Commands")
        self.geometry("640x480")
        self.transient(app)
        top = ttk.Frame(self)
        top.pack(fill="x", padx=8, pady=8)
        self.filter = ttk.Entry(top)
        self.filter.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.filter.bind("<KeyRelease>", lambda e: self._show())
        self.filter.bind("<Return>", lambda e: self._run())
        self.filter.bind("<Escape>", lambda e: self.destroy())
        self.list = tk.Listbox(self, font=("TkFixedFont", 9))
        self.list.pack(fill="both", expand=True, padx=8)
        self.args = ttk.Entry(self)
        self.args.pack(fill="x", padx=8, pady=6)
        self.args.insert(0, '{}')
        ttk.Button(self.args, text="Run", width=5, command=self._run).pack(side="right")
        self.list.bind("<Double-1>", lambda e: self._run())
        self.all = []
        app.server.call("rpc.list", None, self._loaded)
        self.filter.focus_set()

    def _loaded(self, cmds):
        if cmds and not isinstance(cmds, tuple):
            self.all = cmds
            self._show()

    def _show(self):
        t = self.filter.get().lower()
        self.list.delete(0, "end")
        for c in self.all:
            if t in c["name"] or t in c["doc"].lower():
                self.list.insert("end", f"{c['name']:<26} {c['doc']}")

    def _run(self):
        i = self.list.curselection()
        if not i:
            return
        method = self.all[i[0]]["name"]
        try:
            params = json.loads(self.args.get() or "{}")
        except json.JSONDecodeError as problem:
            return self.app.toast(f"params must be JSON: {problem}", error=True)
        self.app.server.call(method, params, lambda r: (self.app.log("CMD", f"{method} -> {r}"),
                                                        self.app.toast(f"{method} done")))


class PrefsDialog(tk.Toplevel):
    """Preferences: Servers (full CRUD: add / edit / delete / test) and Appearance (palette,
    fonts, icon theme). Saved to $MATFORMER_ASSETS/preferences/ (servers.json & gui_preferences.json)."""

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title("Preferences")
        self.geometry("640x520")
        self.transient(app)
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=10, pady=10)
        self._servers_tab(nb)
        self._appearance_tab(nb)
        ttk.Button(self, text="Close", command=self.destroy).pack(anchor="e", padx=10, pady=(0, 10))
        fit_dialog(self, 640, 0)

    def _servers_tab(self, nb):
        tab = ttk.Frame(nb)
        nb.add(tab, text="Servers")
        self.table = TableList(self.app, tab, on_double=self._edit, height=8)
        self.table.headings(["name", "url", "ssh"])
        self._refresh_rows()
        self.table.pack(fill="both", expand=True, padx=8, pady=8)
        row = ttk.Frame(tab)
        row.pack(fill="x", padx=8, pady=4)
        ttk.Button(row, text="Add…", command=self._add).pack(side="left")
        ttk.Button(row, text="Edit…", command=self._edit).pack(side="left", padx=4)
        ttk.Button(row, text="Delete", style="Danger.TButton", command=self._delete).pack(side="left")
        ttk.Button(row, text="Test connection", command=self._test).pack(side="right")

    def _list(self):
        return _clean_saved_servers(self.app.server_specs) or self.app.cfg["server"]

    def _refresh_rows(self):
        self.table.fill([{"name": s["name"], "url": s.get("url", ""),
                          "ssh": s.get("ssh", {}).get("host", "")} for s in self._list()],
                        "No servers configured.")

    def _store(self, servers):
        self.app.server_specs = list(servers)
        self.app._save_settings()
        self._refresh_rows()

    def _selected(self):
        row = self.table.selected()
        return row["name"] if row else None

    def _add(self):
        dlg = ServerSetupDialog(self, app=self.app)
        self.wait_window(dlg)
        if dlg.result:
            self._refresh_rows()

    def _edit(self, *_):
        name = self._selected()
        if not name:
            return
        current = next(s for s in self._list() if s["name"] == name)
        dlg = ServerSetupDialog(self, app=self.app, current=current)
        self.wait_window(dlg)
        if dlg.result:
            self._refresh_rows()

    def _delete(self):
        name = self._selected()
        if name:
            self.app.delete_server_spec(name)
            self._refresh_rows()

    def _test(self):
        name = self._selected()
        if not name:
            return
        s = next(x for x in self._list() if x["name"] == name)
        self.app.toast(f"probing '{name}'…")

        def _probe():
            try:
                st = server_status(s, timeout=2.5)
                msg = f"{name}: {st['state']}" + (f" (port {st['port']}, pid {st['pid']})" if st.get("pid") else "")
                self.app.after(0, lambda m=msg, err=(st["state"] in ("blocked", "port_busy")): self.app.toast(m, error=err))
            except Exception as problem:
                self.app.after(0, lambda p=str(problem): self.app.toast(f"{name}: {p}", error=True))

        threading.Thread(target=_probe, daemon=True).start()

    def _appearance_tab(self, nb):
        tab = ttk.Frame(nb)
        nb.add(tab, text="Appearance")
        a = self.app.appearance
        form = ttk.Frame(tab)
        form.pack(fill="x", padx=14, pady=14)
        form.columnconfigure(1, weight=1, minsize=220)
        r = 0

        def row(label, widget):
            nonlocal r
            ttk.Label(form, text=label).grid(row=r, column=0, sticky="w", pady=4)
            widget.grid(row=r, column=1, sticky="ew", pady=4)
            r += 1

        self.cb_theme = ttk.Combobox(form, values=list(self.app.cfg["themes"]), state="readonly")
        self.cb_theme.set(self.app.theme_name)
        self.cb_theme.bind("<<ComboboxSelected>>", lambda e: self.app.set_theme(self.cb_theme.get()))
        row("Palette:", self.cb_theme)
        from tkinter import font as tkfont
        fams = [""] + sorted(set(tkfont.families(self.app)))
        self.cb_font = ttk.Combobox(form, values=fams)
        self.cb_font.set(a.get("family", ""))
        row("Font family (empty = auto):", self.cb_font)
        self.ui_size = ttk.Spinbox(form, from_=7, to=14, width=5)
        self.ui_size.set(str(a["ui"]))
        row("UI font size:", self.ui_size)
        self.mono_size = ttk.Spinbox(form, from_=7, to=16, width=5)
        self.mono_size.set(str(a["mono"]))
        row("Console font size:", self.mono_size)
        self.cb_icons = ttk.Combobox(form, values=["auto", "none"] + installed_themes(),
                                     state="readonly")
        self.cb_icons.set(a.get("icon_theme", "auto"))
        row("Icon theme (freedesktop):", self.cb_icons)
        ttk.Button(tab, text="Apply",
                   command=lambda: self.app.set_appearance(
                       family=self.cb_font.get(), icon_theme=self.cb_icons.get(),
                       ui=int(self.ui_size.get() or 9), mono=int(self.mono_size.get() or 9))
                   ).pack(anchor="w", padx=14, pady=4)


class ServerDialog(tk.Toplevel):
    """Add/edit one server: plain url or full ssh block (host, port, remote_port, python,
    matformer root, start + tunnel flags)."""

    def __init__(self, parent, current=None):
        super().__init__(parent)
        self.title("Server")
        self.geometry("440x360")
        self.transient(parent)
        self.result = None
        cur = current or {"name": "", "url": "127.0.0.1:8765"}
        ssh = cur.get("ssh") or {}
        form = ttk.Frame(self)
        form.pack(fill="both", expand=True, padx=12, pady=12)
        form.columnconfigure(1, weight=1)
        fields = [("name", cur["name"]), ("url", cur.get("url", "")), ("key", cur.get("key", "")),
                  ("ssh.host", ssh.get("host", "")), ("ssh.port", str(ssh.get("port", 22))),
                  ("ssh.remote_port", str(ssh.get("remote_port", 8765))),
                  ("ssh.key", ssh.get("key", "")),
                  ("ssh.python", ssh.get("python", "python3")), ("ssh.root", ssh.get("root", "")),
                  ("ssh.assets", ssh.get("assets", ""))]
        self.entries = {}
        for i, (key, value) in enumerate(fields):
            ttk.Label(form, text=key.replace("ssh.", "ssh · ") + ":").grid(row=i, column=0, sticky="w", pady=3)
            e = ttk.Entry(form)
            e.insert(0, value)
            e.grid(row=i, column=1, sticky="ew", pady=3)
            self.entries[key] = e
        self.start_var = tk.BooleanVar(value=ssh.get("start", True))
        ttk.Checkbutton(form, text="start the server remotely if nothing answers",
                        variable=self.start_var).grid(row=len(fields), column=1, sticky="w")
        btns = ttk.Frame(self)
        btns.pack(fill="x", padx=12, pady=8)
        ttk.Button(btns, text="Save", style="Accent.TButton", command=self._save).pack(side="right", padx=4)
        ttk.Button(btns, text="Cancel", command=self.destroy).pack(side="right")
        fit_dialog(self, 460, 0)

    def _save(self):
        g = lambda k: self.entries[k].get().strip()
        spec = {"name": g("name"), "url": g("url")}
        if g("key"):
            spec["key"] = g("key")
        if g("ssh.host"):
            spec["ssh"] = {"host": g("ssh.host"), "port": int(g("ssh.port") or 22),
                           "remote_port": int(g("ssh.remote_port") or 8765),
                           "key": g("ssh.key"), "python": g("ssh.python") or "python3",
                           "root": g("ssh.root") or ".", "assets": g("ssh.assets"),
                           "start": bool(self.start_var.get())}
        if spec["name"]:
            self.result = spec
        self.destroy()


# The menu bar and toolbar name verbs, not methods. These are the app-level ones; a page or a
# second frontend registers its own under the same names.
SHELL_VERBS = ("quit", "welcome", "welcome_launch_local", "welcome_connect_server",
               "welcome_configure_server", "configure_server", "open_docs", "connect", "disconnect",
               "toggle_connect", "toggle_model_bar", "load_model", "preferences", "refresh_page",
               "open_config", "open_file", "open_dataset", "export_console", "console",
               "show_failures", "toggle_theme", "unload_model", "start_local_server",
               "start_server", "stop_server", "force_kill_server", "restart_server",
               "detach_window", "detach_activations", "detach_vectors", "detach_inspector",
               "detach_runs", "command_palette", "about", "sync_catalog", "toggle_dock")
for _name in SHELL_VERBS:
    HANDLERS[_name] = (lambda n: lambda app, page, ctx: getattr(app, "do_" + n)())(_name)


def main():
    try:
        App().mainloop()
    except Exception:
        import traceback
        from pathlib import Path as _Path
        crash = _Path.home() / ".matformer" / "gui-crash.log"
        crash.parent.mkdir(parents=True, exist_ok=True)
        crash.write_text(traceback.format_exc(), "utf-8")
        print(traceback.format_exc())
        raise


if __name__ == "__main__":
    sys.exit(main())


# matformer/interface/gui/traffic.py
"""Console: what actually crossed the wire. Every command sent to a server, every answer, error and
event that came back, with the GUI's own tracebacks — the place to look when something fails and
the status bar said only one line.

Off by default and bounded: a training tail or a dataset browse moves a lot of JSON, and a log you
cannot silence is a log you turn off anyway. Rendered in batches, only while it is visible."""
import time
import tkinter as tk
from tkinter import filedialog, ttk

from matformer.interface.gui.tk.widgets import Console

MAX_LINES = 3000


class Traffic(ttk.Frame):
    """A console of server traffic: record toggle, bounded buffer, export."""

    def __init__(self, app, parent):
        super().__init__(parent)
        self.app, self.on, self.buffer = app, False, []
        self._line_count = 0
        head = ttk.Frame(self)
        head.pack(fill="x", pady=(0, 3))
        self.switch = ttk.Checkbutton(head, text="Record", command=lambda: self.set(self.switch.instate(["selected"])))
        self.switch.pack(side="left")
        self.count = ttk.Label(head, text="0 lines", style="Muted.TLabel")
        self.count.pack(side="left", padx=8)
        ttk.Button(head, text="Clear", style="Ghost.TButton", width=6, command=self.clear).pack(side="left")
        ttk.Button(head, text="Export…", style="Ghost.TButton", command=self.export).pack(side="left", padx=4)
        send = ttk.Frame(self)
        send.pack(fill="x", pady=(3, 3))
        ttk.Label(send, text="RPC").pack(side="left")
        self.method = ttk.Entry(send, width=24)
        self.method.pack(side="left", padx=(4, 2))
        self.method.insert(0, "task.state")
        self.params = ttk.Entry(send)
        self.params.pack(side="left", fill="x", expand=True, padx=2)
        self.params.insert(0, "{}")
        ttk.Button(send, text="Send", style="Accent.TButton", width=6,
                   command=self.send).pack(side="left", padx=2)
        self.view = Console(app, self, height=6)
        self.view.pack(fill="both", expand=True)

    @property
    def recording(self):
        return self.on

    def set(self, on):
        """The one way to turn recording on or off, from this widget or from the Local page."""
        self.on = bool(on)
        self.app.traffic_recording = self.on
        if self.switch.instate(["selected"]) != self.on:
            self.switch.state(["selected"] if self.on else ["!selected"])
        self.app.toast("console recording" if self.on else "console idle")

    def toggle(self):
        self.set(self.on)

    def record(self, server, line):
        """Called from the client threads: never touches Tk, only appends."""
        if not self.recording:
            return
        self.buffer.append(f"{time.strftime('%H:%M:%S')}  {server}  {line}")
        del self.buffer[:-MAX_LINES]

    def flush(self):
        """Called by the UI pump: moves what the threads appended into the text, in one go."""
        if not self.buffer:
            return
        lines, self.buffer = self.buffer, []
        for line in lines:
            self.view.put(line + "\n", "err" if " ✗ " in line else None)
        self._line_count = min(MAX_LINES, self._line_count + len(lines))
        self.count.configure(text=f"{self._line_count} lines")

    def clear(self):
        self.buffer.clear()
        self._line_count = 0
        self.view.clear()
        self.count.configure(text="0 lines")

    def export(self):
        path = filedialog.asksaveasfilename(defaultextension=".log", initialfile="console.log",
                                            filetypes=[("Text", "*.log"), ("Text", "*.txt")])
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.view.text.get("1.0", "end"))
        self.app.toast(f"console exported to {path}")

    def send(self):
        import json
        method = self.method.get().strip()
        if not method:
            return
        try:
            params = json.loads(self.params.get() or "{}")
        except json.JSONDecodeError as problem:
            self.view.put(f"{method}: params must be JSON: {problem}\n", "err")
            return
        self.view.put(f"→ {method} {json.dumps(params)}\n", "meta")

        def done(result):
            import json as _json
            if isinstance(result, tuple):
                self.view.put(f"✗ {result[1]}\n", "err")
            else:
                self.view.put(_json.dumps(result, indent=1, default=str) + "\n")
        self.app.server.call(method, params, done)

    def repaint(self, p):
        pass
