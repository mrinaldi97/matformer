import shlex
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from matformer.interface.gui.tk.widgets import Console, ScrollBox, fit_dialog
from matformer.interface.server import fleet as servers_mod
from matformer.interface.server.fleet import (
    DEFAULT_ASSETS_PATH,
    DEFAULT_INSTALL_PATH,
    DEFAULT_REPO_URL,
    build_sync_steps as build_sync_commands,  # noqa: F401
)


class InstallOutputDialog(tk.Toplevel):
    """Non-blocking streaming output window for remote installation/sync (delegates to servers.run_steps)."""

    def __init__(self, parent, app, title: str, steps: list[tuple[str, list[str]]], on_finish=None):
        super().__init__(parent)
        self.app = app
        self.steps = steps
        self.on_finish = on_finish
        self._cancel = threading.Event()
        self._running = True
        self._backgrounded = False

        self.title(title)
        self.transient(parent)
        self.minsize(620, 380)

        footer = ttk.Frame(self)
        footer.pack(side="bottom", fill="x", padx=12, pady=(4, 10))
        self.state_lbl = ttk.Label(footer, text="Starting…", style="Muted.TLabel")
        self.state_lbl.pack(side="left", fill="x", expand=True)
        self.stop_btn = ttk.Button(footer, text="Stop", style="Danger.TButton", command=self._stop)
        self.stop_btn.pack(side="right", padx=(6, 0))
        self.bg_btn = ttk.Button(footer, text="Background", style="Ghost.TButton", command=self._background)
        self.bg_btn.pack(side="right", padx=(6, 0))
        self.close_btn = ttk.Button(footer, text="Close", command=self._close)
        self.close_btn.pack(side="right")

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=12, pady=(10, 4))
        if app is not None and hasattr(app, "palette"):
            self.console = Console(app, body, height=18)
            self.console.pack(fill="both", expand=True)
        else:
            self.console = None
            self.text = tk.Text(body, height=18, wrap="word", state="disabled")
            self.text.pack(fill="both", expand=True)

        self.protocol("WM_DELETE_WINDOW", self._close)
        fit_dialog(self, 680, 420)
        threading.Thread(target=self._run, daemon=True).start()

    def _emit(self, line: str, tag: str = None):
        if not self.winfo_exists():
            return
        if self.console is not None:
            self.console.put(line, tag)
        else:
            self.text.configure(state="normal")
            self.text.insert("end", line)
            self.text.see("end")
            self.text.configure(state="disabled")

    def _set_status(self, text: str):
        if self.winfo_exists():
            self.state_lbl.configure(text=text)

    def _stop(self):
        self._cancel.set()
        self._set_status("Stopping…")

    def _schedule(self, fn):
        target = self if self.winfo_exists() else self.app
        if target is not None:
            try:
                target.after(0, fn)
            except tk.TclError:
                pass

    def _background(self):
        self._backgrounded = True
        if self.app is not None and hasattr(self.app, "toast"):
            self.app.toast(f"{self.title()} moved to background (see Log)")
        if self.winfo_exists():
            self.destroy()

    def _close(self):
        if self._running:
            self._background()
            return
        if self.winfo_exists():
            self.destroy()

    def _run(self):
        def _on_step(idx, total, label, cmd):
            header = f"[{idx}/{total}] {label}\n$ {shlex.join(cmd)}\n"
            self._schedule(lambda s=label: self._set_status(f"{s}…"))
            self._schedule(lambda h=header: self._emit(h, "meta"))
            if self.app is not None and hasattr(self.app, "log"):
                self._schedule(lambda s=label, c=cmd[0]: (
                    self.app.log("INSTALL", f"{s}: {c}"),
                    self.app.status(f"Install [{idx}/{total}]: {s}…") if self._backgrounded else None,
                ))

        def _on_line(raw):
            if self._backgrounded and self.app is not None and hasattr(self.app, "log"):
                self._schedule(lambda ln=raw.rstrip(): self.app.log("INSTALL", ln) if ln else None)
            else:
                self._schedule(lambda ln=raw: self._emit(ln))

        res = servers_mod.run_steps(self.steps, on_step=_on_step, on_line=_on_line, cancel=self._cancel)
        ok = bool(res.get("ok"))
        last_error = str(res.get("error") or "")

        def done():
            self._running = False
            if self.winfo_exists():
                self.stop_btn.configure(state="disabled")
                self.bg_btn.configure(state="disabled")
                if ok:
                    self._set_status("Installation complete.")
                    self._emit("\nDone.\n", "meta")
                else:
                    self._emit(f"\nError: {last_error}\n", "err")
                    self._set_status(last_error or "Installation failed.")
            elif self.app is not None and hasattr(self.app, "toast"):
                if ok:
                    self.app.toast(f"{self.title()}: complete")
                else:
                    self.app.toast(f"{self.title()} failed: {last_error}", error=True)
            if callable(self.on_finish):
                self.on_finish(ok, last_error)

        self._schedule(done)


class ServerSetupDialog(tk.Toplevel):
    """Guided server configuration dialog (delegates spec & install logic to matformer.interface.server.fleet)."""

    def __init__(self, parent, app=None, current=None, on_save=None):
        super().__init__(parent)
        self.app = app or (parent if hasattr(parent, "server_specs") else getattr(parent, "app", None))
        self.on_save = on_save
        self.current = dict(current or {})
        self.old_name = self.current.get("name") or None
        self.result = None
        self.connect_after = False
        self._installing = False
        self._dep_groups = servers_mod.optional_dependency_groups()
        self._full_members = servers_mod.full_group_members()
        self._extra_vars: dict[str, tk.BooleanVar] = {}

        self.title("Edit server" if self.old_name else "Configure server")
        self.transient(parent)
        self.minsize(580, 500)
        self._build()
        self._load(self.current)
        self.bind("<Escape>", lambda _e: self.destroy())
        fit_dialog(self, 660, 740)

    def _build(self):
        footer = ttk.Frame(self)
        footer.pack(side="bottom", fill="x", padx=14, pady=(6, 12))
        self.status_lbl = ttk.Label(footer, text="", style="Muted.TLabel")
        self.status_lbl.pack(side="left", fill="x", expand=True)
        ttk.Button(footer, text="Save & Connect", style="Accent.TButton",
                   command=lambda: self._save(connect=True)).pack(side="right", padx=(6, 0))
        ttk.Button(footer, text="Save", command=lambda: self._save(connect=False)).pack(side="right", padx=(6, 0))
        ttk.Button(footer, text="Cancel", style="Ghost.TButton", command=self.destroy).pack(side="right")

        holder = ttk.Frame(self)
        holder.pack(fill="both", expand=True, padx=14, pady=(10, 4))
        self.scroll = ScrollBox(self.app, holder, width=580) if self.app is not None else None
        body = self.scroll.inner if self.scroll is not None else holder
        if self.scroll is not None:
            self.scroll.pack(fill="both", expand=True)

        pad = {"padx": 6, "pady": 4}

        # ── Connection ─────────────────────────────────────────────────────────
        conn = ttk.LabelFrame(body, text=" Connection ")
        conn.pack(fill="x", pady=(0, 8))
        conn.columnconfigure(1, weight=1)

        ttk.Label(conn, text="Name:").grid(row=0, column=0, sticky="w", **pad)
        self.name_var = tk.StringVar()
        ttk.Entry(conn, textvariable=self.name_var).grid(row=0, column=1, columnspan=3, sticky="ew", **pad)

        ttk.Label(conn, text="Address:").grid(row=1, column=0, sticky="w", **pad)
        self.address_var = tk.StringVar()
        ttk.Entry(conn, textvariable=self.address_var).grid(row=1, column=1, sticky="ew", **pad)

        ttk.Label(conn, text="Port:").grid(row=1, column=2, sticky="w", **pad)
        self.remote_port_var = tk.StringVar(value="8765")
        ttk.Entry(conn, textvariable=self.remote_port_var, width=7).grid(row=1, column=3, sticky="w", **pad)

        ttk.Label(conn, text="host, user@host, or host:port", style="Muted.TLabel").grid(
            row=2, column=1, columnspan=3, sticky="w", padx=6, pady=(0, 4))

        # ── Authentication ─────────────────────────────────────────────────────
        auth = ttk.LabelFrame(body, text=" Authentication ")
        auth.pack(fill="x", pady=(0, 8))
        self.auth_var = tk.StringVar(value="ssh_default")
        modes = (
            ("ssh_default", "SSH key already in ~/.ssh"),
            ("ssh_key", "Provide a private key"),
            ("password", "Login with user and password"),
            ("advanced", "Advanced login (OAuth / custom SSH command)"),
            ("direct", "Direct TCP (no SSH)"),
        )
        for value, label in modes:
            ttk.Radiobutton(auth, text=label, value=value, variable=self.auth_var,
                            command=self._sync_sections).pack(anchor="w", padx=8, pady=2)

        self.auth_detail = ttk.Frame(auth)
        self.auth_detail.pack(fill="x", padx=22, pady=(2, 6))
        self.auth_detail.columnconfigure(1, weight=1)

        self.key_path_var = tk.StringVar()
        self.user_var = tk.StringVar()
        self.ssh_cmd_var = tk.StringVar()
        self.ssh_port_var = tk.StringVar(value="22")

        self._key_row = ttk.Frame(self.auth_detail)
        ttk.Label(self._key_row, text="Private key:").pack(side="left", padx=(0, 6))
        ttk.Entry(self._key_row, textvariable=self.key_path_var).pack(side="left", fill="x", expand=True)
        ttk.Button(self._key_row, text="Browse…", style="Ghost.TButton",
                   command=self._browse_key).pack(side="left", padx=(4, 0))

        self._pwd_row = ttk.Frame(self.auth_detail)
        pwd_top = ttk.Frame(self._pwd_row)
        pwd_top.pack(fill="x")
        ttk.Label(pwd_top, text="Username:").pack(side="left", padx=(0, 6))
        ttk.Entry(pwd_top, textvariable=self.user_var, width=22).pack(side="left")
        ttk.Label(self._pwd_row,
                  text="Password is prompted when connecting via SSH (not saved to disk).",
                  style="Muted.TLabel").pack(anchor="w", pady=(2, 0))

        self._adv_row = ttk.Frame(self.auth_detail)
        ttk.Label(self._adv_row, text="SSH / OAuth command:").pack(side="left", padx=(0, 6))
        ttk.Entry(self._adv_row, textvariable=self.ssh_cmd_var).pack(side="left", fill="x", expand=True)

        self._ssh_port_row = ttk.Frame(self.auth_detail)
        ttk.Label(self._ssh_port_row, text="SSH port:").pack(side="left", padx=(0, 6))
        ttk.Entry(self._ssh_port_row, textvariable=self.ssh_port_var, width=7).pack(side="left")

        # ── Matformer remote setup ──────────────────────────���──────────────────
        self.mf_frame = ttk.LabelFrame(body, text=" Matformer remote setup ")
        self.mf_frame.pack(fill="x", pady=(0, 8))
        self.setup_var = tk.StringVar(value="manual")
        ttk.Radiobutton(self.mf_frame, text="Manually choose matformer_root and default venv",
                        value="manual", variable=self.setup_var,
                        command=self._sync_sections).pack(anchor="w", padx=8, pady=2)

        self._manual_box = ttk.Frame(self.mf_frame)
        self._manual_box.columnconfigure(1, weight=1)
        ttk.Label(self._manual_box, text="Matformer root:").grid(row=0, column=0, sticky="w", **pad)
        self.root_var = tk.StringVar(value="~/matformer")
        ttk.Entry(self._manual_box, textvariable=self.root_var).grid(row=0, column=1, sticky="ew", **pad)
        ttk.Label(self._manual_box, text="Default venv / Python:").grid(row=1, column=0, sticky="w", **pad)
        self.python_var = tk.StringVar(value="python3")
        ttk.Entry(self._manual_box, textvariable=self.python_var).grid(row=1, column=1, sticky="ew", **pad)

        ttk.Radiobutton(self.mf_frame, text="Automatically install Matformer and prepare environment",
                        value="auto", variable=self.setup_var,
                        command=self._sync_sections).pack(anchor="w", padx=8, pady=2)

        self._auto_box = ttk.Frame(self.mf_frame)
        self._auto_box.columnconfigure(1, weight=1)

        ttk.Label(self._auto_box, text="Install path:").grid(row=0, column=0, sticky="w", **pad)
        self.install_path_var = tk.StringVar(value=DEFAULT_INSTALL_PATH)
        ttk.Entry(self._auto_box, textvariable=self.install_path_var).grid(row=0, column=1, sticky="ew", **pad)
        self.install_btn = ttk.Button(self._auto_box, text="Install now…",
                                      style="Accent.TButton", command=self._run_auto_install)
        self.install_btn.grid(row=0, column=2, padx=(4, 6), pady=4)

        self.install_method_var = tk.StringVar(value="rsync")
        method_box = ttk.Frame(self._auto_box)
        method_box.grid(row=1, column=0, columnspan=3, sticky="ew", padx=6, pady=(2, 2))
        ttk.Radiobutton(method_box, text="Copy local matformer_root via rsync",
                        value="rsync", variable=self.install_method_var,
                        command=self._sync_sections).pack(anchor="w", pady=1)
        ttk.Radiobutton(method_box, text="Clone from GitHub (git clone)",
                        value="git", variable=self.install_method_var,
                        command=self._sync_sections).pack(anchor="w", pady=1)

        self._git_url_row = ttk.Frame(self._auto_box)
        self._git_url_row.columnconfigure(1, weight=1)
        ttk.Label(self._git_url_row, text="Git URL:").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=2)
        self.git_url_var = tk.StringVar(value=DEFAULT_REPO_URL)
        ttk.Entry(self._git_url_row, textvariable=self.git_url_var).grid(row=0, column=1, sticky="ew", pady=2)

        self.auto_venv_mode_var = tk.StringVar(value="create")
        env_box = ttk.Frame(self._auto_box)
        env_box.grid(row=3, column=0, columnspan=3, sticky="ew", padx=6, pady=(4, 2))
        ttk.Radiobutton(env_box, text="Create / manage .venv automatically",
                        value="create", variable=self.auto_venv_mode_var,
                        command=self._sync_sections).pack(anchor="w", pady=1)
        ttk.Radiobutton(env_box, text="Use existing remote Python / environment",
                        value="existing", variable=self.auto_venv_mode_var,
                        command=self._sync_sections).pack(anchor="w", pady=1)

        self._auto_env_row = ttk.Frame(self._auto_box)
        self._auto_env_row.columnconfigure(1, weight=1)
        ttk.Label(self._auto_env_row, text="Remote Python / venv:").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=2)
        self.auto_python_var = tk.StringVar(value="python3")
        ttk.Entry(self._auto_env_row, textvariable=self.auto_python_var).grid(row=0, column=1, sticky="ew", pady=2)
        self.auto_pip_install_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(self._auto_env_row, text="Install Matformer into this environment (pip/uv install -e)",
                        variable=self.auto_pip_install_var,
                        command=self._sync_sections).grid(row=1, column=0, columnspan=2, sticky="w", pady=(2, 2))

        # ── Component groups (dynamically read from pyproject.toml) ────────────
        self._extras_frame = ttk.LabelFrame(self._auto_box, text=" Component groups (from pyproject.toml) ")
        self._extras_frame.columnconfigure(1, weight=1)
        for row_idx, grp in enumerate(self._dep_groups):
            gname = grp["name"]
            var = tk.BooleanVar(value=(gname == "full" or gname in self._full_members))
            self._extra_vars[gname] = var
            cb = ttk.Checkbutton(
                self._extras_frame,
                text=gname,
                variable=var,
                command=lambda n=gname: self._on_extra_toggle(n),
            )
            cb.grid(row=row_idx, column=0, sticky="w", padx=(6, 8), pady=1)
            desc = (grp.get("description") or "").strip()
            if len(desc) > 78:
                desc = desc[:75] + "…"
            ttk.Label(self._extras_frame, text=desc, style="Muted.TLabel").grid(
                row=row_idx, column=1, sticky="w", padx=(0, 6), pady=1)
        self._extras_preview = ttk.Label(self._extras_frame, text="", style="Muted.TLabel")
        self._extras_preview.grid(row=len(self._dep_groups), column=0, columnspan=2, sticky="w", padx=6, pady=(4, 4))

        self.install_status = ttk.Label(self._auto_box, text="", style="Muted.TLabel")
        self.install_status.grid(row=6, column=0, columnspan=3, sticky="w", padx=6, pady=(2, 4))

        self.start_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(self.mf_frame, text="Start server remotely if nothing answers",
                        variable=self.start_var).pack(anchor="w", padx=8, pady=(2, 6))

        # ── Server role ────────────────────────────────────────────────────────
        self._role_frame = ttk.LabelFrame(body, text=" Server role ")
        self._role_frame.pack(fill="x", pady=(0, 8))
        self.role_var = tk.StringVar(value="standard")
        ttk.Radiobutton(self._role_frame, text="Standard server", value="standard",
                        variable=self.role_var).pack(anchor="w", padx=8, pady=2)
        ttk.Radiobutton(self._role_frame, text="Login-node of a cluster (SLURM)", value="cluster",
                        variable=self.role_var).pack(anchor="w", padx=8, pady=(2, 6))

        # ── Assets & options ───────────────────────────────────────────────────
        opts = ttk.LabelFrame(body, text=" Assets & options ")
        opts.pack(fill="x", pady=(0, 6))
        opts.columnconfigure(1, weight=1)
        ttk.Label(opts, text="matformer_assets folder:").grid(row=0, column=0, sticky="w", **pad)
        self.assets_var = tk.StringVar(value=DEFAULT_ASSETS_PATH)
        ttk.Entry(opts, textvariable=self.assets_var).grid(row=0, column=1, sticky="ew", **pad)

        ttk.Label(opts, text="API key (optional):").grid(row=1, column=0, sticky="w", **pad)
        self.api_key_var = tk.StringVar()
        ttk.Entry(opts, textvariable=self.api_key_var).grid(row=1, column=1, sticky="ew", **pad)

    def _on_extra_toggle(self, toggled: str):
        if toggled == "full":
            checked = bool(self._extra_vars["full"].get())
            for member in self._full_members:
                if member in self._extra_vars:
                    self._extra_vars[member].set(checked)
        elif "full" in self._extra_vars:
            all_members_on = bool(self._full_members) and all(
                self._extra_vars[m].get() for m in self._full_members if m in self._extra_vars
            )
            self._extra_vars["full"].set(all_members_on)
        self._update_extras_preview()

    def _set_extras(self, extras):
        norm = servers_mod.normalize_install_extras(extras)
        is_full = ("full" in norm)
        for gname, var in self._extra_vars.items():
            if gname == "full":
                var.set(is_full)
            elif is_full:
                var.set(gname in self._full_members)
            else:
                var.set(gname in norm)
        self._update_extras_preview()

    def _selected_extras(self) -> list[str]:
        if "full" in self._extra_vars and self._extra_vars["full"].get():
            return ["full"]
        return [g for g, var in self._extra_vars.items() if g != "full" and var.get()]

    def _update_extras_preview(self):
        suffix = servers_mod.format_install_extras(self._selected_extras())
        label = f"Install target: matformer{suffix}" if suffix else "Install target: matformer (minimal base client, no torch)"
        self._extras_preview.configure(text=label)

    def _load(self, spec):
        if not spec:
            self._set_extras(["full"])
            self._sync_sections()
            return
        self.name_var.set(spec.get("name", ""))
        self.api_key_var.set(spec.get("key", ""))
        self.role_var.set(spec.get("role") or ("cluster" if spec.get("cluster") else "standard"))
        ssh = spec.get("ssh") or {}
        if ssh:
            self.address_var.set(ssh.get("host", ""))
            self.remote_port_var.set(str(ssh.get("remote_port", 8765)))
            self.ssh_port_var.set(str(ssh.get("port", 22)))
            auth_mode = ssh.get("auth_mode") or ("ssh_key" if ssh.get("key") else "ssh_default")
            self.auth_var.set(auth_mode)
            self.key_path_var.set(ssh.get("key", ""))
            self.user_var.set(ssh.get("user", servers_mod.parse_address(ssh.get("host", ""))[0]))
            self.ssh_cmd_var.set(ssh.get("ssh_command", ""))
            self.setup_var.set("auto" if ssh.get("auto_install") or ssh.get("setup_mode") == "auto" else "manual")
            self.root_var.set(ssh.get("root") or "~/matformer")
            self.python_var.set(ssh.get("python") or "python3")
            self.install_path_var.set(ssh.get("install_path") or ssh.get("root") or DEFAULT_INSTALL_PATH)
            self.install_method_var.set(ssh.get("install_method") or "rsync")
            self.git_url_var.set(ssh.get("git_url") or DEFAULT_REPO_URL)
            venv_mode = ssh.get("venv_mode") or (
                "create" if ssh.get("auto_install") and str(ssh.get("python") or "").endswith("/.venv/bin/python")
                else ("existing" if ssh.get("auto_install") else "create")
            )
            self.auto_venv_mode_var.set(venv_mode)
            self.auto_python_var.set(ssh.get("python") or "python3")
            self.auto_pip_install_var.set(bool(ssh.get("pip_install", True)))
            self._set_extras(ssh.get("extras"))
            self.start_var.set(bool(ssh.get("start", True)))
            self.assets_var.set(ssh.get("assets") or spec.get("assets") or DEFAULT_ASSETS_PATH)
        else:
            self.auth_var.set("direct")
            _user, host, port = servers_mod.parse_address(spec.get("url", "127.0.0.1:8765"), 8765)
            self.address_var.set(host)
            self.remote_port_var.set(str(port))
            self.assets_var.set(spec.get("assets") or DEFAULT_ASSETS_PATH)
            self._set_extras(["full"])
        self._sync_sections()

    def _sync_sections(self):
        mode = self.auth_var.get()
        for widget in (self._key_row, self._pwd_row, self._adv_row, self._ssh_port_row):
            widget.pack_forget()
        if mode == "ssh_key":
            self._key_row.pack(fill="x", pady=2)
        elif mode == "password":
            self._pwd_row.pack(fill="x", pady=2)
        elif mode == "advanced":
            self._adv_row.pack(fill="x", pady=2)
        if mode in ("ssh_default", "ssh_key", "password"):
            self._ssh_port_row.pack(fill="x", pady=2)

        self._manual_box.pack_forget()
        self._auto_box.pack_forget()
        self._git_url_row.grid_forget()
        self._auto_env_row.grid_forget()
        self._extras_frame.grid_forget()
        if mode == "direct":
            if self.mf_frame.winfo_ismapped():
                self.mf_frame.pack_forget()
        else:
            if not self.mf_frame.winfo_ismapped():
                self.mf_frame.pack(fill="x", pady=(0, 8), before=self._role_frame)
            if self.setup_var.get() == "auto":
                self._auto_box.pack(fill="x", padx=20, pady=(2, 4))
                if self.install_method_var.get() == "git":
                    self._git_url_row.grid(row=2, column=0, columnspan=3, sticky="ew", padx=22, pady=(2, 2))
                if self.auto_venv_mode_var.get() == "existing":
                    self._auto_env_row.grid(row=4, column=0, columnspan=3, sticky="ew", padx=22, pady=(2, 2))
                if self.auto_venv_mode_var.get() == "create" or self.auto_pip_install_var.get():
                    self._extras_frame.grid(row=5, column=0, columnspan=3, sticky="ew", padx=6, pady=(6, 4))
            else:
                self._manual_box.pack(fill="x", padx=20, pady=(2, 4))

        if self.scroll is not None:
            self.update_idletasks()
            self.scroll._region()

    def _browse_key(self):
        ssh_dir = Path.home() / ".ssh"
        chosen = filedialog.askopenfilename(
            parent=self,
            title="Select SSH private key",
            initialdir=str(ssh_dir) if ssh_dir.is_dir() else str(Path.home()),
        )
        if chosen:
            self.key_path_var.set(chosen)

    def _build_spec_dict(self, *, allow_temp_name: bool = False):
        try:
            remote_port = int(self.remote_port_var.get().strip() or 8765)
        except ValueError as exc:
            raise ValueError("Remote port must be a number.") from exc
        try:
            ssh_port = int(self.ssh_port_var.get().strip() or 22)
        except ValueError as exc:
            raise ValueError("SSH port must be a number.") from exc

        name = self.name_var.get().strip()
        if not name and allow_temp_name:
            name = "remote"
        setup_mode = self.setup_var.get()
        venv_mode = self.auto_venv_mode_var.get() or "create"
        python = (self.auto_python_var.get().strip() if (setup_mode == "auto" and venv_mode == "existing")
                  else self.python_var.get().strip())
        return servers_mod.build_server_spec(
            name=name,
            address=self.address_var.get().strip(),
            remote_port=remote_port,
            auth_mode=self.auth_var.get(),
            ssh_port=ssh_port,
            key_path=self.key_path_var.get().strip(),
            user=self.user_var.get().strip(),
            ssh_command=self.ssh_cmd_var.get().strip(),
            root=self.root_var.get().strip(),
            python=python or "python3",
            assets=self.assets_var.get().strip() or DEFAULT_ASSETS_PATH,
            role=self.role_var.get() or "standard",
            api_key=self.api_key_var.get().strip(),
            setup_mode=setup_mode,
            install_path=self.install_path_var.get().strip() or DEFAULT_INSTALL_PATH,
            install_method=self.install_method_var.get() or "rsync",
            git_url=self.git_url_var.get().strip() or DEFAULT_REPO_URL,
            venv_mode=venv_mode,
            pip_install=bool(self.auto_pip_install_var.get()),
            extras=self._selected_extras(),
            start=bool(self.start_var.get()),
            existing_url=self.current.get("url", "") if self.current.get("ssh") else "",
        )

    def _run_auto_install(self):
        if self._installing:
            return
        try:
            spec = self._build_spec_dict(allow_temp_name=True)
            steps = servers_mod.build_install_steps(spec)
        except Exception as exc:
            return messagebox.showwarning("Cannot install", str(exc), parent=self)

        host = (spec.get("ssh") or {}).get("host", "remote")
        install_path = (spec.get("ssh") or {}).get("install_path") or DEFAULT_INSTALL_PATH
        self._installing = True
        self.install_btn.configure(state="disabled")
        self.install_status.configure(text=f"Installing into {install_path} on {host}…")

        def finished(ok: bool, err: str):
            self._installing = False
            if not self.winfo_exists():
                return
            self.install_btn.configure(state="normal")
            if ok:
                self.install_status.configure(text="Matformer installed and environment ready.")
                if self.app is not None:
                    self.app.toast(f"installed Matformer on {host}")
            else:
                self.install_status.configure(text=f"Failed: {err}")
                if self.app is not None:
                    self.app.toast(f"install failed: {err}", error=True)

        InstallOutputDialog(self, self.app, f"Install Matformer on {host}", steps, on_finish=finished)

    def build_spec(self):
        try:
            return self._build_spec_dict(allow_temp_name=False)
        except ValueError as exc:
            messagebox.showwarning("Invalid server configuration", str(exc), parent=self)
            return None

    def _save(self, connect: bool = False):
        spec = self.build_spec()
        if spec is None:
            return
        self.result = spec
        self.connect_after = bool(connect)
        if self.app is not None and hasattr(self.app, "save_server_spec"):
            self.app.save_server_spec(spec, old_name=self.old_name, connect=connect)
        if callable(self.on_save):
            self.on_save(spec, connect)
        self.destroy()
