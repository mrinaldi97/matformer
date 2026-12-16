import os
import sys
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from matformer.interface.gui.core.nav import docs_target, resolve_python_path
from matformer.interface.gui.tk.server_setup import ServerSetupDialog
from matformer.interface.gui.tk.widgets import TableList, fit_dialog


def open_documentation(app=None) -> str:
    url = docs_target()
    opened = webbrowser.open(url)
    if app is not None and hasattr(app, "toast"):
        if opened:
            app.toast(f"opened documentation: {url}")
        else:
            app.toast(f"documentation URL: {url}")
    return url


class LocalSetupDialog(tk.Toplevel):
    def __init__(self, parent, default_python: str = "", default_assets: str = ""):
        super().__init__(parent)
        self.title("Local instance setup")
        self.transient(parent)
        self.result = None

        repo = Path(__file__).resolve().parents[4]
        venv_py = repo / ".venv" / "bin" / "python"
        py_guess = default_python or (str(venv_py) if venv_py.exists() else sys.executable)
        assets_guess = default_assets or os.environ.get("MATFORMER_ASSETS") or str(Path.home() / "matformer_assets")

        footer = ttk.Frame(self)
        footer.pack(side="bottom", fill="x", padx=14, pady=(6, 12))
        ttk.Button(footer, text="Save & Launch", style="Accent.TButton",
                   command=self._accept).pack(side="right", padx=(6, 0))
        ttk.Button(footer, text="Cancel", style="Ghost.TButton",
                   command=self.destroy).pack(side="right")

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=14, pady=(12, 6))
        body.columnconfigure(1, weight=1)

        ttk.Label(body, text="Configure the local environment.",
                  style="Head.TLabel").grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))

        ttk.Label(body, text="Python / venv:").grid(row=1, column=0, sticky="w", pady=4, padx=(0, 6))
        self.python_var = tk.StringVar(value=py_guess)
        ttk.Entry(body, textvariable=self.python_var, width=44).grid(row=1, column=1, sticky="ew", pady=4)
        ttk.Button(body, text="Browse…", style="Ghost.TButton",
                   command=self._pick_python).grid(row=1, column=2, padx=(6, 0), pady=4)

        ttk.Label(body, text="Assets directory:").grid(row=2, column=0, sticky="w", pady=4, padx=(0, 6))
        self.assets_var = tk.StringVar(value=assets_guess)
        ttk.Entry(body, textvariable=self.assets_var, width=44).grid(row=2, column=1, sticky="ew", pady=4)
        ttk.Button(body, text="Browse…", style="Ghost.TButton",
                   command=self._pick_assets).grid(row=2, column=2, padx=(6, 0), pady=4)

        self.bind("<Return>", lambda _e: self._accept())
        self.bind("<Escape>", lambda _e: self.destroy())
        fit_dialog(self, 560, 0)

    def _pick_python(self):
        chosen = filedialog.askopenfilename(parent=self, title="Select Python executable")
        if chosen:
            self.python_var.set(chosen)

    def _pick_assets(self):
        chosen = filedialog.askdirectory(parent=self, title="Select assets folder")
        if chosen:
            self.assets_var.set(chosen)

    def _accept(self):
        python = resolve_python_path(self.python_var.get())
        assets = str(Path(self.assets_var.get().strip()).expanduser()) if self.assets_var.get().strip() else ""
        if not python:
            return messagebox.showwarning("Missing Python", "Select a Python executable or venv.", parent=self)
        if not assets:
            return messagebox.showwarning("Missing folder", "Select an assets folder.", parent=self)
        self.result = {"local_python": python, "local_assets": assets}
        self.destroy()


class ServerPickerDialog(tk.Toplevel):
    def __init__(self, app, parent=None, on_pick=None, switch_active: bool = True):
        super().__init__(parent or app)
        self.app = app
        self.on_pick = on_pick
        self.switch_active = switch_active
        self.chosen = None
        self.title("Connect to a server")
        self.transient(parent or app)

        footer = ttk.Frame(self)
        footer.pack(side="bottom", fill="x", padx=14, pady=(6, 12))
        ttk.Button(footer, text="Configure new…", style="Ghost.TButton",
                   command=self._add_new).pack(side="left")
        ttk.Button(footer, text="Connect", style="Accent.TButton",
                   command=self._connect).pack(side="right", padx=(6, 0))
        ttk.Button(footer, text="Cancel", style="Ghost.TButton",
                   command=self.destroy).pack(side="right")

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=14, pady=(12, 6))
        self.table = TableList(app, body, on_double=lambda _r=None: self._connect(), height=8)
        self.table.headings(["name", "target", "role", "state"])
        self.table.pack(fill="both", expand=True)
        self._refresh()
        self.bind("<Return>", lambda _e: self._connect())
        self.bind("<Escape>", lambda _e: self.destroy())
        fit_dialog(self, 560, 320)

    def _refresh(self):
        rows = []
        for spec in self.app.server_specs:
            name = spec["name"]
            srv = self.app.servers.get(name)
            ssh = spec.get("ssh") or {}
            target = ssh.get("host") or spec.get("url", "")
            role = spec.get("role") or ("cluster" if spec.get("cluster") else "standard")
            state = "connected" if (srv and srv.up) else "disconnected"
            rows.append({"name": name, "target": target, "role": role, "state": state})
        self.table.fill(rows, "No servers configured.")
        if rows:
            try:
                self.table.tree.selection_set("0")
            except tk.TclError:
                pass

    def _add_new(self):
        dlg = ServerSetupDialog(self, app=self.app)
        self.wait_window(dlg)
        if dlg.result:
            self._refresh()
            if dlg.connect_after:
                self.chosen = dlg.result["name"]
                if callable(self.on_pick):
                    self.on_pick(self.chosen)
                self.destroy()

    def _connect(self):
        row = self.table.selected()
        if not row:
            return
        self.chosen = row["name"]
        if self.switch_active:
            self.app.set_server_name(self.chosen)
        self.app.do_connect(self.chosen)
        if callable(self.on_pick):
            self.on_pick(self.chosen)
        self.destroy()


class ActionHub(ttk.Frame):
    """Domain-agnostic card-grid / action-hub primitive driven purely by declarative data."""

    def __init__(self, app, parent, spec=None, on_action=None):
        super().__init__(parent)
        self.app = app
        self.on_action = on_action
        self._spec = {}
        self._cards = []
        self._panel_width = 620
        self._build_shell()
        app.register_paintable(self)
        if spec:
            self.set_spec(spec)
        else:
            self.repaint(app.palette())

    def _build_shell(self):
        self.canvas = tk.Canvas(self, bd=0, highlightthickness=0)
        self.vbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vbar.set)
        self.vbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        self.outer = tk.Frame(self.canvas, bd=0, highlightthickness=0)
        self._win_id = self.canvas.create_window((0, 0), window=self.outer, anchor="nw")

        self.panel = tk.Frame(self.outer, bd=0, highlightthickness=1, padx=32, pady=28)
        self.panel.pack(pady=36)

        self.title_lbl = tk.Label(self.panel, text="", font=("TkDefaultFont", 17, "bold"), anchor="w")
        self.title_lbl.pack(fill="x")
        self.sub_lbl = tk.Label(self.panel, text="", font=("TkDefaultFont", 10), anchor="w", justify="left")
        self.sub_lbl.pack(fill="x", pady=(4, 18))

        self.cards_frame = tk.Frame(self.panel, bd=0, highlightthickness=0)
        self.cards_frame.pack(fill="both", expand=True)

        self.footer_row = tk.Frame(self.panel, bd=0, highlightthickness=0)
        self.footer_row.pack(fill="x", pady=(16, 0))
        self.note_lbl = tk.Label(self.footer_row, text="", font=("TkDefaultFont", 9), anchor="w")
        self.note_lbl.pack(side="left")
        self.footer_btns = tk.Frame(self.footer_row, bd=0, highlightthickness=0)
        self.footer_btns.pack(side="right")

        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.outer.bind("<Configure>", self._sync_scrollregion)
        self.canvas.bind("<Enter>", lambda _e: self._wheel_bind(True))
        self.canvas.bind("<Leave>", lambda _e: self._wheel_bind(False))

    def _wheel(self, e):
        if not self.winfo_exists() or not getattr(self, "_wheel_active", False):
            return
        self.canvas.yview_scroll(-1 if getattr(e, "num", 0) == 4 or e.delta > 0 else 1, "units")

    def _wheel_bind(self, active: bool):
        self._wheel_active = active
        if active and not getattr(self, "_wheel_bound", False):
            self._wheel_bound = True
            self.canvas.bind_all("<MouseWheel>", self._wheel, add="+")
            self.canvas.bind_all("<Button-4>", self._wheel, add="+")
            self.canvas.bind_all("<Button-5>", self._wheel, add="+")

    def _on_canvas_configure(self, event):
        w = max(event.width, 320)
        self.canvas.itemconfigure(self._win_id, width=w)
        panel_w = min(self._panel_width, max(360, w - 64))
        self.panel.configure(width=panel_w)
        self.sub_lbl.configure(wraplength=max(260, panel_w - 64))
        self._sync_scrollregion()

    def _sync_scrollregion(self, _event=None):
        try:
            self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        except tk.TclError:
            pass

    def _dispatch(self, steps, ctx=None):
        if callable(self.on_action):
            self.on_action(steps, ctx or {})
        elif hasattr(self.app, "shell") and steps:
            self.app.shell.run(steps, ctx or {})

    def set_spec(self, spec: dict):
        self._spec = dict(spec or {})
        self.title_lbl.configure(text=self._spec.get("title", ""))
        self.sub_lbl.configure(text=self._spec.get("subtitle", ""))

        for child in self.cards_frame.winfo_children():
            child.destroy()
        self._cards = []

        cards = list(self._spec.get("cards") or [])
        cols = int(self._spec.get("columns") or (2 if len(cards) >= 5 else 1))
        self._panel_width = int(self._spec.get("width") or (780 if cols == 2 else 600))
        for c in range(cols):
            self.cards_frame.columnconfigure(c, weight=1, uniform="hub_card")

        wrap = 240 if cols == 2 else 390
        for idx, item in enumerate(cards):
            r, c = divmod(idx, cols)
            steps = item.get("do") or []
            ctx = dict(item.get("ctx") or {})
            cmd = (lambda s=steps, cx=ctx: self._dispatch(s, cx))
            self._add_card(
                title=item.get("title", ""),
                subtitle=item.get("subtitle", ""),
                action_label=item.get("action_label") or ("Launch" if item.get("primary") else "Open"),
                primary=bool(item.get("primary", False)),
                command=cmd,
                row=r,
                col=c,
                cols=cols,
                wrap=wrap,
            )

        for child in self.footer_btns.winfo_children():
            child.destroy()
        footer_items = list(self._spec.get("footer") or [])
        for idx, item in enumerate(footer_items):
            steps = item.get("do") or []
            ctx = dict(item.get("ctx") or {})
            ttk.Button(
                self.footer_btns,
                text=item.get("text", ""),
                style="Ghost.TButton",
                command=lambda s=steps, cx=ctx: self._dispatch(s, cx),
            ).pack(side="right", padx=(6 if idx else 0, 0))

        if "note" in self._spec:
            self.set_note(self._spec.get("note", ""))

        self.repaint(self.app.palette())
        try:
            w = max(self.canvas.winfo_width(), 640)
            panel_w = min(self._panel_width, max(360, w - 64))
            self.panel.configure(width=panel_w)
        except tk.TclError:
            pass
        self.after_idle(self._sync_scrollregion)

    def _add_card(self, *, title: str, subtitle: str, action_label: str, primary: bool,
                  command, row: int, col: int, cols: int, wrap: int):
        card = tk.Frame(self.cards_frame, bd=0, highlightthickness=1, padx=14, pady=10, cursor="hand2")
        padx = (0, 6) if (cols == 2 and col == 0) else ((6, 0) if cols == 2 else 0)
        card.grid(row=row, column=col, sticky="nsew", padx=padx, pady=5)

        left = tk.Frame(card, bd=0, highlightthickness=0, cursor="hand2")
        left.pack(side="left", fill="both", expand=True)
        t_lbl = tk.Label(left, text=title, font=("TkDefaultFont", 10, "bold"), anchor="w", cursor="hand2")
        t_lbl.pack(fill="x")
        s_lbl = tk.Label(left, text=subtitle, font=("TkDefaultFont", 9), anchor="w",
                         justify="left", wraplength=wrap, cursor="hand2")
        if subtitle:
            s_lbl.pack(fill="x", pady=(2, 0))

        btn = ttk.Button(
            card,
            text=action_label,
            style="Accent.TButton" if primary else "Ghost.TButton",
            width=9,
            command=command,
        )
        btn.pack(side="right", padx=(10, 0))

        for widget in (card, left, t_lbl, s_lbl):
            widget.bind("<Button-1>", lambda _e, fn=command: fn())
            widget.bind("<Enter>", lambda _e, c=card, lf=left, tl=t_lbl, sl=s_lbl: self._hover(c, lf, tl, sl, True))
            widget.bind("<Leave>", lambda _e, c=card, lf=left, tl=t_lbl, sl=s_lbl: self._hover(c, lf, tl, sl, False))
        self._cards.append((card, left, t_lbl, s_lbl))

    def _hover(self, card, left, t_lbl, s_lbl, entering: bool):
        p = self.app.palette()
        bg = p["hover"] if entering else p["surface"]
        for w in (card, left, t_lbl, s_lbl):
            try:
                w.configure(bg=bg)
            except tk.TclError:
                pass

    def set_note(self, text: str):
        try:
            self.note_lbl.configure(text=str(text or ""))
        except tk.TclError:
            pass

    def show(self, payload):
        if isinstance(payload, dict):
            if "cards" in payload or "title" in payload:
                self.set_spec(payload)
            elif "note" in payload:
                self.set_note(payload["note"])
        elif payload is not None:
            self.set_note(str(payload))

    def repaint(self, p):
        try:
            self.canvas.configure(bg=p["bg"])
            self.outer.configure(bg=p["bg"])
            self.panel.configure(bg=p["surface"], highlightbackground=p["border"], highlightcolor=p["border"])
            self.title_lbl.configure(bg=p["surface"], fg=p["text"])
            self.sub_lbl.configure(bg=p["surface"], fg=p["muted"])
            self.cards_frame.configure(bg=p["surface"])
            self.footer_row.configure(bg=p["surface"])
            self.footer_btns.configure(bg=p["surface"])
            self.note_lbl.configure(bg=p["surface"], fg=p["faint"])
            for card, left, t_lbl, s_lbl in self._cards:
                card.configure(bg=p["surface"], highlightbackground=p["border"])
                left.configure(bg=p["surface"])
                t_lbl.configure(bg=p["surface"], fg=p["text"])
                s_lbl.configure(bg=p["surface"], fg=p["muted"])
        except tk.TclError:
            pass
