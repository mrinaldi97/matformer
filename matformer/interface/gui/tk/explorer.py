import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

from matformer.interface.gui.core import spec
from matformer.interface.gui.tk import theme
from matformer.interface.gui.tk.theme import icon, icon_for
from matformer.interface.gui.tk.widgets import (Console, dismiss, fit_dialog, fmt_time, popup, tip, tooltip)

CELL_W, CELL_H = 112, 108
COMPLETE_DEBOUNCE_MS = 150
COMPLETE_BLUR_MS = 120
TYPEAHEAD_RESET_MS = 700
URI_PREFIXES = (
    "hf://",
    "$DATA_ASSETS/",
    "$CHECKPOINT_ASSETS/",
    "$CONFIG_ASSETS/",
    "$LOG_ASSETS/",
    "$EXPERIMENT_ASSETS/",
    "$STORE_ASSETS/",
    "$ASSETS/",
)


def join(base, name):
    return base.rstrip("/") + "/" + name


def human(n):
    for unit in ("B", "K", "M", "G", "T", "P"):
        if abs(n) < 1024 or unit == "P":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def _ext_ok(row, exts):
    if not exts or row.get("kind") != "file":
        return True
    name = row.get("name") or ""
    return "." in name and ("." + name.rsplit(".", 1)[-1].lower()) in exts


def sort_rows(rows, column="name", reverse=False):
    keyf = {
        "name": lambda r: (r.get("name") or "").lower(),
        "size": lambda r: r.get("size") or 0,
        "mtime": lambda r: str(r.get("mtime") or ""),
    }.get(column, lambda r: (r.get("name") or "").lower())
    ordered = sorted(rows or [], key=keyf, reverse=bool(reverse))
    ordered.sort(key=lambda r: r.get("kind") != "dir")
    return ordered


def prefix_completions(prefix):
    raw = (prefix or "").strip().lower()
    if not raw:
        return []
    return [p for p in URI_PREFIXES if p.lower().startswith(raw) and p.lower() != raw]


def _ssh_target(ssh_cfg):
    host = (ssh_cfg or {}).get("host") or ""
    user = (ssh_cfg or {}).get("user") or ""
    if host and user and "@" not in host:
        return f"{user}@{host}"
    return host


def build_rsync_request(src_name, src_spec, src_path, dst_name, dst_spec, dst_dir, delete=False):
    clean_src = (src_path or "").strip().rstrip("/") or "/"
    clean_dst = ((dst_dir or "").strip().rstrip("/") or "") + "/"
    if not src_path or not dst_dir:
        raise ValueError("Source path and destination folder are required.")
    if src_name == dst_name:
        return src_name, {"src": clean_src, "dst": clean_dst, "delete": bool(delete)}
    src_ssh = (src_spec or {}).get("ssh") or {}
    dst_ssh = (dst_spec or {}).get("ssh") or {}
    dst_host = _ssh_target(dst_ssh)
    src_host = _ssh_target(src_ssh)
    if dst_host:
        return src_name, {
            "src": clean_src,
            "dst": clean_dst,
            "ssh_host": dst_host,
            "ssh_port": int(dst_ssh.get("port") or 22),
            "ssh_key": dst_ssh.get("key") or None,
            "direction": "push",
            "delete": bool(delete),
        }
    if src_host:
        return dst_name, {
            "src": clean_src,
            "dst": clean_dst,
            "ssh_host": src_host,
            "ssh_port": int(src_ssh.get("port") or 22),
            "ssh_key": src_ssh.get("key") or None,
            "direction": "pull",
            "delete": bool(delete),
        }
    raise ValueError(
        f"Cannot rsync between '{src_name}' and '{dst_name}': add an SSH config block to the remote server."
    )


class NavHistory:
    def __init__(self):
        self.back_stack = []
        self.fwd_stack = []

    def push(self, current, target):
        if current and target and current != target:
            self.back_stack.append(current)
            self.fwd_stack.clear()

    def go_back(self, current):
        if not self.back_stack:
            return None
        prev = self.back_stack.pop()
        if current:
            self.fwd_stack.append(current)
        return prev

    def go_forward(self, current):
        if not self.fwd_stack:
            return None
        nxt = self.fwd_stack.pop()
        if current:
            self.back_stack.append(current)
        return nxt

    def clear(self):
        self.back_stack.clear()
        self.fwd_stack.clear()


class _PathCompleter:
    _IGNORE_KEYS = frozenset({
        "Up", "Down", "Left", "Right", "Return", "Escape", "Tab",
        "Shift_L", "Shift_R", "Control_L", "Control_R", "Alt_L", "Alt_R",
        "Home", "End", "Prior", "Next",
    })

    def __init__(self, app, entry, get_server, on_commit, on_escape=None):
        self.app, self.entry = app, entry
        self.get_server, self.on_commit, self.on_escape = get_server, on_commit, on_escape
        self._win, self._box = None, None
        self._after_id, self._blur_id = None, None
        self._seq = 0
        entry.bind("<KeyRelease>", self._on_key, add="+")
        entry.bind("<Tab>", self._on_tab)
        entry.bind("<Down>", self._on_down)
        entry.bind("<Up>", self._on_up)
        entry.bind("<Return>", self._on_return)
        entry.bind("<Escape>", self._on_escape)
        entry.bind("<FocusOut>", self._on_blur, add="+")
        entry.bind("<Destroy>", lambda _e: self.hide(), add="+")

    def _cancel_timers(self):
        for attr in ("_after_id", "_blur_id"):
            job = getattr(self, attr, None)
            if job is not None:
                try:
                    self.entry.after_cancel(job)
                except tk.TclError:
                    pass
                setattr(self, attr, None)

    def _on_key(self, event):
        if event.keysym in self._IGNORE_KEYS:
            return
        if self._after_id is not None:
            try:
                self.entry.after_cancel(self._after_id)
            except tk.TclError:
                pass
        self._after_id = self.entry.after(COMPLETE_DEBOUNCE_MS, self._query)

    def _on_tab(self, _event):
        if self._box is not None and self._box.winfo_exists():
            sel = self._box.curselection()
            idx = sel[0] if sel else 0
            if self._box.size() > 0:
                self._apply(self._box.get(idx), commit=False)
                return "break"
        self._query(tab=True)
        return "break"

    def _on_down(self, _event):
        if self._box is None or not self._box.winfo_exists():
            self._query(tab=False)
            return "break"
        n = self._box.size()
        if not n:
            return "break"
        sel = self._box.curselection()
        nxt = 0 if not sel else min(n - 1, sel[0] + 1)
        self._box.selection_clear(0, "end")
        self._box.selection_set(nxt)
        self._box.see(nxt)
        return "break"

    def _on_up(self, _event):
        if self._box is None or not self._box.winfo_exists():
            return None
        sel = self._box.curselection()
        if not sel:
            return "break"
        prv = max(0, sel[0] - 1)
        self._box.selection_clear(0, "end")
        self._box.selection_set(prv)
        self._box.see(prv)
        return "break"

    def _on_return(self, _event):
        if self._box is not None and self._box.winfo_exists():
            sel = self._box.curselection()
            if sel:
                val = self._box.get(sel[0])
                self._apply(val, commit=not val.endswith("://"))
                return "break"
            self.hide()
        self.on_commit()
        return "break"

    def _on_escape(self, _event):
        if self._win is not None:
            self.hide()
            return "break"
        if self.on_escape:
            self.on_escape()
        return "break"

    def _on_blur(self, _event):
        if self._blur_id is not None:
            try:
                self.entry.after_cancel(self._blur_id)
            except tk.TclError:
                pass
        self._blur_id = self.entry.after(COMPLETE_BLUR_MS, self._maybe_hide)

    def _maybe_hide(self):
        self._blur_id = None
        try:
            focus = self.entry.focus_get()
            if focus is self.entry or focus is self._box:
                return
        except tk.TclError:
            pass
        self.hide()

    def _query(self, tab=False):
        self._after_id = None
        try:
            if not self.entry.winfo_exists():
                return
            text = self.entry.get().strip()
        except tk.TclError:
            return
        if not text:
            return self.hide()
        local = prefix_completions(text)
        if "://" in text:
            return self._show(local, tab)
        srv = self.get_server()
        if srv is not None and srv.up:
            self._seq += 1
            seq = self._seq
            srv.call(
                "fs.complete",
                {"prefix": text},
                lambda res, s=seq, loc=local, t=tab: self._got(s, loc, res, t),
            )
        else:
            self._show(local, tab)

    def _got(self, seq, local, res, tab):
        if seq != self._seq:
            return
        remote = res if isinstance(res, list) else []
        items = list(dict.fromkeys(local + remote))
        self._show(items, tab)

    def _show(self, items, tab=False):
        try:
            if not items or not self.entry.winfo_exists() or not self.entry.winfo_ismapped():
                return self.hide()
        except tk.TclError:
            return self.hide()
        if tab and len(items) == 1:
            self._apply(items[0], commit=False)
            return
        if self._win is None or not self._win.winfo_exists():
            self._win = tk.Toplevel(self.entry)
            self._win.wm_overrideredirect(True)
            self._box = tk.Listbox(
                self._win,
                activestyle="none",
                exportselection=False,
                highlightthickness=1,
                bd=0,
                relief="flat",
                font=("TkFixedFont", 9),
            )
            self._box.pack(fill="both", expand=True)
            self._box.bind("<ButtonRelease-1>", self._on_click)
        self.repaint(self.app.palette())
        self._box.delete(0, "end")
        for item in items:
            self._box.insert("end", item)
        self._box.configure(height=min(8, len(items)))
        x = self.entry.winfo_rootx()
        y = self.entry.winfo_rooty() + self.entry.winfo_height()
        w = max(self.entry.winfo_width(), 240)
        self._win.wm_geometry(f"{w}x{min(8, len(items)) * 20 + 6}+{x}+{y}")
        self._win.lift()

    def _on_click(self, _event):
        if self._box is None or not self._box.winfo_exists():
            return
        sel = self._box.curselection()
        if sel:
            val = self._box.get(sel[0])
            self._apply(val, commit=not val.endswith("://"))

    def _apply(self, value, commit=False):
        self.hide()
        try:
            self.entry.delete(0, "end")
            self.entry.insert(0, value)
            self.entry.icursor("end")
            self.entry.focus_set()
        except tk.TclError:
            return
        if commit:
            self.on_commit()

    def repaint(self, p):
        if self._box is not None:
            try:
                if self._box.winfo_exists():
                    self._box.configure(
                        bg=p["surface"],
                        fg=p["text"],
                        selectbackground=p["accent"],
                        selectforeground=p["accent_fg"],
                        highlightbackground=p["border_strong"],
                        highlightcolor=p["accent"],
                    )
            except tk.TclError:
                pass

    def hide(self):
        self._cancel_timers()
        if self._win is not None:
            try:
                self._win.destroy()
            except tk.TclError:
                pass
            self._win = None
            self._box = None


class Explorer(ttk.Frame):
    def __init__(self, app, parent, root="", exts=(), server=None, win=True, page=None,
                 on_double=None, menu=None, blank_menu=None):
        super().__init__(parent)
        self.app, self._orig_exts, self.exts, self.win = app, tuple(exts), tuple(exts), win
        self.show_all_var = tk.BooleanVar(value=not bool(self._orig_exts))
        self._server_name = server
        self.page, self.on_double = page, on_double
        self.menu_spec, self.blank_spec = menu, blank_menu
        self.path, self.rows = "", []
        self._history = NavHistory()
        self._back = self._history.back_stack
        self._fwd = self._history.fwd_stack
        self._sort_key, self._sort_reverse = "name", False
        self._tree_meta = {}
        self._build_toolbar()
        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=4)
        self.tree = ttk.Treeview(body, columns=("size", "mtime"))
        self.tree.column("#0", width=340, anchor="w")
        self.tree.column("size", width=90, anchor="e")
        self.tree.column("mtime", width=120, anchor="e")
        self.tree.heading("#0", text="Name", anchor="w", command=lambda: self._sort("name"))
        self.tree.heading("size", text="Size", anchor="e", command=lambda: self._sort("size"))
        self.tree.heading("mtime", text="Modified", anchor="e", command=lambda: self._sort("mtime"))
        self._update_sort_headings()
        self.tbar = ttk.Scrollbar(body, command=self.tree.yview)
        self.tree.configure(yscrollcommand=self.tbar.set)
        self.gbar = ttk.Scrollbar(body, orient="vertical", command=lambda *a: self.grid_view.yview(*a))
        self.grid_view = FileGrid(app, body, self._open_row, self._row_menu, self.blank_menu, exts,
                                  on_move=self._on_grid_move)
        self.grid_view.configure(yscrollcommand=self.gbar.set)
        self.tree.bind("<<TreeviewOpen>>", self._pump)
        self.tree.bind("<Double-1>", self._tree_double)
        self.tree.bind("<Button-3>", self._tree_menu)
        self.tree.bind("<ButtonPress-1>", self._tree_drag_start, add="+")
        self.tree.bind("<B1-Motion>", self._tree_drag_motion, add="+")
        self.tree.bind("<ButtonRelease-1>", self._tree_drag_drop, add="+")
        self.tree.bind("<Key>", self._typeahead, add="+")
        self.grid_view.bind("<Key>", self._typeahead, add="+")
        self.grid_view.configure(takefocus=1)
        self._typed, self._typed_job = "", None
        self._tree_drag = None
        self.info = ttk.Label(self, style="Muted.TLabel")
        self.info.pack(fill="x", padx=8, pady=(2, 4))
        app.register_paintable(self)
        self.set_mode(getattr(app, "_fm_mode_user", None) or "icons", user=False)
        if root:
            self.after(60, lambda: self.navigate(root))
        else:
            self.refresh_roots()

    def _build_toolbar(self):
        top = ttk.Frame(self)
        top.pack(fill="x", padx=4, pady=(4, 2))
        self.back_btn = ttk.Button(top, text="◀", width=2, style="Ghost.TButton",
                                   command=self.go_back, state="disabled")
        self.back_btn.pack(side="left")
        tip(self.back_btn, "Back")
        self.fwd_btn = ttk.Button(top, text="▶", width=2, style="Ghost.TButton",
                                  command=self.go_forward, state="disabled")
        self.fwd_btn.pack(side="left")
        tip(self.fwd_btn, "Forward")
        up_btn = ttk.Button(top, text="▲", width=2, style="Ghost.TButton", command=self.go_up)
        up_btn.pack(side="left")
        tip(up_btn, "Up")
        ref_btn = ttk.Button(top, text="⟳", width=2, style="Ghost.TButton", command=self.refresh_fs)
        ref_btn.pack(side="left")
        tip(ref_btn, "Refresh")
        ttk.Separator(top, orient="vertical").pack(side="left", fill="y", padx=5, pady=2)
        self.entry = ttk.Entry(top)
        self.entry.pack(side="left", fill="x", expand=True, padx=2)
        self._completer = _PathCompleter(
            self.app, self.entry, lambda: self.server, self._commit_entry, on_escape=self._show_crumb
        )
        ttk.Button(top, text="Go", width=3, style="Ghost.TButton",
                   command=self._commit_entry).pack(side="left", padx=2)
        ttk.Separator(top, orient="vertical").pack(side="left", fill="y", padx=5, pady=2)
        sort = ttk.Menubutton(top, text="Sort", style="Ghost.TButton")
        self._sort_menu = tk.Menu(sort, tearoff=0, **theme.menu_colors(self.app.palette()))
        for label, column in (("Name", "name"), ("Size", "size"), ("Modified", "mtime")):
            self._sort_menu.add_command(label=label, command=lambda c=column: self._sort(c))
        sort["menu"] = self._sort_menu
        sort.pack(side="left", padx=2)
        ttk.Button(top, text="New folder", style="Ghost.TButton",
                   command=self.mkdir).pack(side="left", padx=2)
        self.mode_btn = ttk.Button(
            top, text="Details", width=7, style="Ghost.TButton",
            command=lambda: self.set_mode("icons" if self._mode == "details" else "details", user=True),
        )
        self.mode_btn.pack(side="left", padx=2)
        self.show_all_chk = ttk.Checkbutton(
            top, text="All files", variable=self.show_all_var, command=self._toggle_show_all
        )
        self.show_all_chk.pack(side="left", padx=(4, 2))
        tip(self.show_all_chk, "Show all files regardless of extension")
        if self.win:
            sync_btn = ttk.Button(top, text="Sync files…", style="Accent.TButton", command=self.open_rsync)
            sync_btn.pack(side="left", padx=(4, 0))
            tip(sync_btn, "Sync files between servers (rsync)")
            if hasattr(self.app, "shell"):
                assets_btn = ttk.Button(top, text="Assets Sync…", style="Ghost.TButton",
                                        command=lambda: self.app.shell.run([{"handler": "sync_assets"}]))
                assets_btn.pack(side="left", padx=(2, 0))
                tip(assets_btn, "Selectively sync asset folders across servers")
        self.places_bar = ttk.Frame(self)
        self.places_bar.pack(fill="x", padx=6, pady=(0, 3))
        self.winfo_toplevel().bind("<Control-l>", self._edit_path, add="+")

    def repaint(self, p):
        try:
            self._sort_menu.configure(**theme.menu_colors(p))
        except tk.TclError:
            pass
        self._completer.repaint(p)

    @property
    def server(self):
        return self.app.server_of(self._server_name or self.app.server_var.get())

    def _toggle_show_all(self):
        self.exts = () if self.show_all_var.get() else self._orig_exts
        self.grid_view.exts = self.exts
        self.grid_view.set_rows(self.rows, self.path)
        if self._mode == "details":
            self._populate_tree_root()

    def _update_nav_buttons(self):
        self.back_btn.configure(state="normal" if self._history.back_stack else "disabled")
        self.fwd_btn.configure(state="normal" if self._history.fwd_stack else "disabled")

    def _show_crumb(self):
        self.entry.delete(0, "end")
        self.entry.insert(0, self.path)
        self.entry.xview_moveto(1.0)

    def _edit_path(self, _e=None):
        if not self.winfo_exists() or not self.winfo_ismapped():
            return
        self.entry.focus_set()
        self.entry.select_range(0, "end")
        self.entry.icursor("end")

    def _commit_entry(self):
        self._completer.hide()
        t = self.entry.get().strip()
        if t:
            self.navigate(t)

    def set_mode(self, mode, user=False):
        self._mode = mode
        self.mode_btn.configure(text="Icons" if mode == "details" else "Details")
        self.tree.pack_forget()
        self.grid_view.pack_forget()
        if mode == "details":
            self.gbar.pack_forget()
            self.tbar.pack(side="right", fill="y")
            self.tree.pack(side="left", fill="both", expand=True)
            self._populate_tree_root()
        else:
            self.tbar.pack_forget()
            self.gbar.pack(side="right", fill="y")
            self.grid_view.pack(side="left", fill="both", expand=True)
        self.app.fm_mode = mode
        if user:
            self.app._fm_mode_user = mode

    def activated(self):
        self.navigate(self.path, history=False) if self.path else self.refresh_roots()

    def _render_places(self, roots):
        for child in self.places_bar.winfo_children():
            child.destroy()
        if not roots:
            return
        ttk.Label(self.places_bar, text="Places:", style="Muted.TLabel").pack(side="left", padx=(0, 4))
        for item in roots:
            path = item["path"]
            label = item.get("name") or path
            btn = ttk.Button(self.places_bar, text=label, style="Ghost.TButton",
                             command=lambda p=path: self.navigate(p))
            btn.pack(side="left", padx=(0, 2))
            tip(btn, path)

    def refresh_roots(self):
        def done(rs):
            if not self.winfo_exists() or not rs or isinstance(rs, tuple):
                return
            self._render_places(rs)
            if not self.path:
                self.navigate(rs[0]["path"], history=False)
        self.server.call("fs.roots", None, done)

    def navigate(self, path, *, history=True):
        self._completer.hide()
        path = (path or "").strip()
        if "://" in path:
            return self.app.open_model(path, self._server_name or self.app.server_var.get())
        target = path or "/"
        if history:
            self._history.push(self.path, target)
        self.path = target
        self._update_nav_buttons()
        self._show_crumb()
        if not self.server.up:
            return self.info.configure(text=f"{self.server.name} is offline")
        self.server.call("fs.list", {"path": self.path},
                         lambda rows, p=self.path: self._show(rows, p))

    def go_back(self):
        prev = self._history.go_back(self.path)
        if prev:
            self.navigate(prev, history=False)

    def go_forward(self):
        nxt = self._history.go_forward(self.path)
        if nxt:
            self.navigate(nxt, history=False)

    def go_up(self):
        parent = self.path.rstrip("/").rsplit("/", 1)[0] or "/"
        if parent != self.path:
            self.navigate(parent)

    def _show(self, rows, expected_path=None):
        if not self.winfo_exists():
            return
        if expected_path is not None and expected_path != self.path:
            return
        if isinstance(rows, tuple):
            self.info.configure(text=str(rows[1]))
            return
        self.rows = sort_rows(rows or [], self._sort_key, self._sort_reverse)
        self.grid_view.set_rows(self.rows, self.path)
        self.info.configure(text=f"{len(self.rows)} items")
        if self._mode == "details":
            self._populate_tree_root()
        else:
            self._show_crumb()

    def _update_sort_headings(self):
        arrow = " ▼" if self._sort_reverse else " ▲"
        for cid, title, key in (("#0", "Name", "name"), ("size", "Size", "size"),
                                ("mtime", "Modified", "mtime")):
            self.tree.heading(cid, text=title + (arrow if self._sort_key == key else ""))

    def _sort(self, column):
        if self._sort_key == column:
            self._sort_reverse = not self._sort_reverse
        else:
            self._sort_key, self._sort_reverse = column, False
        self.rows = sort_rows(self.rows, self._sort_key, self._sort_reverse)
        self._update_sort_headings()
        self.grid_view.set_rows(self.rows, self.path)
        if self._mode == "details":
            self._populate_tree_root()

    def _populate_tree_root(self):
        self._tree_meta.clear()
        self.tree.delete(*self.tree.get_children())
        root_path = self.path or "/"
        node = self.tree.insert("", "end", text=root_path, open=True, tags=(root_path,),
                                image=icon("dir"))
        self._tree_meta[node] = {"path": root_path, "dir": True, "mdat": ""}
        self._insert_tree_rows(node, self.rows, root_path)

    def _insert_tree_rows(self, node, rows, path):
        for r in rows or []:
            if not _ext_ok(r, self.exts):
                continue
            is_dir = r["kind"] == "dir"
            mdat = r.get("mdat") or ""
            full = join(path, r["name"])
            label = f"{r['name']}  [MDAT]" if mdat else r["name"]
            size_text = "" if is_dir else human(r["size"])
            kid = self.tree.insert(node, "end", text=label, image=icon(icon_for(r)),
                                   values=(size_text, fmt_time(r["mtime"])), tags=(full,))
            self._tree_meta[kid] = {"path": full, "dir": is_dir, "mdat": mdat}
            if is_dir:
                self.tree.insert(kid, "end", text="...")

    def _walk(self, nodes):
        for n in nodes:
            yield n
            yield from self._walk(self.tree.get_children(n))

    def _pump(self, _e=None):
        for node in list(self._walk(self.tree.get_children(""))):
            try:
                if not self.tree.item(node, "open"):
                    continue
                kids = self.tree.get_children(node)
                tags = self.tree.item(node, "tags")
                path = tags[0] if tags else None
                if path and len(kids) == 1 and self.tree.item(kids[0], "text") == "...":
                    self.tree.delete(kids[0])
                    self.server.call("fs.list", {"path": path},
                                     lambda rows, n=node, p=path: self._fill_tree(n, rows, p))
            except tk.TclError:
                return

    def _fill_tree(self, node, rows, path):
        try:
            if not self.tree.exists(node) or self.tree.item(node, "tags")[0] != path:
                return
            if isinstance(rows, tuple):
                return
            self._insert_tree_rows(node, sort_rows(rows or [], self._sort_key, self._sort_reverse), path)
        except tk.TclError:
            return
        self._pump()

    def _tree_double(self, _e):
        node = self.tree.focus()
        if not node or not self.tree.item(node, "tags"):
            return
        meta = self._tree_meta.get(node)
        path = meta["path"] if meta else self.tree.item(node, "tags")[0]
        is_dir = meta["dir"] if meta else bool(self.tree.get_children(node))
        if is_dir:
            if any(self.tree.item(k, "text") == "..." for k in self.tree.get_children(node)):
                self.tree.item(node, open=True)
                self._pump()
            elif self.tree.get_children(node):
                self.tree.item(node, open=not self.tree.item(node, "open"))
            else:
                self.navigate(path)
        elif self.win:
            self._open_path(path)
        else:
            self.chosen(path)

    def _tree_menu(self, e):
        node = self.tree.identify_row(e.y)
        if not node:
            m = tk.Menu(self, tearoff=0, **theme.menu_colors(self.app.palette()))
            self.blank_menu(m)
            if m.index("end") is not None:
                popup(m, e.x_root, e.y_root)
            return
        self.tree.selection_set(node)
        meta = self._tree_meta.get(node)
        path = meta["path"] if meta else self.tree.item(node, "tags")[0]
        is_dir = meta["dir"] if meta else bool(self.tree.get_children(node))
        mdat = meta["mdat"] if meta else ""
        self._menu_for(path, is_dir, e, mdat=mdat)

    def _typeahead(self, event):
        char = getattr(event, "char", "")
        if not char or not char.isprintable():
            return
        self._typed += char.lower()
        if self._typed_job:
            try:
                self.after_cancel(self._typed_job)
            except tk.TclError:
                pass
        self._typed_job = self.after(TYPEAHEAD_RESET_MS, lambda: setattr(self, "_typed", ""))
        wanted = self._typed
        for row in self.rows:
            if row["name"].lower().startswith(wanted):
                self._select_row(row)
                return "break"

    def _select_row(self, row):
        if self._mode == "details":
            path = join(self.path, row["name"])
            for node in self._walk(self.tree.get_children("")):
                if self.tree.item(node, "tags") and self.tree.item(node, "tags")[0] == path:
                    self.tree.selection_set(node)
                    self.tree.focus(node)
                    self.tree.see(node)
                    return
        else:
            self.grid_view.selected = row
            self.grid_view._draw()
            height = max(1, self.grid_view.winfo_height())
            region = self.grid_view.cget("scrollregion").split()
            total = float(region[3]) if len(region) == 4 else height
            self.grid_view.yview_moveto(max(0.0, min(1.0, row.get("y", 0) / total)))

    def _open_row(self, row):
        path = join(self.path, row["name"])
        if row["kind"] == "dir":
            return self.navigate(path)
        if self.win:
            self._open_path(path)
        else:
            self.chosen(path)

    def _open_path(self, path):
        if self.page is not None and self.on_double:
            return self.page.run(self.on_double, {"path": path, "name": path.rsplit("/", 1)[-1]})
        self.app.open_file(path, self._server_name or self.app.server_var.get())

    def chosen(self, path):
        self.app.open_file(path, self._server_name or self.app.server_var.get())

    def refresh_fs(self):
        self.navigate(self.path or "/", history=False)

    def open_rsync(self):
        RsyncDialog(self.app, self, initial_path=self.path)

    def _row_menu(self, menu, row):
        self._menu_for_menu(menu, join(self.path, row["name"]), row["kind"] == "dir",
                            row.get("mdat") or "")

    def _post_items(self, menu, path, is_dir, mdat="", spec_items=None):
        from matformer.interface.gui.core import expr
        name = path.rsplit("/", 1)[-1]
        ext = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
        ctx = {"path": path, "name": name, "dir": is_dir, "ext": ext, "mdat": mdat or ""}
        items = self.menu_spec if spec_items is None else spec_items
        need_sep, has_any = False, False
        for item in items or []:
            if item.get("sep"):
                need_sep = has_any
                continue
            if not expr.test(item.get("when"), ctx):
                continue
            if need_sep:
                menu.add_separator()
                need_sep = False
            menu.add_command(label=expr.resolve(item.get("label", ""), ctx),
                             command=lambda s=item.get("do", []), c=ctx: self.page.run(s, c))
            has_any = True

    def blank_menu(self, menu):
        if self.page is not None and self.blank_spec is not None:
            return self._post_items(menu, self.path, True, spec_items=self.blank_spec)
        menu.add_command(label="New folder…", command=self.mkdir)
        menu.add_command(label="Refresh", command=self.refresh_fs)
        menu.add_command(label="Edit path (Ctrl+L)", command=self._edit_path)

    def _menu_for(self, path, is_dir, e, mdat=""):
        m = tk.Menu(self, tearoff=0, **theme.menu_colors(self.app.palette()))
        self._menu_for_menu(m, path, is_dir, mdat)
        if m.index("end") is not None:
            popup(m, e.x_root, e.y_root)

    def _menu_for_menu(self, m, path, is_dir, mdat=""):
        if self.page is not None and self.menu_spec is not None:
            return self._post_items(m, path, is_dir, mdat)
        from matformer.interface.gui.core.files import open_config_viewer, open_properties_dialog
        name, app = path.rsplit("/", 1)[-1], self.app
        low = name.lower()
        kinds = spec.app_cfg().get("files", {})
        is_cfg = not is_dir and low.endswith(tuple(kinds.get("config", ())))
        is_weights = not is_dir and low.endswith(tuple(kinds.get("weights", ())))
        is_data = not is_dir and (low.endswith(tuple(kinds.get("data", ()))) or low.endswith(tuple(kinds.get("generative", ()))))
        if mdat:
            m.add_command(label="Open in Data / MDAT", command=lambda: app.open_dataset(path))
        if is_dir:
            m.add_command(label="Open folder", command=lambda: self.navigate(path))
        if is_cfg or (not is_dir and low.endswith((".ckpt", ".pt"))):
            m.add_command(label="Inspect config…", command=lambda p=path: open_config_viewer(app, p))
        if is_cfg:
            m.add_command(label="Edit config", command=lambda: app.open_config(path))
            m.add_command(label="Train with this config", command=lambda: app.start_training(path))
        if is_weights:
            m.add_command(label="Load as model in Tasks", command=lambda: app.open_model(path))
        if not is_dir and low.endswith(tuple(kinds.get("data", ()))):
            m.add_command(label="Annotate…",
                          command=lambda p=path: app.renderer.open_wizard(app, "annotate", {"input": p}))
        m.add_separator()
        m.add_command(label="Properties…", command=lambda p=path: open_properties_dialog(app, p))
        m.add_command(label="Copy path", command=lambda: app.copy(path))
        if is_weights or is_data or mdat:
            m.add_separator()
            if is_weights:
                m.add_command(label="Add to favourite models", command=lambda: self.fav(path, "models"))
            if is_data or mdat:
                m.add_command(label="Add to favourite datasets", command=lambda: self.fav(path, "datasets"))
        m.add_separator()
        m.add_command(label="Rename…", command=lambda: self.rename(path))
        m.add_command(label="Delete…", command=lambda: self.delete(path))

    def move_into(self, src_path: str, dst_dir: str):
        src_clean = (src_path or "").rstrip("/")
        dst_clean = (dst_dir or "").rstrip("/") or "/"
        if not src_clean or not dst_dir or src_clean == dst_clean:
            return
        if dst_clean.startswith(src_clean + "/"):
            return
        parent = src_clean.rsplit("/", 1)[0] or "/"
        if parent == dst_clean:
            return
        name = src_clean.rsplit("/", 1)[-1]
        dst_name = dst_clean.rsplit("/", 1)[-1] or "/"
        target = join(dst_clean, name)

        def _done(res):
            if isinstance(res, tuple):
                self.app.toast(f"move failed: {res[1]}", error=True)
                return
            self.app.toast(f"moved {name} -> {dst_name}/")
            self.refresh_fs()

        self.server.call("fs.rename", {"path": src_clean, "to": target}, _done)

    def _on_grid_move(self, src_item, dst_folder):
        if not src_item or not dst_folder or dst_folder.get("kind") != "dir":
            return
        if src_item is dst_folder:
            return
        self.move_into(join(self.path, src_item["name"]), join(self.path, dst_folder["name"]))

    def _tree_drag_start(self, event):
        iid = self.tree.identify_row(event.y)
        meta = self._tree_meta.get(iid) if iid else None
        if not iid or not meta or not self.tree.parent(iid):
            self._tree_drag = None
            return
        self._tree_drag = {"iid": iid, "path": meta["path"], "x": event.x, "y": event.y, "active": False}

    def _tree_drag_motion(self, event):
        drag = self._tree_drag
        if not drag:
            return
        if not drag["active"]:
            if abs(event.x - drag["x"]) < 8 and abs(event.y - drag["y"]) < 8:
                return
            drag["active"] = True
            self.tree.configure(cursor="hand2")
        over = self.tree.identify_row(event.y)
        meta = self._tree_meta.get(over) if over else None
        if over and over != drag["iid"] and meta and meta.get("dir"):
            self.tree.selection_set(over)

    def _tree_drag_drop(self, event):
        drag = self._tree_drag
        self._tree_drag = None
        if not drag:
            return
        if drag["active"]:
            self.tree.configure(cursor="")
            over = self.tree.identify_row(event.y)
            meta = self._tree_meta.get(over) if over else None
            if over and over != drag["iid"] and meta and meta.get("dir"):
                self.move_into(drag["path"], meta["path"])

    def mkdir(self):
        name = simpledialog.askstring("New folder", "Name:", parent=self)
        if name:
            self.server.call("fs.mkdir", {"path": join(self.path, name)},
                             lambda r: self.refresh_fs())

    def rename(self, path):
        name = path.rsplit("/", 1)[-1]
        new = simpledialog.askstring("Rename", "New name:", initialvalue=name, parent=self)
        if new and new != name:
            self.server.call("fs.rename", {"path": path, "to": join(path.rsplit("/", 1)[0], new)},
                             lambda r: self.refresh_fs())

    def delete(self, path):
        if messagebox.askyesno("Delete", f"Delete {path.rsplit('/', 1)[-1]} from the server?", parent=self):
            self.server.call("fs.delete", {"path": path}, lambda r: self.refresh_fs())

    def fav(self, path, kind):
        self.server.call("fav.add", {"kind": kind, "item": path},
                         lambda r: self.app.toast(f"added to {kind}: {path}"))

    def server_changed(self):
        self._history.clear()
        self.path = ""
        self._update_nav_buttons()
        self.refresh_roots()


class FileGrid(tk.Canvas):
    def __init__(self, app, parent, on_open, on_menu, blank_menu, exts=(), on_move=None):
        super().__init__(parent, bd=0, highlightthickness=0)
        self.app, self.on_open, self.on_menu, self.on_move = app, on_open, on_menu, on_move
        self.blank_menu_fn, self.exts = blank_menu, tuple(exts)
        self.items, self.selected, self.path = [], None, ""
        self._drag_item, self._drag_start = None, (0, 0)
        self._drag_active, self._drop_target = False, None
        self.bind("<Configure>", lambda e: self._layout())
        self.bind("<Button-1>", lambda e: self._click(e))
        self.bind("<B1-Motion>", self._drag_motion)
        self.bind("<ButtonRelease-1>", self._drag_release)
        self.bind("<Double-Button-1>", lambda e: self._click(e, open_it=True))
        self.bind("<Button-3>", self._right)
        self.bind("<Motion>", self._hover)
        self.bind("<Leave>", lambda e: dismiss())
        self.bind("<Enter>", lambda e: self._wheel_bind(True))
        self.bind("<Leave>", lambda e: self._wheel_bind(False))
        app.register_paintable(self)

    def repaint(self, p):
        self.configure(bg=p["surface"], highlightthickness=0)
        self._draw()

    def _wheel(self, e):
        if not self.winfo_exists() or not self.winfo_ismapped() or not getattr(self, "_wheel_active", False):
            return
        self.yview_scroll(-1 if getattr(e, "num", 0) == 4 or e.delta > 0 else 1, "units")

    def _wheel_bind(self, on):
        self._wheel_active = bool(on)
        if on and not getattr(self, "_wheel_bound", False):
            self._wheel_bound = True
            self.bind("<MouseWheel>", self._wheel, add="+")
            self.bind("<Button-4>", self._wheel, add="+")
            self.bind("<Button-5>", self._wheel, add="+")

    def set_rows(self, rows, path):
        self.path, self.selected = path, None
        self._drag_item, self._drag_active, self._drop_target = None, False, None
        self.items = [r for r in rows if _ext_ok(r, self.exts)]
        self._layout()

    def _layout(self):
        cols = max(1, self.winfo_width() // CELL_W)
        for i, it in enumerate(self.items):
            it["x"], it["y"] = (i % cols) * CELL_W + 8, (i // cols) * CELL_H + 8
        rows = (len(self.items) + cols - 1) // cols if cols else 1
        self.configure(scrollregion=(0, 0, max(self.winfo_width(), cols * CELL_W),
                                     max(self.winfo_height(), rows * CELL_H + 12)))
        self._draw()

    def _draw(self):
        self.delete("all")
        p = self.app.palette()
        for it in self.items:
            x, y = it.get("x", 0), it.get("y", 0)
            sel = it is self.selected
            drop = self._drag_active and it is self._drop_target
            if drop:
                self.create_rectangle(x - 2, y - 2, x + CELL_W - 10, y + CELL_H - 10,
                                      fill=p["accent_soft"], outline=p["accent"], width=2, dash=(4, 2), tags="bg")
            elif sel:
                self.create_rectangle(x - 2, y - 2, x + CELL_W - 10, y + CELL_H - 10,
                                      fill=p["accent_soft"], outline=p["accent"], width=1, tags="bg")
            self.create_image(x + (CELL_W - 20) // 2, y + 40, image=icon(icon_for(it), 48), tags="i")
            if it.get("mdat"):
                bx1, by1 = x + CELL_W - 14, y + 4
                self.create_rectangle(bx1 - 34, by1, bx1, by1 + 14,
                                      fill=p["accent_soft"], outline=p["accent"], width=1)
                self.create_text(bx1 - 17, by1 + 7, text="MDAT", fill=p["accent"],
                                 font=("TkDefaultFont", 7, "bold"))
            self._wrapped(it["name"], x + (CELL_W - 20) // 2, y + 82,
                          p["accent"] if (sel or drop) else p["text"])
        if not self.items:
            self.create_text(self.winfo_width() / 2, self.winfo_height() / 2,
                             text="(empty folder)", fill=p["faint"])

    def _wrapped(self, name, cx, cy, color):
        label = name if len(name) <= 17 else name[:14] + "…"
        self.create_text(cx, cy, text=label, fill=color, font=("TkDefaultFont", 8))

    def _at(self, e):
        x, y = self.canvasx(e.x), self.canvasy(e.y)
        for it in self.items:
            if it["x"] - 2 <= x < it["x"] + CELL_W - 10 and it["y"] - 2 <= y < it["y"] + CELL_H - 10:
                return it
        return None

    def _click(self, e, open_it=False):
        self.focus_set()
        it = self._at(e)
        self.selected = it
        self._drag_item = it if (it and not open_it and self.on_move) else None
        self._drag_start = (e.x, e.y)
        self._drag_active = False
        self._drop_target = None
        self._draw()
        if it and open_it:
            self.on_open(it)

    def _drag_motion(self, e):
        if not self._drag_item:
            return
        if not self._drag_active:
            if abs(e.x - self._drag_start[0]) < 8 and abs(e.y - self._drag_start[1]) < 8:
                return
            self._drag_active = True
            dismiss()
            self.configure(cursor="hand2")
        target = self._at(e)
        new_drop = target if (target and target is not self._drag_item and target.get("kind") == "dir") else None
        if new_drop is not self._drop_target:
            self._drop_target = new_drop
            self._draw()

    def _drag_release(self, _e):
        src = self._drag_item
        dst = self._drop_target
        was_dragging = self._drag_active
        self._drag_item = None
        self._drop_target = None
        self._drag_active = False
        if was_dragging:
            self.configure(cursor="")
            self._draw()
            if src and dst and callable(self.on_move):
                self.on_move(src, dst)

    def _hover(self, e):
        if self._drag_active:
            return
        it = self._at(e)
        if it and (it.get("mdat") or len(it["name"]) > 16 or it["kind"] == "file"):
            detail = f"MDAT ({it['mdat']})" if it.get("mdat") else (
                "Folder" if it["kind"] == "dir" else human(it["size"])
            )
            tooltip(f"{it['name']}\n{detail}   {fmt_time(it['mtime'])}", e.x_root, e.y_root)
        else:
            dismiss()

    def _right(self, e):
        it = self._at(e)
        self.selected = it
        self._draw()
        m = tk.Menu(self, tearoff=0, **theme.menu_colors(self.app.palette()))
        if it:
            self.on_menu(m, it)
        elif self.blank_menu_fn:
            self.blank_menu_fn(m)
        if m.index("end") is not None:
            popup(m, e.x_root, e.y_root)


class _SyncPane(ttk.Frame):
    def __init__(self, app, parent, title, initial_server, initial_path="",
                 on_navigate=None, on_menu=None):
        super().__init__(parent)
        self.app = app
        self.on_navigate = on_navigate
        self.on_menu = on_menu
        self.path, self.rows = "", []
        self._meta = {}
        self._roots = []
        self._last_up = None
        names = list(app.servers.keys())
        chosen = initial_server if initial_server in names else (names[0] if names else "")
        self.srv_var = tk.StringVar(value=chosen)

        head = ttk.Frame(self)
        head.pack(fill="x", pady=(0, 3))
        ttk.Label(head, text=f"{title}:", style="Head.TLabel").pack(side="left", padx=(0, 6))
        self.combo = ttk.Combobox(head, textvariable=self.srv_var, values=names,
                                  state="readonly", width=15)
        self.combo.pack(side="left")
        self.combo.bind("<<ComboboxSelected>>", lambda _e: self._on_server_change())
        self.connect_btn = ttk.Button(head, text="Connect", style="Ghost.TButton", width=8,
                                      command=self._connect_pane_server)
        self.state_lbl = ttk.Label(head, text="", style="Muted.TLabel")
        self.state_lbl.pack(side="left", padx=(8, 4))
        ttk.Button(head, text="⟳", width=2, style="Ghost.TButton",
                   command=self.refresh).pack(side="right")
        ttk.Button(head, text="▲", width=2, style="Ghost.TButton",
                   command=self.go_up).pack(side="right")

        bar = ttk.Frame(self)
        bar.pack(fill="x", pady=(0, 3))
        self.entry = ttk.Entry(bar)
        self.entry.pack(side="left", fill="x", expand=True, padx=(0, 3))
        self._completer = _PathCompleter(app, self.entry, self.server, self._commit_entry)
        ttk.Button(bar, text="Go", width=3, style="Ghost.TButton",
                   command=self._commit_entry).pack(side="left")

        self.places = ttk.Frame(self)
        self.places.pack(fill="x", pady=(0, 3))

        box = ttk.Frame(self)
        box.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(box, columns=("size", "mtime"), selectmode="browse")
        self.tree.column("#0", width=230, anchor="w")
        self.tree.column("size", width=74, anchor="e")
        self.tree.column("mtime", width=116, anchor="e")
        self.tree.heading("#0", text="Name", anchor="w")
        self.tree.heading("size", text="Size", anchor="e")
        self.tree.heading("mtime", text="Modified", anchor="e")
        sbar = ttk.Scrollbar(box, command=self.tree.yview)
        self.tree.configure(yscrollcommand=sbar.set)
        sbar.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="both", expand=True)
        self.tree.bind("<Double-1>", self._on_double)
        self.tree.bind("<Button-3>", self._on_right_click)

        self.info = ttk.Label(self, text="", style="Muted.TLabel")
        self.info.pack(fill="x", pady=(2, 0))
        self._update_status()
        if initial_path:
            self.load_roots(target=initial_path)
        else:
            self.load_roots()

    def server_name(self):
        return self.srv_var.get()

    def set_server(self, name):
        names = list(self.app.servers.keys())
        self.combo.configure(values=names)
        if name in names and self.srv_var.get() != name:
            self.srv_var.set(name)
            self._on_server_change()

    def server(self):
        return self.app.servers.get(self.srv_var.get())

    def spec(self):
        name = self.server_name()
        for sp in getattr(self.app, "server_specs", ()) or ():
            if sp.get("name") == name:
                return sp
        return {}

    def _connect_pane_server(self):
        name = self.server_name()
        if name and hasattr(self.app, "do_connect"):
            self.app.do_connect(name)
            self._update_status()

    def _update_status(self):
        srv = self.server()
        p = self.app.palette()
        up = bool(srv and srv.up)
        connecting = bool(srv and not srv.up and not srv.paused.is_set())
        if up:
            self.state_lbl.configure(text="● online", foreground=p["ok"])
            if self.connect_btn.winfo_ismapped():
                self.connect_btn.pack_forget()
        elif connecting:
            self.state_lbl.configure(text="◌ connecting…", foreground=p["warn"])
            if self.connect_btn.winfo_ismapped():
                self.connect_btn.pack_forget()
        else:
            self.state_lbl.configure(text="○ offline", foreground=p["faint"])
            if not self.connect_btn.winfo_ismapped():
                self.connect_btn.pack(side="left", padx=(4, 0), after=self.state_lbl)
        return up

    def sync_server_state(self):
        names = list(self.app.servers.keys())
        if list(self.combo.cget("values")) != names:
            self.combo.configure(values=names)
        up = self._update_status()
        if up and self._last_up is False:
            self.load_roots(target=self.path or None)
        self._last_up = up

    def _on_server_change(self):
        self.path = ""
        self._last_up = self._update_status()
        self.load_roots()

    def _commit_entry(self):
        t = self.entry.get().strip()
        if t:
            self.navigate(t)

    def go_up(self, propagate=True):
        if not self.path:
            return
        parent = self.path.rstrip("/").rsplit("/", 1)[0] or "/"
        if parent != self.path:
            self.navigate(parent)
            if propagate and callable(self.on_navigate):
                self.on_navigate(self, "up", None)

    def navigate_subdir(self, folder_name: str):
        if not folder_name or not self.path:
            return False
        for row in self.rows:
            if row.get("kind") == "dir" and row.get("name") == folder_name:
                self.navigate(join(self.path, folder_name))
                return True
        return False

    def navigate_place(self, place_name: str):
        for item in self._roots:
            if (item.get("name") or item.get("path")) == place_name:
                self.navigate(item["path"])
                return True
        return False

    def refresh(self):
        self._update_status()
        if self.path:
            self.navigate(self.path)
        else:
            self.load_roots()

    def load_roots(self, target=None):
        srv = self.server()
        self._last_up = self._update_status()
        for child in self.places.winfo_children():
            child.destroy()
        self._roots = []
        if not srv or not srv.up:
            self.tree.delete(*self.tree.get_children())
            self.info.configure(text=f"{self.server_name()} is offline")
            return

        def done(rs):
            if not self.winfo_exists() or not rs or isinstance(rs, tuple):
                return
            self._roots = list(rs)
            for item in rs:
                p = item["path"]
                lbl = item.get("name") or p

                def _go(path=p, name=lbl):
                    self.navigate(path)
                    if callable(self.on_navigate):
                        self.on_navigate(self, "place", name)

                btn = ttk.Button(self.places, text=lbl, style="Ghost.TButton", command=_go)
                btn.pack(side="left", padx=(0, 2))
                tip(btn, p)
            dest = target or (rs[0]["path"] if rs else "/")
            self.navigate(dest)

        srv.call("fs.roots", None, done)

    def navigate(self, path):
        self._completer.hide()
        self.path = (path or "/").strip() or "/"
        self.entry.delete(0, "end")
        self.entry.insert(0, self.path)
        self.entry.xview_moveto(1.0)
        srv = self.server()
        self._last_up = self._update_status()
        if not srv or not srv.up:
            self.tree.delete(*self.tree.get_children())
            self.info.configure(text=f"{self.server_name()} is offline")
            return
        srv.call("fs.list", {"path": self.path}, lambda rows, p=self.path: self._fill(rows, p))

    def _fill(self, rows, expected_path):
        if not self.winfo_exists() or expected_path != self.path:
            return
        if isinstance(rows, tuple):
            self.info.configure(text=str(rows[1]))
            return
        self.rows = sort_rows(rows or [], "name", False)
        self._meta.clear()
        self.tree.delete(*self.tree.get_children())
        for r in self.rows:
            is_dir = r["kind"] == "dir"
            mdat = r.get("mdat") or ""
            full = join(self.path, r["name"])
            label = f"{r['name']}  [MDAT]" if mdat else r["name"]
            iid = self.tree.insert(
                "", "end", text=label, image=icon(icon_for(r)),
                values=("" if is_dir else human(r["size"]), fmt_time(r["mtime"])),
            )
            self._meta[iid] = {"path": full, "name": r["name"], "dir": is_dir, "mdat": mdat}
        self.info.configure(text=f"{len(self.rows)} items")

    def open_folder(self, meta, propagate=True):
        if meta and meta.get("dir"):
            self.navigate(meta["path"])
            if propagate and callable(self.on_navigate):
                self.on_navigate(self, "enter", meta["name"])

    def _on_double(self, _e):
        sel = self.tree.selection()
        if not sel:
            return
        meta = self._meta.get(sel[0])
        if meta and meta["dir"]:
            self.open_folder(meta, propagate=True)

    def _on_right_click(self, event):
        iid = self.tree.identify_row(event.y)
        meta = None
        if iid:
            self.tree.selection_set(iid)
            meta = self._meta.get(iid)
        if not callable(self.on_menu):
            return
        m = tk.Menu(self, tearoff=0, **theme.menu_colors(self.app.palette()))
        self.on_menu(self, m, meta)
        if m.index("end") is not None:
            popup(m, event.x_root, event.y_root)

    def selected_item(self):
        sel = self.tree.selection()
        return self._meta.get(sel[0]) if sel else None


class RsyncDialog(tk.Toplevel):
    def __init__(self, app, parent, initial_path=""):
        super().__init__(parent)
        self.app = app
        self.title("Sync files (rsync)")
        self.transient(parent.winfo_toplevel())
        self._busy = False
        self._pending_jobs = []
        self._inflight_polls = set()
        self._poll_handle = None

        names = list(app.servers.keys())
        left_srv = app.server_var.get() if app.server_var.get() in names else (names[0] if names else "")
        right_srv = next((n for n in names if n != left_srv), left_srv)

        panes = ttk.Frame(self)
        panes.pack(fill="both", expand=True, padx=10, pady=(10, 6))

        self.left = _SyncPane(
            app, panes, "Left server", left_srv, initial_path=initial_path,
            on_navigate=self._on_pane_navigate, on_menu=self._pane_menu,
        )
        self.left.pack(side="left", fill="both", expand=True)

        mid = ttk.Frame(panes)
        mid.pack(side="left", fill="y", padx=10)
        ttk.Frame(mid).pack(fill="y", expand=True)
        center = ttk.Frame(mid)
        center.pack(fill="x")
        self.btn_lr = ttk.Button(center, text="Copy →", style="Accent.TButton", width=12,
                                 command=lambda: self._transfer(self.left, self.right))
        self.btn_lr.pack(pady=(0, 6))
        self.btn_rl = ttk.Button(center, text="← Copy", style="Accent.TButton", width=12,
                                 command=lambda: self._transfer(self.right, self.left))
        self.btn_rl.pack(pady=(0, 12))
        ttk.Separator(center, orient="horizontal").pack(fill="x", pady=6)
        self.sync_nav_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(center, text="Sync\nnavigation", variable=self.sync_nav_var).pack(anchor="w")
        self.delete_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(center, text="Delete extra\nfiles", variable=self.delete_var).pack(anchor="w", pady=(6, 0))
        self.as_job_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(center, text="Background\njob", variable=self.as_job_var).pack(anchor="w", pady=(6, 0))
        ttk.Frame(mid).pack(fill="y", expand=True)

        self.right = _SyncPane(
            app, panes, "Right server", right_srv,
            on_navigate=self._on_pane_navigate, on_menu=self._pane_menu,
        )
        self.right.pack(side="left", fill="both", expand=True)

        status_row = ttk.Frame(self)
        status_row.pack(fill="x", padx=10, pady=(0, 4))
        self.progress = ttk.Progressbar(status_row, mode="indeterminate", length=110)
        self.status_lbl = ttk.Label(status_row, text="Select a file or folder and click Copy.",
                                    style="Muted.TLabel")
        self.status_lbl.pack(side="left")

        log_box = ttk.Frame(self)
        log_box.pack(fill="x", padx=10, pady=(0, 6))
        self.log = Console(app, log_box, height=6)
        self.log.pack(fill="x")

        footer = ttk.Frame(self)
        footer.pack(fill="x", padx=10, pady=(0, 10))
        ttk.Button(footer, text="Connect server…", style="Ghost.TButton",
                   command=self._connect_peer_server).pack(side="left")
        ttk.Button(footer, text="Close", command=self.destroy).pack(side="right")
        self.bind("<Escape>", lambda _e: self.destroy())
        self.bind("<Destroy>", self._on_destroy, add="+")
        fit_dialog(self, 1080, 640)
        self._schedule_poll()

    def _on_destroy(self, event=None):
        if event is not None and event.widget is not self:
            return
        if self._poll_handle is not None:
            try:
                self.after_cancel(self._poll_handle)
            except tk.TclError:
                pass
            self._poll_handle = None

    def _schedule_poll(self):
        if not self.winfo_exists():
            return
        self._poll_handle = self.after(600, self._poll_state)

    def _poll_state(self):
        self._poll_handle = None
        if not self.winfo_exists():
            return
        self.left.sync_server_state()
        self.right.sync_server_state()
        for job in list(self._pending_jobs):
            rname, jid, dst_pane, item_name = job
            key = (rname, jid)
            if key in self._inflight_polls:
                continue
            runner = self.app.servers.get(rname)
            if not runner or not runner.up:
                continue
            self._inflight_polls.add(key)

            def _checked(res, j=job, k=key):
                self._inflight_polls.discard(k)
                if not self.winfo_exists():
                    return
                if isinstance(res, tuple):
                    return
                status = (res or {}).get("status") if isinstance(res, dict) else ""
                if status in ("done", "failed", "cancelled", "aborted"):
                    if j in self._pending_jobs:
                        self._pending_jobs.remove(j)
                    if status == "done":
                        self.status_lbl.configure(text=f"Synced {j[3]}.")
                        self.log.put(f"Job {j[1]} completed — refreshed {j[2].server_name()}.\n", "status")
                        j[2].refresh()
                    else:
                        reason = (res or {}).get("failure_reason") or status
                        self.status_lbl.configure(text=f"Sync {status}: {j[3]}")
                        self.log.put(f"Job {j[1]} {status}: {reason}\n", "err")

            runner.call("jobs.get", {"id": jid}, _checked)
        self._schedule_poll()

    def _connect_peer_server(self):
        from matformer.interface.gui.tk.splash import ServerPickerDialog

        def _picked(name):
            if not self.winfo_exists() or not name:
                return
            self.left.sync_server_state()
            self.right.sync_server_state()
            right_srv = self.right.server()
            if self.right.server_name() == self.left.server_name() or not (right_srv and right_srv.up):
                self.right.set_server(name)
            elif not (self.left.server() and self.left.server().up):
                self.left.set_server(name)
            self.status_lbl.configure(text=f"Connecting to '{name}' in background…")

        ServerPickerDialog(self.app, parent=self, on_pick=_picked, switch_active=False)

    def _on_pane_navigate(self, src_pane, action, target):
        if not self.sync_nav_var.get():
            return
        other = self.right if src_pane is self.left else self.left
        if action == "up":
            other.go_up(propagate=False)
        elif action == "enter" and target:
            other.navigate_subdir(target)
        elif action == "place" and target:
            other.navigate_place(target)

    def _pane_menu(self, pane, menu, meta):
        from matformer.interface.gui.core.files import (
            open_config_viewer, open_dataset_preview, open_properties_dialog,
        )
        other = self.right if pane is self.left else self.left
        sname = pane.server_name()
        if not meta:
            menu.add_command(label="Refresh", command=pane.refresh)
            return
        path = meta["path"]
        is_dir = bool(meta.get("dir"))
        low = (meta.get("name") or "").lower()
        kinds = spec.app_cfg().get("files", {})
        copy_lbl = "Copy to Right →" if pane is self.left else "← Copy to Left"

        if is_dir:
            menu.add_command(label="Open folder", command=lambda: pane.open_folder(meta, propagate=True))
        menu.add_command(label=copy_lbl, command=lambda: self._transfer(pane, other))

        is_config_like = not is_dir and (
            low.endswith(tuple(kinds.get("config", (".yaml", ".yml"))))
            or low.endswith((".ckpt", ".pt"))
        )
        is_dataset = not is_dir and low.endswith(tuple(kinds.get("data", (".jsonl", ".json", ".csv", ".tsv"))))
        if is_config_like or is_dataset:
            menu.add_separator()
        if is_config_like:
            menu.add_command(
                label="Inspect config…",
                command=lambda p=path, s=sname: open_config_viewer(self.app, p, server=s),
            )
        if is_dataset:
            menu.add_command(
                label="Inspect first row…",
                command=lambda p=path, s=sname: open_dataset_preview(
                    self.app, p, server=s, lines=1, title_prefix="First row"
                ),
            )

        menu.add_separator()
        menu.add_command(
            label="Properties…",
            command=lambda p=path, s=sname: open_properties_dialog(self.app, p, server=s),
        )
        menu.add_command(label="Copy path", command=lambda p=path: self.app.copy(p))
        menu.add_separator()
        menu.add_command(label="Refresh", command=pane.refresh)

    def _set_busy(self, busy, text=""):
        self._busy = busy
        state = "disabled" if busy else "normal"
        self.btn_lr.configure(state=state)
        self.btn_rl.configure(state=state)
        if busy:
            if not self.progress.winfo_ismapped():
                self.progress.pack(side="left", padx=(0, 8), before=self.status_lbl)
            self.progress.start(14)
        else:
            self.progress.stop()
            if self.progress.winfo_ismapped():
                self.progress.pack_forget()
        if text:
            self.status_lbl.configure(text=text)

    def _transfer(self, src_pane, dst_pane):
        if self._busy:
            return
        item = src_pane.selected_item()
        if not item:
            self.status_lbl.configure(text="Select a file or folder in the source pane first.")
            return
        if not dst_pane.path:
            self.status_lbl.configure(text="Destination pane has no open folder.")
            return
        try:
            runner_name, params = build_rsync_request(
                src_pane.server_name(), src_pane.spec(), item["path"],
                dst_pane.server_name(), dst_pane.spec(), dst_pane.path,
                delete=self.delete_var.get(),
            )
        except ValueError as err:
            self.status_lbl.configure(text=str(err))
            self.log.put(f"{err}\n", "err")
            return
        runner = self.app.servers.get(runner_name)
        if not runner or not runner.up:
            msg = f"Server '{runner_name}' is offline."
            self.status_lbl.configure(text=msg)
            self.log.put(f"{msg}\n", "err")
            return
        params = dict(params, as_job=bool(self.as_job_var.get()))
        summary_line = (
            f"{src_pane.server_name()}:{item['path']}  ->  {dst_pane.server_name()}:{dst_pane.path}"
        )
        self._set_busy(True, f"Syncing {item['name']}…")
        self.log.put(f"rsync ({runner_name}): {summary_line}\n", "meta")

        def done(res):
            if not self.winfo_exists():
                return
            if isinstance(res, tuple):
                self._set_busy(False, f"rsync failed: {res[1]}")
                self.log.put(f"ERROR: {res[1]}\n", "err")
                return
            jid = (res.get("job") or res.get("id")) if isinstance(res, dict) else None
            if jid and res.get("status"):
                self._set_busy(False, f"Queued background rsync job {jid} on {runner_name}.")
                self.log.put(f"Queued job {jid} ({res.get('status')})\n", "status")
                self._pending_jobs.append((runner_name, jid, dst_pane, item["name"]))
                if hasattr(self.app, "toast"):
                    self.app.toast(f"rsync job {jid} queued on {runner_name}")
                return
            text = (res.get("summary") or res.get("msg") or "done") if isinstance(res, dict) else str(res)
            self._set_busy(False, f"Synced {item['name']}.")
            self.log.put(f"{text}\n", "status")
            dst_pane.refresh()
            if hasattr(self.app, "toast"):
                self.app.toast(f"synced {item['name']}")

        runner.call("fs.rsync", params, done)


def pick(app, parent, root="", exts=(), server=None, title="Browse files on the server"):
    dlg = tk.Toplevel(parent)
    dlg.title(title)
    dlg.geometry("900x600")
    dlg.transient(parent)
    result = {"v": None}
    ex = Explorer(app, dlg, root=root, exts=exts, server=server, win=False)
    ex.set_mode("icons", user=False)
    ex.pack(fill="both", expand=True)
    ex.chosen = lambda p: (result.__setitem__("v", p), dlg.destroy())
    bb = ttk.Frame(dlg)
    bb.pack(fill="x", padx=8, pady=8)

    def ok():
        sel = ex.grid_view.selected if ex._mode == "icons" else None
        if sel:
            result["v"] = join(ex.path, sel["name"])
        else:
            node = ex.tree.focus() if ex._mode == "details" else ""
            result["v"] = ex.tree.item(node, "tags")[0] if node and ex.tree.item(node, "tags") else ex.path
        dlg.destroy()

    ttk.Button(bb, text="OK", style="Accent.TButton", command=ok).pack(side="right", padx=(6, 0))
    ttk.Button(bb, text="Cancel", command=dlg.destroy).pack(side="right")
    dlg.grab_set()
    parent.wait_window(dlg)
    return result["v"]
