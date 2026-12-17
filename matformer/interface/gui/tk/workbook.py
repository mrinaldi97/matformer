"""Domain-agnostic Layer-3 sectioned schema workbook & pattern-keyed override editor.

Zero Matformer concepts: any structured config/schema editor (YAML, TOML, JSON) can drive
`SchemaWorkbook` and `PatternOverridesDialog` purely from declarative node/spec dicts.
"""
from __future__ import annotations

import json
import tkinter as tk
from tkinter import ttk

from matformer.interface.gui.tk.widgets import Console, Form, ScrollBox, fit_dialog


def _tab_label(section: dict) -> str:
    name = (section.get("name") or "").replace("_None", "")
    return section["section"] if (not name or name == "default") else f"{section['section']}.{name}"


def _prepare_group_fields(fields: list[dict]) -> list[dict]:
    out, prev_group = [], None
    for f in fields:
        item = dict(f)
        grp = item.get("group")
        if grp and grp != prev_group:
            item["section"] = grp
        if grp:
            prefix = f"{grp.replace('_', ' ')} · "
            if str(item.get("label", "")).startswith(prefix):
                item["label"] = item["label"][len(prefix):]
        prev_group = grp
        out.append(item)
    return out


def _same_value(current, default, kind: str | None) -> bool:
    if current == default:
        return True
    if kind == "json":
        if current in (None, "") and default in (None, ""):
            return True
        ref = default
        if isinstance(ref, str):
            try:
                ref = json.loads(ref)
            except (ValueError, TypeError):
                pass
        return current == ref
    if kind in ("float", "sci"):
        try:
            a, b = float(current), float(default)
            return abs(a - b) <= 1e-12 * max(1.0, abs(a), abs(b))
        except (TypeError, ValueError):
            return False
    return False


def _flatten_dict(d: dict | None, prefix: str = "") -> dict:
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten_dict(v, key))
        else:
            out[key] = v
    return out


def _unflatten_dict(d: dict | None) -> dict:
    root: dict = {}
    for k, v in (d or {}).items():
        parts = k.split(".")
        node = root
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = v
    return root


class PatternOverridesDialog(tk.Toplevel):
    """Generic editor for pattern-keyed field override dicts, driven purely by a spec dict."""

    def __init__(self, app, spec: dict):
        super().__init__(app)
        self.app = app
        self.spec = dict(spec or {})
        self.item_count = max(1, int(self.spec.get("item_count") or 12))
        self.base_values = dict(self.spec.get("base_values") or {})
        self.rules = {str(k): dict(v) for k, v in (self.spec.get("initial_rules") or {}).items()
                      if isinstance(v, dict)}
        self.presets = list(self.spec.get("selector_presets") or ())
        self.strip_prefix = str(self.spec.get("strip_prefix") or "")
        self.active_key = None
        self.fields = self._normalize_fields(self.spec.get("fields") or [])
        self.title(str(self.spec.get("title") or "Edit overrides"))
        self.transient(app)
        self._build()
        self.bind("<Escape>", lambda _e: self.destroy())
        fit_dialog(self, 860, 580)

    def _normalize_fields(self, raw_fields: list[dict]) -> list[dict]:
        out = []
        pref = self.strip_prefix
        for f in raw_fields:
            item = dict(f)
            sub = item["name"]
            if pref and sub.startswith(pref):
                sub = sub[len(pref):]
            item["name"] = sub
            item["toggle"] = True
            item["on"] = False
            grp = item.get("group") or ""
            item["group"] = grp[len(pref):] if (pref and grp.startswith(pref)) else (grp or None)
            item["label"] = (sub.rsplit(".", 1)[-1] if "." in sub else sub).replace("_", " ").capitalize()
            if sub in self.base_values and self.base_values[sub] is not None:
                item["default"] = self.base_values[sub]
            out.append(item)
        return out

    def _build(self):
        bottom = ttk.Frame(self)
        bottom.pack(side="bottom", fill="x", padx=12, pady=10)
        ttk.Button(bottom, text="Apply", style="Accent.TButton", command=self._apply).pack(side="right", padx=4)
        ttk.Button(bottom, text="Cancel", style="Ghost.TButton", command=self.destroy).pack(side="right")

        pan = ttk.PanedWindow(self, orient="horizontal")
        pan.pack(fill="both", expand=True, padx=12, pady=(12, 4))

        left = ttk.Frame(pan)
        pan.add(left, weight=0)
        ttk.Label(left, text=str(self.spec.get("list_title") or "Rules"), style="Head.TLabel").pack(anchor="w")
        p = self.app.palette()
        self.rule_list = tk.Listbox(left, width=22, height=16, exportselection=False,
                                    font=("TkFixedFont", 9), activestyle="none",
                                    bg=p["surface"], fg=p["text"],
                                    selectbackground=p["accent_soft"], selectforeground=p["text"],
                                    highlightthickness=1, highlightbackground=p["border"], bd=0)
        self.rule_list.pack(fill="both", expand=True, pady=(4, 6))
        self.rule_list.bind("<<ListboxSelect>>", self._select_rule)
        lrow = ttk.Frame(left)
        lrow.pack(fill="x")
        ttk.Button(lrow, text="Add rule", command=self._add_rule).pack(side="left", padx=(0, 4))
        ttk.Button(lrow, text="Remove", style="Ghost.TButton", command=self._del_rule).pack(side="left")

        right = ttk.Frame(pan)
        pan.add(right, weight=1)
        top = ttk.Frame(right)
        top.pack(fill="x", pady=(0, 2))
        ttk.Label(top, text="Selector:").pack(side="left")
        self.sel_combo = ttk.Combobox(top, values=self.presets, width=18)
        self.sel_combo.pack(side="left", padx=6)
        self.sel_combo.bind("<KeyRelease>", lambda _e: self._update_preview())
        self.sel_combo.bind("<<ComboboxSelected>>", lambda _e: self._update_preview())
        if self.spec.get("selector_hint"):
            ttk.Label(top, text=str(self.spec["selector_hint"]), style="Muted.TLabel").pack(side="left")
        self.preview_lbl = ttk.Label(right, text="", style="Muted.TLabel")
        self.preview_lbl.pack(anchor="w", pady=(0, 4))
        if self.spec.get("override_hint"):
            ttk.Label(right, text=str(self.spec["override_hint"]), style="Muted.TLabel").pack(anchor="w", pady=(0, 4))

        self.scroll = ScrollBox(self.app, right, width=10)
        self.scroll.pack(fill="both", expand=True)
        self.form = None
        self._refresh_list(select_first=True)

    def _update_preview(self):
        matcher = self.spec.get("match_pattern")
        if not callable(matcher):
            return
        pat = self.sel_combo.get().strip()
        noun = str(self.spec.get("item_noun") or "item")
        if not pat:
            self.preview_lbl.configure(text=f"Enter a pattern or click 'Add rule' ({self.item_count} {noun}s)")
            return
        matched = matcher(pat, self.item_count)
        if matched:
            shown = ", ".join(str(i) for i in matched[:16]) + (f", … (+{len(matched) - 16})" if len(matched) > 16 else "")
            self.preview_lbl.configure(text=f"Matches {len(matched)}/{self.item_count} {noun}(s): [{shown}]",
                                       foreground=self.app.palette()["ok"])
        else:
            self.preview_lbl.configure(text=f"Matches 0/{self.item_count} {noun}s — check pattern syntax",
                                       foreground=self.app.palette()["warn"])

    def _on_field_change(self, name: str, value):
        dyn = self.spec.get("dynamic_subform")
        if not isinstance(dyn, dict) or name != dyn.get("trigger") or not value:
            return
        fetcher = dyn.get("fetch_fields")
        if not callable(fetcher):
            return
        cur_vals = self.form.values() if self.form else {}
        cur_vals[name] = value
        prefix = str(dyn.get("target_prefix") or "")
        group = str(dyn.get("target_group") or "")

        def _got(new_raw_fields):
            if not self.winfo_exists() or not isinstance(new_raw_fields, list):
                return
            new_sub = [{**f, "name": f"{prefix}{f['name']}", "group": group} for f in new_raw_fields]
            kept = [f for f in self.fields if not f["name"].startswith(prefix)]
            self.fields = kept + self._normalize_fields(new_sub)
            self._build_form(_unflatten_dict(cur_vals))

        fetcher(str(value), _got)

    def _build_form(self, overrides=None):
        if self.form is not None:
            self.form.destroy()
        self.form = Form(self.app, self.scroll.inner, _prepare_group_fields(self.fields),
                         on_field_change=self._on_field_change)
        self.form.pack(fill="x", anchor="n", padx=4, pady=4)
        for name, (_get, put, tog) in self.form.entries.items():
            if name in self.base_values and self.base_values[name] is not None:
                try:
                    put(self.base_values[name])
                except (ValueError, tk.TclError):
                    pass
            if tog is not None:
                tog.set(False)
        if overrides:
            self.form.load(_flatten_dict(overrides))

    def _commit_current(self):
        if self.form is None:
            return
        vals = _unflatten_dict(self.form.values())
        typed = self.sel_combo.get().strip()
        if self.active_key is None:
            if typed and vals:
                self.active_key = typed
                self.rules[self.active_key] = vals
            return
        new_key = typed or self.active_key
        if new_key != self.active_key:
            self.rules.pop(self.active_key, None)
            self.active_key = new_key
        self.rules[self.active_key] = vals

    def _refresh_list(self, select_key=None, select_first: bool = False):
        self.rule_list.delete(0, "end")
        keys = list(self.rules.keys())
        for k in keys:
            self.rule_list.insert("end", k)
        target = select_key if select_key in keys else (keys[0] if (select_first and keys) else None)
        if target is not None:
            self.rule_list.selection_set(keys.index(target))
            self.active_key = target
            self.sel_combo.set(target)
            self._build_form(self.rules.get(target))
        else:
            self.active_key = None
            self.sel_combo.set("")
            self._build_form({})
        self._update_preview()

    def _select_rule(self, _event=None):
        sel = self.rule_list.curselection()
        if not sel:
            return
        chosen = self.rule_list.get(sel[0])
        if chosen == self.active_key:
            return
        self._commit_current()
        self.active_key = chosen
        self.sel_combo.set(chosen)
        self._build_form(self.rules.get(chosen))
        self._update_preview()

    def _add_rule(self):
        self._commit_current()
        typed = self.sel_combo.get().strip()
        chosen = typed if (typed and typed not in self.rules) else next(
            (s for s in self.presets if s not in self.rules), f"rule_{len(self.rules)}")
        self.rules[chosen] = {}
        self._refresh_list(select_key=chosen)

    def _del_rule(self):
        if self.active_key is None:
            return
        self.rules.pop(self.active_key, None)
        self.active_key = None
        self._refresh_list(select_first=True)

    def _apply(self):
        self._commit_current()
        cleaned = {k: v for k, v in self.rules.items() if k and v}
        cb = self.spec.get("on_apply")
        if callable(cb):
            cb(cleaned)
        self.destroy()


def build_schema_workbook(app, parent, node, page):
    """Generic lazy-tabbed schema workbook driven purely by node config & RPC names from TOML."""
    tabs = ttk.Notebook(parent)
    blank = ttk.Frame(tabs)
    ttk.Label(blank, justify="center", style="Muted.TLabel",
              text=node.get("empty", "no document open")).pack(expand=True)
    tabs.add(blank, text="welcome")
    state = {"path": "", "tabs": {}, "order": [], "raw": None, "raw_tab": None,
             "raw_loaded": False, "raw_initial": "", "history": [], "extra_overrides": {},
             "want_select": None}
    variant_rpc = node.get("variant_rpc", "")
    raw_read_rpc = node.get("raw_read_rpc", "")
    section_actions = node.get("section_actions") or {}
    dynamic_fields = node.get("dynamic_fields") or []

    def field_value(entry, field_name: str):
        for form in (entry.get("basic_form"), entry.get("adv_form")):
            if form is not None and field_name in form.entries:
                try:
                    return form.entries[field_name][0]()
                except (KeyError, ValueError, tk.TclError):
                    pass
        for f in entry["section"]["fields"]:
            if f["name"] == field_name:
                return f.get("default")
        return None

    def set_override(entry, override_key: str, field_name: str, value):
        state["extra_overrides"][override_key] = value
        for form in (entry.get("basic_form"), entry.get("adv_form")):
            if form is not None and field_name in form.entries:
                form.load({field_name: value})

    def _rebuild_section_forms(entry, preserve_values=None):
        scroll = entry.get("scroll")
        if scroll is None:
            return
        for child in list(scroll.inner.winfo_children()):
            child.destroy()
        fields = entry["section"]["fields"]
        basic = [f for f in fields if not f.get("advanced")]
        advanced = [f for f in fields if f.get("advanced")]
        entry["basic_fields"], entry["adv_fields"], entry["adv_form"] = basic, advanced, None

        def _on_change(name, value, e=entry):
            if not value or not app.server.up:
                return
            for rule in dynamic_fields:
                if name != rule.get("trigger") or not rule.get("rpc"):
                    continue
                cur_vals = {}
                for fm in (e.get("basic_form"), e.get("adv_form")):
                    if fm is not None:
                        cur_vals.update(fm.values())
                cur_vals[name] = value
                t_pref = rule.get("target_prefix", "")
                t_grp = rule.get("target_group", "")

                def _got(res, tp=t_pref, tg=t_grp, val=value):
                    if isinstance(res, tuple) or not isinstance(res, dict):
                        return
                    new_sub = [{**f, "name": f"{tp}{f['name']}", "group": tg} for f in (res.get("fields") or [])]
                    e["section"]["fields"] = [f for f in e["section"]["fields"] if not f["name"].startswith(tp)] + new_sub
                    _rebuild_section_forms(e, preserve_values=cur_vals)
                    app.toast(f"loaded {val} schema fields")

                app.server.call(rule["rpc"], {"category": rule.get("category", ""), "variant": str(value)}, _got)

        basic_form = Form(app, scroll.inner, _prepare_group_fields(basic), on_field_change=_on_change)
        basic_form.pack(fill="x", anchor="n", padx=8, pady=(6, 4))
        if preserve_values:
            basic_form.load(preserve_values)
        entry["basic_form"] = basic_form

        if advanced:
            adv_btn = ttk.Button(scroll.inner, text=f"Advanced options ({len(advanced)})", style="Ghost.TButton")
            adv_btn.pack(anchor="w", padx=8, pady=(6, 4))
            adv_holder = ttk.Frame(scroll.inner)

            def _toggle_adv(e=entry, btn=adv_btn, holder=adv_holder, adv=advanced, pv=preserve_values):
                e["adv_visible"] = not e["adv_visible"]
                if e["adv_visible"]:
                    if e["adv_form"] is None:
                        e["adv_form"] = Form(app, holder, _prepare_group_fields(adv), on_field_change=_on_change)
                        e["adv_form"].pack(fill="x", anchor="n")
                        if pv:
                            e["adv_form"].load(pv)
                    holder.pack(fill="x", anchor="n", padx=8, pady=(0, 8))
                    btn.configure(text=f"Hide advanced options ({len(adv)})")
                else:
                    holder.pack_forget()
                    btn.configure(text=f"Advanced options ({len(adv)})")

            adv_btn.configure(command=_toggle_adv)
            if entry.get("adv_visible"):
                entry["adv_visible"] = False
                _toggle_adv()

    def _build_section_tab(entry):
        entry["built"] = True
        sec, frame, label = entry["section"], entry["frame"], entry["label"]
        hdr = ttk.Frame(frame)
        hdr.pack(fill="x", padx=10, pady=(8, 4))
        ttk.Label(hdr, text=f"Section: {label}", style="Head.TLabel").pack(side="left")
        ttk.Label(hdr, text="Type:", style="Muted.TLabel").pack(side="left", padx=(16, 4))
        variants = sec.get("variants") or []
        cur_var = sec.get("variant") or ""
        if variants and variant_rpc:
            vcombo = ttk.Combobox(hdr, values=variants, state="readonly", width=20)
            vcombo.set(cur_var)
            vcombo.pack(side="left")

            def _switch(_event=None, cb=vcombo, s=sec):
                chosen = cb.get()
                if not chosen or chosen == s.get("variant"):
                    return
                app.server.call(
                    variant_rpc,
                    {"path": state["path"], "section": s["section"], "variant": chosen, "name": s.get("name")},
                    lambda res: (cb.set(s.get("variant") or ""), app.toast(str(res[1]), error=True))
                    if isinstance(res, tuple)
                    else (app.toast(f"{label}: type set to {chosen}"), show(res)),
                )

            vcombo.bind("<<ComboboxSelected>>", _switch)
        else:
            ttk.Label(hdr, text=cur_var or "default").pack(side="left")

        sec_act = section_actions.get(sec["section"])
        if isinstance(sec_act, dict) and sec_act.get("handler"):
            ttk.Button(
                hdr,
                text=str(sec_act.get("label", "Action")),
                style="Ghost.TButton",
                command=lambda e=entry, a=sec_act: page.run(
                    [{"handler": a["handler"]}],
                    {"entry": e, "section": e["section"], "label": e["label"], "path": state["path"],
                     "field_value": field_value, "set_override": set_override, "extra_overrides": state["extra_overrides"]},
                ),
            ).pack(side="right")

        ttk.Separator(frame, orient="horizontal").pack(fill="x", padx=8, pady=(2, 4))
        scroll = ScrollBox(app, frame, width=10)
        scroll.pack(fill="both", expand=True)
        entry["scroll"] = scroll
        _rebuild_section_forms(entry)

    def _ensure_tab(tab_id=None):
        if not tab_id:
            try:
                tab_id = tabs.select()
            except tk.TclError:
                return
        if tab_id == state["raw_tab"]:
            if state["raw"] is None:
                state["raw"] = Console(app, tabs.nametowidget(tab_id), editable=True)
                state["raw"].pack(fill="both", expand=True)
            if not state["raw_loaded"] and state["path"] and raw_read_rpc:
                state["raw_loaded"] = True

                def _got_raw(res):
                    if isinstance(res, dict) and state["raw"] is not None:
                        txt = res.get("text", "")
                        state["raw_initial"] = txt
                        state["raw"].clear()
                        state["raw"].put(txt)
                        state["raw"].flush()

                app.server.call(raw_read_rpc, {"path": state["path"]}, _got_raw)
            return
        entry = state["tabs"].get(tab_id)
        if entry is not None and not entry["built"]:
            _build_section_tab(entry)

    tabs.bind("<<NotebookTabChanged>>", lambda _e: _ensure_tab())

    def show(payload):
        if not isinstance(payload, dict) or "sections" not in payload:
            page.set_subtitle("read failed")
            return
        prev_label = state.pop("want_select", None) or tabs.dsl_current()
        for tab_id in list(tabs.tabs()):
            w = tabs.nametowidget(tab_id)
            tabs.forget(tab_id)
            w.destroy()
        state.update(tabs={}, order=[], extra_overrides={}, raw=None, raw_tab=None,
                     raw_loaded=False, raw_initial="", want_select=None)
        sections = payload["sections"]
        select_id = None
        for section in sections:
            label = _tab_label(section)
            tab = ttk.Frame(tabs)
            tabs.add(tab, text=label)
            tid = str(tab)
            entry = {"frame": tab, "section": section, "label": label, "built": False,
                     "basic_form": None, "adv_form": None, "adv_visible": False,
                     "basic_fields": [], "adv_fields": []}
            state["tabs"][tid] = entry
            state["order"].append(entry)
            if label == prev_label:
                select_id = tid
        raw_tab = ttk.Frame(tabs)
        tabs.add(raw_tab, text=node.get("raw_tab", "file"))
        state["raw_tab"] = str(raw_tab)
        if prev_label == node.get("raw_tab", "file"):
            select_id = state["raw_tab"]
        if select_id:
            tabs.select(select_id)
        elif tabs.tabs():
            tabs.select(tabs.tabs()[0])
        _ensure_tab(tabs.select() if tabs.tabs() else None)
        page.set_subtitle(f"{state['path']}   ·   {len(sections)} sections")
        if state["path"] and state["path"] not in state["history"]:
            state["history"] = [state["path"]] + state["history"][:12]
        box = page.refs.get(node.get("path_combo", "config_path"))
        if box is not None:
            box.configure(values=state["history"])
            box.set(state["path"])

    def open_add_entry(sections_info, on_submit):
        by_cat = {r["category"]: r for r in sections_info if isinstance(r, dict) and r.get("category")}
        categories = sorted(by_cat)
        if not categories:
            return
        top = tk.Toplevel(app)
        top.title("Add entry")
        top.transient(app)
        body = ttk.Frame(top)
        body.pack(fill="both", expand=True, padx=14, pady=12)
        body.columnconfigure(1, weight=1)
        ttk.Label(body, text="Section:").grid(row=0, column=0, sticky="w", padx=(0, 10), pady=4)
        sec_cb = ttk.Combobox(body, values=categories, state="readonly", width=26)
        sec_cb.grid(row=0, column=1, sticky="ew", pady=4)
        ttk.Label(body, text="Variant:").grid(row=1, column=0, sticky="w", padx=(0, 10), pady=4)
        var_cb = ttk.Combobox(body, values=[], state="readonly", width=26)
        var_cb.grid(row=1, column=1, sticky="ew", pady=4)
        ttk.Label(body, text="Entry name:").grid(row=2, column=0, sticky="w", padx=(0, 10), pady=4)
        name_ent = ttk.Entry(body, width=26)
        name_ent.grid(row=2, column=1, sticky="ew", pady=4)
        name_hint = ttk.Label(body, text="", style="Muted.TLabel")
        name_hint.grid(row=3, column=1, sticky="w")

        def _on_sec(_event=None):
            info = by_cat.get(sec_cb.get(), {})
            variants = info.get("variants") or []
            var_cb.configure(values=variants, state="readonly" if variants else "normal")
            var_cb.set(info.get("default") or (variants[0] if variants else ""))
            is_multi = bool(info.get("multi", True))
            if is_multi:
                name_ent.configure(state="normal")
                name_hint.configure(text="Required for multi-entry sections")
            else:
                name_ent.delete(0, "end")
                name_ent.configure(state="disabled")
                name_hint.configure(text="Single-entry section (no entry name needed)")

        sec_cb.bind("<<ComboboxSelected>>", _on_sec)
        sec_cb.set(categories[0])
        _on_sec()
        bottom = ttk.Frame(top)
        bottom.pack(side="bottom", fill="x", padx=14, pady=(0, 12))

        def _ok():
            sec = sec_cb.get().strip()
            is_multi = bool(by_cat.get(sec, {}).get("multi", True))
            name = name_ent.get().strip() if is_multi else ""
            if not sec or (is_multi and not name):
                return app.toast("section and entry name are required", error=True)
            state["want_select"] = f"{sec}.{name}" if (is_multi and name and name != "default") else sec
            on_submit(sec, var_cb.get().strip(), name)
            top.destroy()

        ttk.Button(bottom, text="Add", style="Accent.TButton", command=_ok).pack(side="right", padx=4)
        ttk.Button(bottom, text="Cancel", style="Ghost.TButton", command=top.destroy).pack(side="right")
        top.bind("<Escape>", lambda _e: top.destroy())
        top.bind("<Return>", lambda _e: _ok())
        fit_dialog(top, 440, 0)

    def overrides():
        out = []
        for entry in state["order"]:
            if not entry["built"]:
                continue
            sec = entry["section"]
            prefix = f"{sec['section']}.{sec['name']}" if sec.get("name") else sec["section"]
            for form, flds in ((entry["basic_form"], entry["basic_fields"]),
                               (entry["adv_form"], entry["adv_fields"])):
                if form is None:
                    continue
                for field in flds:
                    full_key = f"{prefix}.{field['name']}"
                    if full_key in state["extra_overrides"]:
                        continue
                    try:
                        current = form.entries[field["name"]][0]()
                    except (KeyError, ValueError, tk.TclError):
                        continue
                    if not _same_value(current, field.get("default"), field.get("kind")):
                        out.append(f"{full_key}={json.dumps(current)}")
        for key, val in state["extra_overrides"].items():
            out.append(f"{key}={json.dumps(val)}")
        return out

    def dsl_dirty():
        if overrides():
            return True
        if state["raw"] is not None and state["raw_loaded"]:
            return state["raw"].text.get("1.0", "end-1c") != state["raw_initial"]
        return False

    def dsl_close():
        for tab_id in list(tabs.tabs()):
            w = tabs.nametowidget(tab_id)
            tabs.forget(tab_id)
            w.destroy()
        state.update(path="", tabs={}, order=[], extra_overrides={}, raw=None,
                     raw_tab=None, raw_loaded=False, raw_initial="")
        b = ttk.Frame(tabs)
        ttk.Label(b, justify="center", style="Muted.TLabel",
                  text=node.get("empty", "no document open")).pack(expand=True)
        tabs.add(b, text="welcome")
        box = page.refs.get(node.get("path_combo", "config_path"))
        if box is not None:
            try:
                box.set("")
            except tk.TclError:
                pass
        page.set_subtitle("")

    tabs.show = show
    tabs.open_add_entry = open_add_entry
    tabs.dsl_overrides = overrides
    tabs.dsl_dirty = dsl_dirty
    tabs.dsl_is_dirty = dsl_dirty
    tabs.dsl_close = dsl_close
    tabs.dsl_path = lambda: state["path"]
    tabs.dsl_set_path = lambda value: state.update(path=value)
    tabs.dsl_raw = lambda: (state["raw"].text.get("1.0", "end-1c") if state["raw"] else "")
    tabs.dsl_raw_into = lambda text: (
        state["raw"] and (state.update(raw_initial=text), state["raw"].clear(), state["raw"].put(text)))
    tabs.dsl_current = lambda: tabs.tab(tabs.select(), "text") if tabs.tabs() else ""
    page.refs[node.get("id") or "sheets"] = tabs
    return tabs
