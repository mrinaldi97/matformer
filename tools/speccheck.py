"""Static check of the page specs: no typo should ever reach the screen.

Every component type must be registered, every step must name a verb the interpreter knows, and
every source, view id or table a spec points at must exist in the same spec. What a page hands to
the server (`params`, `args`) is opaque here: that vocabulary belongs to the server.

    python3 tools/speccheck.py
"""
import glob
import os
import sys
import tomllib

sys.path.insert(0, "/home/matteo/Ricerca/miei_progetti/matformer")
os.environ.setdefault("MATFORMER_SERVER", "0")

from matformer.interface.gui.core import page as core_page  # noqa: E402
from matformer.interface.gui.tk import render  # noqa: E402
from matformer.interface.gui.tk import shell as _shell  # noqa: E402,F401  (registers SHELL_VERBS)

# Keys that are containers, data for the server, or modifiers of a primary verb.
SKIP = {"params", "args", "rename", "var", "cells", "each", "upsert", "pairs", "info_extra",
        "menu", "items", "children", "do", "pack", "layout", "when", "on", "source", "page", "dialog"}
problems = []


def names_of(spec):
    ids = set()

    def hunt(node):
        if isinstance(node, dict):
            if node.get("id"):
                ids.add(node["id"])
            for key, value in node.items():
                if key not in SKIP:
                    hunt(value)
        elif isinstance(node, list):
            for value in node:
                hunt(value)
    hunt(spec.get("view", []))
    hunt(spec.get("page", {}).get("actions", []))
    return ids, set(spec.get("source", {})), set(spec.get("dialog", {}))


def check_steps(container, key, where, ids, dialogs):
    for step in container.get(key) or []:
        if not isinstance(step, dict):
            problems.append(f"{where}: {key} entry is not a table")
            continue
        if key in ("menu", "items") and ("do" in step or "items" in step or step.get("sep")):
            if "do" in step:
                check(step.get("do", []), where, ids, dialogs)
            if isinstance(step.get("items"), list):
                check_steps(step, "items", where, ids, dialogs)
            continue
        primary = set(step) & set(core_page.PRIMARY)
        if not primary and "dialog" not in step:
            problems.append(f"{where}: step has no primary verb: {sorted(step)}")
        if "dialog" in step and isinstance(step["dialog"], str) \
                and step["dialog"] not in dialogs:
            problems.append(f"{where}: dialog '{step['dialog']}' is not declared")
        if "handler" in step and isinstance(step["handler"], str) \
                and step["handler"] not in core_page.HANDLERS:
            problems.append(f"{where}: unknown handler '{step['handler']}'")
        for pointer in ("from_table", "clear", "into"):
            value = step.get(pointer)
            if isinstance(value, str) and value and pointer != "into" and value not in ids:
                problems.append(f"{where}: {pointer} -> unknown view '{value}'")


def check(steps, where, ids, dialogs):
    for step in steps:
        if isinstance(step, dict):
            check_steps({"x": [step]}, "x", where, ids, dialogs)


def walk(node, where, ids, sources, dialogs):
    if isinstance(node, dict):
        kind = node.get("type")
        if kind and kind not in render.BUILDERS:
            problems.append(f"{where}: unknown component '{kind}'")
        if node.get("source") and node["source"] not in sources:
            problems.append(f"{where}: view binds unknown source '{node['source']}'")
        if node.get("after") and node["after"] not in sources:
            problems.append(f"{where}: source waits for unknown source '{node['after']}'")
        for key in ("do", "menu", "items"):
            if isinstance(node.get(key), list):
                check_steps(node, key, where, ids, dialogs)
        for key, value in node.items():
            if key not in SKIP:
                walk(value, where, ids, sources, dialogs)
    elif isinstance(node, list):
        for item in node:
            walk(item, where, ids, sources, dialogs)


def main():
    from matformer.interface.gui.core.spec import normalize_panel_spec
    paths = sorted(glob.glob("matformer/interface/gui/toml/pages/*.toml"))
    panel_paths = sorted(glob.glob("matformer/**/gui_panels/*.toml", recursive=True))
    all_paths = [(p, False) for p in paths] + [(p, True) for p in panel_paths]
    for path, is_panel in all_paths:
        name = os.path.relpath(path)
        try:
            spec = tomllib.loads(open(path, encoding="utf-8").read())
            if is_panel:
                pid = os.path.splitext(os.path.basename(path))[0]
                spec = normalize_panel_spec(spec, pid)
        except Exception as problem:
            problems.append(f"{name}: TOML: {problem}")
            continue
        ids, sources, dialogs = names_of(spec)
        for source_name, source in spec.get("source", {}).items():
            if source and not ({"rpc", "cmd", "local", "var"} & set(source)):
                problems.append(f"{name}: source '{source_name}' has no rpc, cmd, local or var")
        for name_key in ("on_open", "poll_sources"):
            for source_name in spec.get("page", {}).get(name_key) or []:
                if source_name not in sources:
                    problems.append(f"{name}: {name_key} names unknown source '{source_name}'")
        walk(spec.get("view", []), name, ids, sources, dialogs)
        walk(spec.get("page", {}).get("actions", []), name, ids, sources, dialogs)
        for dname, dspec in (spec.get("dialog") or {}).items():
            if isinstance(dspec, dict) and isinstance(dspec.get("do"), list):
                check_steps(dspec, "do", f"{name}:dialog.{dname}", ids, dialogs)
        for tab in _tabs(spec):
            for source_name in tab.get("fetch") or []:
                if source_name not in sources:
                    problems.append(f"{name}: tab '{tab.get('tab')}' fetches unknown "
                                    f"source '{source_name}'")
    # Also validate app.toml menus, toolbar, and contextual page_menus
    app_cfg = tomllib.loads(open("matformer/interface/gui/toml/app.toml", encoding="utf-8").read())
    for item in app_cfg.get("toolbar") or []:
        check(item.get("do") or [], "app.toml:toolbar", set(), set())
    for menu in app_cfg.get("menu") or []:
        for item in menu.get("items") or []:
            if isinstance(item, dict) and not item.get("sep"):
                check(item.get("do") or [], f"app.toml:menu.{menu.get('title')}", set(), set())
    for scope, menus in (app_cfg.get("page_menus") or {}).items():
        for menu in menus or []:
            for item in menu.get("items") or []:
                if isinstance(item, dict) and not item.get("sep"):
                    check(item.get("do") or [], f"app.toml:page_menus.{scope}", set(), set())
    for dname, dspec in (app_cfg.get("dialog") or {}).items():
        if isinstance(dspec, dict) and isinstance(dspec.get("do"), list):
            check_steps(dspec, "do", f"app.toml:dialog.{dname}", set(), set())
    # Enforce 3-layer separation: ZERO tkinter imports in gui/core/
    import ast
    for path in sorted(glob.glob("matformer/interface/gui/core/*.py")):
        tree = ast.parse(open(path, encoding="utf-8").read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("tkinter"):
                        problems.append(f"{path}: forbidden tkinter import '{alias.name}' in gui/core")
            elif isinstance(node, ast.ImportFrom):
                if (node.module or "").startswith("tkinter"):
                    problems.append(f"{path}: forbidden tkinter import '{node.module}' in gui/core")
    print(f"checked {len(all_paths)} specs ({len(paths)} pages, {len(panel_paths)} plugin panels) + app.toml + 3-layer gate")
    if problems:
        print("\n".join(problems))
        return 1
    print("clean")
    return 0


def _tabs(spec):
    found = []

    def hunt(node):
        if isinstance(node, dict):
            if node.get("type") == "tabs":
                found.extend(node.get("children") or [])
            for value in node.values():
                hunt(value)
        elif isinstance(node, list):
            for value in node:
                hunt(value)
    hunt(spec.get("view", []))
    return found


sys.exit(main())
