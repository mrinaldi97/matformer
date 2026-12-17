"""Generic Layer-2 UI handlers (view persistence, spec editing, column picking, var watchers)."""
from __future__ import annotations

import json
from pathlib import Path

from matformer.interface.gui.core.page import handler


@handler("watch_refresh")
def watch_refresh(app, page, ctx):
    step = ctx.get("step") or {}
    name, source = step.get("var"), step.get("source")
    var = page.vars.get(name)
    if var is None or not source:
        return
    wired = page.data.setdefault("_watched_vars", set())
    if (name, source) in wired:
        return
    wired.add((name, source))
    var.watch(lambda _val, s=source: page.fetch([s]))


@handler("edit_spec")
def edit_spec(app, page, ctx):
    step = ctx["step"]
    fields = step.get("fields") or []
    key = step.get("list")
    items = page.data.get(key) or []
    spec = ctx.get("spec")
    if spec is None:
        index = (ctx.get("row") or {}).get("index")
        if index is not None and 0 <= int(index) < len(items):
            spec = items[int(index)]

    def save(new):
        items_list = page.data.setdefault(key, [])
        if spec in items_list:
            items_list[items_list.index(spec)] = new
        else:
            items_list.append(new)
        if step.get("refresh"):
            page.fetch(step["refresh"] if isinstance(step["refresh"], list) else [step["refresh"]])
        page.paint()

    page.renderer.open_spec_dialog(page.view, step.get("title", "Edit"), fields, spec, save)


@handler("choose_columns")
def choose_columns(app, page, ctx):
    step = ctx["step"]
    available = page.data.get(step.get("available")) or []
    current = page.data.get(step.get("current"))

    def save(chosen):
        page.data[step.get("current")] = chosen
        page.paint()

    page.renderer.open_columns_dialog(page.view, available, current, save)


def _view_dir() -> Path:
    folder = Path.home() / ".matformer" / "views"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_view_state(page, keys, name: str) -> None:
    if not name:
        return
    path = _view_dir() / f"{name}.plotview.json"
    path.write_text(json.dumps({key: page.data.get(key) for key in keys}, indent=1), "utf-8")
    page.app.toast(f"view saved: {path}")


def list_saved_views() -> list[str]:
    return sorted(p.stem for p in _view_dir().glob("*.plotview.json"))


def load_view_state(page, keys, choice: str) -> None:
    if not choice or choice not in list_saved_views():
        return
    saved = json.loads((_view_dir() / f"{choice}.plotview.json").read_text("utf-8"))
    for key in keys:
        if key in saved:
            page.data[key] = saved[key]
    page.paint()


def reset_view_state(page, keys) -> None:
    for key in keys:
        page.data[key] = [] if key in ("panels", "wide_columns") else None
    page.paint()


@handler("view_menu")
def view_menu(app, page, ctx):
    keys = ctx["step"].get("keys") or []
    page.renderer.open_view_menu(app, page, keys)
