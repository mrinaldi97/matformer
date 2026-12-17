"""Prompt history and saved prompt library (Layer 2 — pure Python)."""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

from .page import handler

PROMPTS_FILE = Path.home() / ".matformer_prompts.json"
MAX_HISTORY = 200


def _load_store(path: Path | None = None) -> dict:
    p = path or PROMPTS_FILE
    try:
        data = json.loads(p.read_text("utf-8"))
        if isinstance(data, dict):
            return {"history": list(data.get("history") or []), "saved": list(data.get("saved") or [])}
    except (OSError, json.JSONDecodeError):
        pass
    return {"history": [], "saved": []}


def _save_store(data: dict, path: Path | None = None) -> None:
    p = path or PROMPTS_FILE
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, indent=2, ensure_ascii=False), "utf-8")
    except OSError:
        pass


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _preview(text: str, limit: int = 90) -> str:
    one = " ".join(str(text or "").splitlines()).strip()
    return one if len(one) <= limit else one[: limit - 1] + "…"


def record_prompt_history(text: str, *, task: str = "", model: str = "", path: Path | None = None) -> dict | None:
    clean = str(text or "").strip()
    if not clean:
        return None
    store = _load_store(path)
    hist = store["history"]
    if hist and hist[0].get("text") == clean and hist[0].get("task", "") == (task or ""):
        hist[0]["timestamp"] = _now_iso()
        if model:
            hist[0]["model"] = model
        _save_store(store, path)
        return hist[0]
    entry = {"id": uuid.uuid4().hex[:10], "text": clean, "task": str(task or ""),
             "model": str(model or ""), "timestamp": _now_iso()}
    hist.insert(0, entry)
    del hist[MAX_HISTORY:]
    _save_store(store, path)
    return entry


def upsert_saved_prompt(*, text: str, title: str = "", category: str = "General",
                        task: str = "", entry_id: str = "", path: Path | None = None) -> dict:
    clean = str(text or "").strip()
    if not clean:
        raise ValueError("Prompt text cannot be empty.")
    cat = str(category or "").strip() or "General"
    lbl = str(title or "").strip() or _preview(clean, 48)
    store = _load_store(path)
    now = _now_iso()
    if entry_id:
        for item in store["saved"]:
            if item.get("id") == entry_id:
                item.update({"title": lbl, "category": cat, "text": clean, "task": str(task or ""), "updated_at": now})
                _save_store(store, path)
                return item
    item = {"id": entry_id or uuid.uuid4().hex[:10], "title": lbl, "category": cat,
            "text": clean, "task": str(task or ""), "updated_at": now}
    store["saved"].insert(0, item)
    _save_store(store, path)
    return item


def _delete_entry(bucket: str, entry_id: str, path: Path | None = None) -> bool:
    store = _load_store(path)
    before = len(store[bucket])
    store[bucket] = [x for x in store[bucket] if x.get("id") != entry_id]
    if len(store[bucket]) != before:
        _save_store(store, path)
        return True
    return False


def delete_saved_prompt(entry_id: str, path: Path | None = None) -> bool:
    return _delete_entry("saved", entry_id, path)


def delete_history_entry(entry_id: str, path: Path | None = None) -> bool:
    return _delete_entry("history", entry_id, path)


def clear_history(path: Path | None = None) -> int:
    store = _load_store(path)
    n = len(store["history"])
    store["history"] = []
    _save_store(store, path)
    return n


def _filter_query(page) -> tuple[str, str]:
    g = getattr(page, "getters", {}) or {}
    return (
        str(g["prompt_search"]() if "prompt_search" in g else "").strip().lower(),
        str(g["prompt_category"]() if "prompt_category" in g else "").strip(),
    )


def saved_prompts_rows(page) -> list[dict]:
    q, cat = _filter_query(page)
    rows = []
    for item in _load_store()["saved"]:
        item_cat = str(item.get("category") or "General")
        if cat and cat != "All categories" and item_cat.lower() != cat.lower():
            continue
        hay = f"{item.get('title', '')} {item_cat} {item.get('text', '')} {item.get('task', '')}".lower()
        if q and q not in hay:
            continue
        rows.append({**item, "category": item_cat, "preview": _preview(item.get("text", ""))})
    return rows


def history_prompts_rows(page) -> list[dict]:
    q, _cat = _filter_query(page)
    return [
        {**item, "preview": _preview(item.get("text", ""))}
        for item in _load_store()["history"]
        if not q or q in f"{item.get('text', '')} {item.get('task', '')} {item.get('model', '')}".lower()
    ]


def prompt_categories_rows(_page) -> list[dict]:
    cats = sorted({str(item.get("category") or "General") for item in _load_store()["saved"]})
    return [{"category": "All categories"}] + [{"category": c} for c in cats]


def _refresh_prompt_views(app, page=None):
    targets = [page] if page is not None else []
    for p in getattr(app, "pages", {}).values():
        if p not in targets and (getattr(p, "spec", {}).get("page", {}).get("id") == "task"
                                 or "saved_prompts" in (getattr(p, "spec", {}).get("source") or {})):
            targets.append(p)
    for p in targets:
        if hasattr(p, "fetch"):
            try:
                p.fetch(["saved_prompts", "prompt_history", "prompt_categories"])
            except Exception:
                pass


def _load_prompt_into_box(app, page, ctx) -> str | None:
    text = str(((ctx or {}).get("row") or {}).get("text") or "").strip()
    if not text:
        app.toast("select a prompt first", error=True)
        return None
    box = page.refs.get("prompt")
    if box is not None:
        page.renderer.set_value(box, text)
    tabs = page.refs.get("center_tabs")
    if tabs is not None:
        try:
            page.renderer.select_tab(tabs, 0)
        except Exception:
            pass
    return text


@handler("prompt_refresh")
def prompt_refresh(app, page, ctx):
    _refresh_prompt_views(app, page)


@handler("prompt_use")
def prompt_use(app, page, ctx):
    if _load_prompt_into_box(app, page, ctx):
        app.toast("loaded prompt into input box")


@handler("prompt_send_now")
def prompt_send_now(app, page, ctx):
    if _load_prompt_into_box(app, page, ctx):
        from .task import send
        send(app, page, ctx)


@handler("prompt_save_dialog")
def prompt_save_dialog(app, page, ctx):
    step = (ctx or {}).get("step") or {}
    if step.get("source", "current") == "row":
        row = (ctx or {}).get("row") or {}
        initial = {
            "id": row.get("id", "") if step.get("edit") else "",
            "title": row.get("title", ""),
            "category": row.get("category", "General") or "General",
            "text": row.get("text", ""),
        }
    else:
        getter = (getattr(page, "getters", {}) or {}).get("prompt")
        initial = {"id": "", "title": "", "category": "General", "text": str(getter() if getter else "").strip()}
    spec = (page.spec.get("dialog") or {}).get("save_prompt")
    if spec:
        page.renderer.open_dialog(app, spec, page.context({"prompt_edit": initial}))


@handler("prompt_upsert")
def prompt_upsert(app, page, ctx):
    answers = dict((ctx or {}).get("answers") or {})
    try:
        item = upsert_saved_prompt(
            text=answers.get("text", ""),
            title=answers.get("title", ""),
            category=answers.get("category", "General"),
            task=page.spec.get("page", {}).get("task_type", ""),
            entry_id=answers.get("id", ""),
        )
    except ValueError as exc:
        return app.toast(str(exc), error=True)
    app.toast(f"saved prompt '{item['title']}' [{item['category']}]")
    _refresh_prompt_views(app, page)


@handler("prompt_delete_saved")
def prompt_delete_saved(app, page, ctx):
    pid = str(((ctx or {}).get("row") or {}).get("id") or "")
    if not pid:
        return app.toast("select a saved prompt first", error=True)
    if delete_saved_prompt(pid):
        app.toast("deleted saved prompt")
        _refresh_prompt_views(app, page)


@handler("prompt_delete_history")
def prompt_delete_history(app, page, ctx):
    pid = str(((ctx or {}).get("row") or {}).get("id") or "")
    if not pid:
        return app.toast("select a history entry first", error=True)
    if delete_history_entry(pid):
        app.toast("removed history entry")
        _refresh_prompt_views(app, page)


@handler("prompt_clear_history")
def prompt_clear_history(app, page, ctx):
    n = clear_history()
    app.toast(f"cleared {n} history entry(ies)")
    _refresh_prompt_views(app, page)
