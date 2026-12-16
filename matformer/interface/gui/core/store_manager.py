"""Frontend-independent handlers for the Activation Store Manager page (ZERO tkinter imports)."""
from __future__ import annotations

import json

from . import exports
from .page import handler


def _val(page, name, default=""):
    g = page.getters.get(name)
    if g is None:
        return default
    try:
        v = g()
        return default if v is None else v
    except Exception:
        return default


def _fmt_bytes(n) -> str:
    if n is None:
        return "—"
    v = float(n)
    for u in ("B", "KiB", "MiB", "GiB", "TiB"):
        if v < 1024.0 or u == "TiB":
            return f"{int(n):,} B" if u == "B" else f"{v:.2f} {u}"
        v /= 1024.0
    return str(n)


def _split_csv(raw) -> list[str] | None:
    items = [s.strip() for s in str(raw or "").split(",") if s.strip()]
    return items or None


def _store_params(page) -> dict:
    path = str(_val(page, "sm_path", "") or "").strip()
    backend = str(_val(page, "sm_backend", "lmdb") or "lmdb").strip()
    out = {"backend": backend}
    if path:
        out["path"] = path
    return out


@handler("sm_inspect")
def sm_inspect(app, page, ctx):
    if not app.server.up:
        return app.toast("connect to a server first", error=True)
    params = _store_params(page)

    def _done(res):
        if isinstance(res, tuple):
            return app.toast(f"inspect failed: {res[1]}", error=True)
        if not isinstance(res, dict):
            return
        page.data["sm_info"] = res
        details = res.get("databank_details") or []
        bank_rows = [
            {
                "name": d.get("name", ""),
                "row_count": d.get("row_count", 0),
                "addresses": len(d.get("addresses") or ()),
                "has_clusters": "yes" if d.get("has_clusters") else "no",
                "_addresses": list(d.get("addresses") or ()),
            }
            for d in details
        ]
        page.renderer.set_rows(page.refs.get("sm_banks_table"), bank_rows, "no databanks")
        info_rows = [
            {"property": "Path", "value": str(res.get("path") or "")},
            {"property": "Backend", "value": str(res.get("store_backend") or res.get("backend") or "")},
            {"property": "Disk size", "value": _fmt_bytes(res.get("file_size_bytes"))},
            {"property": "Databanks", "value": str(len(bank_rows))},
            {"property": "Cluster catalogs", "value": str(res.get("cluster_catalog_count", 0))},
        ]
        page.renderer.set_rows(page.refs.get("sm_info_table"), info_rows, "empty")
        bank_names = [r["name"] for r in bank_rows if r["name"]]
        combo = page.refs.get("sm_databank")
        if combo is not None:
            page.renderer.set_options(combo, bank_names, auto=True)
        if bank_names:
            page.set_value("sm_databank", bank_names[0])
            page.data["sm_active_bank"] = bank_names[0]
        page.data["sm_offset"] = 0
        sm_browse_rows(app, page, {"databank": bank_names[0] if bank_names else ""})
        sm_refresh_catalogs(app, page, {})

    app.server.call("store.inspect", params, _done)


@handler("sm_select_bank")
def sm_select_bank(app, page, ctx):
    row = (ctx or {}).get("row") or {}
    name = row.get("name")
    if name:
        page.set_value("sm_databank", name)
        page.data["sm_offset"] = 0
        sm_browse_rows(app, page, {})


@handler("sm_browse_rows")
def sm_browse_rows(app, page, ctx):
    if not app.server.up:
        return
    bank = str((ctx or {}).get("databank") or _val(page, "sm_databank", "") or page.data.get("sm_active_bank") or "").strip()
    if not bank:
        return
    page.data["sm_active_bank"] = bank
    try:
        limit = max(1, int(float(_val(page, "sm_page_size", 100) or 100)))
    except (TypeError, ValueError):
        limit = 100
    offset = max(0, int(page.data.get("sm_offset") or 0))
    params = {
        **_store_params(page),
        "databank": bank,
        "offset": offset,
        "limit": limit,
        "search": str(_val(page, "sm_search", "") or "").strip(),
        "label": str(_val(page, "sm_label_filter", "") or "").strip() or None,
    }

    def _done(res):
        if isinstance(res, tuple):
            return app.toast(f"browse failed: {res[1]}", error=True)
        if not isinstance(res, dict):
            return
        rows = []
        for r in res.get("rows") or []:
            addrs = r.get("addresses") or []
            rows.append({
                "id": r.get("id"),
                "label": r.get("label") if r.get("label") is not None else "",
                "num_tokens": r.get("num_tokens", ""),
                "addresses": len(addrs) if isinstance(addrs, list) else addrs,
                "text_preview": str(r.get("text_preview") or "").replace("\n", " ⏎ "),
            })
        total = int(res.get("total", len(rows)))
        page.data["sm_total"] = total
        page.renderer.set_rows(page.refs.get("sm_rows_table"), rows, "no matching rows")
        lbl = page.refs.get("sm_page_lbl")
        if lbl is not None:
            end = min(total, offset + len(rows))
            start = (offset + 1) if rows else 0
            page.renderer.set_text(lbl, f"{start}-{end} of {total}")

    app.server.call("store.rows", params, _done)


@handler("sm_step_offset")
def sm_step_offset(app, page, ctx):
    mode = ((ctx or {}).get("step") or {}).get("mode", "next")
    try:
        size = max(1, int(float(_val(page, "sm_page_size", 100) or 100)))
    except (TypeError, ValueError):
        size = 100
    cur = max(0, int(page.data.get("sm_offset") or 0))
    total = int(page.data.get("sm_total") or 0)
    if mode == "first":
        nxt = 0
    elif mode == "prev":
        nxt = max(0, cur - size)
    else:
        nxt = cur + size if (cur + size < total or total == 0) else cur
    page.data["sm_offset"] = nxt
    sm_browse_rows(app, page, {})


def _format_row_detail(res: dict) -> str:
    lines = [
        f"Databank: {res.get('databank')}   ·   Row ID: {res.get('id')}   ·   Label: {res.get('label')}",
        "",
        "--- Text ---",
        str(res.get("text") or "(no text)"),
        "",
        "--- Tensors ---",
    ]
    for addr, info in (res.get("tensors") or {}).items():
        lines.append(f"  {addr}: shape={info.get('shape')}  dtype={info.get('dtype')}  tokens={info.get('num_tokens')}")
    meta = res.get("meta") or {}
    if meta:
        lines.extend(["", "--- Metadata ---", json.dumps(meta, indent=2, ensure_ascii=False, default=str)])
    return "\n".join(lines)


@handler("sm_row_detail")
def sm_row_detail(app, page, ctx):
    row = (ctx or {}).get("row") or {}
    rid = row.get("id")
    if rid is None or not app.server.up:
        return
    bank = str(_val(page, "sm_databank", "") or "").strip()
    params = {**_store_params(page), "databank": bank, "row_id": rid}

    def _done(res):
        if isinstance(res, tuple):
            return app.toast(str(res[1]), error=True)
        if isinstance(res, dict):
            page.data["sm_last_detail"] = res
            view = page.refs.get("sm_detail")
            if view is not None:
                page.renderer.console_set(view, _format_row_detail(res))

    app.server.call("store.row_detail", params, _done)


@handler("sm_row_detail_window")
def sm_row_detail_window(app, page, ctx):
    detail = page.data.get("sm_last_detail")
    if isinstance(detail, dict):
        app.renderer.result_window(app, f"Row #{detail.get('id')} ({detail.get('databank')})", detail)
    else:
        app.toast("select a row first", error=True)


@handler("sm_delete_rows")
def sm_delete_rows(app, page, ctx):
    rows = page.renderer.selected_rows(page.refs.get("sm_rows_table"))
    if not rows:
        one = (ctx or {}).get("row")
        if one:
            rows = [one]
    ids = [r["id"] for r in rows if "id" in r]
    if not ids:
        return app.toast("select at least one row to delete", error=True)
    bank = str(_val(page, "sm_databank", "") or "").strip()
    if not page.renderer.confirm(app, f"Permanently delete {len(ids)} row(s) from '{bank}'?", page.view):
        return
    params = {**_store_params(page), "databank": bank, "row_ids": ids}
    app.server.call(
        "store.delete_rows", params,
        lambda r: app.toast(str(r[1]), error=True) if isinstance(r, tuple)
        else (app.toast(f"deleted {r.get('deleted_rows', len(ids))} row(s)"), sm_inspect(app, page, {})),
    )


@handler("sm_delete_bank")
def sm_delete_bank(app, page, ctx):
    bank = ((ctx or {}).get("row") or {}).get("name") or str(_val(page, "sm_databank", "") or "").strip()
    if not bank:
        return app.toast("select a databank first", error=True)
    if not page.renderer.confirm(app, f"Permanently delete entire databank '{bank}'?", page.view):
        return
    params = {**_store_params(page), "databank": bank}
    app.server.call(
        "store.delete_bank", params,
        lambda r: app.toast(str(r[1]), error=True) if isinstance(r, tuple)
        else (app.toast(f"deleted databank '{bank}'"), sm_inspect(app, page, {})),
    )


@handler("sm_export_selected_rows")
def sm_export_selected_rows(app, page, ctx):
    rows = page.renderer.selected_rows(page.refs.get("sm_rows_table"))
    ids = [str(r["id"]) for r in rows if "id" in r]
    dlg_spec = dict((page.spec.get("dialog") or {}).get("export_subset") or {})
    if not dlg_spec:
        return
    fields = []
    for f in dlg_spec.get("fields") or []:
        item = dict(f)
        if item.get("name") == "row_ids" and ids:
            item["default"] = ", ".join(ids)
        fields.append(item)
    dlg_spec["fields"] = fields
    app.renderer.open_dialog(app, dlg_spec, {"_page": page, "value": page.values()})


@handler("sm_export_subset")
def sm_export_subset(app, page, ctx):
    ans = dict((ctx or {}).get("answers") or {})
    target = str(ans.get("target_path") or "").strip()
    if not target:
        return app.toast("target store path is required", error=True)
    raw_rids = _split_csv(ans.get("row_ids"))
    row_ids = [int(x) if x.isdigit() else x for x in raw_rids] if raw_rids else None
    raw_cids = _split_csv(ans.get("cluster_ids"))
    cluster_ids = [int(x) for x in raw_cids if x.lstrip("-").isdigit()] if raw_cids else None
    params = {
        **_store_params(page),
        "target_path": target,
        "databanks": _split_csv(ans.get("databanks")),
        "addresses": _split_csv(ans.get("addresses")),
        "labels": _split_csv(ans.get("labels")),
        "row_ids": row_ids,
        "catalog_uuid": str(ans.get("catalog_uuid") or "").strip() or None,
        "cluster_ids": cluster_ids,
        "include_clusters": bool(ans.get("include_clusters", True)),
    }

    def _done(res):
        if isinstance(res, tuple):
            return app.toast(f"subset export failed: {res[1]}", error=True)
        app.toast(f"exported {res.get('total_rows', 0)} row(s) -> {res.get('path', target)} ({_fmt_bytes(res.get('file_size_bytes'))})")

    app.server.call("store.export_subset", params, _done)


@handler("sm_open_in_activations")
def sm_open_in_activations(app, page, ctx):
    path = str(_val(page, "sm_path", "") or "").strip()
    if not path:
        return app.toast("choose a store path first", error=True)
    if hasattr(app, "open_store"):
        app.open_store(path, "activations")


@handler("sm_refresh_catalogs")
def sm_refresh_catalogs(app, page, ctx):
    if not app.server.up:
        return
    app.server.call(
        "store.cluster_list", _store_params(page),
        lambda r: None if isinstance(r, tuple) else page.renderer.set_rows(
            page.refs.get("sm_catalogs_table"), r.get("catalogs") or [], "no saved cluster catalogs"
        ),
    )


@handler("sm_catalog_inspect")
def sm_catalog_inspect(app, page, ctx):
    row = (ctx or {}).get("row") or {}
    uid = row.get("uuid")
    if not uid:
        return
    app.server.call(
        "store.cluster_get", {**_store_params(page), "catalog_uuid": uid},
        lambda r: app.toast(str(r[1]), error=True) if isinstance(r, tuple)
        else app.renderer.result_window(app, f"Cluster Catalog {uid[:8]}", r.get("catalog") or r),
    )


@handler("sm_catalog_export")
def sm_catalog_export(app, page, ctx):
    row = (ctx or {}).get("row") or (page.rows_by_table.get("sm_catalogs_table") or {})
    uid = row.get("uuid")
    if not uid:
        return app.toast("select a cluster catalog first", error=True)
    ans = dict((ctx or {}).get("answers") or {})
    max_ex = int(ans.get("max_examples") or 0)
    fmt = str(ans.get("format") or "json").lower()
    dest = str(ans.get("destination") or "textarea")
    remote_path = str(ans.get("remote_path") or "").strip()
    params = {
        "catalog_uuid": uid,
        "max_examples": None if max_ex <= 0 else max_ex,
        "fmt": fmt,
        "path": remote_path if (dest == "remote" and remote_path) else None,
        "store_path": str(_val(page, "sm_path", "") or "").strip() or None,
        "backend": str(_val(page, "sm_backend", "lmdb") or "lmdb"),
    }

    def _done(res):
        if isinstance(res, tuple):
            return app.toast(str(res[1]), error=True)
        text = str(res.get("text") or "")
        if dest == "remote":
            return app.toast(f"saved clusters to {res.get('path') or remote_path}")
        if dest == "local":
            p = app.renderer.export_ask("Export clusters", f"clusters_{uid[:8]}.{fmt}", exports.DATA_FORMATS)
            if p:
                exports.write_text(p, text, title=f"Clusters {uid[:8]}")
                app.toast(f"saved {p}")
            return
        app.renderer.result_window(app, f"Cluster Examples ({uid[:8]})", text)

    app.server.call("store.cluster_export", params, _done)


@handler("sm_catalog_delete")
def sm_catalog_delete(app, page, ctx):
    row = (ctx or {}).get("row") or {}
    uid = row.get("uuid")
    if not uid:
        return
    if not page.renderer.confirm(app, f"Delete cluster catalog '{uid[:8]}'?", page.view):
        return
    app.server.call(
        "store.cluster_delete", {**_store_params(page), "catalog_uuid": uid},
        lambda r: app.toast(str(r[1]), error=True) if isinstance(r, tuple)
        else (app.toast(f"deleted catalog {uid[:8]}"), sm_inspect(app, page, {})),
    )
