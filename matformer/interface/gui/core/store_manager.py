"""Activation Store Manager stateful handlers (Layer 2 — pure Python)."""
from __future__ import annotations

import json

from . import expr
from .controllers import Paginator
from .page import handler


def _store_params(page) -> dict:
    path = str(page.val("sm_path", "") or "").strip()
    out = {"backend": str(page.val("sm_backend", "lmdb") or "lmdb").strip()}
    if path:
        out["path"] = path
    return out


def _pager(page) -> Paginator:
    pg = page.data.get("_sm_pager")
    if not isinstance(pg, Paginator):
        pg = Paginator(page_size=100)
        page.data["_sm_pager"] = pg
    try:
        pg.page_size = max(1, int(float(page.val("sm_page_size", 100) or 100)))
    except (TypeError, ValueError):
        pg.page_size = 100
    return pg


@handler("sm_inspect")
def sm_inspect(app, page, ctx):
    if not app.server.up:
        return app.toast("connect to a server first", error=True)

    def _done(res):
        if isinstance(res, tuple):
            return app.toast(f"inspect failed: {res[1]}", error=True)
        if not isinstance(res, dict):
            return
        page.data["sm_info"] = res
        bank_rows = [
            {
                "name": d.get("name", ""),
                "row_count": d.get("row_count", 0),
                "addresses": len(d.get("addresses") or ()),
                "has_clusters": "yes" if d.get("has_clusters") else "no",
                "_addresses": list(d.get("addresses") or ()),
            }
            for d in (res.get("databank_details") or ())
        ]
        page.renderer.set_rows(page.refs.get("sm_banks_table"), bank_rows, "no databanks")
        info_rows = [
            {"property": "Path", "value": str(res.get("path") or "")},
            {"property": "Backend", "value": str(res.get("store_backend") or res.get("backend") or "")},
            {"property": "Disk size", "value": expr.format_bytes(res.get("file_size_bytes"))},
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
        _pager(page).first()
        sm_browse_rows(app, page, {"databank": bank_names[0] if bank_names else ""})
        app.server.call(
            "store.cluster_list", _store_params(page),
            lambda r: None if isinstance(r, tuple) else page.renderer.set_rows(
                page.refs.get("sm_catalogs_table"), r.get("catalogs") or [], "no saved cluster catalogs"
            ),
        )

    app.server.call("store.inspect", _store_params(page), _done)


@handler("sm_select_bank")
def sm_select_bank(app, page, ctx):
    name = ((ctx or {}).get("row") or {}).get("name")
    if name:
        page.set_value("sm_databank", name)
        _pager(page).first()
        sm_browse_rows(app, page, {})


@handler("sm_browse_rows")
def sm_browse_rows(app, page, ctx):
    if not app.server.up:
        return
    bank = str((ctx or {}).get("databank") or page.val("sm_databank", "") or page.data.get("sm_active_bank") or "").strip()
    if not bank:
        return
    page.data["sm_active_bank"] = bank
    pg = _pager(page)
    params = {
        **_store_params(page),
        "databank": bank,
        "offset": pg.offset,
        "limit": pg.page_size,
        "search": str(page.val("sm_search", "") or "").strip(),
        "label": str(page.val("sm_label_filter", "") or "").strip() or None,
    }

    def _done(res):
        if isinstance(res, tuple):
            return app.toast(f"browse failed: {res[1]}", error=True)
        if not isinstance(res, dict):
            return
        rows = [
            {
                "id": r.get("id"),
                "label": r.get("label") if r.get("label") is not None else "",
                "num_tokens": r.get("num_tokens", ""),
                "addresses": len(r.get("addresses") or ()) if isinstance(r.get("addresses"), list) else (r.get("addresses") or 0),
                "text_preview": str(r.get("text_preview") or "").replace("\n", " ⏎ "),
            }
            for r in (res.get("rows") or ())
        ]
        pg.total = int(res.get("total", len(rows)))
        page.renderer.set_rows(page.refs.get("sm_rows_table"), rows, "no matching rows")
        lbl = page.refs.get("sm_page_lbl")
        if lbl is not None:
            page.renderer.set_text(lbl, pg.range_label(len(rows)))

    app.server.call("store.rows", params, _done)


@handler("sm_step_offset")
def sm_step_offset(app, page, ctx):
    mode = ((ctx or {}).get("step") or {}).get("mode", "next")
    pg = _pager(page)
    (pg.first if mode == "first" else (pg.prev if mode == "prev" else pg.next))()
    sm_browse_rows(app, page, {})


@handler("sm_row_detail")
def sm_row_detail(app, page, ctx):
    rid = ((ctx or {}).get("row") or {}).get("id")
    if rid is None or not app.server.up:
        return
    params = {**_store_params(page), "databank": str(page.val("sm_databank", "") or "").strip(), "row_id": rid}

    def _done(res):
        if isinstance(res, tuple):
            return app.toast(str(res[1]), error=True)
        if isinstance(res, dict):
            page.data["sm_last_detail"] = res
            lines = [
                f"Databank: {res.get('databank')}   ·   Row ID: {res.get('id')}   ·   Label: {res.get('label')}",
                "", "--- Text ---", str(res.get("text") or "(no text)"), "", "--- Tensors ---",
                *(f"  {addr}: shape={info.get('shape')}  dtype={info.get('dtype')}  tokens={info.get('num_tokens')}"
                  for addr, info in (res.get("tensors") or {}).items()),
            ]
            if res.get("meta"):
                lines.extend(["", "--- Metadata ---", json.dumps(res["meta"], indent=2, ensure_ascii=False, default=str)])
            view = page.refs.get("sm_detail")
            if view is not None:
                page.renderer.console_set(view, "\n".join(lines))

    app.server.call("store.row_detail", params, _done)


@handler("sm_export_selected_rows")
def sm_export_selected_rows(app, page, ctx):
    rows = page.renderer.selected_rows(page.refs.get("sm_rows_table"))
    ids = [str(r["id"]) for r in rows if "id" in r]
    dlg_spec = dict((page.spec.get("dialog") or {}).get("export_subset") or {})
    if not dlg_spec:
        return
    dlg_spec["fields"] = [
        ({**f, "default": ", ".join(ids)} if f.get("name") == "row_ids" and ids else dict(f))
        for f in (dlg_spec.get("fields") or ())
    ]
    app.renderer.open_dialog(app, dlg_spec, {"_page": page, "value": page.values()})
