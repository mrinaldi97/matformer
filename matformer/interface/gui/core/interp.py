"""Frontend-independent interpretability handlers (Clusters, Persistent Live, Group Highlight,
Geometry/Probe/kNN, Top-Activating Examples, Batch Projections, Neutral Reference PCA Basis).
ZERO tkinter imports — strictly Layer 2."""
from __future__ import annotations

import json

from . import exports
from .page import _report_failure, handler
from .store import _apply_reduction_result, _show_vector_actions, _val


def _palette_color(idx: int) -> str:
    colors = ("#e11d48", "#2563eb", "#16a34a", "#d97706", "#7c3aed",
              "#0891b2", "#ea580c", "#4f46e5", "#0d9488", "#be123c")
    return colors[idx % len(colors)]


# ── Multi-select Sequence Group Highlight on Scatter ─────────────────────────────────────────

def _series_to_overlay_points(series_dict: dict) -> list[dict]:
    xs = series_dict.get("x") or []
    ys = series_dict.get("y") or []
    zs = series_dict.get("z")
    ids = series_dict.get("ids") or []
    labels = series_dict.get("labels") or []
    texts = series_dict.get("texts") or []
    pts = []
    for i in range(min(len(xs), len(ys))):
        pt = {
            "x": float(xs[i]),
            "y": float(ys[i]),
            "id": ids[i] if i < len(ids) else i,
            "label": labels[i] if i < len(labels) else "",
            "text": texts[i] if i < len(texts) else "",
        }
        if zs is not None and i < len(zs):
            pt["z"] = float(zs[i])
        pts.append(pt)
    return pts


@handler("store_highlight_group")
def store_highlight_group(app, page, ctx):
    rid = page.data.get("reduction_id")
    if not rid:
        return app.toast("compute a scatter plot first", error=True)
    rows = page.renderer.selected_rows(page.refs.get("sequences_table"))
    if not rows:
        one = (ctx or {}).get("row")
        if one:
            rows = [one]
    ids = [r.get("id") for r in rows if r.get("id") is not None]
    if not ids:
        return app.toast("select one or more sequences (Shift/Ctrl+click) first", error=True)
    scheme = str(((ctx or {}).get("step") or {}).get("scheme") or "single")

    def _done(res):
        if isinstance(res, tuple):
            return app.toast(f"highlight failed: {res[1]}", error=True)
        plot = page.refs.get("scatter_plot")
        if plot is None or not isinstance(res, dict):
            return
        overlays = res.get("overlays") or []
        if not overlays:
            return app.toast("none of the selected sequences are in the current reduction", error=True)
        for prev_name in list(page.data.get("_group_overlays") or ()):
            if hasattr(plot, "clear_overlays"):
                plot.clear_overlays(prev_name)
        new_names = []
        for idx, ov in enumerate(overlays):
            oname = f"group:{ov.get('name', idx)}"
            color = ov.get("color") or ("#e11d48" if scheme == "single" else _palette_color(idx))
            pts = _series_to_overlay_points(ov)
            if pts:
                page.renderer.plot_overlay(plot, oname, pts, color=color, append=False)
                new_names.append(oname)
        page.data["_group_overlays"] = new_names
        app.toast(f"highlighted {res.get('count', len(ids))} sequence(s) ({scheme}, {len(new_names)} group(s))")

    app.server.call("store.group_overlay", {"reduction_id": rid, "ids": ids, "scheme": scheme}, _done)


# ── Clusters Tab ─────────────────────────────────────────────────────────────────────────────

def _render_catalog_clusters(page, catalog: dict):
    page.data["active_catalog"] = catalog
    page.data["active_catalog_uuid"] = catalog.get("uuid")
    rows = []
    for c in catalog.get("clusters") or []:
        rows.append({
            "id": c.get("id"),
            "label": c.get("label") or "",
            "source": c.get("source") or "auto",
            "size": len(c.get("member_ids") or c.get("member_indices") or ()),
            "_member_ids": list(c.get("member_ids") or ()),
            "_member_indices": list(c.get("member_indices") or ()),
        })
    page.renderer.set_rows(page.refs.get("clusters_table"), rows, "no clusters in this catalog")
    lbl = page.refs.get("cluster_uuid_lbl")
    if lbl is not None:
        uid = str(catalog.get("uuid") or "")
        alg = catalog.get("algorithm") or ""
        page.renderer.set_text(lbl, f"Catalog {uid[:8]}  ·  {alg}  ·  {len(rows)} cluster(s)" if uid else "No catalog")


@handler("cluster_refresh")
def cluster_refresh(app, page, ctx):
    if not app.server.up:
        return
    addr = str(_val(page, "address", "") or "").strip() or None
    rid = page.data.get("reduction_id")
    params = {"address": addr}
    if rid:
        params["reduction_id"] = rid

    def _done(res):
        if isinstance(res, tuple) or not isinstance(res, dict):
            return
        cats = res.get("catalogs") or []
        page.data["cluster_catalogs"] = cats
        cb = page.refs.get("cluster_catalog_pick")
        opts = [f"{c.get('uuid', '')[:8]} · {c.get('algorithm', '')} ({c.get('cluster_count', 0)})" for c in cats]
        if cb is not None:
            page.renderer.set_options(cb, opts, auto=True)
        if cats and not page.data.get("active_catalog_uuid"):
            cluster_load_catalog(app, page, {"catalog_uuid": cats[0].get("uuid")})
        elif not cats and not page.data.get("active_catalog"):
            page.renderer.set_rows(page.refs.get("clusters_table"), [], "no clusters yet — click 'Find K-Means…' or register a selection")

    app.server.call("store.cluster_list", params, _done)


@handler("cluster_load_catalog")
def cluster_load_catalog(app, page, ctx):
    uid = (ctx or {}).get("catalog_uuid")
    if not uid:
        picked = str(_val(page, "cluster_catalog_pick", "") or "")
        prefix = picked.split(" ", 1)[0].strip()
        for c in page.data.get("cluster_catalogs") or []:
            if str(c.get("uuid", "")).startswith(prefix) and prefix:
                uid = c.get("uuid")
                break
    if not uid or not app.server.up:
        return
    app.server.call(
        "store.cluster_get", {"catalog_uuid": uid},
        lambda r: app.toast(str(r[1]), error=True) if isinstance(r, tuple)
        else _render_catalog_clusters(page, r.get("catalog") or r),
    )


@handler("cluster_run")
def cluster_run(app, page, ctx):
    rid = page.data.get("reduction_id")
    if not rid:
        return app.toast("compute a scatter plot first", error=True)
    ans = dict((ctx or {}).get("answers") or {})
    algo = str(ans.get("algorithm") or "kmeans")
    params = {
        "n_clusters": int(ans.get("n_clusters") or 5),
        "init": str(ans.get("init") or "k-means++"),
        "n_init": int(ans.get("n_init") or 10),
        "max_iter": int(ans.get("max_iter") or 300),
        "metric": str(ans.get("metric") or "euclidean"),
        "space": str(ans.get("space") or "coords"),
        "random_state": int(ans.get("random_state") if ans.get("random_state") not in (None, "") else 42),
    }

    def _done(res):
        if isinstance(res, tuple):
            return _report_failure(app, app.server_name, "store.cluster_run", res[1], dialog=True)
        cat = res.get("catalog") or res
        _render_catalog_clusters(page, cat)
        cluster_refresh(app, page, {})
        app.toast(f"found {res.get('cluster_count', len(cat.get('clusters') or []))} clusters (catalog {str(cat.get('uuid', ''))[:8]})")

    app.server.call("store.cluster_run", {"reduction_id": rid, "algorithm": algo, "params": params, "save": True}, _done)


@handler("cluster_register_manual")
def cluster_register_manual(app, page, ctx):
    rid = page.data.get("reduction_id")
    if not rid:
        return app.toast("compute a scatter plot first", error=True)
    ids = list(page.data.get("selected_ids") or [])
    if not ids:
        sel_rows = page.renderer.selected_rows(page.refs.get("sequences_table"))
        ids = [r.get("id") for r in sel_rows if r.get("id") is not None]
    if not ids:
        return app.toast("select points on the scatter plot or rows in Sequences first", error=True)
    label = (ctx or {}).get("label")
    if label is None:
        label = page.renderer.ask(app, "Register Manual Cluster", "Cluster label (optional):", page.view)
        if label is None:
            return
    params = {
        "reduction_id": rid,
        "member_ids": ids,
        "label": str(label or "").strip(),
        "catalog_uuid": page.data.get("active_catalog_uuid"),
        "save": True,
    }

    def _done(res):
        if isinstance(res, tuple):
            return _report_failure(app, app.server_name, "store.cluster_register", res[1], dialog=True)
        cat = res.get("catalog") or res
        _render_catalog_clusters(page, cat)
        cluster_refresh(app, page, {})
        app.toast(f"registered manual cluster #{(res.get('cluster') or {}).get('id', '?')} ({len(ids)} pts)")

    app.server.call("store.cluster_register", params, _done)


@handler("cluster_rename")
def cluster_rename(app, page, ctx):
    uid = page.data.get("active_catalog_uuid")
    row = (ctx or {}).get("row") or (page.rows_by_table.get("clusters_table") or {})
    cid = row.get("id")
    if uid is None or cid is None:
        return app.toast("select a cluster first", error=True)
    new_lbl = page.renderer.ask(app, f"Rename cluster #{cid}", "New cluster label:", page.view)
    if new_lbl is None:
        return
    app.server.call(
        "store.cluster_rename", {"catalog_uuid": uid, "cluster_id": int(cid), "label": new_lbl.strip()},
        lambda r: app.toast(str(r[1]), error=True) if isinstance(r, tuple)
        else (_render_catalog_clusters(page, r.get("catalog") or r), app.toast(f"cluster #{cid} -> '{new_lbl.strip()}'")),
    )


@handler("cluster_highlight")
def cluster_highlight(app, page, ctx):
    rid = page.data.get("reduction_id")
    row = (ctx or {}).get("row") or (page.rows_by_table.get("clusters_table") or {})
    ids = list(row.get("_member_ids") or ())
    if not rid or not ids:
        return
    cid = row.get("id", 0)
    lbl = row.get("label") or f"cluster #{cid}"
    def _got(r):
        if isinstance(r, tuple) or not isinstance(r, dict):
            return
        ovs = r.get("overlays") or []
        if not ovs:
            return
        pts = _series_to_overlay_points(ovs[0])
        if pts:
            page.renderer.plot_overlay(
                page.refs.get("scatter_plot"), f"cluster:{cid}",
                pts, color=_palette_color(int(cid or 0)), append=False,
            )
            app.toast(f"highlighted {lbl} ({len(pts)} pts)")

    app.server.call("store.group_overlay", {"reduction_id": rid, "ids": ids, "scheme": "single"}, _got)


@handler("cluster_delete")
def cluster_delete(app, page, ctx):
    uid = page.data.get("active_catalog_uuid")
    row = (ctx or {}).get("row") or (page.rows_by_table.get("clusters_table") or {})
    cid = row.get("id")
    if uid is None or cid is None:
        return app.toast("select a cluster first", error=True)
    if not page.renderer.confirm(app, f"Delete cluster #{cid} from catalog {uid[:8]}?", page.view):
        return
    app.server.call(
        "store.cluster_delete", {"catalog_uuid": uid, "cluster_id": int(cid)},
        lambda r: app.toast(str(r[1]), error=True) if isinstance(r, tuple)
        else (_render_catalog_clusters(page, r.get("catalog") or {}), app.toast(f"deleted cluster #{cid}")),
    )


@handler("cluster_export")
def cluster_export(app, page, ctx):
    uid = page.data.get("active_catalog_uuid")
    if not uid:
        return app.toast("no active cluster catalog", error=True)
    ans = dict((ctx or {}).get("answers") or {})
    max_ex = int(ans.get("max_examples") or 0)
    fmt = str(ans.get("format") or "json").lower()
    dest = str(ans.get("destination") or "textarea")
    remote_path = str(ans.get("remote_path") or "").strip()

    def _done(res):
        if isinstance(res, tuple):
            return app.toast(str(res[1]), error=True)
        text = str(res.get("text") or "")
        if dest == "remote":
            return app.toast(f"saved clusters -> {res.get('path') or remote_path}")
        if dest == "local":
            p = app.renderer.export_ask("Export clusters", f"clusters_{uid[:8]}.{fmt}", exports.DATA_FORMATS)
            if p:
                exports.write_text(p, text, title=f"Clusters {uid[:8]}")
                app.toast(f"saved {p}")
            return
        app.renderer.result_window(app, f"Clusters {uid[:8]} ({fmt})", text)

    app.server.call(
        "store.cluster_export",
        {"catalog_uuid": uid, "max_examples": None if max_ex <= 0 else max_ex, "fmt": fmt,
         "path": remote_path if (dest == "remote" and remote_path) else None},
        _done,
    )


@handler("cluster_import")
def cluster_import(app, page, ctx):
    uid = page.data.get("active_catalog_uuid")
    if not uid:
        return app.toast("select or create a cluster catalog first", error=True)
    ans = dict((ctx or {}).get("answers") or {})
    content = str(ans.get("content") or "").strip()
    path = str(ans.get("path") or "").strip()
    if not content and not path:
        return app.toast("paste annotated JSON/CSV or provide a file path", error=True)
    params = {
        "catalog_uuid": uid,
        "path": path or None,
        "content": content or None,
        "fmt": str(ans.get("format") or "json").lower(),
        "strict_uuid": bool(ans.get("strict_uuid", False)),
    }

    def _done(res):
        if isinstance(res, tuple):
            return _report_failure(app, app.server_name, "store.cluster_import", res[1], dialog=True)
        cat = res.get("catalog") or res
        _render_catalog_clusters(page, cat)
        warn = " (UUID mismatch warning!)" if res.get("uuid_mismatch") else ""
        app.toast(f"imported {res.get('updated', 0)} cluster label(s){warn}")

    app.server.call("store.cluster_import", params, _done)


# ── Persistent Live Sequences Tab ────────────────────────────────────────────────────────────

def _sync_live_table(page):
    tbl = page.refs.get("live_table")
    if tbl is not None:
        page.renderer.set_rows(tbl, list(page.data.get("live_sequences") or []), "no saved live prompts yet")


def reproject_kept_live(app, page):
    kept = list(page.data.get("live_sequences") or [])
    rid = page.data.get("reduction_id")
    if not kept or not rid or not app.server.up:
        return
    texts = [item["prompt"] for item in kept if item.get("prompt")]
    if not texts:
        return
    saved_pool = str((page.data.get("reduce_params") or {}).get("pool") or "mean")
    params = {
        "reduction_id": rid,
        "socket": str(_val(page, "address", "") or "").strip() or None,
        "pooling": kept[0].get("pooling") or saved_pool,
        "texts": texts,
    }

    def _done(res):
        if isinstance(res, tuple) or not isinstance(res, dict):
            return
        pts = res.get("points") or []
        plot = page.refs.get("scatter_plot")
        if plot is not None and pts:
            page.renderer.plot_overlay(plot, "live", pts, color="#111111", append=False)
        for i, item in enumerate(kept):
            if i < len(pts):
                pt = pts[i]
                item["coords"] = f"({pt.get('x', 0):.3f}, {pt.get('y', 0):.3f})"
        _sync_live_table(page)

    app.server.call("store.project_live", params, _done)


@handler("live_add_prompt")
def live_add_prompt(app, page, ctx):
    prompt = str(_val(page, "live_prompt_entry", "") or "").strip()
    if not prompt:
        return app.toast("enter a prompt to add", error=True)
    pool = str((page.data.get("reduce_params") or {}).get("pool") or "mean")
    kept = page.data.setdefault("live_sequences", [])
    if not any(item.get("prompt") == prompt for item in kept):
        kept.append({"prompt": prompt, "pooling": pool, "coords": ""})
    page.set_value("live_prompt_entry", "")
    _sync_live_table(page)
    reproject_kept_live(app, page)


@handler("live_reproject_all")
def live_reproject_all(app, page, ctx):
    if not page.data.get("live_sequences"):
        return app.toast("no saved live prompts to project", error=True)
    if not page.data.get("reduction_id"):
        return app.toast("compute a scatter plot or open a reference basis first", error=True)
    reproject_kept_live(app, page)
    app.toast("re-projecting saved live prompts…")


@handler("live_remove_selected")
def live_remove_selected(app, page, ctx):
    row = (ctx or {}).get("row") or (page.rows_by_table.get("live_table") or {})
    prompt = row.get("prompt")
    if not prompt:
        return
    kept = [item for item in (page.data.get("live_sequences") or []) if item.get("prompt") != prompt]
    page.data["live_sequences"] = kept
    _sync_live_table(page)
    if kept:
        reproject_kept_live(app, page)
    else:
        plot = page.refs.get("scatter_plot")
        if plot is not None and hasattr(plot, "clear_overlays"):
            plot.clear_overlays("live")


@handler("live_clear_all")
def live_clear_all(app, page, ctx):
    page.data["live_sequences"] = []
    _sync_live_table(page)
    plot = page.refs.get("scatter_plot")
    if plot is not None and hasattr(plot, "clear_overlays"):
        plot.clear_overlays("live")


# ── Geometry, Linear Probe & High-D Nearest Neighbors ────────────────────────────────────────

@handler("store_geometry")
def store_geometry(app, page, ctx):
    rid = page.data.get("reduction_id")
    if not rid:
        return app.toast("compute a scatter plot first", error=True)
    app.server.call(
        "store.geometry", {"reduction_id": rid},
        lambda r: _report_failure(app, app.server_name, "store.geometry", r[1], dialog=True)
        if isinstance(r, tuple) else app.renderer.result_window(app, "Embedding Geometry & Intrinsic Dim", r),
    )


@handler("store_linear_probe")
def store_linear_probe(app, page, ctx):
    rid = page.data.get("reduction_id")
    if not rid:
        return app.toast("compute a scatter plot first", error=True)
    ans = dict((ctx or {}).get("answers") or {})
    pos = str(ans.get("pos_label") or "").strip()
    if not pos:
        return app.toast("positive label is required", error=True)
    params = {
        "reduction_id": rid,
        "pos_label": pos,
        "neg_label": str(ans.get("neg_label") or "").strip() or None,
        "reg": float(ans.get("reg") or 1.0),
        "with_direction": True,
        "save_vector_name": str(ans.get("save_vector_name") or "").strip() or None,
        "vector_store": str(ans.get("vector_store") or "").strip() or None,
    }

    def _done(res):
        if isinstance(res, tuple):
            return _report_failure(app, app.server_name, "store.linear_probe", res[1], dialog=True)
        vec = res.get("direction")
        summary_res = {
            "vector": vec,
            "norm": 1.0,
            "count": int(res.get("n_pos", 0)) + int(res.get("n_neg", 0)),
            "saved_as": (res.get("saved") or {}).get("name") if isinstance(res.get("saved"), dict) else res.get("saved"),
        }
        acc = res.get("accuracy")
        margin = res.get("margin")
        title = f"Linear Probe ({pos} vs {params['neg_label'] or 'rest'}) · acc={acc:.1%}" if isinstance(acc, (int, float)) else f"Linear Probe ({pos})"
        sock = str(_val(page, "address", "") or "")
        _show_vector_actions(app, page, title, summary_res, default_socket=sock)

    app.server.call("store.linear_probe", params, _done)


@handler("store_highd_neighbors")
def store_highd_neighbors(app, page, ctx):
    rid = page.data.get("reduction_id")
    if not rid:
        return app.toast("compute a scatter plot first", error=True)
    pt = (ctx or {}).get("point") or {}
    item_id = pt.get("id")
    if item_id is None:
        sel = list(page.data.get("selected_ids") or [])
        item_id = sel[0] if sel else None
    if item_id is None:
        row = page.rows_by_table.get("sequences_table") or {}
        item_id = row.get("id")
    if item_id is None:
        return app.toast("click or select a point/sequence first", error=True)
    app.server.call(
        "store.neighbors", {"reduction_id": rid, "item_id": item_id, "k": 15, "metric": "cosine"},
        lambda r: _report_failure(app, app.server_name, "store.neighbors", r[1], dialog=True)
        if isinstance(r, tuple) else app.renderer.result_window(
            app, f"High-D Nearest Neighbors — #{item_id}", r.get("neighbors") or r
        ),
    )


# ── Top-Activating Examples Tab ──────────────────────────────────────────────────────────────

@handler("store_top_activating")
def store_top_activating(app, page, ctx):
    if not app.server.up:
        return app.toast("connect to a server first", error=True)
    addr = str(_val(page, "address", "") or "").strip()
    if not addr:
        return app.toast("select a socket address first", error=True)
    target_kind = str(_val(page, "topact_kind", "channel") or "channel")
    target_val = str(_val(page, "topact_target", "0") or "").strip()
    score_mode = str(_val(page, "topact_mode", "max") or "max")
    try:
        k = max(1, int(float(_val(page, "topact_k", 20) or 20)))
    except (TypeError, ValueError):
        k = 20
    params = {"address": addr, "k": k, "score_mode": score_mode}
    if target_kind == "channel":
        try:
            params["channel"] = int(target_val or 0)
        except ValueError:
            return app.toast("channel must be an integer index", error=True)
    elif target_kind == "sae_latent":
        try:
            params["latent"] = int(target_val or 0)
        except ValueError:
            return app.toast("SAE latent must be an integer index", error=True)
    elif target_kind == "direction":
        try:
            params["direction"] = json.loads(target_val)
        except Exception:
            return app.toast("paste a JSON float list for direction", error=True)
    elif target_kind == "vector":
        if "::" in target_val:
            vs, vn = target_val.split("::", 1)
            params["vector_store"], params["vector_name"] = vs.strip(), vn.strip()
        else:
            params["vector_name"] = target_val

    def _done(res):
        if isinstance(res, tuple):
            return _report_failure(app, app.server_name, "store.top_activating", res[1], dialog=True)
        top = res.get("top") or []
        page.data["topact_result"] = res
        rows = [
            {
                "rank": r.get("rank", i + 1),
                "id": r.get("id"),
                "score": round(float(r.get("score", 0.0)), 4),
                "mean_score": round(float(r.get("mean_score", 0.0)), 4),
                "peak_token": r.get("peak_token", ""),
                "label": r.get("label") or "",
                "text": str(r.get("text") or "").replace("\n", " ⏎ ")[:160],
                "_raw": r,
            }
            for i, r in enumerate(top)
        ]
        page.renderer.set_rows(page.refs.get("topact_table"), rows, "no activating examples found")
        app.toast(f"scanned {res.get('scanned', 0)} sequence(s) -> top {len(rows)} ({res.get('target_desc', '')})")

    app.server.call("store.top_activating", params, _done)


@handler("topact_select_row")
def topact_select_row(app, page, ctx):
    row = (ctx or {}).get("row") or {}
    raw = row.get("_raw") or {}
    view = page.refs.get("topact_detail")
    if view is None or not raw:
        return
    tokens = raw.get("tokens") or []
    scores = raw.get("token_scores") or []
    lines = [
        f"Rank #{raw.get('rank')}  ·  ID={raw.get('id')}  ·  Label={raw.get('label') or '-'}  "
        f"·  Score={raw.get('score', 0):.4f}  ·  Peak token={raw.get('peak_token')!r}",
        "",
    ]
    if tokens and scores:
        hi_thresh = max(abs(float(s)) for s in scores) * 0.55 if scores else 0.0
        marked = []
        for tok, sc in zip(tokens, scores):
            fsc = float(sc)
            if abs(fsc) >= hi_thresh and hi_thresh > 0:
                marked.append(f"«{tok} [{fsc:+.2f}]»")
            else:
                marked.append(str(tok))
        lines.append(" ".join(marked))
    else:
        lines.append(str(raw.get("text") or ""))
    page.renderer.console_set(view, "\n".join(lines))


@handler("topact_export")
def topact_export(app, page, ctx):
    res = page.data.get("topact_result")
    if not isinstance(res, dict):
        return app.toast("run Top Activating first", error=True)
    app.renderer.result_window(app, f"Top Activating ({res.get('target_desc', '')})", res.get("top") or res)


# ── Batch Projections Job & Neutral Reference PCA Basis ──────────────────────────────────────

@handler("store_batch_project")
def store_batch_project(app, page, ctx):
    ans = dict((ctx or {}).get("answers") or {})
    split_csv = lambda s: [x.strip() for x in str(s or "").split(",") if x.strip()]
    addrs = split_csv(ans.get("addresses")) or list(page.data.get("addresses") or [])
    methods = split_csv(ans.get("methods")) or ["pca"]
    dims = [int(d) for d in split_csv(ans.get("dims")) if d.isdigit()] or [2]
    poolings = split_csv(ans.get("poolings")) or ["mean"]
    out_dir = str(ans.get("output_dir") or "").strip()
    if not out_dir:
        return app.toast("output directory is required", error=True)
    params = {
        "addresses": addrs,
        "methods": methods,
        "dims": dims,
        "poolings": poolings,
        "output_dir": out_dir,
        "export_mode": str(ans.get("export_mode") or "both"),
        "fmt": str(ans.get("fmt") or "png"),
        "dpi": int(ans.get("dpi") or 200),
        "width_cm": float(ans.get("width_cm") or 19.0),
        "height_cm": float(ans.get("height_cm") or 11.5),
        "color_by": str(ans.get("color_by") or "").strip() or None,
        "normalize": bool(ans.get("normalize", False)),
        "as_job": True,
    }
    app.server.call(
        "store.batch_project", params,
        lambda r: _report_failure(app, app.server_name, "store.batch_project", r[1], dialog=True)
        if isinstance(r, tuple) else app.toast(f"batch projection job queued ({r.get('id') or r.get('job') or 'started'})"),
    )


@handler("store_fit_reference_basis")
def store_fit_reference_basis(app, page, ctx):
    ans = dict((ctx or {}).get("answers") or {})
    name = str(ans.get("name") or "neutral_basis").strip()
    raw_texts = str(ans.get("texts") or "").strip()
    params = {
        "name": name,
        "address": str(ans.get("address") or _val(page, "address", "") or "").strip() or None,
        "pooling": str(ans.get("pooling") or "mean"),
        "n_components": 3 if "3" in str(ans.get("n_components") or "2") else 2,
        "dataset_desc": str(ans.get("dataset_desc") or "").strip(),
        "normalize": bool(ans.get("normalize", False)),
    }
    if raw_texts:
        params["texts"] = [ln.strip() for ln in raw_texts.splitlines() if ln.strip()]

    def _done(res):
        if isinstance(res, tuple):
            return _report_failure(app, app.server_name, "store.fit_reference_basis", res[1], dialog=True)
        bid = (res.get("basis") or {}).get("basis_id") or res.get("basis_id")
        app.toast(f"fitted reference basis '{name}' ({bid})")
        if ans.get("open_now", True) and bid:
            store_open_reference_basis(app, page, {"answers": {"basis_id": bid, "show_cloud": False}})

    app.server.call("store.fit_reference_basis", params, _done)


@handler("store_open_reference_basis")
def store_open_reference_basis(app, page, ctx):
    ans = dict((ctx or {}).get("answers") or {})
    bid = str(ans.get("basis_id") or "").strip()
    if not bid:
        return app.toast("choose a reference basis", error=True)
    show_cloud = bool(ans.get("show_cloud", False))

    def _done(res):
        if isinstance(res, tuple):
            return _report_failure(app, app.server_name, "store.open_reference_basis", res[1], dialog=True)
        nc = int((res.get("basis") or {}).get("n_components") or 2)
        _apply_reduction_result(app, page, res, "pca", nc)
        app.toast(f"opened neutral reference basis '{bid}' (ready for live prompts & trajectories)")

    app.server.call("store.open_reference_basis", {"basis_id": bid, "show_cloud": show_cloud}, _done)


@handler("store_scatter_reset")
def store_scatter_reset(app, page, ctx):
    plot = page.refs.get("scatter_plot")
    if plot is not None and hasattr(plot, "reset_view"):
        plot.reset_view()


@handler("store_scatter_clear_sel")
def store_scatter_clear_sel(app, page, ctx):
    page.data["selected_ids"] = []
    plot = page.refs.get("scatter_plot")
    if plot is not None and hasattr(plot, "clear_selection"):
        plot.clear_selection()


@handler("store_open_manager")
def store_open_manager(app, page, ctx):
    path = str(_val(page, "store_filename", "") or "").strip()
    if hasattr(app, "open_store") and path:
        app.open_store(path, "store_manager")
    elif hasattr(app, "select_page"):
        app.select_page("store_manager")
