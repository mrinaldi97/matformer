"""Activation-store and vector verbs (unified, DRY, frontend-independent).

Handles BOTH `activations` and `steering` (Vectors) workbenches as well as detached
visualization windows:
  - Dynamic databank & socket-address discovery (`store.databanks` / `vectors.databanks`)
  - Explicit on-demand summary (never auto-runs on open or document click)
  - Cached & abortable job-backed 2D/3D PCA/UMAP/t-SNE reductions (`Plot` / `Plot3D`)
  - Pinned coordinates (`store.inverse_project`) & cluster centroids (`store.centroid`) with
    copy-to-clipboard / send-to-steering / save-to-store / export actions
  - Accumulating live text/dataset projections onto frozen space (black crosses) &
    live/stored generation trajectory replay + GIF export
  - Click-to-highlight sequences & detachable Sequences window
"""
from __future__ import annotations

import json
from matformer.utils.presentations.progress import natural_sort_key
from .page import handler, _report_failure


def _store_spec(page):
    def get(name, default=""):
        getter = page.getters.get(name)
        return getter() if getter else default
    raw_kind = (get("kind") or "").strip()
    return {
        "filename": (get("store_filename") or "").strip(),
        "backend": get("store_backend") or "lmdb",
        "databank": (get("store_databank") or "").strip(),
        "kind": "" if raw_kind.lower() in ("", "all", "*") else raw_kind,
    }


def _val(page, name, default=None):
    getter = page.getters.get(name)
    if getter is None:
        return default
    raw = getter()
    return default if raw in (None, "") else raw


def _int_val(page, name, default: int) -> int:
    try:
        return int(float(_val(page, name, default)))
    except (TypeError, ValueError):
        return default


def _set_databanks(page, banks):
    clean = sorted({str(b) for b in (banks or []) if b}, key=natural_sort_key)
    page.data["banks"] = clean
    page.fetch(["banks"])
    combo = page.refs.get("store_databank")
    if combo is not None and clean:
        cur = (_store_spec(page).get("databank") or "").strip()
        if not cur or cur not in clean:
            page.renderer.set_value(combo, clean[0])


def _refresh_databanks(app, page, spec, on_done=None):
    if not spec.get("filename") or not app.server.up:
        if callable(on_done):
            on_done([])
        return
    rpc = "vectors.databanks" if page.page_id == "steering" else "store.databanks"

    def _got(res):
        banks = []
        if isinstance(res, dict):
            banks = res.get("databanks") or []
        elif isinstance(res, list):
            banks = res
        if banks:
            _set_databanks(page, banks)
        if callable(on_done):
            on_done(banks)

    app.server.call(rpc, {"filename": spec["filename"], "backend": spec.get("backend") or "lmdb"}, _got)


@handler("store_publish")
def store_publish(app, page, ctx):
    page.data["store"] = _store_spec(page)


@handler("store_open")
def store_open(app, page, ctx):
    store_publish(app, page, ctx)
    spec = page.data["store"]
    if not spec.get("filename"):
        return app.toast("choose a store file first", error=True)
    app.last_store = spec
    if page.page_id == "activations":
        params = {
            "filename": spec["filename"],
            "backend": spec.get("backend") or "lmdb",
        }
        if spec.get("databank"):
            params["databank"] = spec["databank"]

        def _opened(payload):
            if isinstance(payload, tuple):
                _report_failure(app, app.server_name, "store.inspect", payload[1], dialog=True)
                return
            if isinstance(payload, dict) and payload.get("databanks"):
                _set_databanks(page, payload["databanks"])
            page.fetch(["state", "sequences"])

        app.server.call("store.inspect", params, _opened)
        return

    if spec.get("databank"):
        page.fetch(["vectors", "active"])
        return

    def _after_banks(banks):
        store_publish(app, page, ctx)
        cur_spec = page.data["store"]
        if not cur_spec.get("databank") and banks:
            cur_spec["databank"] = banks[0]
        page.fetch(["vectors", "active"])

    _refresh_databanks(app, page, spec, on_done=_after_banks)


@handler("store_refresh")
def store_refresh(app, page, ctx):
    store_publish(app, page, ctx)
    spec = page.data["store"]
    if spec.get("filename"):
        app.last_store = spec
        _refresh_databanks(app, page, spec)
    if page.page_id == "activations":
        page.fetch(["state", "sequences"])
    else:
        page.fetch(["vectors", "active"])


@handler("need_store")
def need_store(app, page, ctx):
    if not (page.data.get("store") or {}).get("filename"):
        app.toast("choose a store file first", error=True)
        return False
    return True


@handler("prefill_socket")
def prefill_socket(app, page, ctx):
    row = ctx.get("row") or {}
    if not row:
        return
    page.set_value("socket", row.get("address") or "")
    page.set_value("alpha", row.get("alpha") or 1.0)


@handler("seed_store")
def seed_store(app, page, ctx):
    """Point the store header at the assets store folder if nothing was chosen yet."""
    if _store_spec(page).get("filename"):
        return

    def got(info):
        if not info or isinstance(info, tuple):
            return
        roots = (info.get("roots") if isinstance(info, dict) else info) or []
        for root in roots:
            if root.get("name") in ("store", "stores", "matformer_assets"):
                base = root["path"].rstrip("/")
                default_file = (
                    f"{base}/steering_vectors.lmdb"
                    if root.get("name") in ("store", "stores")
                    else f"{base}/stores/steering_vectors.lmdb"
                )
                page.renderer.set_value(page.refs.get("store_filename"), default_file)
                store_publish(app, page, {})
                return

    app.server.call("fs.roots", None, got)


@handler("store_state")
def store_state(app, page, ctx):
    """`store.state` answered: update stores table, dynamic databanks, and address choices.
    Never auto-runs `store.summary` (explicitly triggered by user via Compute Summary)."""
    payload = ctx.get("result")
    stores = page.refs.get("stores_table")
    addresses = page.refs.get("address")
    if not isinstance(payload, dict):
        if stores is not None:
            page.renderer.set_rows(stores, [], "open a store file above or mount one in Inspector")
        if addresses is not None:
            page.renderer.set_options(addresses, [])
        return
    rows = payload.get("stores") or []
    if stores is not None:
        page.renderer.set_rows(
            stores,
            [{"store": one.get("store"), "path": one.get("path"),
              "databank": one.get("databank"), "sequences": one.get("sequences")} for one in rows],
            "no store open",
        )
    if not rows:
        return
    first = rows[0]
    backend = "duckdb" if "duck" in str(first.get("backend", "")).lower() else "lmdb"
    banks = first.get("databanks") or []
    if banks:
        _set_databanks(page, banks)
    page.data["store"] = {
        **page.data.get("store", {}),
        "backend": backend,
        "databank": first.get("databank") or page.data.get("store", {}).get("databank", ""),
    }
    page.renderer.set_value(page.refs.get("store_backend"), backend)
    if first.get("databank"):
        page.renderer.set_value(page.refs.get("store_databank"), first.get("databank"))
    found = sorted({one for row in rows for one in (row.get("addresses") or [])}, key=natural_sort_key)
    page.data["addresses"] = list(found)
    if addresses is not None:
        page.renderer.set_options(addresses, found, auto=True)
    page.set_subtitle(f"{len(rows)} store(s)   ·   {len(found)} address(es)")


@handler("vectors_state")
def vectors_state(app, page, ctx):
    """`vectors.list` answered: populate table, databanks, and socket address selector."""
    payload = ctx.get("result")
    table = page.refs.get("vectors_table")
    if payload is None:
        return
    if isinstance(payload, list):
        rows = payload
        banks = []
        addresses = sorted({str(r.get("address")) for r in rows if isinstance(r, dict) and r.get("address")},
                           key=natural_sort_key)
        databank = (page.data.get("store") or {}).get("databank", "")
    elif isinstance(payload, dict):
        rows = payload.get("vectors") or []
        banks = payload.get("databanks") or []
        addresses = list(payload.get("addresses") or [])
        if not addresses:
            addresses = sorted({str(r.get("address")) for r in rows if isinstance(r, dict) and r.get("address")},
                               key=natural_sort_key)
        databank = payload.get("databank") or (page.data.get("store") or {}).get("databank", "")
    else:
        if table is not None:
            page.renderer.set_rows(table, [], "no store yet: choose a file, or save the first vector")
        return
    # Cap rendered table rows so huge 14k+ vector stores keep Tk snappy
    shown_rows = rows[:500]
    if table is not None:
        page.renderer.set_rows(table, shown_rows, "no vectors found in this databank")
    if banks:
        _set_databanks(page, banks)
    addr_box = page.refs.get("address")
    if addr_box is not None and addresses:
        # Prefer auto-selecting an address with >= 2 vectors so Plot works immediately
        counts = {}
        for r in rows:
            if isinstance(r, dict) and r.get("address"):
                a = str(r["address"])
                counts[a] = counts.get(a, 0) + 1
        preferred = next((a for a in addresses if counts.get(a, 0) >= 2), addresses[0])
        ordered = [preferred] + [a for a in addresses if a != preferred]
        page.data["addresses"] = list(ordered)
        page.renderer.set_options(addr_box, ordered, auto=True)
    suffix = f" (showing first {len(shown_rows)})" if len(rows) > len(shown_rows) else ""
    page.set_subtitle(f"{len(rows)} vector(s){suffix}   ·   {databank}"
                      + (f"   ·   {len(addresses)} address(es)" if addresses else ""))


@handler("steering_only")
def steering_only(app, page, ctx):
    payload = ctx.get("result")
    rows = [one for one in (payload or {}).get("plugins", [])
            if one.get("kind") == "steering"] if not isinstance(payload, tuple) else []
    panel = page.refs.get("steering_panel")
    if panel is not None and hasattr(panel, "show"):
        panel.show(rows)
    table = page.refs.get("active_table")
    if table is not None:
        page.renderer.set_rows(table, rows, "steering is off")


@handler("plot_answer")
def plot_answer(app, page, ctx):
    """Draw histogram or structured Plot/Plot3D payload."""
    plot = page.refs.get("plot") or page.refs.get("dist_plot")
    payload = ctx.get("result")
    if plot is None or not isinstance(payload, dict):
        return
    if payload.get("__plot__") or payload.get("__plot3d__"):
        page.renderer.plot_object(plot, payload)
    elif "edges" in payload:
        title = payload.get("title") or "Activation Distribution"
        if payload.get("x_label") or payload.get("y_label"):
            edges = payload.get("edges") or []
            counts = payload.get("counts") or []
            xs = [(edges[i] + edges[i + 1]) * 0.5 for i in range(min(len(counts), max(0, len(edges) - 1)))]
            page.renderer.plot_object(plot, {
                "__plot__": True,
                "kind": "hist",
                "title": title,
                "x_label": payload.get("x_label") or "value",
                "y_label": payload.get("y_label") or "count",
                "series": [{"name": payload.get("mode") or "count", "kind": "hist", "x": xs, "y": counts[:len(xs)]}],
                "overlays": [],
                "meta": payload.get("stats") or {},
            })
        else:
            page.renderer.plot_bars(plot, payload["edges"], payload["counts"], title)
        desc_lbl = page.refs.get("dist_desc")
        if desc_lbl is not None:
            desc = str(payload.get("description") or "")
            stats = payload.get("stats") or {}
            if stats:
                sbits = "  ·  ".join(f"{k}={v:.4g}" for k, v in stats.items() if isinstance(v, (int, float)))
                desc = f"{desc}   ({sbits})" if desc else sbits
            page.renderer.set_text(desc_lbl, desc)
    elif "points" in payload:
        page.renderer.plot_points(plot, payload["points"], payload.get("variance"))


@handler("summary_rows")
def summary_rows(app, page, ctx):
    table = page.refs.get("summary_table")
    if table is None:
        return
    payload = ctx.get("result")
    if not isinstance(payload, dict):
        page.renderer.set_rows(table, [], "click 'Summary' above to compute statistics")
        return
    skip = ("ids", "per_sequence_norms", "norms", "quantiles")
    rows = [{"property": key, "value": value} for key, value in payload.items()
            if key not in skip]
    rows += [{"property": f"norms.{key}", "value": f"{value:.4g}"}
             for key, value in (payload.get("norms") or {}).items()]
    rows += [{"property": key, "value": f"{value:.4g}"}
             for key, value in (payload.get("quantiles") or {}).items()]
    page.renderer.set_rows(table, rows, "no summary")


def _apply_reduction_result(app, page, res, method: str, n_components: int):
    if not isinstance(res, dict):
        return
    page.data["reduction_id"] = res.get("reduction_id")
    page.data["reduction_meta"] = res
    page.data["selected_ids"] = []
    meta_cols = ["(none)"] + list(res.get("metadata_columns") or [])
    cbox = page.refs.get("viz_color_by")
    if cbox is not None:
        page.renderer.set_options(cbox, meta_cols, auto=False)
    plot_widget = page.refs.get("scatter_plot")
    plot_payload = res.get("plot") or res
    if plot_widget is not None:
        page.renderer.plot_object(plot_widget, plot_payload)
        shown = res.get("shown_points", len(res.get("points") or []))
        total = res.get("total_points", shown)
        cached = " (cached)" if res.get("cached") else ""
        if hasattr(plot_widget, "set_readout"):
            plot_widget.set_readout(
                f"{method.upper()} {n_components}D{cached}  |  showing {shown}/{total} point(s)  |  use Move / Select / Zoom / Pin + above"
            )
    # Auto-reproject any kept live sequences onto the newly active address/reduction
    kept_live = list(page.data.get("live_sequences") or [])
    if kept_live and res.get("reduction_id") and app.server.up:
        from . import interp
        interp.reproject_kept_live(app, page)
    # Refresh saved cluster catalogs matching this store/address
    if page.refs.get("clusters_table") is not None and app.server.up:
        from . import interp
        interp.cluster_refresh(app, page, {})


def _poll_reduce_job(app, page, job_id: str, result_path: str, reduction_path: str,
                     method: str, n_components: int):
    """Watch an abortable background reduction job and load the finished plot automatically."""
    if not app.server.up:
        return

    def _check(res):
        if isinstance(res, tuple) or not isinstance(res, dict):
            return
        status = str(res.get("status") or "")
        if status in ("queued", "starting", "running"):
            if hasattr(app, "after"):
                app.after(600, lambda: _poll_reduce_job(
                    app, page, job_id, result_path, reduction_path, method, n_components))
            return
        if status != "done":
            app.toast(f"reduction job {job_id} {status}", error=(status == "failed"))
            return
        if reduction_path:
            app.server.call(
                "store.load_reduction", {"path": reduction_path},
                lambda loaded: (
                    _apply_reduction_result(app, page, loaded, method, n_components)
                    if isinstance(loaded, dict)
                    else app.toast(f"reduction load failed: {loaded[1]}", error=True)
                ),
            )
            return
        if result_path:
            app.server.call(
                "fs.read", {"path": result_path},
                lambda raw: (
                    isinstance(raw, dict)
                    and raw.get("text")
                    and _apply_reduction_result(app, page, json.loads(raw["text"]), method, n_components)
                ),
            )

    app.server.call("jobs.get", {"id": job_id}, _check)


# ── Unified Interactive Scatter / 3D Reduction & Exploration Handlers ─────────

@handler("store_reduce")
def store_reduce(app, page, ctx):
    """Run 2D/3D PCA, UMAP, or t-SNE on either an activation store OR a vector store.
    UMAP/t-SNE (or explicit `as_job=True`) run as abortable background jobs."""
    if not app.server.up:
        return app.toast("connect to a server first", error=True)
    is_vectors = (page.page_id == "steering")
    store_publish(app, page, ctx)
    spec = page.data.get("store") or {}
    saved_params = dict(page.data.get("reduce_params") or {})

    method = str(_val(page, "viz_method", saved_params.get("method", "pca")) or "pca").lower()
    dims_raw = str(_val(page, "viz_dims", "2D") or "2D")
    n_components = 3 if "3" in dims_raw else 2
    color_by = str(_val(page, "viz_color_by", "") or "").strip() or None
    if color_by in ("(none)", "none"):
        color_by = None
    group_by_label = bool(_val(page, "viz_group_avg", False))
    text_filter = str(_val(page, "viz_text_filter", "") or "").strip() or None
    label_filter = str(_val(page, "viz_label_filter", "") or "").strip() or None
    max_points = _int_val(page, "viz_max_points", saved_params.get("max_points", 2000))
    force = bool((ctx or {}).get("force", False))
    all_addresses = bool((ctx or {}).get("all_addresses", page.data.get("all_addresses", False)))
    # Run heavy iterative methods (UMAP / t-SNE) as abortable background jobs by default
    as_job = bool((ctx or {}).get("as_job", method in ("umap", "tsne") or saved_params.get("as_job", False)))

    params = {
        "method": method,
        "n_components": n_components,
        "color_by": color_by,
        "group_by_label": group_by_label,
        "text_filter": text_filter,
        "label_filter": label_filter,
        "max_points": max_points if max_points > 0 else None,
        "perplexity": float(saved_params.get("perplexity", 30.0)),
        "n_neighbors": int(saved_params.get("n_neighbors", 15)),
        "min_dist": float(saved_params.get("min_dist", 0.1)),
        "metric": str(saved_params.get("metric", "euclidean")),
        "normalize": bool(saved_params.get("normalize", False)),
        "seed": int(saved_params.get("seed", 42)),
        "force_recompute": force,
        "as_job": as_job,
    }
    if is_vectors:
        if not spec.get("filename"):
            return app.toast("choose a vector store file first", error=True)
        params.update({
            "filename": spec["filename"],
            "backend": spec.get("backend") or "lmdb",
            "databank": spec.get("databank") or "vectors",
            "all_addresses": all_addresses,
        })
        if not all_addresses:
            addr = str(_val(page, "address", "") or "").strip()
            if addr:
                params["address"] = addr
        kind = str(_val(page, "kind", "all") or "all")
        if kind != "all":
            params["kind"] = kind
        rpc = "vectors.reduce"
    else:
        address = str(_val(page, "address", "") or "").strip()
        if not address:
            return app.toast("select a socket address first", error=True)
        params.update({
            "address": address,
            "start": _int_val(page, "start", 0),
            "limit": _int_val(page, "limit", 256),
            "pool": str(saved_params.get("pool", "mean")),
        })
        rpc = "store.reduce"

    app.begin_request(app.server_name, rpc)

    def _done(res):
        err = res[1] if isinstance(res, tuple) else None
        app.end_request(app.server_name, rpc, error=err)
        if err:
            _report_failure(app, app.server_name, rpc, err, dialog=True)
            return
        if not isinstance(res, dict):
            return
        jid = res.get("id") or res.get("job")
        if jid and res.get("status") in ("queued", "starting", "running"):
            page.data["active_reduce_job"] = jid
            plot_widget = page.refs.get("scatter_plot")
            if plot_widget is not None and hasattr(plot_widget, "set_readout"):
                plot_widget.set_readout(f"Computing {method.upper()} {n_components}D as job {jid} (abortable in Jobs)…")
            app.toast(f"reduction job {jid} started (abortable in Jobs)")
            _poll_reduce_job(
                app, page, jid,
                res.get("result_path") or "",
                res.get("reduction_path") or "",
                method, n_components,
            )
            return
        _apply_reduction_result(app, page, res, method, n_components)

    app.server.call(rpc, params, _done)


@handler("store_reduce_all_addresses")
def store_reduce_all_addresses(app, page, ctx):
    """Whole-model combined scatter plot across all socket addresses (hidden feature)."""
    store_reduce(app, page, {**(ctx or {}), "all_addresses": True})


@handler("store_set_reduce_params")
def store_set_reduce_params(app, page, ctx):
    answers = dict((ctx or {}).get("answers") or ((ctx or {}).get("step") or {}).get("answers") or {})
    page.data["reduce_params"] = {**(page.data.get("reduce_params") or {}), **answers}
    app.toast("reduction parameters updated")
    store_reduce(app, page, {"force": True})


@handler("store_point_clicked")
def store_point_clicked(app, page, ctx):
    pt = (ctx or {}).get("point") or {}
    if not pt:
        return
    if pt.get("overlay"):
        lines = [
            f"Series: {pt.get('series') or 'live'}",
            f"Label: {pt.get('label') or '-'}",
            f"Coords: ({pt.get('x'):.4f}, {pt.get('y'):.4f}" + (f", {pt.get('z'):.4f})" if pt.get("z") is not None else ")"),
            "",
            str(pt.get("text") or "(no text attached)"),
        ]
        app.renderer.result_window(app, f"Projected point — {pt.get('id')}", "\n".join(lines))
        return
    pid = pt.get("id")
    meta = pt.get("meta") or {}
    if page.page_id == "steering":
        spec = page.data.get("store") or _store_spec(page)
        name = meta.get("name") or str(pid)
        kind = meta.get("kind")
        params = {
            "filename": spec.get("filename"),
            "backend": spec.get("backend") or "lmdb",
            "databank": spec.get("databank") or "vectors",
            "name": name,
        }
        if kind:
            params["kind"] = kind
        app.server.call(
            "vectors.get", params,
            lambda res: not isinstance(res, tuple) and app.renderer.result_window(app, f"Vector — {name}", res),
        )
        return
    lines = [
        f"Document / Sequence ID: {pid}",
        f"Label: {pt.get('label') or '-'}",
        f"Coords: ({pt.get('x'):.4f}, {pt.get('y'):.4f}" + (f", {pt.get('z'):.4f})" if pt.get("z") is not None else ")"),
    ]
    if meta:
        lines.append("Metadata: " + ", ".join(f"{k}={v}" for k, v in meta.items() if k != "text"))
    lines.append("")
    lines.append(str(pt.get("text") or meta.get("text") or "(no text stored on this sequence)"))
    app.renderer.result_window(app, f"Document — {pid}", "\n".join(lines))


def _show_vector_actions(app, page, title: str, res: dict, default_socket: str = ""):
    """Offer immediate Copy-to-Clipboard, Export JSON, and Send-to-Steering for an inverse point
    or cluster centroid vector (never drops raw unreadable dicts on the user)."""
    vec = res.get("vector") or res.get("centroid") or res.get("model_coords")
    norm = res.get("norm")
    nearest = res.get("nearest_ids") or []
    summary = []
    if res.get("reduced_coords") is not None:
        summary.append(f"Reduced coords: {res['reduced_coords']}")
    if res.get("coords") is not None:
        summary.append(f"Pinned coords: {res['coords']}")
    if res.get("count") is not None:
        summary.append(f"Points averaged: {res['count']}")
    if norm is not None:
        summary.append(f"Model vector norm: {float(norm):.5g}")
    if isinstance(vec, list):
        summary.append(f"Dimension: {len(vec)}   Preview: {[round(float(x), 4) for x in vec[:8]]}…")
    if nearest:
        summary.append(f"Nearest IDs: {', '.join(str(x) for x in nearest[:8])}")
    if res.get("saved_as"):
        summary.append(f"Saved to vector store as: {res['saved_as']}")

    vec_json = json.dumps(vec) if isinstance(vec, list) else ""
    if vec_json and hasattr(app, "copy"):
        app.copy(vec_json)
        summary.append("\nVector JSON copied to clipboard (ready to paste in Steering).")

    def _steer_now(dlg=None):
        sock = default_socket or str(_val(page, "address", "") or "").strip()
        if not sock:
            app.toast("vector copied to clipboard — open Steering & paste")
            if dlg is not None and hasattr(dlg, "destroy"):
                dlg.destroy()
            return
        app.server.call(
            "steer.apply",
            {"name": title.lower().replace(" ", "_")[:24], "direction": vec,
             "socket": sock, "alpha": 1.0, "positions": "all"},
            lambda r: (
                app.toast(str(r[1]), error=True) if isinstance(r, tuple)
                else (app.toast(f"mounted steering on {sock}"),
                      dlg is not None and hasattr(dlg, "destroy") and dlg.destroy())
            ),
        )

    actions = []
    if vec_json:
        actions.append({"label": "Copy vector JSON", "command": lambda _d: app.copy(vec_json)})

        def _export_vec(_d):
            path = page.renderer.export_ask(
                "Export direction vector", "direction.json", [("JSON vector", "*.json")]
            )
            if path:
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(vec_json)
                app.toast(f"saved vector -> {path}")

        actions.append({"label": "Export JSON…", "variant": "ghost", "command": _export_vec})
        actions.append({"label": "Mount as Steering", "variant": "primary", "command": _steer_now})

    page.renderer.action_dialog(app, title, "\n".join(summary), actions=actions)


@handler("store_coord_clicked")
def store_coord_clicked(app, page, ctx):
    coords = (ctx or {}).get("coords")
    rid = page.data.get("reduction_id")
    if not coords or not rid or not app.server.up:
        return

    def _done(res):
        if isinstance(res, tuple) or not isinstance(res, dict):
            return
        plot_widget = page.refs.get("scatter_plot")
        norm = res.get("norm")
        nearest = ", ".join(str(x) for x in (res.get("nearest_ids") or [])[:4])
        cstr = ", ".join(f"{float(c):.4f}" for c in coords)
        msg = f"Pinned ({cstr}) -> model approx norm={norm:.4g} | nearest=[{nearest}]" if norm is not None else f"Pinned ({cstr})"
        if plot_widget is not None and hasattr(plot_widget, "set_readout"):
            plot_widget.set_readout(msg)
        page.data["last_inverse"] = res
        sock = str(_val(page, "address", "") or (page.data.get("reduction_meta") or {}).get("address") or "")
        _show_vector_actions(app, page, f"Pinned Point ({cstr})", res, default_socket=sock)

    app.server.call("store.inverse_project", {"reduction_id": rid, "coords": coords}, _done)


@handler("store_region_selected")
def store_region_selected(app, page, ctx):
    pts = (ctx or {}).get("points") or []
    page.data["selected_ids"] = [pt.get("id") for pt in pts if pt.get("id") is not None]
    page.data["selected_centroid"] = (ctx or {}).get("centroid")


@handler("store_centroid")
def store_centroid(app, page, ctx):
    rid = page.data.get("reduction_id")
    if not rid:
        return app.toast("compute a scatter reduction first", error=True)
    answers = dict((ctx or {}).get("answers") or {})
    ids = page.data.get("selected_ids") or None
    label = (answers.get("label") or "").strip() or None
    save_as = (answers.get("save_as") or "").strip() or None
    vector_store = (answers.get("vector_store") or "").strip() or None
    params = {"reduction_id": rid}
    if ids and not label:
        params["ids"] = ids
    if label:
        params["label"] = label
        cby = str(_val(page, "viz_color_by", "") or "").strip()
        if cby and cby not in ("(none)", "none"):
            params["color_by"] = cby
    if save_as:
        params["save_as"] = save_as
        if vector_store:
            params["vector_store"] = vector_store

    def _done(res):
        if isinstance(res, tuple):
            return _report_failure(app, app.server_name, "store.centroid", res[1], dialog=True)
        if isinstance(res, dict):
            rc = res.get("reduced_coords")
            show_on_plot = bool(answers.get("show_on_plot", True))
            if show_on_plot and rc and page.refs.get("scatter_plot") is not None:
                pt = {"x": rc[0], "y": rc[1], "id": f"centroid:{label or 'sel'}",
                      "label": f"centroid({label or 'sel'})",
                      "text": f"Centroid of {res.get('count', 0)} points"}
                if len(rc) >= 3:
                    pt["z"] = rc[2]
                page.renderer.plot_overlay(page.refs["scatter_plot"], "centroid", [pt],
                                           color="#dc2626", append=True)
            if answers.get("only_plot"):
                app.toast(f"centroid plotted ({res.get('count', 0)} points)")
                return
            sock = str(_val(page, "address", "") or (page.data.get("reduction_meta") or {}).get("address") or "")
            _show_vector_actions(app, page, f"Cluster Centroid ({label or 'selection'})", res, default_socket=sock)

    app.server.call("store.centroid", params, _done)


@handler("store_export_selection")
def store_export_selection(app, page, ctx):
    ids = page.data.get("selected_ids") or []
    if not ids:
        # Also accept multi-selected rows from sequences_table
        sel_rows = page.renderer.selected_rows(page.refs.get("sequences_table"))
        ids = [r.get("id") for r in sel_rows if r.get("id") is not None]
    if not ids:
        return app.toast("select points on the scatter plot or rows in Sequences first", error=True)
    answers = dict((ctx or {}).get("answers") or {})
    dest = str(answers.get("destination") or "remote")
    fmt = str(answers.get("format") or "jsonl").lower()
    out_path = (answers.get("output_path") or "").strip()
    if dest == "remote" and not out_path:
        return app.toast("specify a server output path (or pick local / textarea)", error=True)
    if dest in ("textarea", "local"):
        import tempfile
        import os as _os
        tmp_remote = f"/tmp/matformer_sel_{id(page)}.{fmt}"
        params = {
            "ids": ids,
            "output_path": tmp_remote,
            "format": fmt,
            "reduction_id": page.data.get("reduction_id"),
        }
        if answers.get("assign_label"):
            params["assign_label"] = answers["assign_label"]
            params["label_column"] = answers.get("label_column") or "label"

        def _after_tmp(res):
            if isinstance(res, tuple):
                return _report_failure(app, app.server_name, "store.export_selection", res[1], dialog=True)
            def _got_text(raw):
                if isinstance(raw, tuple):
                    return app.toast(str(raw[1]), error=True)
                text = (raw.get("text") if isinstance(raw, dict) else str(raw)) or ""
                if dest == "textarea":
                    app.renderer.result_window(app, f"Selected documents ({len(ids)})", text)
                else:
                    from . import exports as _exp
                    lp = app.renderer.export_ask("Save selected documents", f"selection.{fmt}", _exp.DATA_FORMATS)
                    if lp:
                        _exp.write_text(lp, text, title=f"Selected documents ({len(ids)})")
                        app.toast(f"saved {len(ids)} document(s) -> {lp}")
            app.server.call("fs.read", {"path": res.get("path") or tmp_remote}, _got_text)

        app.server.call("store.export_selection", params, _after_tmp)
        return
    params = {
        "ids": ids,
        "output_path": out_path,
        "format": fmt,
        "reduction_id": page.data.get("reduction_id"),
    }
    if answers.get("assign_label"):
        params["assign_label"] = answers["assign_label"]
        params["label_column"] = answers.get("label_column") or "label"

    def _done(res):
        if isinstance(res, tuple):
            return _report_failure(app, app.server_name, "store.export_selection", res[1], dialog=True)
        app.toast(f"exported {len(ids)} document(s) -> {out_path}")

    app.server.call("store.export_selection", params, _done)


@handler("store_project_live")
def store_project_live(app, page, ctx):
    rid = page.data.get("reduction_id")
    if not rid:
        return app.toast("compute a scatter reduction first", error=True)
    answers = dict((ctx or {}).get("answers") or {})
    raw_texts = (answers.get("texts") or "").strip()
    dataset_path = (answers.get("dataset_path") or "").strip()
    saved_pool = (page.data.get("reduce_params") or {}).get("pool") or "mean"
    params = {
        "reduction_id": rid,
        "socket": (answers.get("socket") or _val(page, "address", "") or "").strip() or None,
        "pooling": answers.get("pooling") or saved_pool,
    }
    if raw_texts:
        params["texts"] = [ln.strip() for ln in raw_texts.splitlines() if ln.strip()]
    elif dataset_path:
        params["dataset_path"] = dataset_path
        params["text_column"] = answers.get("text_column") or "text"
        if answers.get("label_column"):
            params["label_column"] = answers["label_column"]
        params["aggregate_by_label"] = bool(answers.get("aggregate_by_label", False))
        if answers.get("limit"):
            params["limit"] = int(answers["limit"])
    else:
        return app.toast("enter prompt text(s) or choose a dataset", error=True)

    app.begin_request(app.server_name, "store.project_live")

    def _done(res):
        err = res[1] if isinstance(res, tuple) else None
        app.end_request(app.server_name, "store.project_live", error=err)
        if err:
            return _report_failure(app, app.server_name, "store.project_live", err, dialog=True)
        pts = (res or {}).get("points") or []
        plot_widget = page.refs.get("scatter_plot")
        if plot_widget is not None and pts:
            page.renderer.plot_overlay(plot_widget, "live", pts, color="#111111", append=True)
            if raw_texts:
                kept = page.data.setdefault("live_sequences", [])
                pool = params.get("pooling") or "mean"
                for i, t in enumerate(params.get("texts") or []):
                    pt = pts[i] if i < len(pts) else {}
                    cstr = f"({pt.get('x', 0):.3f}, {pt.get('y', 0):.3f})" if "x" in pt else ""
                    if not any(item.get("prompt") == t for item in kept):
                        kept.append({"prompt": t, "pooling": pool, "coords": cstr})
                    else:
                        for item in kept:
                            if item.get("prompt") == t:
                                item["coords"] = cstr
                                item["pooling"] = pool
                if page.refs.get("live_table") is not None:
                    page.renderer.set_rows(page.refs["live_table"], kept, "no kept live sequences")
            app.toast(f"projected {len(pts)} live point(s) onto frozen space")

    app.server.call("store.project_live", params, _done)


@handler("store_highlight_sequence")
def store_highlight_sequence(app, page, ctx):
    """Clicking a row in Sequences highlights that exact point on the scatter plot."""
    row = (ctx or {}).get("row") or {}
    pid = row.get("id")
    if pid is None:
        return
    plot_widget = page.refs.get("scatter_plot")
    if plot_widget is not None and hasattr(plot_widget, "highlight_point"):
        plot_widget.highlight_point(pid)


@handler("detach_sequences")
def detach_sequences(app, page, ctx):
    """Open a detachable, live-searchable Sequences window linked to this page's scatter plot."""
    rows = page.data.get("sequences") or []
    if isinstance(rows, dict):
        rows = rows.get("rows") or []

    def _on_sel(row):
        if row and row.get("id") is not None:
            pw = page.refs.get("scatter_plot")
            if pw is not None and hasattr(pw, "highlight_point"):
                pw.highlight_point(row["id"])

    def _reload(cb):
        page.fetch(["sequences"])
        if hasattr(app, "after"):
            def _deliver():
                latest = page.data.get("sequences") or []
                cb(latest.get("rows") if isinstance(latest, dict) else latest)
            app.after(400, _deliver)

    page.renderer.detach_table(app, f"Sequences — {app.server_name}", rows,
                               on_select=_on_sel, on_reload=_reload)


@handler("store_save_reduction")
def store_save_reduction(app, page, ctx):
    rid = page.data.get("reduction_id")
    if not rid:
        return app.toast("compute a reduction first", error=True)
    answers = dict((ctx or {}).get("answers") or {})
    params = {"reduction_id": rid}
    if answers.get("name"):
        params["name"] = answers["name"]
    if answers.get("path"):
        params["path"] = answers["path"]
    app.server.call(
        "store.save_reduction", params,
        lambda res: _report_failure(app, app.server_name, "store.save_reduction", res[1], dialog=True)
        if isinstance(res, tuple)
        else app.toast(f"saved reduction -> {(res or {}).get('path', '')}"),
    )


@handler("store_load_reduction")
def store_load_reduction(app, page, ctx):
    answers = dict((ctx or {}).get("answers") or {})
    path = (answers.get("path") or "").strip()
    if not path:
        return app.toast("choose a saved reduction file", error=True)

    def _done(res):
        if isinstance(res, tuple):
            return _report_failure(app, app.server_name, "store.load_reduction", res[1], dialog=True)
        if isinstance(res, dict):
            page.data["reduction_id"] = res.get("reduction_id")
            plot_widget = page.refs.get("scatter_plot")
            if plot_widget is not None:
                page.renderer.plot_object(plot_widget, res.get("plot") or res)
            app.toast(f"loaded reduction {res.get('reduction_id')}")

    app.server.call("store.load_reduction", {"path": path}, _done)


@handler("store_replay_trajectory")
def store_replay_trajectory(app, page, ctx):
    rid = page.data.get("reduction_id")
    if not rid:
        return app.toast("compute a scatter reduction first", error=True)
    answers = dict((ctx or {}).get("answers") or {})
    gen_id = (answers.get("generation_id") or "").strip() or None
    params = {"reduction_id": rid}
    if gen_id:
        params["generation_id"] = gen_id

    def _done(res):
        if isinstance(res, tuple):
            return _report_failure(app, app.server_name, "store.trajectory", res[1], dialog=True)
        if isinstance(res, dict):
            page.data["trajectory_id"] = res.get("trajectory_id")
            steps = res.get("steps") or []
            plot_widget = page.refs.get("scatter_plot")
            if plot_widget is not None:
                page.renderer.plot_trajectory(plot_widget, steps)
            app.toast(f"loaded trajectory ({len(steps)} steps)")

    app.server.call("store.trajectory", params, _done)


@handler("store_export_gif")
def store_export_gif(app, page, ctx):
    tid = page.data.get("trajectory_id")
    if not tid:
        return app.toast("load or record a generation trajectory first", error=True)
    path = page.renderer.export_ask(
        "Export trajectory GIF", "trajectory.gif", [("Animated GIF", "*.gif")]
    )
    if not path:
        return
    app.server.call(
        "store.export_trajectory_gif",
        {"trajectory_id": tid, "output_path": path, "fps": 2.0},
        lambda res: _report_failure(app, app.server_name, "store.export_trajectory_gif", res[1], dialog=True)
        if isinstance(res, tuple)
        else app.toast(f"exported GIF -> {path}"),
    )


def notify_live_visualizers(app, *, text: str = None, generation_id: str = None):
    """Push live model text or generation trajectory steps into any OPEN (currently visible
    or detached!) Activation/Vector visualization pane whose 'Live' toggle is enabled."""
    if not getattr(app, "server", None) or not app.server.up:
        return
    candidates = []
    cur_id = getattr(app, "current", None)
    if cur_id in ("activations", "steering"):
        pg = getattr(app, "pages", {}).get(cur_id)
        if pg is not None:
            candidates.append(pg)
    for win, pg in getattr(app, "_detached_windows", []) or []:
        if getattr(pg, "page_id", "") in ("activations", "steering"):
            if hasattr(win, "winfo_exists") and not win.winfo_exists():
                continue
            candidates.append(pg)
    for pg in candidates:
        rid = pg.data.get("reduction_id")
        if not rid or not bool(_val(pg, "viz_live", False)):
            continue
        plot_widget = pg.refs.get("scatter_plot")
        if plot_widget is None:
            continue

        def _handle_err(res, p=pg):
            if isinstance(res, tuple):
                msg = str(res[1] if len(res) > 1 else "")
                if "not found in cache" in msg.lower():
                    p.data["reduction_id"] = None
                return True
            return False

        if generation_id:
            gid = None if generation_id == "latest" else generation_id
            params = {"reduction_id": rid, "force_recompute": True}
            if gid:
                params["generation_id"] = gid
            app.server.call(
                "store.trajectory",
                params,
                lambda res, p=pg, pw=plot_widget: (
                    not _handle_err(res, p)
                    and isinstance(res, dict)
                    and (p.data.__setitem__("trajectory_id", res.get("trajectory_id")),
                         p.renderer.plot_trajectory(pw, res.get("steps") or []))
                ),
            )
        elif text:
            sock = str(_val(pg, "address", "") or (pg.data.get("reduction_meta") or {}).get("address") or "").strip() or None
            pool = (pg.data.get("reduce_params") or {}).get("pool") or "mean"
            app.server.call(
                "store.project_live",
                {"reduction_id": rid, "texts": [text], "socket": sock, "pooling": pool},
                lambda res, p=pg, pw=plot_widget: (
                    not _handle_err(res, p)
                    and isinstance(res, dict)
                    and res.get("points")
                    and p.renderer.plot_overlay(pw, "live", res["points"], color="#111111", append=True)
                ),
            )


@handler("steer_set_alpha")
def steer_set_alpha(app, page, ctx):
    row = (ctx or {}).get("row") or {}
    pid = row.get("id") or row.get("name")
    val = (ctx or {}).get("value")
    if not pid or val is None or not app.server.up:
        return
    app.server.call("steer.set_alpha", {"id": pid, "alpha": float(val)})


@handler("whole_model_cluster_map")
def whole_model_cluster_map(app, page, ctx):
    """Matformer-specific model-map logic driving the domain-agnostic ClusterMapDialog primitive."""
    if not getattr(app, "_model_loaded", False):
        return app.toast("load a model first to view the Whole Model Cluster Map", error=True)

    palettes = {
        "embed":  ((204, 244, 240), (15, 118, 110)),
        "attn":   ((214, 232, 255), (11, 59, 145)),
        "mlp":    ((233, 218, 255), (91, 33, 182)),
        "norm":   ((226, 232, 240), (71, 85, 105)),
        "head":   ((209, 250, 229), (4, 120, 87)),
        "plugin": ((255, 237, 213), (194, 65, 12)),
        "other":  ((224, 231, 255), (55, 48, 163)),
    }
    legend = [
        ("#0f766e", "Embed"), ("#1d4ed8", "Attention"), ("#6d28d9", "MLP"),
        ("#475569", "Norm"), ("#047857", "Head"), ("#c2410c", "Plugin"),
        ("#d9363e", "Zero-ablated"), ("#eab308", "Edited"),
    ]

    def _fetch(cb):
        def _got(res):
            if isinstance(res, tuple):
                app.toast(str(res[1]), error=True)
                cb([], f"Error: {res[1]}")
                return
            groups = (res or {}).get("groups") or []
            n_params = sum(len(g.get("params") or []) for g in groups)
            cb(groups, f"Loaded {len(groups)} sections ({n_params} parameters). Double-click a cluster to edit; right-click for actions.")
        app.server.call("param.model_map", {"max_blocks_per_param": 64}, _got)

    def _hover(item, block):
        st = " [ZEROED]" if block.get("zeroed") else (" [EDITED]" if block.get("edited") else "")
        return (
            f"{item.get('name', '')} [{block.get('start', 0)}..{block.get('end', 0)}]  |  "
            f"component={item.get('component')}  norm={block.get('norm', 0):.4g}  shape={item.get('shape')}{st}"
        )

    def _open_channels(item, _block, _win):
        page.run([{"handler": "param_edit_channels"}], {"row": {"name": item.get("name")}})

    def _menu(item, _block, win):
        pname = str(item.get("name") or "")

        def _after(msg):
            app.toast(msg)
            page.fetch(["params"])
            win.reload()

        def _zero():
            app.server.call(
                "param.zero_all", {"name": pname},
                lambda r: app.toast(str(r[1]), error=True) if isinstance(r, tuple) else _after(f"zeroed {pname}"),
            )

        def _scale():
            raw = page.renderer.ask(app, "Scale parameter", f"Scale '{pname}' by:", win)
            if not raw:
                return
            try:
                factor = float(raw)
            except ValueError:
                return app.toast("enter a valid float", error=True)
            app.server.call(
                "param.set_all", {"name": pname, "scale": factor},
                lambda r: app.toast(str(r[1]), error=True) if isinstance(r, tuple) else _after(f"scaled {pname} by {factor:g}"),
            )

        def _restore():
            app.server.call(
                "param.restore", {"name": pname},
                lambda r: app.toast(str(r[1]), error=True) if isinstance(r, tuple) else _after(f"restored {pname}"),
            )

        return [
            {"label": f"Open channel editor ({pname})…", "command": lambda: _open_channels(item, _block, win)},
            {"sep": True},
            {"label": f"Zero ablate entire '{pname}'", "command": _zero},
            {"label": f"Scale entire '{pname}'…", "command": _scale},
            {"label": f"Restore original '{pname}'", "command": _restore},
        ]

    page.renderer.open_cluster_map(app, {
        "title": f"Whole Model Cluster Map — {app.server_name}",
        "heading": "Whole Model Cluster Map",
        "hint": "Hover for stats · Double-click to inspect/edit channels · Right-click to zero/scale/restore",
        "palettes": palettes,
        "legend": legend,
        "fetch": _fetch,
        "format_hover": _hover,
        "on_double": _open_channels,
        "menu_items": _menu,
    })


@handler("store_step_address")
def store_step_address(app, page, ctx):
    """Switch to previous (-1) or next (+1) address, syncing the dropdown and re-plotting."""
    addrs = list(page.data.get("addresses") or [])
    if not addrs:
        return app.toast("no addresses loaded", error=True)
    delta = int(((ctx or {}).get("step") or {}).get("delta", 1))
    cur = str(_val(page, "address", "") or "").strip()
    idx = addrs.index(cur) if cur in addrs else 0
    nxt = addrs[(idx + delta) % len(addrs)]
    page.set_value("address", nxt)
    if page.data.get("reduction_id"):
        store_reduce(app, page, {})


@handler("store_detach_plot")
def store_detach_plot(app, page, ctx):
    """Detach the active InteractivePlotCanvas into a decorated live-mirrored window with compact controls."""
    plot = page.refs.get("scatter_plot")
    if plot is None:
        return app.toast("no plot to detach", error=True)
    is_vec = page.page_id == "steering"
    addrs = list(page.data.get("addresses") or [])
    cur_addr = str(_val(page, "address", "") or "")
    cur_method = str(_val(page, "viz_method", "pca") or "pca")
    cur_dim = str(_val(page, "viz_dims", "2D") or "2D")
    saved_pool = str((page.data.get("reduce_params") or {}).get("pool") or "mean")
    cur_live = bool(_val(page, "viz_live", False))

    def _set_and_plot(field_id, val):
        page.set_value(field_id, val)
        store_reduce(app, page, {})

    def _set_pool(val):
        page.data.setdefault("reduce_params", {})["pool"] = val
        store_reduce(app, page, {"force": True})

    def _step_addr(delta):
        store_step_address(app, page, {"step": {"delta": delta}})

    controls = []
    if addrs:
        controls.extend([
            {"kind": "button", "text": "<", "width": 3, "command": lambda: _step_addr(-1)},
            {"kind": "combo", "value": cur_addr, "values": addrs, "width": 24,
             "on_change": lambda v: _set_and_plot("address", v)},
            {"kind": "button", "text": ">", "width": 3, "command": lambda: _step_addr(1)},
        ])
    controls.extend([
        {"kind": "label", "text": "Method"},
        {"kind": "combo", "value": cur_method, "values": ["pca", "umap", "tsne"], "width": 7,
         "on_change": lambda v: _set_and_plot("viz_method", v)},
        {"kind": "combo", "value": cur_dim, "values": ["2D", "3D"], "width": 4,
         "on_change": lambda v: _set_and_plot("viz_dims", v)},
    ])
    if not is_vec:
        controls.extend([
            {"kind": "label", "text": "Pool"},
            {"kind": "combo", "value": saved_pool,
             "values": ["mean", "last", "first", "max", "min", "norm_max"], "width": 8,
             "on_change": _set_pool},
        ])
    controls.extend([
        {"kind": "check", "text": "Live", "value": cur_live,
         "on_change": lambda v: page.set_value("viz_live", bool(v))},
        {"kind": "button", "text": "Plot", "primary": True,
         "command": lambda: store_reduce(app, page, {})},
    ])
    title = f"Detached Plot — {cur_addr or page.spec['page'].get('title', 'Explorer')} ({app.server_name})"
    page.renderer.detach_plot(app, title, plot, controls=controls)


@handler("no_op")
def no_op(app, page, ctx):
    return None


@handler("internals_banner")
def internals_banner(app, page, ctx):
    """Show a yellow warning banner in Model Inspector whenever live weights have been edited."""
    banner = page.refs.get("edit_banner")
    if banner is None:
        return
    payload = ctx.get("result")
    if isinstance(payload, dict):
        count = int(payload.get("edited_count", 0))
    elif isinstance(payload, list):
        count = sum(1 for row in payload
                    if isinstance(row, dict) and float(row.get("edited") or 0) > 0)
    else:
        count = 0
    text = (f"Warning: {count} live weight tensor(s) modified in memory (use Restore to revert)."
            if count > 0 else "")
    page.renderer.set_text(banner, text)
