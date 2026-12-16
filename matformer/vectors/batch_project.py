from __future__ import annotations

import itertools
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from matformer import vectors as V
from matformer.utils import matformer_assets
from matformer.utils.presentations.progress import MatformerProgress
from matformer.vectors import analysis as A


def _parse_str_list(value: Any, default: Sequence[str] = ()) -> list[str]:
    if value is None:
        return list(default)
    if isinstance(value, str):
        items = [part.strip() for part in re.split(r"[,;\n]+", value) if part.strip()]
        return items or list(default)
    out = [str(v).strip() for v in value if str(v).strip()]
    return out or list(default)


def _parse_int_list(value: Any, default: Sequence[int] = (2,)) -> list[int]:
    if value is None:
        return list(default)
    if isinstance(value, (int, float)):
        return [int(value)]
    if isinstance(value, str):
        items = [int(part.strip()) for part in re.split(r"[,;\n]+", value) if part.strip()]
        return items or list(default)
    out = [int(v) for v in value if str(v).strip()]
    return out or list(default)


def _safe_stem(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_") or "item"


def run_batch_projections(
    store_path: str,
    *,
    addresses: Any,
    methods: Any = ("pca",),
    dims: Any = (2,),
    poolings: Any = ("mean",),
    output_dir: str | Path,
    export_mode: str = "both",
    fmt: str = "png",
    dpi: int = 200,
    width_cm: float = 19.0,
    height_cm: float = 11.5,
    databank: str = "default",
    color_by: Optional[str] = None,
    normalize: bool = False,
    limit: Optional[int] = None,
    backend: Optional[str] = None,
    perplexity: float = 30.0,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    metric: str = "euclidean",
    seed: int = 42,
    max_points: Optional[int] = None,
) -> dict[str, Any]:
    eff_export = str(export_mode or "both").strip().lower()
    if eff_export not in ("data", "image", "both"):
        raise ValueError(f"unknown export_mode '{eff_export}' (data, image, both)")
    eff_fmt = str(fmt or "png").strip().lower().lstrip(".")
    if eff_fmt not in ("png", "svg", "pdf"):
        raise ValueError(f"unknown image format '{eff_fmt}' (png, svg, pdf)")

    method_list = [m.lower() for m in _parse_str_list(methods, ("pca",))]
    dim_list = _parse_int_list(dims, (2,))
    pool_list = _parse_str_list(poolings, ("mean",))
    for m in method_list:
        if m not in ("pca", "umap", "tsne"):
            raise ValueError(f"unknown reduction method '{m}' (pca, umap, tsne)")
    for d in dim_list:
        if d not in (2, 3):
            raise ValueError(f"projection dim must be 2 or 3 (got {d})")

    physical = V.store(
        store_path, backend=backend, databank=databank,
        readonly=True, must_exist=True, auto_databank=True, prefer_activations=True,
    )
    resolved_store = getattr(getattr(physical, "config", None), "filename", None) or str(store_path)
    be = physical._backend_name() if hasattr(physical, "_backend_name") else (backend or "lmdb")
    chosen_bank = physical.databank

    out_root = Path(os.path.expanduser(matformer_assets.expand(str(output_dir))))
    out_root.mkdir(parents=True, exist_ok=True)

    if eff_export in ("image", "both"):
        import matplotlib
        matplotlib.use("Agg")

    figsize = (max(1.0, float(width_cm)) / 2.54, max(1.0, float(height_cm)) / 2.54)
    dpi_val = max(36, int(dpi or 200))
    eff_limit = int(limit) if limit not in (None, "", 0) else 0

    items: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    try:
        avail_addrs = list(physical.available_addresses() or [])
        addr_list = A.resolve_addresses(_parse_str_list(addresses), avail_addrs)
        combos = list(itertools.product(addr_list, pool_list, method_list, dim_list))
        extracted_cache: dict[tuple[str, str], tuple] = {}

        with MatformerProgress(total=len(combos), desc="batch_project", unit="proj") as pbar:
            for addr, pool, method, dim in combos:
                stem = f"{_safe_stem(addr)}__{_safe_stem(pool)}__{method}_{dim}d"
                try:
                    cache_key = (addr, pool)
                    if cache_key not in extracted_cache:
                        extracted_cache[cache_key] = A.extract_activation_records(
                            physical, addr, start=0, limit=eff_limit, pool=pool,
                        )
                    rec_ids, vecs, metas, texts = extracted_cache[cache_key]
                    payload = A.reduce_vectors(
                        rec_ids, vecs, metas, texts,
                        store_path=resolved_store,
                        backend=be,
                        databank=chosen_bank,
                        source_kind="activation",
                        address=addr,
                        method=method,
                        n_components=dim,
                        perplexity=perplexity,
                        n_neighbors=n_neighbors,
                        min_dist=min_dist,
                        metric=metric,
                        normalize=normalize,
                        seed=seed,
                        color_by=color_by,
                        max_points=max_points,
                        force_recompute=True,
                        pooling=pool,
                    )
                    plot = payload["plot"]
                    files: dict[str, str] = {}
                    if eff_export in ("data", "both"):
                        json_path = out_root / f"{stem}.json"
                        csv_path = out_root / f"{stem}.csv"
                        json_path.write_text(plot.to_json(indent=2), encoding="utf-8")
                        csv_path.write_text(plot.to_csv(), encoding="utf-8")
                        files["json"] = str(json_path)
                        files["csv"] = str(csv_path)
                    if eff_export in ("image", "both"):
                        img_path = out_root / f"{stem}.{eff_fmt}"
                        plot.render_matplotlib(save_to=img_path, dpi=dpi_val, figsize=figsize)
                        files["image"] = str(img_path)

                    items.append({
                        "address": addr,
                        "pooling": pool,
                        "method": method,
                        "dim": dim,
                        "title": plot.title,
                        "total_points": payload["total_points"],
                        "shown_points": payload["shown_points"],
                        "explained_variance_ratio": payload.get("explained_variance_ratio"),
                        "files": files,
                    })
                except Exception as exc:
                    errors.append({
                        "address": addr,
                        "pooling": pool,
                        "method": method,
                        "dim": dim,
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                pbar.set_postfix(addr=addr.split(".")[-1], method=method, dim=dim)
                pbar.update(1)
    finally:
        V.close_store(physical)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "store_path": resolved_store,
        "backend": be,
        "databank": chosen_bank,
        "output_dir": str(out_root),
        "export_mode": eff_export,
        "fmt": eff_fmt,
        "dpi": dpi_val,
        "width_cm": float(width_cm),
        "height_cm": float(height_cm),
        "count": len(items),
        "error_count": len(errors),
        "items": items,
        "errors": errors,
    }
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def execute_job(spec: dict[str, Any]) -> dict[str, Any]:
    store_path = spec.get("store_path") or (spec.get("store") or {}).get("filename") or spec.get("path")
    if not store_path:
        raise ValueError("batch_project job needs store_path")
    output_dir = spec.get("output_dir")
    if not output_dir:
        raise ValueError("batch_project job needs output_dir")
    return run_batch_projections(
        store_path,
        addresses=spec.get("addresses") or "*",
        methods=spec.get("methods") or ("pca",),
        dims=spec.get("dims") or (2,),
        poolings=spec.get("poolings") or ("mean",),
        output_dir=output_dir,
        export_mode=spec.get("export_mode") or "both",
        fmt=spec.get("fmt") or "png",
        dpi=int(spec.get("dpi") or 200),
        width_cm=float(spec.get("width_cm") or 19.0),
        height_cm=float(spec.get("height_cm") or 11.5),
        databank=spec.get("databank") or "default",
        color_by=spec.get("color_by") or None,
        normalize=bool(spec.get("normalize", False)),
        limit=spec.get("limit"),
        backend=spec.get("backend") or (spec.get("store") or {}).get("backend"),
        perplexity=float(spec.get("perplexity", 30.0)),
        n_neighbors=int(spec.get("n_neighbors", 15)),
        min_dist=float(spec.get("min_dist", 0.1)),
        metric=str(spec.get("metric") or "euclidean"),
        seed=int(spec.get("seed", 42)),
        max_points=spec.get("max_points"),
    )
