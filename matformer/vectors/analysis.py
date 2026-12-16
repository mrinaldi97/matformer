# matformer/vectors/analysis.py
"""Unified backend engine for activation & vector store analysis:
LRU-cached dimensionality reductions (2D/3D PCA, UMAP, t-SNE), live subset filtering,
inverse projection, cluster centroids, selection export, live frozen-space projection,
and generation trajectory replay + GIF export."""
from __future__ import annotations

import csv
import fnmatch
import hashlib
import json
import os
import re
import threading
import uuid
from contextlib import nullcontext
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from matformer.utils import env_variables as ENV
from matformer.utils.presentations.progress import natural_sort_key
from matformer.utils.presentations.viz_objects import Plot, Plot3D, PlotSeries

_PALETTE = (
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173",
)
_TEXT_KEYS = ("text", "original_text", "content", "prompt", "sentence", "cumulative_text", "description")
_PRIORITY_COLS = ("label", "address", "lemma", "group", "kind", "category", "class", "split", "word", "source")


class _LRUCache:
    def __init__(self, maxsize: int):
        self._maxsize = max(1, int(maxsize))
        self._data: "OrderedDict[Any, Any]" = OrderedDict()
        self._lock = threading.RLock()

    def get(self, key: Any, default: Any = None) -> Any:
        with self._lock:
            if key not in self._data:
                return default
            self._data.move_to_end(key)
            return self._data[key]

    def put(self, key: Any, value: Any) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self._maxsize:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __contains__(self, key: Any) -> bool:
        with self._lock:
            return key in self._data


SUMMARY_CACHE = _LRUCache(ENV.SUMMARY_CACHE_SIZE)
REDUCTION_CACHE = _LRUCache(ENV.REDUCTION_CACHE_SIZE)
REDUCTIONS_BY_ID = _LRUCache(ENV.REDUCTION_CACHE_SIZE)
TRAJECTORY_CACHE = _LRUCache(ENV.TRAJECTORY_CACHE_SIZE)
TRAJECTORIES_BY_KEY = _LRUCache(ENV.TRAJECTORY_CACHE_SIZE)


def safe_quantiles(values: torch.Tensor, qs=(0.01, 0.05, 0.5, 0.95, 0.99)) -> list[float]:
    """Compute quantiles safely on arbitrarily large tensors via deterministic strided subsampling."""
    flat = values.detach().float().reshape(-1)
    cap = max(1, int(ENV.QUANTILE_SAMPLE_SIZE))
    if flat.numel() > cap:
        stride = max(1, flat.numel() // cap)
        flat = flat[::stride][:cap]
    q_tensor = torch.tensor(qs, dtype=flat.dtype, device=flat.device)
    return torch.quantile(flat, q_tensor).tolist()


def _flatten_meta(raw: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not isinstance(raw, dict):
        return out
    nested_meta = raw.get("meta")
    if isinstance(nested_meta, dict):
        inner = nested_meta.get("metadata")
        if isinstance(inner, dict):
            for k, v in inner.items():
                out[str(k)] = v
        for k, v in nested_meta.items():
            if k != "metadata":
                out[str(k)] = v
    inner_top = raw.get("metadata")
    if isinstance(inner_top, dict):
        for k, v in inner_top.items():
            out.setdefault(str(k), v)
    for k, v in raw.items():
        if k not in ("meta", "metadata"):
            out[str(k)] = v
    return out


def _extract_text(meta: dict[str, Any]) -> str:
    for key in _TEXT_KEYS:
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _discover_columns(metas: list[dict[str, Any]]) -> list[str]:
    seen: set[str] = set()
    for m in metas:
        for k, v in m.items():
            if k.startswith("_") or k in ("id", "sequence", "pool_positions", "offset_mapping", "input_ids"):
                continue
            if v is None or isinstance(v, (str, int, float, bool)):
                seen.add(k)
    priority = [c for c in _PRIORITY_COLS if c in seen]
    rest = sorted(seen - set(priority))
    return priority + rest


def _pick_color_column(color_by: Optional[str], columns: list[str], source_kind: str,
                       *, all_addresses: bool = False) -> Optional[str]:
    if color_by:
        return str(color_by)
    if all_addresses and "address" in columns:
        return "address"
    for candidate in ("label", "lemma", "group", "kind" if source_kind == "vector" else None):
        if candidate and candidate in columns:
            return candidate
    return None


def _label_value(meta: dict[str, Any], col: Optional[str]) -> Optional[str]:
    if not col:
        return None
    val = meta.get(col)
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        return str(val[0]) if val else None
    return str(val)


def _parse_label_filter(label_filter: Any, default_col: Optional[str]) -> dict[str, Any]:
    if label_filter is None or label_filter == "" or label_filter == {}:
        return {}
    if isinstance(label_filter, dict):
        return {str(k): v for k, v in label_filter.items() if v not in (None, "")}
    text = str(label_filter).strip()
    if not text:
        return {}
    if "=" in text:
        parsed: dict[str, Any] = {}
        for part in re.split(r"[;,]+", text):
            part = part.strip()
            if "=" in part:
                k, v = part.split("=", 1)
                parsed[k.strip()] = v.strip()
        return parsed
    return {default_col or "label": text}


def _matches_pattern(val: Any, pattern: Any) -> bool:
    if isinstance(pattern, (list, tuple, set)):
        return any(_matches_pattern(val, p) for p in pattern)
    if val is None:
        return False
    s_val = str(val)
    s_pat = str(pattern)
    if any(ch in s_pat for ch in "*?["):
        return fnmatch.fnmatchcase(s_val.lower(), s_pat.lower())
    return s_val.lower() == s_pat.lower()


def filter_records(
    ids: list[Any],
    vectors: torch.Tensor,
    metas: list[dict[str, Any]],
    texts: list[str],
    *,
    subset_ids: Optional[Sequence[Any]] = None,
    text_filter: Optional[str] = None,
    label_filter: Any = None,
    color_by: Optional[str] = None,
) -> tuple[list[Any], torch.Tensor, list[dict[str, Any]], list[str]]:
    keep = list(range(len(ids)))
    if subset_ids is not None:
        wanted_str = {str(x) for x in subset_ids}
        keep = [i for i in keep if str(ids[i]) in wanted_str]
    if text_filter:
        pat = str(text_filter).strip()
        if pat.startswith("/") and pat.endswith("/") and len(pat) > 2:
            pat = pat[1:-1]
        elif pat.startswith("regex:"):
            pat = pat[6:]
        try:
            rx = re.compile(pat, re.IGNORECASE)
            keep = [i for i in keep if rx.search(texts[i] or json.dumps(metas[i], default=str))]
        except re.error:
            low = pat.lower()
            keep = [i for i in keep if low in (texts[i] or json.dumps(metas[i], default=str)).lower()]
    lf = _parse_label_filter(label_filter, color_by)
    if lf:
        keep = [
            i for i in keep
            if all(_matches_pattern(metas[i].get(col), pat) for col, pat in lf.items())
        ]
    if not keep:
        raise ValueError("filter matched 0 records")
    idx_t = torch.tensor(keep, dtype=torch.long)
    return (
        [ids[i] for i in keep],
        vectors[idx_t],
        [metas[i] for i in keep],
        [texts[i] for i in keep],
    )


def _subsample_indices(labels: list[Optional[str]], total: int, max_points: Optional[int]) -> list[int]:
    if not max_points or total <= int(max_points):
        return list(range(total))
    cap = max(2, int(max_points))
    groups: dict[str, list[int]] = {}
    for i, lbl in enumerate(labels):
        groups.setdefault("" if lbl is None else str(lbl), []).append(i)
    if len(groups) <= 1:
        step = total / cap
        return [min(total - 1, int(i * step)) for i in range(cap)]
    picked: list[int] = []
    # Stratified deterministic sampling proportional to group size (at least 1 per group if cap allows)
    for _, idxs in sorted(groups.items()):
        quota = max(1, int(round(cap * len(idxs) / total)))
        if len(idxs) <= quota:
            picked.extend(idxs)
        else:
            stride = len(idxs) / quota
            picked.extend(idxs[min(len(idxs) - 1, int(j * stride))] for j in range(quota))
    picked = sorted(set(picked))
    if len(picked) > cap:
        stride = len(picked) / cap
        picked = [picked[min(len(picked) - 1, int(j * stride))] for j in range(cap)]
    return picked


def resolve_addresses(requested: Sequence[str], available: Sequence[str]) -> list[str]:
    """Resolve explicit socket names or glob patterns against `available` store addresses."""
    avail_sorted = sorted(available, key=natural_sort_key)
    if not requested or (len(requested) == 1 and requested[0] == "*"):
        if not avail_sorted:
            raise RuntimeError("store has no addresses to project")
        return avail_sorted
    resolved: list[str] = []
    seen: set[str] = set()
    for pat in requested:
        if any(ch in pat for ch in "*?["):
            for addr in avail_sorted:
                if fnmatch.fnmatchcase(addr, pat) and addr not in seen:
                    seen.add(addr)
                    resolved.append(addr)
        elif pat not in seen:
            seen.add(pat)
            resolved.append(pat)
    if not resolved:
        raise ValueError(f"no store addresses matched {list(requested)} (available: {avail_sorted[:10]})")
    return resolved


def extract_activation_records(
    store,
    address: str,
    *,
    start: int = 0,
    limit: int = 256,
    pool: str = "mean",
    positions: Optional[Sequence[int]] = None,
    ids: Optional[Sequence[int]] = None,
) -> tuple[list[Any], torch.Tensor, list[dict[str, Any]], list[str]]:
    from matformer.vectors.pooling import pool_tensor

    n_store = len(store)
    if ids is not None:
        seq_ids = [int(i) for i in ids if 0 <= int(i) < n_store]
    else:
        end = n_store if not limit else min(int(start) + int(limit), n_store)
        seq_ids = list(range(int(start), end))
    if not seq_ids:
        raise RuntimeError(f"the store has {n_store} sequences: nothing to read")
    chunks_vec = []
    metas_all: list[dict[str, Any]] = []
    texts_all: list[str] = []
    for s in range(0, len(seq_ids), 256):
        chunk = seq_ids[s:s + 256]
        batch = store.fetch(address, chunk)
        tensor = batch.tensor if hasattr(batch, "tensor") else batch
        mask = getattr(batch, "padding_mask", None)
        cu = getattr(batch, "cu_seqlens", None)
        raw_metas = store.metadata(chunk) if hasattr(store, "metadata") else [None] * len(chunk)
        chunk_metas = [_flatten_meta(m) for m in raw_metas]
        chunk_texts = [_extract_text(fm) for fm in chunk_metas]
        chunk_tokens = [fm.get("tokens") for fm in chunk_metas]
        pooled = pool_tensor(
            tensor.detach().cpu(),
            mask.detach().cpu() if mask is not None else None,
            cu.tolist() if cu is not None else None,
            pool=pool or "mean",
            positions=positions,
            texts=chunk_texts,
            tokens=(chunk_tokens if any(isinstance(t, (list, tuple)) for t in chunk_tokens) else None),
        )
        chunks_vec.append(pooled)
        metas_all.extend(chunk_metas)
        texts_all.extend(chunk_texts)
    return seq_ids, torch.cat(chunks_vec, dim=0).float(), metas_all, texts_all


def extract_vector_records(
    physical,
    *,
    start: int = 0,
    limit: int = 0,
    kind: Optional[str] = None,
    label: Optional[str] = None,
    tag: Optional[str] = None,
    address: Optional[str] = None,
    ids: Optional[Sequence[Any]] = None,
    include_address_in_text: bool = False,
) -> tuple[list[Any], torch.Tensor, list[dict[str, Any]], list[str]]:
    from matformer import vectors as V

    rows = V.list_records(physical, kind=kind, label=label, tag=tag, address=address)
    if ids is not None:
        wanted = {str(x) for x in ids}
        rows = [r for r in rows if str(r.get("name")) in wanted or str(r.get("id")) in wanted]
    else:
        if start:
            rows = rows[int(start):]
        if limit:
            rows = rows[:int(limit)]
    if not rows:
        raise RuntimeError("no vector records match the selection")
    vecs = torch.stack([V.vector_of(physical, r) for r in rows]).float()
    out_ids = [r["name"] for r in rows]
    metas = []
    texts = []
    for r in rows:
        fm = _flatten_meta(r)
        addr = r.get("address")
        if addr is not None:
            fm["address"] = addr
        metas.append(fm)
        base_text = _extract_text(fm) or str(r.get("name", ""))
        if include_address_in_text and addr:
            prefix = f"[{addr}]"
            texts.append(base_text if prefix in base_text else f"{prefix} {base_text}")
        else:
            texts.append(base_text)
    return out_ids, vecs, metas, texts


@dataclass
class ReductionState:
    reduction_id: str
    store_path: Optional[str]
    backend: str
    databank: str
    source_kind: str
    address: Optional[str]
    method: str
    n_components: int
    params: dict[str, Any]
    filter_spec: dict[str, Any]
    ids: list[Any]
    labels: list[Optional[str]]
    texts: list[str]
    metas: list[dict[str, Any]]
    metadata_columns: list[str]
    color_by: Optional[str]
    vectors: torch.Tensor
    coords: torch.Tensor
    normalize: bool
    mean: Optional[torch.Tensor]
    components: Optional[torch.Tensor]
    explained_variance: Optional[list[float]]
    explained_variance_ratio: Optional[list[float]]
    reducer: Any
    total_points: int
    shown_indices: list[int]

    @property
    def metric(self) -> str:
        return str((self.params or {}).get("metric") or "euclidean")

    def axes(self) -> list[str]:
        prefix = {"pca": "PC", "umap": "UMAP", "tsne": "tSNE"}.get(self.method, self.method.upper())
        return [f"{prefix}{i + 1}" for i in range(self.n_components)]

    def axis_labels(self) -> list[str]:
        base = self.axes()
        if self.explained_variance_ratio:
            return [f"{a} ({100.0 * r:.1f}%)" for a, r in zip(base, self.explained_variance_ratio)]
        return base

    def build_plot(self, *, cached: bool = False) -> Plot:
        ax_labels = self.axis_labels()
        pool_raw = str((self.params or {}).get("pooling") or (self.params or {}).get("pool") or "").strip()
        if self.address:
            target = self.address
        elif self.filter_spec.get("all_addresses"):
            target = f"{self.databank} (all addresses)" if self.databank else "all addresses"
        elif self.databank:
            target = self.databank
        else:
            target = ""
        title_parts = [f"{self.method.upper()}({self.n_components}D)"]
        if pool_raw:
            title_parts.append(pool_raw.upper())
        if target:
            title_parts.append(target)
        title = " - ".join(title_parts)
        bounds = (self.params or {}).get("bounds")
        meta = {
            "reduction_id": self.reduction_id,
            "method": self.method,
            "n_components": self.n_components,
            "pooling": pool_raw,
            "total_points": self.total_points,
            "shown_points": len(self.shown_indices),
            "color_by": self.color_by,
            "metadata_columns": list(self.metadata_columns),
            "explained_variance": self.explained_variance,
            "explained_variance_ratio": self.explained_variance_ratio,
            "cached": cached,
        }
        if self.n_components == 3:
            plot: Plot = Plot3D(
                kind="scatter", title=title,
                x_label=ax_labels[0], y_label=ax_labels[1], z_label=ax_labels[2],
                bounds=(dict(bounds) if isinstance(bounds, dict) else None),
                meta=meta,
            )
        else:
            plot = Plot(
                kind="scatter", title=title,
                x_label=ax_labels[0], y_label=ax_labels[1],
                bounds=(dict(bounds) if isinstance(bounds, dict) else None),
                meta=meta,
            )
        grouped: "OrderedDict[str, list[int]]" = OrderedDict()
        for idx in self.shown_indices:
            lbl = self.labels[idx]
            key = str(lbl) if lbl is not None else "all"
            grouped.setdefault(key, []).append(idx)
        for s_idx, (grp_name, grp_indices) in enumerate(grouped.items()):
            color = _PALETTE[s_idx % len(_PALETTE)]
            xs = [float(self.coords[i, 0]) for i in grp_indices]
            ys = [float(self.coords[i, 1]) for i in grp_indices]
            zs = [float(self.coords[i, 2]) for i in grp_indices] if self.n_components == 3 else None
            plot.series.append(PlotSeries(
                name=grp_name,
                x=xs, y=ys, z=zs,
                kind="scatter", color=color, marker="o", size=4.0,
                ids=[self.ids[i] for i in grp_indices],
                labels=[str(self.labels[i]) if self.labels[i] is not None else "" for i in grp_indices],
                texts=[self.texts[i] for i in grp_indices],
                meta=[self.metas[i] for i in grp_indices],
            ))
        return plot

    def to_payload(self, *, cached: bool = False) -> dict[str, Any]:
        plot = self.build_plot(cached=cached)
        shown_ids = [self.ids[i] for i in self.shown_indices]
        shown_labels = [self.labels[i] for i in self.shown_indices]
        shown_coords = self.coords[self.shown_indices] if self.shown_indices else torch.empty((0, self.n_components))
        points = []
        for idx in self.shown_indices:
            pt: dict[str, Any] = {
                "id": self.ids[idx],
                "x": float(self.coords[idx, 0]),
                "y": float(self.coords[idx, 1]),
                "label": self.labels[idx],
                "text": self.texts[idx],
                "meta": self.metas[idx],
            }
            pt_addr = self.metas[idx].get("address") or self.address
            if pt_addr is not None:
                pt["address"] = pt_addr
            if self.n_components == 3:
                pt["z"] = float(self.coords[idx, 2])
            points.append(pt)
        return {
            "plot": plot,
            "reduction_id": self.reduction_id,
            "method": self.method,
            "n_components": self.n_components,
            "axes": self.axes(),
            "explained_variance": self.explained_variance,
            "explained_variance_ratio": self.explained_variance_ratio,
            "variance": self.explained_variance,
            "points": points,
            "coords": shown_coords.tolist(),
            "ids": shown_ids,
            "labels": shown_labels,
            "metadata_columns": list(self.metadata_columns),
            "color_by": self.color_by,
            "total_points": self.total_points,
            "shown_points": len(shown_ids),
            "cached": cached,
            "address": self.address,
            "databank": self.databank,
            "pooling": str((self.params or {}).get("pooling") or (self.params or {}).get("pool") or ""),
        }


def get_reduction(reduction_id: str) -> ReductionState:
    state = REDUCTIONS_BY_ID.get(str(reduction_id))
    if state is None:
        raise KeyError(f"reduction '{reduction_id}' not found in cache")
    return state


def reduce_vectors(
    ids: list[Any],
    vectors: torch.Tensor,
    metas: list[dict[str, Any]],
    texts: list[str],
    *,
    store_path: Optional[str] = None,
    backend: str = "lmdb",
    databank: str = "",
    source_kind: str = "activation",
    address: Optional[str] = None,
    method: str = "pca",
    n_components: int = 2,
    perplexity: float = 30.0,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    metric: str = "euclidean",
    normalize: bool = False,
    seed: int = 42,
    text_filter: Optional[str] = None,
    label_filter: Any = None,
    subset_ids: Optional[Sequence[Any]] = None,
    color_by: Optional[str] = None,
    group_by_label: bool = False,
    max_points: Optional[int] = None,
    force_recompute: bool = False,
    all_addresses: bool = False,
    pooling: str = "",
) -> dict[str, Any]:
    algo = str(method or "pca").strip().lower()
    if algo not in ("pca", "umap", "tsne"):
        raise ValueError(f"unknown reduction method '{algo}' (choose pca, umap, tsne)")
    k_dim = int(n_components or 2)
    if k_dim not in (2, 3):
        raise ValueError(f"n_components must be 2 or 3 (got {k_dim})")
    cap = ENV.STORE_DEFAULT_MAX_POINTS if max_points is None else int(max_points)

    filter_spec = {
        "text_filter": text_filter,
        "label_filter": label_filter,
        "subset_ids": list(subset_ids) if subset_ids is not None else None,
        "color_by": color_by,
        "group_by_label": bool(group_by_label),
        "all_addresses": bool(all_addresses),
    }
    params = {
        "n_components": k_dim,
        "perplexity": float(perplexity),
        "n_neighbors": int(n_neighbors),
        "min_dist": float(min_dist),
        "metric": str(metric),
        "normalize": bool(normalize),
        "seed": int(seed),
        "max_points": cap,
        "n_input": len(ids),
        "dim": int(vectors.shape[1]) if vectors.ndim == 2 else 0,
        "pooling": str(pooling or ""),
    }
    cache_key = (
        os.path.abspath(str(store_path)) if store_path else None,
        str(databank),
        str(address or ""),
        str(source_kind),
        json.dumps(filter_spec, sort_keys=True, default=str),
        algo,
        json.dumps(params, sort_keys=True, default=str),
    )
    if store_path and not force_recompute:
        cached_state = REDUCTION_CACHE.get(cache_key)
        if cached_state is not None:
            REDUCTIONS_BY_ID.put(cached_state.reduction_id, cached_state)
            return cached_state.to_payload(cached=True)

    all_cols = _discover_columns(metas)
    eff_color = _pick_color_column(color_by, all_cols, source_kind, all_addresses=bool(all_addresses))
    f_ids, f_vecs, f_metas, f_texts = filter_records(
        ids, vectors, metas, texts,
        subset_ids=subset_ids, text_filter=text_filter,
        label_filter=label_filter, color_by=eff_color,
    )
    f_labels = [_label_value(m, eff_color) for m in f_metas]

    if group_by_label:
        grouped: "OrderedDict[str, list[int]]" = OrderedDict()
        for idx, lbl in enumerate(f_labels):
            grouped.setdefault("(unlabelled)" if lbl is None else str(lbl), []).append(idx)
        g_ids, g_vecs, g_metas, g_texts, g_labels = [], [], [], [], []
        for lbl, idxs in grouped.items():
            g_ids.append(lbl)
            g_vecs.append(f_vecs[idxs].mean(dim=0))
            g_labels.append(lbl)
            g_texts.append(f"{lbl} (n={len(idxs)})")
            g_metas.append({
                (eff_color or "label"): lbl,
                "count": len(idxs),
                "member_ids": [f_ids[i] for i in idxs],
            })
        f_ids, f_vecs, f_metas, f_texts, f_labels = g_ids, torch.stack(g_vecs), g_metas, g_texts, g_labels

    X = f_vecs.detach().float()
    if normalize:
        X = X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)
    n_samples, dim = X.shape
    if n_samples < k_dim or dim < k_dim:
        raise ValueError(f"need at least {k_dim} samples and {k_dim} dimensions for {k_dim}D {algo} "
                         f"(got {n_samples}x{dim})")

    mean: Optional[torch.Tensor] = None
    components: Optional[torch.Tensor] = None
    explained_var: Optional[list[float]] = None
    explained_ratio: Optional[list[float]] = None
    reducer: Any = None

    if algo == "pca":
        mean = X.mean(dim=0)
        Xc = X - mean
        if n_samples * dim <= ENV.SPECTRAL_MAX_ELEMENTS:
            _, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
            components = Vh[:k_dim].contiguous()
            coords = Xc @ components.T
            denom = max(n_samples - 1, 1)
            total_var = float((Xc ** 2).sum() / denom)
            explained_var = [float((s * s) / denom) for s in S[:k_dim]]
            explained_ratio = [(v / total_var) if total_var > 0 else 0.0 for v in explained_var]
        else:
            q = min(k_dim + 4, min(n_samples, dim))
            _, S, V = torch.pca_lowrank(Xc, q=q, center=False)
            components = V[:, :k_dim].T.contiguous()
            coords = Xc @ components.T
            denom = max(n_samples - 1, 1)
            total_var = float((Xc ** 2).sum() / denom)
            explained_var = [float((s * s) / denom) for s in S[:k_dim]]
            explained_ratio = [(v / total_var) if total_var > 0 else 0.0 for v in explained_var]
    elif algo == "umap":
        try:
            import umap
        except ImportError as exc:
            raise RuntimeError("UMAP projection requires 'umap-learn' installed on the server") from exc
        nn = max(2, min(int(n_neighbors or 15), n_samples - 1))
        reducer = umap.UMAP(
            n_components=k_dim, n_neighbors=nn,
            min_dist=float(min_dist), metric=str(metric), random_state=int(seed),
        )
        coords = torch.as_tensor(reducer.fit_transform(X.numpy()), dtype=torch.float32)
    else:  # tsne
        try:
            from sklearn.manifold import TSNE
        except ImportError as exc:
            raise RuntimeError("t-SNE projection requires 'scikit-learn' installed on the server") from exc
        perp = max(1.0, min(float(perplexity or 30.0), float(max(1, n_samples - 1)) - 1e-3))
        tsne = TSNE(
            n_components=k_dim, perplexity=perp, metric=str(metric),
            random_state=int(seed), init=("pca" if n_samples > k_dim else "random"),
            learning_rate="auto",
        )
        coords = torch.as_tensor(tsne.fit_transform(X.numpy()), dtype=torch.float32)

    shown_indices = _subsample_indices(f_labels, n_samples, cap if cap > 0 else None)
    rid = f"{algo}{k_dim}d-{uuid.uuid4().hex[:10]}"
    state = ReductionState(
        reduction_id=rid,
        store_path=os.path.abspath(str(store_path)) if store_path else None,
        backend=backend,
        databank=databank,
        source_kind=source_kind,
        address=address,
        method=algo,
        n_components=k_dim,
        params=params,
        filter_spec=filter_spec,
        ids=f_ids,
        labels=f_labels,
        texts=f_texts,
        metas=f_metas,
        metadata_columns=_discover_columns(f_metas),
        color_by=eff_color,
        vectors=X,
        coords=coords,
        normalize=bool(normalize),
        mean=mean,
        components=components,
        explained_variance=explained_var,
        explained_variance_ratio=explained_ratio,
        reducer=reducer,
        total_points=n_samples,
        shown_indices=shown_indices,
    )
    REDUCTIONS_BY_ID.put(rid, state)
    if store_path:
        REDUCTION_CACHE.put(cache_key, state)
    return state.to_payload(cached=False)


def run_reduction(
    store_or_spec: Any,
    *,
    source_kind: str = "activation",
    store_path: Optional[str] = None,
    backend: Optional[str] = None,
    address: Optional[str] = None,
    all_addresses: bool = False,
    start: int = 0,
    limit: int = 0,
    pool: str = "mean",
    kind: Optional[str] = None,
    label: Optional[str] = None,
    tag: Optional[str] = None,
    ids: Optional[Sequence[Any]] = None,
    method: str = "pca",
    n_components: int = 2,
    perplexity: float = 30.0,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    metric: str = "euclidean",
    normalize: bool = False,
    seed: int = 42,
    text_filter: Optional[str] = None,
    label_filter: Any = None,
    color_by: Optional[str] = None,
    group_by_label: bool = False,
    max_points: Optional[int] = None,
    force_recompute: bool = False,
    lock: Any = None,
) -> dict[str, Any]:
    """Extract activation or vector records from `store_or_spec` and run 2D/3D dimensionality reduction."""
    from matformer import vectors as V

    owned = not (hasattr(store_or_spec, "available_addresses") and hasattr(store_or_spec, "databank"))
    if owned:
        spec = {"filename": str(store_or_spec)} if isinstance(store_or_spec, (str, Path)) else dict(store_or_spec or {})
        physical = V.store({**spec, "readonly": True})
    else:
        spec = {}
        physical = store_or_spec

    eff_kind = str(source_kind or "activation").lower()
    avail_addrs: Optional[list[str]] = None
    try:
        with (lock if lock is not None else nullcontext()):
            eff_path = (
                store_path
                or getattr(getattr(physical, "config", None), "filename", None)
                or spec.get("filename")
                or spec.get("path")
            )
            eff_be = str(
                backend
                or spec.get("backend")
                or (physical._backend_name() if hasattr(physical, "_backend_name") else (
                    "duckdb" if "duckdb" in type(physical).__name__.lower()
                    or str(eff_path or "").lower().endswith(".duckdb") else "lmdb"))
            ).lower()
            databank = physical.databank
            if eff_kind == "vector":
                avail_addrs = V.vector_addresses(V.list_records(physical))
                eff_addr = None if all_addresses else (address or (avail_addrs[0] if avail_addrs else None))
                eff_pool = ""
                rec_ids, vecs, metas, texts = extract_vector_records(
                    physical, start=int(start or 0), limit=int(limit or 0),
                    kind=kind, label=label, tag=tag, address=eff_addr, ids=ids,
                    include_address_in_text=bool(all_addresses),
                )
            else:
                eff_addr = None if all_addresses else address
                if not eff_addr:
                    addrs = list(physical.available_addresses() or [])
                    eff_addr = addrs[0] if addrs else None
                if not eff_addr:
                    raise RuntimeError("store has no addresses to reduce")
                eff_pool = str(pool or "mean")
                rec_ids, vecs, metas, texts = extract_activation_records(
                    physical, eff_addr, start=int(start or 0), limit=int(limit or 256),
                    pool=eff_pool, ids=ids,
                )
        res = reduce_vectors(
            rec_ids, vecs, metas, texts,
            store_path=eff_path, backend=eff_be, databank=databank,
            source_kind=eff_kind, address=eff_addr, all_addresses=bool(all_addresses),
            pooling=eff_pool,
            method=method, n_components=int(n_components or 2),
            perplexity=float(perplexity), n_neighbors=int(n_neighbors),
            min_dist=float(min_dist), metric=str(metric or "euclidean"),
            normalize=bool(normalize), seed=int(seed),
            text_filter=text_filter, label_filter=label_filter,
            color_by=color_by, group_by_label=bool(group_by_label),
            max_points=max_points, force_recompute=bool(force_recompute),
        )
        if eff_kind == "vector":
            res["available_addresses"] = avail_addrs or []
            res["all_addresses"] = bool(all_addresses)
        return res
    finally:
        if owned:
            V.close_store(physical)


def execute_reduce_job(spec: dict) -> dict:
    """Abortable job entrypoint for store.reduce / vectors.reduce. Saves Plot JSON + reduction.pkl."""
    store_spec = dict(spec.get("store") or {})
    if not (store_spec.get("filename") or store_spec.get("path")):
        raise ValueError("execute_reduce_job needs store.filename")
    runtime = (
        spec.get("runtime")
        or os.path.dirname(os.environ.get("MATFORMER_STATUS", ""))
        or os.path.dirname(os.environ.get("MATFORMER_JOB_SPEC_FILE", ""))
    )
    if not runtime:
        raise ValueError("execute_reduce_job needs a runtime directory")
    os.makedirs(runtime, exist_ok=True)
    source_kind = str(spec.get("source_kind") or "activation").lower()
    all_addresses = bool(spec.get("all_addresses", False))
    payload = run_reduction(
        store_spec,
        source_kind=source_kind,
        address=spec.get("address"),
        all_addresses=all_addresses,
        start=int(spec.get("start") or 0),
        limit=int(spec.get("limit") or (0 if source_kind == "vector" else 256)),
        pool=str(spec.get("pooling") or spec.get("pool") or ("mean" if source_kind == "activation" else "")),
        kind=spec.get("kind"),
        label=spec.get("label"),
        tag=spec.get("tag"),
        ids=spec.get("ids"),
        method=spec.get("method") or "pca",
        n_components=int(spec.get("n_components") or 2),
        perplexity=float(spec.get("perplexity", 30.0)),
        n_neighbors=int(spec.get("n_neighbors", 15)),
        min_dist=float(spec.get("min_dist", 0.1)),
        metric=str(spec.get("metric") or "euclidean"),
        normalize=bool(spec.get("normalize", False)),
        seed=int(spec.get("seed", 42)),
        text_filter=spec.get("text_filter"),
        label_filter=spec.get("label_filter"),
        color_by=spec.get("color_by"),
        group_by_label=bool(spec.get("group_by_label", False)),
        max_points=spec.get("max_points"),
        force_recompute=True,
    )
    reduction_path = os.path.join(runtime, "reduction.pkl")
    result_path = os.path.join(runtime, "result.json")
    save_reduction(payload["reduction_id"], path=reduction_path)
    wire = dict(payload)
    if isinstance(wire.get("plot"), Plot):
        wire["plot"] = wire["plot"].asdict()
    wire["reduction_path"] = reduction_path
    wire["all_addresses"] = all_addresses
    tmp_path = result_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(wire, handle, default=str)
    os.replace(tmp_path, result_path)
    return {
        "reduction_id": payload["reduction_id"],
        "result_path": result_path, "reduction_path": reduction_path,
        "total_points": payload["total_points"], "shown_points": payload["shown_points"],
    }


# ── Persistence ────────────────────────────────────────────────────────────────────────────────

def save_reduction(reduction_id: str, path: Optional[str] = None, name: Optional[str] = None) -> dict[str, Any]:
    state = get_reduction(reduction_id)
    if path is None:
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name or state.reduction_id))
        root = ENV.assets_root()
        base = Path(root) / "reductions" if root else Path("reductions")
        path = str(base / f"{stem}.pt")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": 1,
        "reduction_id": state.reduction_id,
        "store_path": state.store_path,
        "backend": state.backend,
        "databank": state.databank,
        "source_kind": state.source_kind,
        "address": state.address,
        "method": state.method,
        "n_components": state.n_components,
        "params": state.params,
        "filter_spec": state.filter_spec,
        "ids": state.ids,
        "labels": state.labels,
        "texts": state.texts,
        "metas": state.metas,
        "metadata_columns": state.metadata_columns,
        "color_by": state.color_by,
        "vectors": state.vectors.cpu(),
        "coords": state.coords.cpu(),
        "normalize": state.normalize,
        "mean": state.mean.cpu() if state.mean is not None else None,
        "components": state.components.cpu() if state.components is not None else None,
        "explained_variance": state.explained_variance,
        "explained_variance_ratio": state.explained_variance_ratio,
        "total_points": state.total_points,
        "shown_indices": state.shown_indices,
    }
    torch.save(payload, str(target))
    return {"path": str(target), "reduction_id": state.reduction_id, "points": state.total_points}


def load_reduction(path: str) -> dict[str, Any]:
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"saved reduction not found: {path}")
    raw = torch.load(str(src), map_location="cpu", weights_only=False)
    state = ReductionState(
        reduction_id=str(raw["reduction_id"]),
        store_path=raw.get("store_path"),
        backend=str(raw.get("backend") or "lmdb"),
        databank=str(raw.get("databank") or ""),
        source_kind=str(raw.get("source_kind") or "activation"),
        address=raw.get("address"),
        method=str(raw["method"]),
        n_components=int(raw["n_components"]),
        params=dict(raw.get("params") or {}),
        filter_spec=dict(raw.get("filter_spec") or {}),
        ids=list(raw["ids"]),
        labels=list(raw["labels"]),
        texts=list(raw["texts"]),
        metas=list(raw["metas"]),
        metadata_columns=list(raw.get("metadata_columns") or []),
        color_by=raw.get("color_by"),
        vectors=torch.as_tensor(raw["vectors"], dtype=torch.float32),
        coords=torch.as_tensor(raw["coords"], dtype=torch.float32),
        normalize=bool(raw.get("normalize", False)),
        mean=(torch.as_tensor(raw["mean"], dtype=torch.float32) if raw.get("mean") is not None else None),
        components=(torch.as_tensor(raw["components"], dtype=torch.float32) if raw.get("components") is not None else None),
        explained_variance=raw.get("explained_variance"),
        explained_variance_ratio=raw.get("explained_variance_ratio"),
        reducer=None,
        total_points=int(raw.get("total_points", len(raw["ids"]))),
        shown_indices=list(raw.get("shown_indices") or range(len(raw["ids"]))),
    )
    REDUCTIONS_BY_ID.put(state.reduction_id, state)
    out = state.to_payload(cached=True)
    out["path"] = str(src)
    return out


# ── Inverse projection, Centroids, Selection Export, Frozen Live Projection ────────────────────

def inverse_project(reduction_id: str, coords: Sequence[float], *, k: int = 5, top_dims: int = 10) -> dict[str, Any]:
    state = get_reduction(reduction_id)
    z = torch.as_tensor(coords, dtype=torch.float32).flatten()
    if z.numel() != state.n_components:
        raise ValueError(f"expected {state.n_components} coordinates, got {z.numel()}")
    dists = torch.cdist(z.unsqueeze(0), state.coords).squeeze(0)
    k_eff = max(1, min(int(k), state.coords.shape[0]))
    nn_dists, nn_idx = torch.topk(dists, k=k_eff, largest=False)

    if state.method == "pca" and state.mean is not None and state.components is not None:
        vec = state.mean + z @ state.components
        mode = "exact_pca"
    else:
        weights = 1.0 / nn_dists.clamp_min(1e-6)
        weights = weights / weights.sum()
        vec = (weights[:, None] * state.vectors[nn_idx]).sum(dim=0)
        mode = "knn_idw"

    n_top = max(1, min(int(top_dims), int(vec.numel())))
    top_idx = torch.topk(vec.abs(), k=n_top).indices.tolist()
    top_dims_list = [{"dim": int(d), "value": float(vec[d])} for d in top_idx]
    nearest = [
        {
            "id": state.ids[i],
            "distance": float(d),
            "label": state.labels[i],
            "text": state.texts[i],
        }
        for i, d in zip(nn_idx.tolist(), nn_dists.tolist())
    ]
    return {
        "reduction_id": state.reduction_id,
        "mode": mode,
        "coords": z.tolist(),
        "dim": int(vec.numel()),
        "norm": float(vec.norm()),
        "top_dims": top_dims_list,
        "nearest_ids": [n["id"] for n in nearest],
        "nearest": nearest,
        "vector": vec.tolist(),
    }


def compute_centroid(
    reduction_id: str,
    *,
    ids: Optional[Sequence[Any]] = None,
    label: Any = None,
    color_by: Optional[str] = None,
    save_as: Optional[str] = None,
    vector_store: Any = None,
    kind: str = "prototype",
    address: Optional[str] = None,
    description: Optional[str] = None,
) -> dict[str, Any]:
    state = get_reduction(reduction_id)
    if ids is not None:
        wanted = {str(x) for x in ids}
        picked = [i for i, item_id in enumerate(state.ids) if str(item_id) in wanted]
    elif label is not None:
        col = color_by or state.color_by
        target = str(label)
        if col:
            picked = [i for i, m in enumerate(state.metas) if _label_value(m, col) == target]
        else:
            picked = [i for i, lbl in enumerate(state.labels) if lbl is not None and str(lbl) == target]
    else:
        picked = list(range(len(state.ids)))
    if not picked:
        raise ValueError("no matching points for centroid calculation")

    idx_t = torch.tensor(picked, dtype=torch.long)
    red_centroid = state.coords[idx_t].mean(dim=0)
    mod_centroid = state.vectors[idx_t].mean(dim=0)
    saved_public = None
    if save_as:
        from matformer import vectors as V
        if vector_store is None:
            raise ValueError("save_as requires vector_store (path or {filename, backend?, databank?})")
        spec = {"filename": vector_store} if isinstance(vector_store, (str, Path)) else dict(vector_store)
        spec["readonly"] = False
        physical = V.store(spec)
        saved = V.save(physical, V.VectorRecord(
            name=str(save_as),
            vector=mod_centroid.tolist(),
            kind=kind or "prototype",
            label=(str(label) if label is not None else None),
            address=address or state.address,
            description=description or f"centroid of {len(picked)} points ({state.reduction_id})",
            normalize=False,
            meta={
                "reduction_id": state.reduction_id,
                "count": len(picked),
                "reduced_coords": red_centroid.tolist(),
                "member_ids": [state.ids[i] for i in picked[:50]],
            },
        ))
        saved_public = V.as_public(saved)
    return {
        "reduction_id": state.reduction_id,
        "count": len(picked),
        "ids": [state.ids[i] for i in picked],
        "label": label,
        "coords": red_centroid.tolist(),
        "dim": int(mod_centroid.numel()),
        "norm": float(mod_centroid.norm()),
        "vector": mod_centroid.tolist(),
        "saved": saved_public,
    }


def export_selection(
    ids: Sequence[Any],
    output_path: str,
    *,
    format: str = "jsonl",
    store: Any = None,
    source_kind: str = "activation",
    reduction_id: Optional[str] = None,
    assign_label: Any = None,
    label_column: str = "label",
) -> dict[str, Any]:
    fmt = str(format or "jsonl").strip().lower()
    if fmt not in ("jsonl", "csv"):
        raise ValueError(f"unsupported export format '{fmt}' (choose jsonl or csv)")
    id_list = list(ids or [])
    if not id_list:
        raise ValueError("export_selection needs at least one id")

    rows: list[dict[str, Any]] = []
    state = REDUCTIONS_BY_ID.get(str(reduction_id)) if reduction_id else None
    if state is not None:
        by_id = {str(item_id): idx for idx, item_id in enumerate(state.ids)}
        for wanted in id_list:
            idx = by_id.get(str(wanted))
            if idx is None:
                continue
            row = {"id": state.ids[idx], **state.metas[idx]}
            if state.texts[idx] and "text" not in row:
                row["text"] = state.texts[idx]
            row["x"] = float(state.coords[idx, 0])
            row["y"] = float(state.coords[idx, 1])
            if state.n_components == 3:
                row["z"] = float(state.coords[idx, 2])
            if assign_label is not None:
                row[label_column] = assign_label
                state.metas[idx][label_column] = assign_label
                if state.color_by == label_column:
                    state.labels[idx] = str(assign_label)
            rows.append(row)
    elif store is not None:
        if source_kind == "vector":
            from matformer import vectors as V
            wanted_set = {str(x) for x in id_list}
            for rec in V.list_records(store):
                if str(rec.get("name")) in wanted_set or str(rec.get("id")) in wanted_set:
                    row = {"id": rec["name"], **_flatten_meta(rec)}
                    if assign_label is not None:
                        row[label_column] = assign_label
                    rows.append(row)
        else:
            int_ids = [int(i) for i in id_list if 0 <= int(i) < len(store)]
            metas = store.metadata(int_ids) if int_ids else []
            for sid, m in zip(int_ids, metas):
                row = {"id": sid, **_flatten_meta(m)}
                if assign_label is not None:
                    row[label_column] = assign_label
                rows.append(row)
    else:
        raise ValueError("export_selection needs an open store, filename, or reduction_id")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "jsonl":
        with open(target, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, default=str) + "\n")
    else:
        cols: list[str] = []
        seen: set[str] = set()
        for row in rows:
            for k in row.keys():
                if k not in seen:
                    seen.add(k)
                    cols.append(k)
        with open(target, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=cols)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: (json.dumps(v, default=str) if isinstance(v, (dict, list)) else v)
                                 for k, v in row.items()})
    return {"path": str(target), "format": fmt, "count": len(rows), "assigned_label": assign_label}


def _is_unit_normalized(mat: torch.Tensor) -> bool:
    if mat.ndim != 2 or mat.shape[0] == 0:
        return False
    norms = mat.norm(dim=1)
    med = float(norms.median().item())
    if not (0.95 <= med <= 1.05):
        return False
    return float((norms - 1.0).abs().max().item()) < 0.05


def project_vectors_frozen(state: ReductionState, new_vectors: torch.Tensor, *, k: int = 5) -> torch.Tensor:
    """Project new model-space vectors `(M, D)` into `state`'s FROZEN reduced space without
    recomputing store statistics or mutating `state`."""
    mat = torch.as_tensor(new_vectors, dtype=torch.float32)
    if mat.ndim == 1:
        mat = mat.unsqueeze(0)
    if mat.shape[1] != state.vectors.shape[1]:
        raise ValueError(f"dimension mismatch: reduction expects {state.vectors.shape[1]}, got {mat.shape[1]}")
    ref = state.vectors.float()
    unit_space = bool(state.normalize) or _is_unit_normalized(ref)
    if unit_space:
        mat = mat / mat.norm(dim=1, keepdim=True).clamp_min(1e-12)
        ref = ref / ref.norm(dim=1, keepdim=True).clamp_min(1e-12)
    if state.method == "pca" and state.mean is not None and state.components is not None:
        return (mat - state.mean) @ state.components.T
    if state.method == "umap" and state.reducer is not None and hasattr(state.reducer, "transform"):
        return torch.as_tensor(state.reducer.transform(mat.numpy()), dtype=torch.float32)
    # k-NN projection in model space (fallback for t-SNE & reloaded UMAP): match metric & scale
    if unit_space or state.metric == "cosine":
        mat_u = mat / mat.norm(dim=1, keepdim=True).clamp_min(1e-12)
        ref_u = ref / ref.norm(dim=1, keepdim=True).clamp_min(1e-12)
        dists = (1.0 - (mat_u @ ref_u.T)).clamp_min(0.0)
    else:
        dists = torch.cdist(mat, ref)
    k_eff = max(1, min(int(k), ref.shape[0]))
    nn_dists, nn_idx = torch.topk(dists, k=k_eff, largest=False, dim=1)
    # Adaptive temperature softmax prevents hub collapse when distances are similar in magnitude
    spread = (nn_dists[:, -1:] - nn_dists[:, :1]).clamp_min(1e-4)
    shifted = nn_dists - nn_dists[:, :1]
    weights = torch.softmax(-shifted / (spread * 0.5), dim=1)
    return (weights.unsqueeze(-1) * state.coords[nn_idx]).sum(dim=1)


def embed_texts(
    session,
    texts: Sequence[str],
    address: str,
    pool: str = "mean",
    batch_size: int = ENV.EMBED_BATCH_SIZE,
) -> torch.Tensor:
    """Run `texts` through `session` and return pooled `(N, D)` embeddings captured at `address`."""
    from matformer.matformer_registry import registry
    from matformer.vectors.pooling import pool_tensor

    model = session.model
    cache = getattr(model, "cache", None)
    if cache is None:
        raise RuntimeError("loaded model has no activation cache")
    temporary = None
    mounted = [
        plug for plug in (getattr(model, "plugins", None) or {}).values()
        if getattr(plug, "kind", "") == "activation_cache"
        and getattr(getattr(plug, "socket", None), "address", None) == address
    ]
    if not mounted and hasattr(model, "attach"):
        definition = registry.get_definition("plugin", "activation_cache")
        cfg = definition(**{}) if isinstance(definition, type) else definition
        temporary = model.attach(address, cfg, name="project_live_cache")
    vecs = []
    text_list = list(texts)
    step = max(1, int(batch_size or ENV.EMBED_BATCH_SIZE))
    try:
        for start in range(0, len(text_list), step):
            chunk = text_list[start:start + step]
            batch = session.batch(chunk)
            cache.storage.setdefault("activation_cache", {}).clear()
            with torch.no_grad():
                model(batch)
            captured = (cache.storage.get("activation_cache") or {}).get(address)
            if isinstance(captured, list) and captured:
                captured = captured[-1]
            if captured is None:
                raise RuntimeError(f"socket '{address}' produced no activation cache entry")
            tensor = captured.tensor if hasattr(captured, "tensor") else captured
            mask = getattr(captured, "padding_mask", None)
            cu = getattr(captured, "cu_seqlens", None)
            pooled = pool_tensor(
                tensor.detach().cpu(),
                mask.detach().cpu() if mask is not None else None,
                cu.tolist() if cu is not None else None,
                pool=pool or "mean",
            )
            vecs.append(pooled)
    finally:
        if temporary:
            for plug in temporary:
                model.detach(plug.socket.address, plug.name)
    return torch.cat(vecs, dim=0).float()


def load_contrastive_dataset(
    path: str,
    *,
    positive_column: Optional[str] = None,
    negative_column: Optional[str] = None,
    text_column: str = "text",
    label_column: Optional[str] = None,
    positive_label: Optional[str] = None,
    negative_label: Optional[str] = None,
    limit: int = 0,
) -> tuple[list[str], list[str]]:
    """Load positive and negative text pairs from a CSV, TSV, JSON, JSONL, or Parquet dataset."""
    from matformer.vectors.pooling import _load_corpus_rows

    if not Path(path).is_file():
        raise FileNotFoundError(f"contrastive dataset not found: {path}")
    rows = _load_corpus_rows(path, text_column=text_column or "text", limit=int(limit or 0))
    pos, neg = [], []
    if positive_column and negative_column:
        for row in rows:
            p_val = str(row.get(positive_column) or "").strip()
            n_val = str(row.get(negative_column) or "").strip()
            if p_val:
                pos.append(p_val)
            if n_val:
                neg.append(n_val)
    elif label_column and positive_label is not None and negative_label is not None:
        pos_t, neg_t, col = str(positive_label), str(negative_label), text_column or "text"
        for row in rows:
            lbl, txt = row.get(label_column), str(row.get(col) or "").strip()
            if not txt or lbl is None:
                continue
            if str(lbl) == pos_t:
                pos.append(txt)
            elif str(lbl) == neg_t:
                neg.append(txt)
    else:
        raise ValueError(
            "contrastive dataset needs either (positive_column + negative_column) "
            "or (text_column + label_column + positive_label + negative_label)"
        )
    if not pos or not neg:
        raise RuntimeError(f"contrastive dataset '{path}' yielded positive={len(pos)}, negative={len(neg)}")
    return pos, neg


def build_contrastive_vector(
    target_store: Any,
    name: str,
    address: str,
    *,
    positive_texts: Optional[Sequence[str]] = None,
    negative_texts: Optional[Sequence[str]] = None,
    dataset_path: Optional[str] = None,
    positive_column: Optional[str] = None,
    negative_column: Optional[str] = None,
    text_column: str = "text",
    label_column: Optional[str] = None,
    source_store: Any = None,
    positive_label: Optional[str] = None,
    negative_label: Optional[str] = None,
    label_key: str = "label",
    pool: str = "mean",
    positions: Optional[Sequence[int]] = None,
    alpha: float = 1.0,
    normalize: bool = True,
    description: str = "",
    limit: int = 0,
    batch_size: int = ENV.EMBED_BATCH_SIZE,
    mode: Optional[str] = None,
    session: Any = None,
    embed_fn: Any = None,
) -> dict[str, Any]:
    """Compute a contrastive steering direction from prompts, a dataset, or a labelled store, and save it."""
    from matformer import vectors as V
    from matformer.vectors.pooling import _label_of

    if not name or not address:
        raise ValueError("vectors.contrastive needs 'name' and socket 'address'")
    eff_mode = str(mode or "").strip().lower()
    pos_list = [str(t).strip() for t in (positive_texts or []) if str(t).strip()]
    neg_list = [str(t).strip() for t in (negative_texts or []) if str(t).strip()]
    model_source: Optional[str] = None
    source_desc: Optional[str] = None

    if eff_mode != "store" and dataset_path and not (pos_list and neg_list):
        pos_list, neg_list = load_contrastive_dataset(
            dataset_path, positive_column=positive_column, negative_column=negative_column,
            text_column=text_column, label_column=label_column, positive_label=positive_label,
            negative_label=negative_label, limit=int(limit or 0),
        )
        source_desc = f"dataset:{dataset_path} ({len(pos_list)}+ / {len(neg_list)}-)"

    eff_pool = str(pool or "mean")
    if eff_mode != "store" and pos_list and neg_list:
        step = max(1, int(batch_size or ENV.EMBED_BATCH_SIZE))
        if embed_fn is not None:
            def _embed_all(items: list[str]) -> list:
                out_vecs = []
                for s in range(0, len(items), step):
                    out_vecs.extend(embed_fn(items[s:s + step], address, eff_pool))
                return out_vecs
            pos_vecs, neg_vecs = _embed_all(pos_list), _embed_all(neg_list)
        else:
            if session is None:
                from matformer.interface.commands.tasks import active_session
                session = active_session()
            pos_vecs = embed_texts(session, pos_list, address, eff_pool, batch_size=step)
            neg_vecs = embed_texts(session, neg_list, address, eff_pool, batch_size=step)
        if session is not None:
            model_source = getattr(session, "source", None)
        else:
            try:
                from matformer.interface.commands.tasks import active_session
                model_source = getattr(active_session(), "source", None)
            except Exception:
                model_source = None
        source_desc = source_desc or f"contrastive prompts ({len(pos_vecs)}+ / {len(neg_vecs)}-)"
    elif (source_store is not None or eff_mode == "store") and positive_label is not None and negative_label is not None:
        src_arg = source_store if source_store is not None else target_store
        if hasattr(src_arg, "available_addresses") and hasattr(src_arg, "databank"):
            src_obj = src_arg
            src_name = getattr(getattr(src_obj, "config", None), "filename", "")
        else:
            src_spec = {"filename": str(src_arg)} if isinstance(src_arg, (str, Path)) else dict(src_arg)
            src_spec["readonly"] = True
            if not src_spec.get("databank") or src_spec.get("databank") == "default":
                src_obj = V.store(src_spec, auto_databank=True, prefer_activations=True)
            else:
                src_obj = V.store(src_spec)
            src_name = src_spec.get("filename") or src_spec.get("path") or ""
        pos_vecs, neg_vecs = [], []
        pos_t, neg_t = str(positive_label), str(negative_label)
        try:
            raw_addrs = src_obj.available_addresses()
            avail_addrs = list(raw_addrs) if isinstance(raw_addrs, (list, tuple, set)) else None
        except Exception:
            avail_addrs = None
        use_vector_store, vec_addr = False, address
        if not (avail_addrs and address in avail_addrs and address != "vector"):
            try:
                all_v = V.list_records(src_obj)
            except Exception:
                all_v = []
            if all_v:
                use_vector_store = True
                if not any(r.get("address") == address for r in all_v):
                    vec_addr = None if all(r.get("address") is None for r in all_v) else address
        if use_vector_store:
            try:
                _, vecs, metas, _ = extract_vector_records(
                    src_obj, start=0, limit=int(limit or 0), address=vec_addr,
                )
            except RuntimeError:
                vecs, metas = torch.empty((0, 0)), []
        else:
            _, vecs, metas, _ = extract_activation_records(
                src_obj, address, start=0, limit=int(limit or 0), pool=eff_pool, positions=positions,
            )
        for idx, meta in enumerate(metas):
            lbl = _label_of(meta, label_key or "label")
            if lbl is not None:
                if str(lbl) == pos_t:
                    pos_vecs.append(vecs[idx])
                elif str(lbl) == neg_t:
                    neg_vecs.append(vecs[idx])
        if not pos_vecs or not neg_vecs:
            raise RuntimeError(
                f"insufficient labelled sequences for '{label_key}': "
                f"positive('{positive_label}')={len(pos_vecs)}, negative('{negative_label}')={len(neg_vecs)}"
            )
        source_desc = f"store:{src_name} ({positive_label} - {negative_label})"
    else:
        raise ValueError(
            "vectors.contrastive needs (positive_texts + negative_texts), "
            "dataset_path, or (source_store + positive_label + negative_label)"
        )

    raw_dir = V.contrastive_direction(pos_vecs, neg_vecs, normalize=False)
    separation = float(raw_dir.norm())
    physical = (
        target_store if (hasattr(target_store, "available_addresses") and hasattr(target_store, "databank"))
        else V.store({**(dict(target_store) if isinstance(target_store, dict) else {"filename": str(target_store)}),
                      "readonly": False})
    )
    saved = V.save(physical, V.VectorRecord(
        name=name, vector=raw_dir.tolist(), kind="steering", address=address,
        alpha=float(alpha), description=description or source_desc,
        model=model_source, source=source_desc, pool=eff_pool, pooling=eff_pool,
        normalize=bool(normalize),
        meta={"n_positive": len(pos_vecs), "n_negative": len(neg_vecs),
              "separation_norm": separation, "label_key": label_key},
    ))
    return {
        "vector": V.as_public(saved),
        "n_positive": len(pos_vecs),
        "n_negative": len(neg_vecs),
        "separation_norm": separation,
        "msg": f"saved steering vector '{name}' ({len(pos_vecs)}+ / {len(neg_vecs)}-)",
    }


def project_live(
    reduction_id: str,
    *,
    texts: Optional[Sequence[str]] = None,
    dataset_path: Optional[str] = None,
    text_column: str = "text",
    label_column: Optional[str] = None,
    aggregate_by_label: bool = False,
    socket: Optional[str] = None,
    pooling: str = "mean",
    vectors: Any = None,
    labels: Optional[Sequence[Any]] = None,
    limit: int = 0,
    batch_size: int = ENV.EMBED_BATCH_SIZE,
    session: Any = None,
) -> dict[str, Any]:
    state = get_reduction(reduction_id)
    texts_list: list[str] = []
    labels_list: list[Optional[str]] = []

    if vectors is not None:
        mat = torch.as_tensor(vectors, dtype=torch.float32)
        if mat.ndim == 1:
            mat = mat.unsqueeze(0)
        texts_list = [str(t) for t in texts] if texts is not None else [f"live-{i}" for i in range(mat.shape[0])]
        labels_list = [str(l) if l is not None else None for l in labels] if labels is not None else [None] * mat.shape[0]
    else:
        if texts is not None:
            texts_list = [texts] if isinstance(texts, str) else [str(t) for t in texts]
            labels_list = ([str(l) if l is not None else None for l in labels]
                           if labels is not None else [None] * len(texts_list))
        elif dataset_path:
            from matformer.vectors.pooling import _load_corpus_rows
            rows = _load_corpus_rows(dataset_path, text_column=text_column, limit=int(limit or 0))
            for r in rows:
                t = str(r.get(text_column) or "").strip()
                if t:
                    texts_list.append(t)
                    lbl = r.get(label_column) if label_column else r.get("label")
                    labels_list.append(str(lbl) if lbl is not None else None)
        else:
            raise ValueError("project_live needs texts, dataset_path, or vectors")
        if not texts_list:
            raise ValueError("project_live received no non-empty texts")
        if session is None:
            from matformer.interface.commands.tasks import active_session
            session = active_session()
        target_socket = socket or state.address
        if not target_socket:
            raise ValueError("project_live needs a socket address (none stored on the reduction)")
        mat = embed_texts(session, texts_list, target_socket, pooling, batch_size=batch_size)

    if aggregate_by_label and any(l is not None for l in labels_list):
        grouped: "OrderedDict[str, list[int]]" = OrderedDict()
        for i, lbl in enumerate(labels_list):
            grouped.setdefault("(unlabelled)" if lbl is None else str(lbl), []).append(i)
        agg_vecs, agg_texts, agg_labels = [], [], []
        for lbl, idxs in grouped.items():
            agg_vecs.append(mat[idxs].mean(dim=0))
            agg_labels.append(lbl)
            agg_texts.append(f"{lbl} (n={len(idxs)})")
        mat, texts_list, labels_list = torch.stack(agg_vecs), agg_texts, agg_labels

    projected = project_vectors_frozen(state, mat)
    xs = [float(projected[i, 0]) for i in range(projected.shape[0])]
    ys = [float(projected[i, 1]) for i in range(projected.shape[0])]
    zs = [float(projected[i, 2]) for i in range(projected.shape[0])] if state.n_components == 3 else None

    overlay = PlotSeries(
        name="live",
        x=xs, y=ys, z=zs,
        kind="cross", color="#111111", marker="x", size=8.0,
        labels=[l or "" for l in labels_list],
        texts=texts_list,
    )
    points = []
    for i in range(projected.shape[0]):
        pt: dict[str, Any] = {
            "kind": "cross",
            "color": "#111111",
            "x": xs[i],
            "y": ys[i],
            "text": texts_list[i],
            "label": labels_list[i],
        }
        if zs is not None:
            pt["z"] = zs[i]
        points.append(pt)
    return {
        "reduction_id": state.reduction_id,
        "method": state.method,
        "n_components": state.n_components,
        "overlay": overlay.asdict(),
        "points": points,
    }


# ── Generation Trajectory Replay & GIF Export ──────────────────────────────────────────────────

def _load_trajectory_from_store(store, generation_id: Optional[str]) -> tuple[str, list[dict[str, Any]]]:
    from matformer import vectors as V

    # Try vector-store records first
    try:
        recs = V.list_records(store)
    except Exception:
        recs = []
    traj_recs = []
    for r in recs:
        fm = _flatten_meta(r)
        gid = fm.get("generation_id")
        if gid is not None and (generation_id is None or str(gid) == str(generation_id)):
            traj_recs.append((r, fm))
    if traj_recs:
        chosen_gid = str(generation_id) if generation_id is not None else str(traj_recs[-1][1]["generation_id"])
        selected = [(r, fm) for r, fm in traj_recs if str(fm.get("generation_id")) == chosen_gid]
        selected.sort(key=lambda pair: int(pair[1].get("step", 0)))
        steps = [
            {
                "generation_id": chosen_gid,
                "step": int(fm.get("step", idx + 1)),
                "token_id": fm.get("token_id"),
                "token_text": str(fm.get("token_text") or ""),
                "cumulative_text": str(fm.get("cumulative_text") or fm.get("description") or ""),
                "vector": V.vector_of(store, r),
            }
            for idx, (r, fm) in enumerate(selected)
        ]
        return chosen_gid, steps
    raise KeyError(f"generation trajectory '{generation_id}' not found in store")


def project_trajectory(
    reduction_id: str,
    *,
    generation_id: Optional[str] = None,
    vectors: Any = None,
    tokens: Optional[Sequence[str]] = None,
    texts: Optional[Sequence[str]] = None,
    store: Any = None,
    force_recompute: bool = False,
) -> dict[str, Any]:
    state = get_reduction(reduction_id)
    if vectors is None and not force_recompute:
        key = (state.reduction_id, str(generation_id) if generation_id is not None else None)
        cached_tid = TRAJECTORIES_BY_KEY.get(key)
        if cached_tid is not None:
            cached_traj = TRAJECTORY_CACHE.get(cached_tid)
            if cached_traj is not None:
                return {**cached_traj, "cached": True}

    if vectors is not None:
        mat = torch.as_tensor(vectors, dtype=torch.float32)
        if mat.ndim == 1:
            mat = mat.unsqueeze(0)
        gid = str(generation_id or f"traj-{uuid.uuid4().hex[:8]}")
        tok_list = [str(t) for t in tokens] if tokens is not None else [f"t{i}" for i in range(mat.shape[0])]
        txt_list = [str(t) for t in texts] if texts is not None else ["".join(tok_list[:i + 1]) for i in range(mat.shape[0])]
        step_nums = list(range(1, mat.shape[0] + 1))
        tids = [None] * mat.shape[0]
    else:
        from matformer.vectors.pooling import get_live_trajectory
        raw_steps = None
        gid = str(generation_id) if generation_id is not None else ""
        try:
            gid, raw_steps = get_live_trajectory(generation_id)
        except KeyError:
            if store is not None:
                gid, raw_steps = _load_trajectory_from_store(store, generation_id)
            else:
                raise
        if not raw_steps:
            raise ValueError(f"trajectory '{gid}' has no recorded steps")
        mat = torch.stack([torch.as_tensor(s["vector"], dtype=torch.float32).flatten() for s in raw_steps])
        tok_list = [str(s.get("token_text") or s.get("token") or "") for s in raw_steps]
        txt_list = [str(s.get("cumulative_text") or s.get("text") or "") for s in raw_steps]
        step_nums = [int(s.get("step", i + 1)) for i, s in enumerate(raw_steps)]
        tids = [s.get("token_id") for s in raw_steps]

    projected = project_vectors_frozen(state, mat)
    steps_out = []
    xs, ys, zs = [], [], ([] if state.n_components == 3 else None)
    for i in range(projected.shape[0]):
        x, y = float(projected[i, 0]), float(projected[i, 1])
        xs.append(x)
        ys.append(y)
        entry: dict[str, Any] = {
            "step": step_nums[i],
            "token_id": tids[i],
            "token": tok_list[i],
            "text": txt_list[i],
            "x": x,
            "y": y,
        }
        if zs is not None:
            z = float(projected[i, 2])
            zs.append(z)
            entry["z"] = z
        steps_out.append(entry)

    trail = PlotSeries(
        name=f"trajectory:{gid}",
        x=xs, y=ys, z=zs,
        kind="trail", color="#111111", marker="x", size=7.0,
        labels=tok_list, texts=txt_list,
    )
    tid = f"traj-{hashlib.sha1(f'{state.reduction_id}:{gid}:{len(steps_out)}'.encode()).hexdigest()[:10]}"
    record = {
        "trajectory_id": tid,
        "reduction_id": state.reduction_id,
        "generation_id": gid,
        "n_components": state.n_components,
        "steps": steps_out,
        "trail": trail.asdict(),
        "cached": False,
    }
    TRAJECTORY_CACHE.put(tid, record)
    TRAJECTORIES_BY_KEY.put((state.reduction_id, gid), tid)
    return record


def export_trajectory_gif(
    trajectory_id: str,
    output_path: str,
    *,
    fps: float = 2.0,
    figsize: tuple[float, float] = (6.0, 5.0),
    dpi: int = 100,
) -> dict[str, Any]:
    traj = TRAJECTORY_CACHE.get(str(trajectory_id))
    if traj is None:
        raise KeyError(f"trajectory '{trajectory_id}' not found in cache")
    state = get_reduction(traj["reduction_id"])
    steps = traj["steps"]
    if not steps:
        raise ValueError("trajectory has no steps to render")

    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("GIF export requires Pillow ('pip install Pillow')") from exc
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot = state.build_plot()
    frames: list[Any] = []
    is_3d = state.n_components == 3
    for i in range(len(steps)):
        fig = plt.figure(figsize=figsize, dpi=dpi)
        ax = fig.add_subplot(111, projection="3d") if is_3d else fig.add_subplot(111)
        for s in plot.series:
            if not s.x:
                continue
            kw = {"label": s.name or None, "alpha": 0.45}
            if s.color:
                kw["color"] = s.color
            if is_3d:
                ax.scatter(s.x, s.y, s.z or [0.0] * len(s.x), s=18, **kw)
            else:
                ax.scatter(s.x, s.y, s=18, **kw)
        tx = [steps[j]["x"] for j in range(i + 1)]
        ty = [steps[j]["y"] for j in range(i + 1)]
        if is_3d:
            tz = [steps[j].get("z", 0.0) for j in range(i + 1)]
            ax.plot(tx, ty, tz, color="#111111", linewidth=1.6, alpha=0.8)
            ax.scatter([tx[-1]], [ty[-1]], [tz[-1]], color="#111111", marker="X", s=110, zorder=10)
            ax.set_zlabel(plot.z_label)
        else:
            ax.plot(tx, ty, color="#111111", linewidth=1.6, alpha=0.8)
            ax.scatter([tx[-1]], [ty[-1]], color="#111111", marker="X", s=110, zorder=10)
            ax.grid(True, alpha=0.25)
        ax.set_xlabel(plot.x_label)
        ax.set_ylabel(plot.y_label)
        cur = steps[i]
        subtitle = cur.get("text") or cur.get("token") or ""
        if len(subtitle) > 60:
            subtitle = "..." + subtitle[-57:]
        ax.set_title(f"Step {cur['step']}: {cur['token']!r}\n{subtitle}", fontsize=9)
        fig.tight_layout()
        fig.canvas.draw()
        import numpy as np
        arr = np.asarray(fig.canvas.buffer_rgba())
        img = Image.fromarray(arr, mode="RGBA").convert("P", palette=Image.ADAPTIVE)
        frames.append(img)
        plt.close(fig)

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(20, int(round(1000.0 / max(float(fps), 0.1))))
    frames[0].save(
        str(target),
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
    )
    return {"path": str(target), "frames": len(frames), "fps": float(fps), "trajectory_id": str(trajectory_id)}


# ── Histogram Modes & High-D Geometry Analysis ─────────────────────────────────────────────────

_HIGHLIGHT_PALETTE = (
    "#e6194b", "#f58231", "#ffe119", "#3cb44b", "#42d4f4",
    "#4363d8", "#911eb4", "#f032e6", "#bfef45", "#fabed4",
)


def compute_histogram(
    tensor: Any,
    padding_mask: Optional[torch.Tensor] = None,
    *,
    address: str = "",
    bins: int = 40,
    mode: str = "values",
    pool: str = "mean",
    ids: Optional[Sequence[Any]] = None,
    start: int = 0,
    limit: int = ENV.STORE_SUMMARY_LIMIT,
) -> dict[str, Any]:
    from matformer.vectors.pooling import pool_tensor

    if not isinstance(tensor, torch.Tensor) and hasattr(tensor, "fetch"):
        seq_ids = list(range(int(start), min(int(start) + int(limit), len(tensor))))
        if not seq_ids:
            raise RuntimeError(f"the store has {len(tensor)} sequences: nothing to read")
        batch = tensor.fetch(address, seq_ids)
        tensor = batch.tensor if hasattr(batch, "tensor") else batch
        padding_mask = getattr(batch, "padding_mask", None)
        ids = seq_ids

    eff_mode = str(mode or "values").strip().lower()
    if eff_mode not in ("values", "l2_norm", "cosine_mean", "sparsity"):
        raise ValueError(f"unknown histogram mode '{eff_mode}' (values, l2_norm, cosine_mean, sparsity)")

    flat = tensor.detach().float().cpu()
    pmask = padding_mask.detach().bool().cpu() if padding_mask is not None else None
    eff_pool = str(pool or "mean").strip()
    suffix = f" - {address}" if address else ""

    if eff_mode == "values":
        vals = flat[~pmask] if pmask is not None else flat.reshape(-1)
        x_label, y_label = "activation value", "count"
        title = f"Activation values{suffix}"
        description = "Raw scalar activation values across sampled tensors."
    elif eff_mode in ("l2_norm", "cosine_mean"):
        pooled = pool_tensor(flat, mask=pmask, pool=eff_pool)
        if eff_mode == "l2_norm":
            vals = pooled.norm(dim=1)
            x_label, y_label = "vector L2 norm", "sequences"
            title = f"Sequence L2 norm ({eff_pool}){suffix}"
            description = f"L2 norm of {eff_pool}-pooled sequence vectors."
        else:
            unit = pooled / pooled.norm(dim=1, keepdim=True).clamp_min(1e-12)
            mean_v = pooled.mean(dim=0)
            mean_u = mean_v / mean_v.norm().clamp_min(1e-12)
            vals = (unit @ mean_u).clamp(-1.0, 1.0)
            x_label, y_label = "cosine similarity to mean", "sequences"
            title = f"Cosine similarity to mean ({eff_pool}){suffix}"
            description = f"Cosine similarity of each {eff_pool}-pooled sequence vector to the corpus mean vector."
    else:  # sparsity
        if flat.ndim == 3:
            per_seq = []
            for i in range(flat.shape[0]):
                row = flat[i][~pmask[i]] if pmask is not None else flat[i]
                row = row[torch.isfinite(row)]
                per_seq.append(float((row.abs() < 1e-3).float().mean()) if row.numel() else 0.0)
            vals = torch.tensor(per_seq, dtype=torch.float32)
        elif flat.ndim == 2:
            vals = (flat.abs() < 1e-3).float().mean(dim=1)
        else:
            vals = (flat.abs() < 1e-3).float().mean().unsqueeze(0)
        x_label, y_label = "fraction near zero", "sequences"
        title = f"Near-zero sparsity{suffix}"
        description = "Fraction of near-zero entries (|x| < 1e-3) per sequence."

    vals = vals.reshape(-1)
    vals = vals[torch.isfinite(vals)]
    bins_i = max(1, int(bins or 40))
    id_list = list(ids) if ids is not None else []
    if vals.numel() == 0:
        return {
            "address": address, "ids": id_list, "bins": bins_i, "mode": eff_mode,
            "title": title, "x_label": x_label, "y_label": y_label, "description": description,
            "edges": [], "counts": [], "stats": {}, "empty": True,
        }
    lo, hi = float(vals.min()), float(vals.max())
    if hi <= lo:
        hi = lo + 1e-9
    counts = torch.histc(vals, bins=bins_i, min=lo, max=hi)
    edges = torch.linspace(lo, hi, bins_i + 1)
    stats = {
        "mean": float(vals.mean()),
        "std": float(vals.std()) if vals.numel() > 1 else 0.0,
        "min": float(vals.min()),
        "max": float(vals.max()),
        "median": float(vals.median()),
        "count": int(vals.numel()),
    }
    return {
        "address": address,
        "ids": id_list,
        "bins": bins_i,
        "mode": eff_mode,
        "title": title,
        "x_label": x_label,
        "y_label": y_label,
        "description": description,
        "edges": edges.tolist(),
        "counts": counts.tolist(),
        "stats": stats,
    }


def compute_geometry_stats(state: ReductionState) -> dict[str, Any]:
    X = state.vectors.detach().float()
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("geometry stats require a non-empty 2D vector matrix")
    n_samples, dim = int(X.shape[0]), int(X.shape[1])
    Xc = X - X.mean(dim=0, keepdim=True)
    denom = max(n_samples - 1, 1)

    if n_samples * dim <= ENV.SPECTRAL_MAX_ELEMENTS and min(n_samples, dim) <= 2048:
        s = torch.linalg.svdvals(Xc)
        eigvals = (s * s) / denom
    elif n_samples <= dim:
        gram = (Xc @ Xc.T) / denom
        eigvals = torch.linalg.eigvalsh(gram).flip(0)
    else:
        cov = (Xc.T @ Xc) / denom
        eigvals = torch.linalg.eigvalsh(cov).flip(0)
    eigvals = eigvals.clamp_min(0.0)

    total_var = float(eigvals.sum().item())
    sq_sum = float((eigvals * eigvals).sum().item())
    participation_ratio = (total_var * total_var / sq_sum) if sq_sum > 0.0 else 0.0
    ratios = (eigvals / total_var) if total_var > 0.0 else torch.zeros_like(eigvals)
    cum = torch.cumsum(ratios, dim=0)

    def _rank_for(threshold: float) -> int:
        if cum.numel() == 0:
            return 0
        hits = torch.nonzero(cum >= threshold, as_tuple=False)
        return int(hits[0].item()) + 1 if hits.numel() > 0 else int(cum.numel())

    groups: "OrderedDict[str, list[int]]" = OrderedDict()
    has_labels = any(lbl is not None for lbl in state.labels)
    for idx, lbl in enumerate(state.labels):
        key = ("(unlabelled)" if lbl is None else str(lbl)) if has_labels else "all"
        groups.setdefault(key, []).append(idx)

    label_names = sorted(groups.keys())
    centroids: list[torch.Tensor] = []
    label_stats: list[dict[str, Any]] = []
    for lbl in label_names:
        idxs = groups[lbl]
        sub = X[idxs]
        c = sub.mean(dim=0)
        dists = (sub - c).norm(dim=1)
        centroids.append(c)
        label_stats.append({
            "label": lbl,
            "count": len(idxs),
            "mean_radius": float(dists.mean().item()),
            "max_radius": float(dists.max().item()),
            "centroid_norm": float(c.norm().item()),
        })

    C = torch.stack(centroids)
    euclid = torch.cdist(C, C)
    Cu = C / C.norm(dim=1, keepdim=True).clamp_min(1e-12)
    cos_sim = (Cu @ Cu.T).clamp(-1.0, 1.0)
    cos_dist = (1.0 - cos_sim).clamp_min(0.0)

    cosine_matrix: dict[str, dict[str, float]] = {}
    euclidean_matrix: dict[str, dict[str, float]] = {}
    pairwise_rows: list[dict[str, Any]] = []
    for i, la in enumerate(label_names):
        cosine_matrix[la] = {lb: float(cos_sim[i, j].item()) for j, lb in enumerate(label_names)}
        euclidean_matrix[la] = {lb: float(euclid[i, j].item()) for j, lb in enumerate(label_names)}
        for j in range(i + 1, len(label_names)):
            pairwise_rows.append({
                "label_a": la,
                "label_b": label_names[j],
                "cosine_similarity": float(cos_sim[i, j].item()),
                "cosine_distance": float(cos_dist[i, j].item()),
                "euclidean_distance": float(euclid[i, j].item()),
            })

    return {
        "reduction_id": state.reduction_id,
        "n_samples": n_samples,
        "dim": dim,
        "participation_ratio": float(participation_ratio),
        "effective_dim": float(participation_ratio),
        "total_variance": total_var,
        "rank_50": _rank_for(0.50),
        "rank_90": _rank_for(0.90),
        "rank_95": _rank_for(0.95),
        "explained_variance_ratio": [float(v) for v in ratios[:64].tolist()],
        "cumulative_variance": [float(v) for v in cum[:64].tolist()],
        "labels": label_names,
        "label_stats": label_stats,
        "pairwise_rows": pairwise_rows,
        "cosine_matrix": cosine_matrix,
        "euclidean_matrix": euclidean_matrix,
    }


def _solve_ridge(X: torch.Tensor, y: torch.Tensor, reg: float) -> tuple[torch.Tensor, float]:
    n, d = X.shape
    mu = X.mean(dim=0)
    y_bar = float(y.mean().item())
    Xc = X - mu
    yc = y - y_bar
    lam = max(1e-6, float(reg))
    if d <= n:
        A = Xc.T @ Xc
        A.diagonal().add_(lam)
        w = torch.linalg.solve(A, Xc.T @ yc)
    else:
        K = Xc @ Xc.T
        K.diagonal().add_(lam)
        alpha = torch.linalg.solve(K, yc)
        w = Xc.T @ alpha
    b = y_bar - float((mu @ w).item())
    return w, b


def _fit_linear_probe_vectors(
    X: torch.Tensor,
    labels: Sequence[Any],
    pos_label: Any,
    neg_label: Any = None,
    *,
    reg: float = 1.0,
    with_direction: bool = False,
    reduction_id: Optional[str] = None,
    address: Optional[str] = None,
    save_vector_name: Optional[str] = None,
    vector_store: Any = None,
) -> dict[str, Any]:
    target_pos = str(pos_label)
    pos_idx = [i for i, lbl in enumerate(labels) if lbl is not None and str(lbl) == target_pos]
    if neg_label is not None and str(neg_label) != "":
        target_neg: Optional[str] = str(neg_label)
        neg_idx = [i for i, lbl in enumerate(labels) if lbl is not None and str(lbl) == target_neg]
    else:
        target_neg = None
        pos_set = set(pos_idx)
        neg_idx = [i for i in range(len(labels)) if i not in pos_set]

    if not pos_idx or not neg_idx:
        raise ValueError(
            f"linear probe needs positive and negative examples "
            f"(pos='{target_pos}': {len(pos_idx)}, neg='{target_neg or 'rest'}': {len(neg_idx)})"
        )

    X = X.detach().float()
    all_idx = pos_idx + neg_idx
    X_sub = X[all_idx]
    y_sub = torch.cat([
        torch.ones(len(pos_idx), dtype=torch.float32),
        -torch.ones(len(neg_idx), dtype=torch.float32),
    ])

    n_folds = min(5, len(pos_idx), len(neg_idx))
    fold_accuracies: list[float] = []
    tp = fp = tn = fn = 0
    if n_folds >= 2:
        correct = 0
        total = 0
        for fold in range(n_folds):
            val_pos = [pos_idx[i] for i in range(fold, len(pos_idx), n_folds)]
            tr_pos = [pos_idx[i] for i in range(len(pos_idx)) if i % n_folds != fold]
            val_neg = [neg_idx[i] for i in range(fold, len(neg_idx), n_folds)]
            tr_neg = [neg_idx[i] for i in range(len(neg_idx)) if i % n_folds != fold]
            X_tr = X[tr_pos + tr_neg]
            y_tr = torch.cat([torch.ones(len(tr_pos)), -torch.ones(len(tr_neg))])
            X_val = X[val_pos + val_neg]
            y_val = torch.cat([torch.ones(len(val_pos)), -torch.ones(len(val_neg))])
            w_f, b_f = _solve_ridge(X_tr, y_tr, reg)
            preds = torch.where((X_val @ w_f + b_f) >= 0.0, 1.0, -1.0)
            f_corr = int((preds == y_val).sum().item())
            f_tot = int(y_val.numel())
            fold_accuracies.append(f_corr / max(f_tot, 1))
            correct += f_corr
            total += f_tot
            tp += int(((preds == 1.0) & (y_val == 1.0)).sum().item())
            fp += int(((preds == 1.0) & (y_val == -1.0)).sum().item())
            tn += int(((preds == -1.0) & (y_val == -1.0)).sum().item())
            fn += int(((preds == -1.0) & (y_val == 1.0)).sum().item())
        cv_accuracy: Optional[float] = correct / max(total, 1)
        f_mean = sum(fold_accuracies) / len(fold_accuracies)
        cv_std: Optional[float] = float(
            (sum((a - f_mean) ** 2 for a in fold_accuracies) / len(fold_accuracies)) ** 0.5
        )
    else:
        cv_accuracy = None
        cv_std = None

    w, b = _solve_ridge(X_sub, y_sub, reg)
    train_preds = torch.where((X_sub @ w + b) >= 0.0, 1.0, -1.0)
    train_accuracy = float((train_preds == y_sub).float().mean().item())
    accuracy = float(cv_accuracy if cv_accuracy is not None else train_accuracy)
    if n_folds < 2:
        tp = int(((train_preds == 1.0) & (y_sub == 1.0)).sum().item())
        fp = int(((train_preds == 1.0) & (y_sub == -1.0)).sum().item())
        tn = int(((train_preds == -1.0) & (y_sub == -1.0)).sum().item())
        fn = int(((train_preds == -1.0) & (y_sub == 1.0)).sum().item())

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    w_unit = w / w.norm().clamp_min(1e-12)
    margin = float((X[pos_idx] @ w_unit).mean().item() - (X[neg_idx] @ w_unit).mean().item())
    if margin < 0:
        w_unit = -w_unit
        margin = -margin

    n_top = min(15, int(w_unit.numel()))
    top_idx = torch.topk(w_unit.abs(), k=n_top).indices.tolist()
    top_channels = [{"channel": int(c), "weight": float(w_unit[c].item())} for c in top_idx]

    saved_public = None
    if save_vector_name:
        from matformer import vectors as V
        if vector_store is None:
            raise ValueError("save_vector_name requires vector_store (path or {filename, backend?, databank?})")
        spec = {"filename": str(vector_store)} if isinstance(vector_store, (str, Path)) else dict(vector_store)
        spec["readonly"] = False
        physical = V.store(spec)
        saved = V.save(physical, V.VectorRecord(
            name=str(save_vector_name),
            vector=w_unit.tolist(),
            kind="probe",
            label=target_pos,
            address=address,
            description=f"linear probe: {target_pos} vs {target_neg or 'rest'} (acc={accuracy:.3f})",
            normalize=True,
            meta={
                "reduction_id": reduction_id,
                "address": address,
                "pos_label": target_pos,
                "neg_label": target_neg,
                "reg": float(reg),
                "accuracy": accuracy,
                "cv_std": cv_std,
                "f1": f1,
                "margin": margin,
                "n_pos": len(pos_idx),
                "n_neg": len(neg_idx),
            },
        ))
        saved_public = V.as_public(saved)

    out: dict[str, Any] = {
        "reduction_id": reduction_id,
        "address": address,
        "pos_label": target_pos,
        "neg_label": target_neg,
        "reg": float(reg),
        "accuracy": accuracy,
        "train_accuracy": train_accuracy,
        "cv_folds": int(n_folds if n_folds >= 2 else 0),
        "fold_accuracies": fold_accuracies,
        "cv_std": cv_std,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "margin": margin,
        "n_pos": len(pos_idx),
        "n_neg": len(neg_idx),
        "dim": int(w_unit.numel()),
        "top_channels": top_channels,
        "saved": saved_public,
    }
    if with_direction:
        out["direction"] = w_unit.tolist()
    return out


def fit_linear_probe(
    state: ReductionState,
    pos_label: Any,
    neg_label: Any = None,
    *,
    reg: float = 1.0,
    with_direction: bool = False,
    save_vector_name: Optional[str] = None,
    vector_store: Any = None,
) -> dict[str, Any]:
    """Fit a Ridge linear probe on the original high-D pooled vectors of a cached ReductionState."""
    return _fit_linear_probe_vectors(
        state.vectors,
        state.labels,
        pos_label,
        neg_label=neg_label,
        reg=reg,
        with_direction=with_direction,
        reduction_id=state.reduction_id,
        address=state.address,
        save_vector_name=save_vector_name,
        vector_store=vector_store,
    )


def fit_linear_probe_on_store(
    store: Any,
    address: Optional[str] = None,
    pos_label: Any = None,
    neg_label: Any = None,
    *,
    addresses: Any = None,
    reg: float = 1.0,
    pool: str = "mean",
    start: int = 0,
    limit: int = 256,
    ids: Optional[Sequence[Any]] = None,
    color_by: Optional[str] = None,
    text_filter: Optional[str] = None,
    label_filter: Any = None,
    with_direction: bool = False,
    save_vector_name: Optional[str] = None,
    vector_store: Any = None,
) -> dict[str, Any]:
    """Fit a Ridge linear probe directly on high-D pooled activations from one or multiple store addresses."""
    eff_pool = str(pool or "mean")
    avail = list(store.available_addresses() or [])
    target_spec = addresses if addresses is not None else address
    if target_spec is None:
        if not avail:
            raise RuntimeError("store has no addresses to probe")
        matched, is_multi = [avail[0]], False
    elif isinstance(target_spec, (list, tuple)):
        matched = sorted(resolve_addresses([str(p) for p in target_spec], avail), key=natural_sort_key)
        is_multi = True
    else:
        ps = str(target_spec)
        is_multi = any(c in ps for c in "*?[")
        matched = resolve_addresses([ps], avail) if is_multi else [ps]

    def _probe_one(addr: str, vec_name: Optional[str]) -> dict[str, Any]:
        rec_ids, vecs, metas, texts = extract_activation_records(
            store, addr, start=start, limit=limit, pool=eff_pool, ids=ids,
        )
        all_cols = _discover_columns(metas)
        eff_color = _pick_color_column(color_by, all_cols, "activation")
        _, f_vecs, f_metas, _ = filter_records(
            rec_ids, vecs, metas, texts,
            text_filter=text_filter, label_filter=label_filter, color_by=eff_color,
        )
        f_labels = [_label_value(m, eff_color) for m in f_metas]
        res = _fit_linear_probe_vectors(
            f_vecs,
            f_labels,
            pos_label,
            neg_label=neg_label,
            reg=reg,
            with_direction=with_direction,
            address=addr,
            save_vector_name=vec_name,
            vector_store=vector_store,
        )
        res["pooling"] = eff_pool
        res["label_column"] = eff_color
        return res

    if not is_multi:
        return _probe_one(matched[0], save_vector_name)
    results = [_probe_one(addr, f"{save_vector_name}__{addr}" if save_vector_name else None) for addr in matched]
    best = max(results, key=lambda r: r["accuracy"])
    return {
        "pos_label": str(pos_label),
        "neg_label": (str(neg_label) if neg_label not in (None, "") else None),
        "pooling": eff_pool,
        "reg": float(reg),
        "count": len(results),
        "best_address": best["address"],
        "best_accuracy": best["accuracy"],
        "results": results,
    }


def highd_neighbors(
    state: ReductionState,
    *,
    index: Optional[int] = None,
    item_id: Any = None,
    k: int = 10,
    metric: str = "cosine",
) -> dict[str, Any]:
    n = len(state.ids)
    if n < 2:
        raise ValueError("neighbors requires at least 2 points in the reduction")
    if index is not None:
        q_idx = int(index)
        if not (0 <= q_idx < n):
            raise IndexError(f"index {q_idx} out of range [0, {n})")
    elif item_id is not None:
        target = str(item_id)
        q_idx = next((i for i, iid in enumerate(state.ids) if str(iid) == target), -1)
        if q_idx < 0:
            raise KeyError(f"item_id '{item_id}' not found in reduction '{state.reduction_id}'")
    else:
        raise ValueError("neighbors requires either 'index' or 'item_id'")

    eff_metric = str(metric or "cosine").strip().lower()
    X = state.vectors.detach().float()
    q = X[q_idx]
    if eff_metric == "cosine":
        Xu = X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)
        qu = q / q.norm().clamp_min(1e-12)
        sims = (Xu @ qu).clamp(-1.0, 1.0)
        dists = (1.0 - sims).clamp_min(0.0)
    elif eff_metric == "euclidean":
        dists = (X - q).norm(dim=1)
        sims = 1.0 / (1.0 + dists)
    else:
        raise ValueError(f"unknown neighbors metric '{eff_metric}' (cosine, euclidean)")

    dists_masked = dists.clone()
    dists_masked[q_idx] = float("inf")
    k_eff = max(1, min(int(k or 10), n - 1))
    picked = torch.topk(dists_masked, k=k_eff, largest=False).indices.tolist()

    return {
        "reduction_id": state.reduction_id,
        "metric": eff_metric,
        "query": {
            "index": q_idx,
            "id": state.ids[q_idx],
            "label": state.labels[q_idx],
            "text": state.texts[q_idx],
        },
        "neighbors": [
            {
                "index": int(i),
                "id": state.ids[i],
                "label": state.labels[i],
                "text": state.texts[i],
                "similarity": float(sims[i].item()),
                "distance": float(dists[i].item()),
            }
            for i in picked
        ],
    }


def group_overlay(
    state: ReductionState,
    *,
    indices: Optional[Sequence[int]] = None,
    ids: Optional[Sequence[Any]] = None,
    scheme: str = "single",
    name: str = "selection",
) -> dict[str, Any]:
    n = len(state.ids)
    selected: list[int] = []
    seen: set[int] = set()
    if indices is not None:
        for raw_i in indices:
            i = int(raw_i)
            if not (0 <= i < n):
                raise IndexError(f"index {i} out of range [0, {n})")
            if i not in seen:
                seen.add(i)
                selected.append(i)
    if ids is not None:
        by_id = {str(iid): i for i, iid in enumerate(state.ids)}
        for raw_id in ids:
            i = by_id.get(str(raw_id))
            if i is not None and i not in seen:
                seen.add(i)
                selected.append(i)
    if not selected:
        raise ValueError("group_overlay matched 0 points")

    eff_scheme = str(scheme or "single").strip().lower()
    if eff_scheme not in ("single", "by_label"):
        raise ValueError(f"unknown group_overlay scheme '{eff_scheme}' (single, by_label)")

    def _series_for(grp_name: str, grp_idxs: list[int], color: str) -> dict[str, Any]:
        zs = [float(state.coords[i, 2]) for i in grp_idxs] if state.n_components == 3 else None
        return PlotSeries(
            name=grp_name,
            x=[float(state.coords[i, 0]) for i in grp_idxs],
            y=[float(state.coords[i, 1]) for i in grp_idxs],
            z=zs,
            kind="scatter",
            color=color,
            marker="s",
            size=8.0,
            ids=[state.ids[i] for i in grp_idxs],
            labels=[str(state.labels[i]) if state.labels[i] is not None else "" for i in grp_idxs],
            texts=[state.texts[i] for i in grp_idxs],
            meta=[state.metas[i] for i in grp_idxs],
        ).asdict()

    if eff_scheme == "single":
        overlays = [_series_for(name or "selection", selected, _HIGHLIGHT_PALETTE[0])]
    else:
        grouped: "OrderedDict[str, list[int]]" = OrderedDict()
        for i in selected:
            lbl = "(unlabelled)" if state.labels[i] is None else str(state.labels[i])
            grouped.setdefault(lbl, []).append(i)
        overlays = [
            _series_for(f"{name}:{lbl}" if name else lbl, idxs, _HIGHLIGHT_PALETTE[g_idx % len(_HIGHLIGHT_PALETTE)])
            for g_idx, (lbl, idxs) in enumerate(grouped.items())
        ]

    return {
        "reduction_id": state.reduction_id,
        "scheme": eff_scheme,
        "count": len(selected),
        "indices": selected,
        "ids": [state.ids[i] for i in selected],
        "overlays": overlays,
    }
