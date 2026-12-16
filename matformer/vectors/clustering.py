from __future__ import annotations

import csv
import io
import json
import os
import uuid
from abc import ABC, abstractmethod
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from matformer.matformer_registry import registry


class _CatalogCache:
    def __init__(self, maxsize: int = 64):
        self._maxsize = max(1, int(maxsize))
        self._data: "OrderedDict[str, ClusterCatalog]" = OrderedDict()

    def get(self, key: str, default: Any = None) -> Any:
        key = str(key)
        if key not in self._data:
            return default
        self._data.move_to_end(key)
        return self._data[key]

    def put(self, catalog: "ClusterCatalog") -> None:
        key = str(catalog.uuid)
        self._data[key] = catalog
        self._data.move_to_end(key)
        while len(self._data) > self._maxsize:
            self._data.popitem(last=False)

    def delete(self, key: str) -> bool:
        return self._data.pop(str(key), None) is not None

    def values(self) -> list["ClusterCatalog"]:
        return list(self._data.values())

    def clear(self) -> None:
        self._data.clear()


CLUSTER_CATALOGS = _CatalogCache(64)


@dataclass
class ClusterEntry:
    id: int
    label: str = ""
    source: str = "auto"
    member_indices: list[int] = field(default_factory=list)
    member_ids: list[Any] = field(default_factory=list)
    centroid_coords: Optional[list[float]] = None
    centroid_vector: Optional[list[float]] = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": int(self.id),
            "label": str(self.label or ""),
            "source": str(self.source or "auto"),
            "size": len(self.member_indices),
            "member_indices": [int(i) for i in self.member_indices],
            "member_ids": list(self.member_ids),
            "centroid_coords": (list(self.centroid_coords) if self.centroid_coords is not None else None),
            "centroid_vector": (list(self.centroid_vector) if self.centroid_vector is not None else None),
            "meta": dict(self.meta or {}),
        }

    def summary(self) -> dict[str, Any]:
        return {
            "id": int(self.id),
            "label": str(self.label or ""),
            "source": str(self.source or "auto"),
            "size": len(self.member_indices),
            "centroid_coords": (list(self.centroid_coords) if self.centroid_coords is not None else None),
            "meta": dict(self.meta or {}),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ClusterEntry":
        return cls(
            id=int(data["id"]),
            label=str(data.get("label") or ""),
            source=str(data.get("source") or "auto"),
            member_indices=[int(i) for i in (data.get("member_indices") or [])],
            member_ids=list(data.get("member_ids") or []),
            centroid_coords=(list(data["centroid_coords"]) if data.get("centroid_coords") is not None else None),
            centroid_vector=(list(data["centroid_vector"]) if data.get("centroid_vector") is not None else None),
            meta=dict(data.get("meta") or {}),
        )


@dataclass
class ClusterCatalog:
    uuid: str = field(default_factory=lambda: str(uuid.uuid4()))
    store_path: Optional[str] = None
    databank: str = ""
    address: Optional[str] = None
    reduction_id: Optional[str] = None
    method: str = ""
    n_components: int = 2
    pooling: str = ""
    algorithm: str = "kmeans"
    params: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    clusters: list[ClusterEntry] = field(default_factory=list)

    def next_cluster_id(self) -> int:
        return max((int(c.id) for c in self.clusters), default=-1) + 1

    def get_cluster(self, cluster_id: int) -> ClusterEntry:
        cid = int(cluster_id)
        for entry in self.clusters:
            if int(entry.id) == cid:
                return entry
        raise KeyError(f"cluster {cid} not found in catalog '{self.uuid}'")

    def set_label(self, cluster_id: int, label: str) -> ClusterEntry:
        entry = self.get_cluster(cluster_id)
        entry.label = str(label)
        return entry

    def delete_cluster(self, cluster_id: int) -> bool:
        cid = int(cluster_id)
        for idx, entry in enumerate(self.clusters):
            if int(entry.id) == cid:
                self.clusters.pop(idx)
                return True
        raise KeyError(f"cluster {cid} not found in catalog '{self.uuid}'")

    def add_manual_cluster(
        self,
        member_indices: Sequence[int],
        member_ids: Optional[Sequence[Any]] = None,
        *,
        label: str = "",
        coords: Optional[torch.Tensor] = None,
        vectors: Optional[torch.Tensor] = None,
        centroid_coords: Optional[Sequence[float]] = None,
        centroid_vector: Optional[Sequence[float]] = None,
        meta: Optional[dict[str, Any]] = None,
    ) -> ClusterEntry:
        raw_indices = [int(i) for i in (member_indices or [])]
        seen: set[int] = set()
        dedup_indices: list[int] = []
        dedup_ids: list[Any] = []
        for pos, idx in enumerate(raw_indices):
            if idx in seen:
                continue
            seen.add(idx)
            dedup_indices.append(idx)
            if member_ids is not None and pos < len(member_ids):
                dedup_ids.append(member_ids[pos])
        if not dedup_indices:
            raise ValueError("manual cluster requires at least one member index")
        if member_ids is None:
            dedup_ids = list(dedup_indices)
        elif len(dedup_ids) != len(dedup_indices):
            raise ValueError("member_ids length must match member_indices")

        c_coords: Optional[list[float]] = list(centroid_coords) if centroid_coords is not None else None
        if c_coords is None and coords is not None:
            t = torch.as_tensor(coords, dtype=torch.float32)
            idx_t = torch.tensor(dedup_indices, dtype=torch.long)
            c_coords = t[idx_t].mean(dim=0).tolist()

        c_vec: Optional[list[float]] = list(centroid_vector) if centroid_vector is not None else None
        if c_vec is None and vectors is not None:
            t = torch.as_tensor(vectors, dtype=torch.float32)
            idx_t = torch.tensor(dedup_indices, dtype=torch.long)
            c_vec = t[idx_t].mean(dim=0).tolist()

        entry = ClusterEntry(
            id=self.next_cluster_id(),
            label=str(label or ""),
            source="manual",
            member_indices=dedup_indices,
            member_ids=dedup_ids,
            centroid_coords=c_coords,
            centroid_vector=c_vec,
            meta=dict(meta or {}),
        )
        self.clusters.append(entry)
        return entry

    def to_dict(self, *, with_members: bool = True) -> dict[str, Any]:
        if not with_members:
            return {**self.summary(), "members_omitted": True}
        return {
            "uuid": str(self.uuid),
            "store_path": self.store_path,
            "databank": str(self.databank or ""),
            "address": self.address,
            "reduction_id": self.reduction_id,
            "method": str(self.method or ""),
            "n_components": int(self.n_components),
            "pooling": str(self.pooling or ""),
            "algorithm": str(self.algorithm or ""),
            "params": dict(self.params or {}),
            "created_at": str(self.created_at or ""),
            "clusters": [c.to_dict() for c in self.clusters],
        }

    def summary(self) -> dict[str, Any]:
        return {
            "uuid": str(self.uuid),
            "store_path": self.store_path,
            "databank": str(self.databank or ""),
            "address": self.address,
            "reduction_id": self.reduction_id,
            "method": str(self.method or ""),
            "n_components": int(self.n_components),
            "pooling": str(self.pooling or ""),
            "algorithm": str(self.algorithm or ""),
            "params": dict(self.params or {}),
            "created_at": str(self.created_at or ""),
            "cluster_count": len(self.clusters),
            "total_members": sum(len(c.member_indices) for c in self.clusters),
            "clusters": [c.summary() for c in self.clusters],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ClusterCatalog":
        return cls(
            uuid=str(data.get("uuid") or uuid.uuid4()),
            store_path=data.get("store_path"),
            databank=str(data.get("databank") or ""),
            address=data.get("address"),
            reduction_id=data.get("reduction_id"),
            method=str(data.get("method") or ""),
            n_components=int(data.get("n_components") or 2),
            pooling=str(data.get("pooling") or ""),
            algorithm=str(data.get("algorithm") or ""),
            params=dict(data.get("params") or {}),
            created_at=str(data.get("created_at") or datetime.now(timezone.utc).isoformat()),
            clusters=[ClusterEntry.from_dict(c) for c in (data.get("clusters") or [])],
        )


class BaseClusterer(ABC):
    algorithm: str = ""
    description: str = ""

    @classmethod
    def option_schema(cls) -> list[dict[str, Any]]:
        return []

    @abstractmethod
    def fit_predict(
        self,
        data: torch.Tensor,
        **params: Any,
    ) -> tuple[list[int], Optional[torch.Tensor], dict[str, Any]]:
        raise NotImplementedError


@registry.register("clusterer", "kmeans", "default", requires=["torch"])
class KMeansClusterer(BaseClusterer):
    algorithm = "kmeans"
    description = "K-Means clustering (Euclidean or spherical Cosine)"

    @classmethod
    def option_schema(cls) -> list[dict[str, Any]]:
        return [
            {"name": "n_clusters", "type": "int", "default": 5, "min": 1},
            {"name": "init", "type": "choice", "default": "k-means++", "choices": ["k-means++", "random"]},
            {"name": "n_init", "type": "int", "default": 10, "min": 1},
            {"name": "max_iter", "type": "int", "default": 300, "min": 1},
            {"name": "tol", "type": "float", "default": 1e-4, "min": 0.0},
            {"name": "random_state", "type": "int", "default": 42},
            {"name": "metric", "type": "choice", "default": "euclidean", "choices": ["euclidean", "cosine"]},
            {"name": "space", "type": "choice", "default": "coords", "choices": ["coords", "vectors"]},
        ]

    @staticmethod
    def _torch_kmeans(
        X: torch.Tensor,
        n_clusters: int,
        init: str,
        n_init: int,
        max_iter: int,
        tol: float,
        random_state: Optional[int],
    ) -> tuple[list[int], torch.Tensor, float, int]:
        n_samples = X.shape[0]
        gen = torch.Generator(device=X.device)
        if random_state is not None:
            gen.manual_seed(int(random_state))
        best_inertia = float("inf")
        best_labels: Optional[torch.Tensor] = None
        best_centers: Optional[torch.Tensor] = None
        best_iters = 0
        for _ in range(max(1, n_init)):
            if init == "k-means++":
                first = int(torch.randint(n_samples, (1,), generator=gen).item())
                centers = [X[first]]
                for _c in range(1, n_clusters):
                    cur = torch.stack(centers)
                    d2 = torch.cdist(X, cur).pow(2).min(dim=1).values
                    total = float(d2.sum().item())
                    if total <= 0.0:
                        pick = int(torch.randint(n_samples, (1,), generator=gen).item())
                    else:
                        probs = d2 / total
                        pick = int(torch.multinomial(probs, 1, generator=gen).item())
                    centers.append(X[pick])
                centroids = torch.stack(centers)
            else:
                perm = torch.randperm(n_samples, generator=gen)[:n_clusters]
                centroids = X[perm].clone()

            labels = torch.zeros(n_samples, dtype=torch.long)
            n_iter = 0
            for it in range(1, max_iter + 1):
                n_iter = it
                dists = torch.cdist(X, centroids)
                labels = dists.argmin(dim=1)
                new_centers = centroids.clone()
                for c in range(n_clusters):
                    mask = labels == c
                    if mask.any():
                        new_centers[c] = X[mask].mean(dim=0)
                    else:
                        far = dists.min(dim=1).values.argmax()
                        new_centers[c] = X[far]
                shift = float((new_centers - centroids).pow(2).sum().sqrt().item())
                centroids = new_centers
                if shift <= tol:
                    break
            inertia = float((X - centroids[labels]).pow(2).sum().item())
            if inertia < best_inertia:
                best_inertia = inertia
                best_labels = labels
                best_centers = centroids
                best_iters = n_iter
        assert best_labels is not None and best_centers is not None
        return best_labels.tolist(), best_centers, best_inertia, best_iters

    def fit_predict(
        self,
        data: torch.Tensor,
        *,
        n_clusters: int = 5,
        init: str = "k-means++",
        n_init: Any = 10,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: Optional[int] = 42,
        metric: str = "euclidean",
        space: str = "coords",
    ) -> tuple[list[int], Optional[torch.Tensor], dict[str, Any]]:
        X = torch.as_tensor(data, dtype=torch.float32)
        if X.ndim != 2 or X.shape[0] == 0:
            raise ValueError(f"kmeans expects non-empty 2D tensor, got shape {tuple(X.shape)}")
        k = int(n_clusters)
        if k < 1 or k > X.shape[0]:
            raise ValueError(f"n_clusters must be in [1, {X.shape[0]}], got {k}")
        eff_init = str(init or "k-means++")
        if eff_init not in ("k-means++", "random"):
            raise ValueError(f"unsupported kmeans init '{eff_init}' (k-means++, random)")
        eff_metric = str(metric or "euclidean").strip().lower()
        if eff_metric not in ("euclidean", "cosine"):
            raise ValueError(f"unsupported kmeans metric '{eff_metric}' (euclidean, cosine)")
        eff_space = str(space or "coords").strip().lower()
        if eff_space not in ("coords", "vectors"):
            raise ValueError(f"unsupported kmeans space '{eff_space}' (coords, vectors)")

        work = X / X.norm(dim=1, keepdim=True).clamp_min(1e-12) if eff_metric == "cosine" else X
        n_init_val: Any = "auto" if str(n_init).strip().lower() == "auto" else max(1, int(n_init))
        max_iter_val = max(1, int(max_iter))
        tol_val = max(0.0, float(tol))
        rs_val = None if random_state is None else int(random_state)

        try:
            from sklearn.cluster import KMeans as SKKMeans
            model = SKKMeans(
                n_clusters=k,
                init=eff_init,
                n_init=n_init_val,
                max_iter=max_iter_val,
                tol=tol_val,
                random_state=rs_val,
            )
            raw_labels = model.fit_predict(work.detach().cpu().numpy())
            centers = torch.as_tensor(model.cluster_centers_, dtype=torch.float32)
            labels = [int(v) for v in raw_labels.tolist()]
            inertia = float(model.inertia_)
            n_iter = int(model.n_iter_)
        except ImportError:
            n_init_int = 10 if n_init_val == "auto" else int(n_init_val)
            labels, centers, inertia, n_iter = self._torch_kmeans(
                work.detach().cpu(), k, eff_init, n_init_int, max_iter_val, tol_val, rs_val,
            )

        if eff_metric == "cosine":
            centers = centers / centers.norm(dim=1, keepdim=True).clamp_min(1e-12)

        meta = {
            "n_clusters": k,
            "init": eff_init,
            "n_init": n_init_val,
            "max_iter": max_iter_val,
            "tol": tol_val,
            "random_state": rs_val,
            "metric": eff_metric,
            "space": eff_space,
            "inertia": inertia,
            "n_iter": n_iter,
        }
        return labels, centers, meta


def _registered_clusterer_variants() -> dict[str, Any]:
    cat = registry.registry.get("clusterer")
    if cat is not None and getattr(cat, "variants", None):
        return dict(cat.variants)
    return {}


def list_clusterers() -> list[dict[str, Any]]:
    variants = _registered_clusterer_variants()
    out: list[dict[str, Any]] = []
    for name in sorted(variants):
        try:
            inst = registry.create("clusterer", name)
            cls = type(inst)
        except Exception:
            continue
        out.append({
            "algorithm": name,
            "class": cls.__name__,
            "description": getattr(cls, "description", ""),
            "options": cls.option_schema() if hasattr(cls, "option_schema") else [],
        })
    if not out:
        out.append({
            "algorithm": KMeansClusterer.algorithm,
            "class": KMeansClusterer.__name__,
            "description": KMeansClusterer.description,
            "options": KMeansClusterer.option_schema(),
        })
    return out


def get_clusterer(algorithm: str = "kmeans") -> BaseClusterer:
    algo = str(algorithm or "kmeans").strip().lower()
    variants = _registered_clusterer_variants()
    if algo in variants:
        return registry.create("clusterer", algo)
    if algo == "kmeans":
        return KMeansClusterer()
    avail = sorted(set(variants) | {"kmeans"})
    raise ValueError(f"unknown clusterer '{algo}' (available: {avail})")


def cluster_reduction(
    state: Any,
    algorithm: str = "kmeans",
    params: Optional[dict[str, Any]] = None,
) -> ClusterCatalog:
    algo = str(algorithm or "kmeans").strip().lower()
    eff_params = dict(params or {})
    space = str(eff_params.get("space") or "coords").strip().lower()
    if space not in ("coords", "vectors"):
        raise ValueError(f"unsupported clustering space '{space}' (coords, vectors)")
    data = state.coords if space == "coords" else state.vectors
    clusterer = get_clusterer(algo)
    assignments, _centers, run_meta = clusterer.fit_predict(data, **eff_params)
    if len(assignments) != len(state.ids):
        raise RuntimeError(f"clusterer '{algo}' returned {len(assignments)} assignments for {len(state.ids)} items")

    by_cluster: dict[int, list[int]] = {}
    for idx, cid in enumerate(assignments):
        by_cluster.setdefault(int(cid), []).append(idx)

    entries: list[ClusterEntry] = []
    for prog_id, raw_cid in enumerate(sorted(by_cluster)):
        idxs = by_cluster[raw_cid]
        idx_t = torch.tensor(idxs, dtype=torch.long)
        label_counts = Counter(
            str(state.labels[i]) for i in idxs if i < len(state.labels) and state.labels[i] is not None
        )
        entry_meta: dict[str, Any] = {"raw_cluster_id": raw_cid}
        if label_counts:
            entry_meta["label_counts"] = dict(label_counts.most_common(10))
        entries.append(ClusterEntry(
            id=prog_id,
            label="",
            source="auto",
            member_indices=idxs,
            member_ids=[state.ids[i] for i in idxs],
            centroid_coords=state.coords[idx_t].mean(dim=0).tolist(),
            centroid_vector=state.vectors[idx_t].mean(dim=0).tolist(),
            meta=entry_meta,
        ))

    state_params = getattr(state, "params", None) or {}
    pooling = str(state_params.get("pooling") or state_params.get("pool") or "")
    catalog = ClusterCatalog(
        store_path=getattr(state, "store_path", None),
        databank=str(getattr(state, "databank", "") or ""),
        address=getattr(state, "address", None),
        reduction_id=getattr(state, "reduction_id", None),
        method=str(getattr(state, "method", "") or ""),
        n_components=int(getattr(state, "n_components", 2) or 2),
        pooling=pooling,
        algorithm=algo,
        params={**eff_params, **run_meta},
        clusters=entries,
    )
    CLUSTER_CATALOGS.put(catalog)
    return catalog


def _lookup(mapping: Optional[dict], key: Any, default: Any = None) -> Any:
    if not mapping:
        return default
    if key in mapping:
        return mapping[key]
    skey = str(key)
    if skey in mapping:
        return mapping[skey]
    return default


def export_clusters(
    catalog: ClusterCatalog,
    texts_by_id: Optional[dict[Any, str]] = None,
    labels_by_id: Optional[dict[Any, Any]] = None,
    *,
    max_examples: Optional[int] = 10,
    fmt: str = "json",
    path: Optional[str | Path] = None,
) -> dict[str, Any]:
    out_fmt = str(fmt or "json").strip().lower()
    if out_fmt not in ("json", "jsonl", "csv"):
        raise ValueError(f"unsupported cluster export format '{out_fmt}' (json, jsonl, csv)")

    cap = None if (max_examples is None or int(max_examples) <= 0) else int(max_examples)
    exported_clusters: list[dict[str, Any]] = []
    for entry in catalog.clusters:
        mids = entry.member_ids if cap is None else entry.member_ids[:cap]
        examples = [
            {
                "id": mid,
                "text": str(_lookup(texts_by_id, mid, "") or ""),
                "original_label": _lookup(labels_by_id, mid, None),
            }
            for mid in mids
        ]
        exported_clusters.append({
            "id": int(entry.id),
            "label": str(entry.label or ""),
            "source": str(entry.source or "auto"),
            "size": len(entry.member_indices),
            "meta": dict(entry.meta or {}),
            "examples": examples,
        })

    if out_fmt == "json":
        payload = {
            "catalog_uuid": catalog.uuid,
            "store_path": catalog.store_path,
            "databank": catalog.databank,
            "address": catalog.address,
            "reduction_id": catalog.reduction_id,
            "method": catalog.method,
            "n_components": catalog.n_components,
            "pooling": catalog.pooling,
            "algorithm": catalog.algorithm,
            "clusters": exported_clusters,
        }
        text = json.dumps(payload, indent=2, ensure_ascii=False, default=str)
    elif out_fmt == "jsonl":
        lines = [
            json.dumps({"catalog_uuid": catalog.uuid, **row}, ensure_ascii=False, default=str)
            for row in exported_clusters
        ]
        text = "\n".join(lines) + ("\n" if lines else "")
    else:
        buf = io.StringIO()
        cols = ["catalog_uuid", "id", "label", "source", "size", "meta", "examples"]
        writer = csv.DictWriter(buf, fieldnames=cols)
        writer.writeheader()
        for row in exported_clusters:
            writer.writerow({
                "catalog_uuid": catalog.uuid,
                "id": row["id"],
                "label": row["label"],
                "source": row["source"],
                "size": row["size"],
                "meta": json.dumps(row["meta"], ensure_ascii=False, default=str),
                "examples": json.dumps(row["examples"], ensure_ascii=False, default=str),
            })
        text = buf.getvalue()

    written_path: Optional[str] = None
    if path is not None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        written_path = str(target)

    return {
        "catalog_uuid": catalog.uuid,
        "format": out_fmt,
        "count": len(exported_clusters),
        "path": written_path,
        "text": text,
    }


def _parse_cluster_import(payload_or_path: Any, fmt: Optional[str] = None) -> tuple[Optional[str], list[dict[str, Any]]]:
    if isinstance(payload_or_path, dict):
        src_uuid = payload_or_path.get("catalog_uuid") or payload_or_path.get("uuid")
        rows = list(payload_or_path.get("clusters") or [])
        return (str(src_uuid) if src_uuid else None), rows
    if isinstance(payload_or_path, list):
        src_uuid = next((r.get("catalog_uuid") for r in payload_or_path if isinstance(r, dict) and r.get("catalog_uuid")), None)
        return (str(src_uuid) if src_uuid else None), [dict(r) for r in payload_or_path if isinstance(r, dict)]

    inferred_fmt = str(fmt or "").strip().lower()
    raw_text: str
    if isinstance(payload_or_path, Path):
        if not payload_or_path.is_file():
            raise FileNotFoundError(str(payload_or_path))
        if not inferred_fmt:
            inferred_fmt = payload_or_path.suffix.lstrip(".").lower()
        raw_text = payload_or_path.read_text(encoding="utf-8")
    elif isinstance(payload_or_path, str):
        stripped = payload_or_path.strip()
        cand = Path(stripped) if ("\n" not in stripped and len(stripped) < 4096) else None
        if cand is not None and cand.is_file():
            if not inferred_fmt:
                inferred_fmt = cand.suffix.lstrip(".").lower()
            raw_text = cand.read_text(encoding="utf-8")
        else:
            raw_text = payload_or_path
    else:
        raise TypeError(f"unsupported import payload type: {type(payload_or_path).__name__}")

    text = raw_text.strip()
    if not text:
        raise ValueError("cluster label import payload is empty")

    if not inferred_fmt:
        if text.startswith("{") or text.startswith("["):
            inferred_fmt = "json"
        else:
            inferred_fmt = "csv"

    if inferred_fmt == "json":
        try:
            parsed = json.loads(text)
            return _parse_cluster_import(parsed)
        except json.JSONDecodeError:
            inferred_fmt = "jsonl"

    if inferred_fmt == "jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        src_uuid = next((r.get("catalog_uuid") for r in rows if isinstance(r, dict) and r.get("catalog_uuid")), None)
        return (str(src_uuid) if src_uuid else None), rows

    if inferred_fmt == "csv":
        reader = csv.DictReader(io.StringIO(raw_text))
        rows = [dict(r) for r in reader]
        src_uuid = next((r.get("catalog_uuid") for r in rows if r.get("catalog_uuid")), None)
        return (str(src_uuid) if src_uuid else None), rows

    raise ValueError(f"unsupported cluster import format '{inferred_fmt}' (json, jsonl, csv)")


def import_cluster_labels(
    catalog: ClusterCatalog,
    payload_or_path: Any,
    *,
    fmt: Optional[str] = None,
    strict_uuid: bool = False,
) -> dict[str, Any]:
    source_uuid, rows = _parse_cluster_import(payload_or_path, fmt=fmt)
    warnings: list[str] = []
    uuid_mismatch = False
    if source_uuid is not None and str(source_uuid) != str(catalog.uuid):
        msg = f"cluster catalog UUID mismatch: target '{catalog.uuid}' vs imported '{source_uuid}'"
        if strict_uuid:
            raise ValueError(msg)
        uuid_mismatch = True
        warnings.append(msg)

    by_id = {int(c.id): c for c in catalog.clusters}
    updated_ids: list[int] = []
    unmatched_ids: list[Any] = []
    for row in rows:
        raw_id = row.get("id", row.get("cluster_id"))
        if raw_id is None or str(raw_id).strip() == "":
            continue
        try:
            cid = int(raw_id)
        except (TypeError, ValueError):
            unmatched_ids.append(raw_id)
            continue
        entry = by_id.get(cid)
        if entry is None:
            unmatched_ids.append(cid)
            continue
        if "label" in row and row["label"] is not None:
            entry.label = str(row["label"])
        raw_meta = row.get("meta")
        if isinstance(raw_meta, str) and raw_meta.strip():
            try:
                raw_meta = json.loads(raw_meta)
            except json.JSONDecodeError:
                raw_meta = None
        if isinstance(raw_meta, dict) and raw_meta:
            entry.meta.update(raw_meta)
        updated_ids.append(cid)

    CLUSTER_CATALOGS.put(catalog)
    return {
        "catalog_uuid": catalog.uuid,
        "source_uuid": source_uuid,
        "uuid_mismatch": uuid_mismatch,
        "warnings": warnings,
        "updated": len(updated_ids),
        "updated_ids": updated_ids,
        "unmatched_ids": unmatched_ids,
        "catalog": catalog.to_dict(),
    }


# ── Cache-through catalog persistence & member metadata ────────────────────────────────────────

def load_catalog(catalog_uuid: str, *, store: Any = None) -> ClusterCatalog:
    """Fetch a ClusterCatalog from the in-memory LRU cache or load it from `store`."""
    cached = CLUSTER_CATALOGS.get(str(catalog_uuid))
    if cached is not None:
        return cached
    if store is not None:
        cat = ClusterCatalog.from_dict(store.load_cluster_catalog(str(catalog_uuid)))
        CLUSTER_CATALOGS.put(cat)
        return cat
    raise KeyError(f"cluster catalog '{catalog_uuid}' not found")


def save_catalog(
    catalog: ClusterCatalog,
    *,
    store: Any = None,
    persist: bool = True,
    ignore_os_err: bool = False,
) -> bool:
    """Update the in-memory cache and optionally persist `catalog` into `store`."""
    CLUSTER_CATALOGS.put(catalog)
    if not persist or store is None:
        return False
    try:
        store.save_cluster_catalog(catalog)
        return True
    except (PermissionError, OSError):
        if not ignore_os_err:
            raise
    return False


def list_catalogs(
    *,
    store: Any = None,
    store_path_filter: Optional[str] = None,
    databank: Optional[str] = None,
    address: Optional[str] = None,
    reduction_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """List cluster catalog summaries merged across `store` and the in-memory cache."""
    by_uuid: dict[str, dict[str, Any]] = {}
    if store is not None:
        for item in store.list_cluster_catalogs(databank=databank, address=address):
            if reduction_id is None or item.get("reduction_id") == reduction_id:
                by_uuid[str(item["uuid"])] = item
    abs_filter = os.path.abspath(store_path_filter) if store_path_filter else None
    for cat in CLUSTER_CATALOGS.values():
        if abs_filter and cat.store_path and os.path.abspath(cat.store_path) != abs_filter:
            continue
        if databank is not None and str(cat.databank or "") != str(databank):
            continue
        if address is not None and cat.address != address:
            continue
        if reduction_id is not None and cat.reduction_id != reduction_id:
            continue
        by_uuid[str(cat.uuid)] = cat.summary()
    return sorted(by_uuid.values(), key=lambda x: x.get("created_at", ""), reverse=True)


def delete_catalog(
    catalog_uuid: str,
    *,
    store: Any = None,
    cluster_id: Optional[int] = None,
) -> dict[str, Any]:
    """Delete one cluster from a catalog, or delete the entire catalog from cache and `store`."""
    cid_str = str(catalog_uuid)
    if cluster_id is None:
        removed_mem = CLUSTER_CATALOGS.delete(cid_str)
        removed_store = False
        if store is not None:
            try:
                store.delete_cluster_catalog(cid_str)
                removed_store = True
            except KeyError:
                removed_store = False
        if not (removed_mem or removed_store):
            raise KeyError(f"cluster catalog '{catalog_uuid}' not found")
        return {"deleted_catalog": cid_str}
    cat = load_catalog(cid_str, store=store)
    cat.delete_cluster(int(cluster_id))
    save_catalog(cat, store=store)
    return {"deleted_cluster": int(cluster_id), "uuid": cat.uuid, "catalog": cat.to_dict()}


def register_manual_cluster(
    state: Any,
    *,
    member_indices: Optional[Sequence[int]] = None,
    member_ids: Optional[Sequence[Any]] = None,
    label: str = "",
    catalog_uuid: Optional[str] = None,
    store: Any = None,
    persist: bool = True,
) -> tuple[ClusterCatalog, ClusterEntry, bool]:
    """Validate selection against `state`, add a manual cluster to a catalog, and optionally persist."""
    if member_indices is not None:
        idxs = [int(i) for i in member_indices]
    elif member_ids is not None:
        want = {str(x) for x in member_ids}
        idxs = [i for i, sid in enumerate(state.ids) if str(sid) in want]
    else:
        idxs = []
    if not idxs:
        raise ValueError("cluster_register needs at least one member index or id")
    n_pts = len(state.ids)
    bad = [i for i in idxs if i < 0 or i >= n_pts]
    if bad:
        raise IndexError(f"member_indices out of range [0, {n_pts}): {bad[:5]}")

    if catalog_uuid:
        catalog = load_catalog(catalog_uuid, store=store)
    else:
        sp = getattr(state, "params", None) or {}
        catalog = ClusterCatalog(
            store_path=state.store_path, databank=state.databank, address=state.address,
            reduction_id=state.reduction_id, method=state.method, n_components=state.n_components,
            pooling=str(sp.get("pooling") or sp.get("pool") or ""), algorithm="manual",
        )
    entry = catalog.add_manual_cluster(
        idxs, member_ids=[state.ids[i] for i in idxs], label=label,
        coords=state.coords, vectors=state.vectors,
    )
    saved = save_catalog(catalog, store=store, persist=persist)
    return catalog, entry, saved


def resolve_member_metadata(
    catalog: ClusterCatalog,
    *,
    store: Any = None,
) -> tuple[dict[Any, str], dict[Any, Any]]:
    """Resolve `(texts_by_id, labels_by_id)` for catalog members via cached reduction or `store`."""
    from matformer.vectors import analysis as A

    texts_by_id: dict[Any, str] = {}
    labels_by_id: dict[Any, Any] = {}
    state = A.REDUCTIONS_BY_ID.get(str(catalog.reduction_id)) if catalog.reduction_id else None
    if state is not None:
        for mid, txt, lbl in zip(state.ids, state.texts, state.labels):
            texts_by_id[mid], labels_by_id[mid] = txt, lbl
    elif store is not None and catalog.databank:
        for entry in catalog.clusters:
            for mid in entry.member_ids:
                if isinstance(mid, int):
                    try:
                        row = store.get_row(catalog.databank, mid, include_tensors=False)
                        texts_by_id[mid] = row["text"]
                        labels_by_id[mid] = row["label"]
                    except KeyError:
                        pass
    return texts_by_id, labels_by_id
