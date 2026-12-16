# matformer/vectors.py
"""Vectors as first-class objects: directions, embeddings, prototypes and probes.

The physical storage is the activation store the framework already has (LMDB or DuckDB, one
databank per collection, metadata per sequence), so a vector inherits its format, its portability
and its ability to hold millions of rows without a second database. What this module adds is the
*meaning*: every vector has a name, a kind, an optional label, the position it belongs to, the
metric it should be compared with, and free metadata (model, source, description, tags).

Two uses are indistinguishable to the store and only differ in what reads them:

* a steering direction (`kind="steering"`) is mounted on a socket by the steering plugin;
* an embedding or a prototype (`kind="embedding"`, `"prototype"`) is compared with a new vector
  to label a document, an activation or a prompt.

Nothing here is server-specific: the server RPC and the plugins both call this module, so a
script and the GUI save, find and compare the same records."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

import torch

_COLLECTIONS = ("steering", "embeddings", "prototypes", "probes", "vectors")
_KIND_FIELDS = ("name", "kind", "label", "address", "alpha", "description", "tags",
                "metric", "model", "source", "pool", "pooling", "normalize", "meta")
_CACHE = {}


@dataclass
class VectorRecord:
    name: str
    vector: Any
    kind: str = "vector"
    label: Optional[str] = None
    address: Optional[str] = None       # socket / layer / position this vector belongs to
    alpha: float = 1.0
    description: str = ""
    tags: list = field(default_factory=list)
    metric: str = "cosine"              # cosine | dot | l2
    model: Optional[str] = None
    source: Optional[str] = None
    pool: Optional[str] = None          # mean | last, for embeddings
    pooling: str = ""
    normalize: bool = False
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.pooling and self.pool:
            self.pooling = str(self.pool)
        elif self.pooling and not self.pool:
            self.pool = str(self.pooling)


def normalize_kind(kind: str) -> str:
    kind = str(kind or "vector").strip().lower()
    return kind or "vector"


def evict_store(physical) -> None:
    """Remove a store handle (or any already-closed handle) from the process cache."""
    dead = [k for k, v in list(_CACHE.items()) if v is physical or getattr(v, "_closed", False)]
    for k in dead:
        _CACHE.pop(k, None)


def close_store(physical) -> None:
    """Close a store handle and evict it from the process cache (idempotent)."""
    if physical is None:
        return
    evict_store(physical)
    try:
        physical.close()
    except Exception:
        pass


def _expand_store_path(filename) -> str:
    from matformer.utils import matformer_assets
    return os.path.abspath(os.path.expanduser(matformer_assets.expand(str(filename))))


def list_databanks(filename: str, backend: str = "lmdb") -> list[str]:
    """Return all databanks present in an activation/vector store file."""
    if not filename:
        raise ValueError("list_databanks needs a filename")
    abspath = _expand_store_path(filename)
    backend = str(backend or "lmdb").lower()
    for (cached_path, cached_backend, _db, _ro), handle in list(_CACHE.items()):
        if getattr(handle, "_closed", False):
            _CACHE.pop((cached_path, cached_backend, _db, _ro), None)
            continue
        if cached_path == abspath and cached_backend == backend:
            return list(handle.list_databank())
    if not os.path.exists(abspath):
        raise FileNotFoundError(abspath)
    from matformer.plugins.plugin_modules.save_activations import list_store_databanks
    return list_store_databanks(abspath, backend=backend)


def store(
    spec,
    *,
    backend: Optional[str] = None,
    databank: Optional[str] = None,
    readonly: Optional[bool] = None,
    auto_databank: bool = False,
    prefer_activations: bool = True,
    must_exist: bool = False,
    strict_bank: bool = False,
):
    """Canonical opener & process cache for activation/vector stores.

    Accepts a path, a `{filename, backend, databank, readonly}` spec dict, or an already-open
    store handle (upgrading a read-only handle to writable when `readonly=False`)."""
    from matformer.matformer_registry import registry

    if hasattr(spec, "available_addresses") and hasattr(spec, "databank"):
        if readonly is False and getattr(spec, "readonly", False):
            spath = getattr(getattr(spec, "config", None), "filename", None) or getattr(spec, "filename", None)
            if not spath:
                raise PermissionError("activation store is open read-only")
            be = str(backend or (spec._backend_name() if hasattr(spec, "_backend_name") else (
                "duckdb" if "duckdb" in type(spec).__name__.lower() else "lmdb"))).lower()
            return store({"filename": spath, "backend": be,
                          "databank": databank or spec.databank or "default", "readonly": False})
        return spec

    raw = {"filename": str(spec)} if isinstance(spec, (str, os.PathLike)) else dict(spec or {})
    filename = raw.get("filename") or raw.get("path")
    if not filename:
        raise ValueError("a vector store needs a filename")
    abspath = _expand_store_path(filename)
    eff_readonly = bool(raw.get("readonly", False) if readonly is None else readonly)
    if must_exist and not os.path.exists(abspath):
        raise FileNotFoundError(abspath)
    be_in = backend or raw.get("backend")
    eff_backend = str(be_in or ("duckdb" if abspath.lower().endswith(".duckdb") else "lmdb")).lower()
    eff_bank = databank if databank is not None else raw.get("databank")
    if auto_databank or strict_bank:
        if strict_bank or not eff_bank or eff_bank == "default":
            avail = list_databanks(abspath, backend=eff_backend) if (os.path.exists(abspath) or eff_readonly) else []
            if strict_bank and eff_bank and avail and eff_bank not in avail:
                raise ValueError(f"Databank '{eff_bank}' not found in '{abspath}'. Available: {avail}")
            if not eff_bank or (eff_bank == "default" and avail and "default" not in avail):
                eff_bank = "activations" if (prefer_activations and "activations" in avail) else (avail[0] if avail else "default")
    else:
        eff_bank = eff_bank or "vectors"

    if not eff_readonly:
        parent = os.path.dirname(abspath)
        if parent:
            os.makedirs(parent, exist_ok=True)
    for k, v in list(_CACHE.items()):
        if getattr(v, "_closed", False):
            _CACHE.pop(k, None)
    key = (abspath, eff_backend, eff_bank, eff_readonly)
    if key in _CACHE:
        return _CACHE[key]
    # LMDB forbids opening the same environment twice in one process.
    # A writable handle satisfies readonly readers; upgrading readonly -> writable closes the old handle.
    if eff_readonly and (abspath, eff_backend, eff_bank, False) in _CACHE:
        return _CACHE[(abspath, eff_backend, eff_bank, False)]
    if not eff_readonly and (abspath, eff_backend, eff_bank, True) in _CACHE:
        old = _CACHE.pop((abspath, eff_backend, eff_bank, True))
        try:
            old.close()
        except Exception:
            pass
    kind = f"activation_store_{eff_backend}"
    cls = registry.get_definition("plugin", kind)
    if cls is None:
        raise ValueError(f"backend '{eff_backend}' has no activation store")
    cfg = cls.from_dict({"filename": abspath, "databank": eff_bank,
                         "readonly": eff_readonly, "preload": True})
    opened = registry.create("plugin", kind, config=cfg, model_config=None, cache=None)
    _CACHE[key] = opened
    return opened


def _physical(meta):
    """The address a record is stored under physically. New records use one; older ones used the
    semantic address itself, so both are readable."""
    return meta.get("_address") or meta.get("address") or "vector"


def _records(physical, drop_deleted=True):
    """Latest record per (kind, name), plus its id. A later save of the same name wins."""
    ids = list(range(len(physical)))
    metas = physical.metadata(ids) if ids else []
    found = {}
    for sid, meta in zip(ids, metas):
        if not isinstance(meta, dict) or not meta.get("name"):
            continue
        found[(meta.get("kind", "vector"), meta["name"])] = dict(meta, id=sid)
    rows = list(found.values())
    if drop_deleted:
        rows = [r for r in rows if not r.get("deleted")]
    return sorted(rows, key=lambda r: (r.get("kind", ""), r["name"]))


def find(physical, name, kind=None):
    for record in _records(physical):
        if record["name"] == name and (kind is None or record.get("kind") == kind):
            return record
    return None


def vector_of(physical, record) -> torch.Tensor:
    batch = physical.fetch(_physical(record), [record["id"]])
    tensor = batch.tensor if hasattr(batch, "tensor") else batch
    return tensor.detach().float().flatten()


def save(physical, record: VectorRecord) -> dict:
    """Store one vector as a new sequence; the previous record with the same name stays readable
    as history but is no longer the current one."""
    if not record.name:
        raise ValueError("a vector needs a name")
    tensor = torch.as_tensor(record.vector, dtype=torch.float32).flatten()
    if tensor.numel() == 0:
        raise ValueError("the vector is empty")
    norm = float(tensor.norm())
    if record.normalize or record.metric == "cosine" and record.kind in ("embedding", "prototype"):
        tensor = tensor / max(norm, 1e-12)
    eff_pooling = str(record.pooling or record.pool or "")
    meta = {
        "schema": 1, "name": record.name, "kind": normalize_kind(record.kind),
        "label": record.label, "address": record.address, "alpha": float(record.alpha),
        "description": record.description, "tags": list(record.tags or []),
        "metric": record.metric, "model": record.model, "source": record.source,
        "pool": record.pool or (eff_pooling or None), "pooling": eff_pooling,
        "dim": int(tensor.numel()), "norm": norm,
        "normalized": bool(record.normalize or
                           (record.metric == "cosine" and record.kind in ("embedding", "prototype"))),
        "created": time.time(), "meta": record.meta or {}, "_address": "vector",
    }
    sid = int(physical.next_id)
    physical._write([(sid, json.dumps(meta))], [physical._encode(sid, "vector", tensor)])
    physical.next_id = sid + 1
    physical.flush()
    return dict(meta, id=sid)


def delete(physical, name, kind=None) -> bool:
    """Hide a record: a tombstone keeps the history (the store is append-only) but `list` and
    `get` stop returning it."""
    record = find(physical, name, kind)
    if record is None:
        return False
    meta = {**record, "deleted": True, "deleted_at": time.time(), "_address": _physical(record),
            "id": None}
    meta.pop("id", None)
    sid = int(physical.next_id)
    tensor = vector_of(physical, record)
    physical._write([(sid, json.dumps(meta))], [physical._encode(sid, "vector", tensor)])
    physical.next_id = sid + 1
    physical.flush()
    return True


def list_records(physical, kind=None, label=None, tag=None, address=None) -> list:
    rows = _records(physical)
    if kind:
        rows = [r for r in rows if r.get("kind") == normalize_kind(kind)]
    if label is not None:
        rows = [r for r in rows if r.get("label") == label]
    if tag:
        rows = [r for r in rows if tag in (r.get("tags") or [])]
    if address:
        rows = [r for r in rows if r.get("address") == address]
    return rows


def _matrix(physical, rows):
    return torch.stack([vector_of(physical, row) for row in rows]) if rows else torch.empty(0)


def _score_matrix(vectors, query, metric):
    query = torch.as_tensor(query, dtype=torch.float32).flatten()
    if metric == "cosine":
        a = vectors / vectors.norm(dim=1, keepdim=True).clamp_min(1e-12)
        q = query / query.norm().clamp_min(1e-12)
        return a @ q
    if metric == "dot":
        return vectors @ query
    if metric == "l2":
        return -(vectors - query).norm(dim=1)
    raise ValueError(f"unknown metric '{metric}' (cosine, dot, l2)")


def nearest(physical, query, k=5, kind=None, label=None, metric="cosine") -> list:
    rows = list_records(physical, kind=kind, label=label)
    if not rows:
        return []
    vectors = _matrix(physical, rows)
    if vectors.shape[1] != torch.as_tensor(query).flatten().numel():
        raise ValueError(f"dimension mismatch: store {vectors.shape[1]}, query "
                         f"{torch.as_tensor(query).flatten().numel()}")
    scores = _score_matrix(vectors, query, metric)
    order = torch.argsort(scores, descending=True)[:max(1, int(k))]
    return [{**{key: rows[i].get(key) for key in ("name", "kind", "label", "address",
                                                  "description", "tags", "id")},
             "score": float(scores[i])} for i in order.tolist()]


def classify(physical, query, k=5, kind=None, label=None, metric="cosine") -> dict:
    """Label a vector by its neighbours: the top-k vote, weighted by similarity, plus the best
    per-label score. The same call labels a document embedding, an activation or a prompt."""
    neighbours = nearest(physical, query, k=k, kind=kind, label=label, metric=metric)
    votes, best = {}, {}
    for one in neighbours:
        name = one.get("label")
        if name is None:
            continue
        weight = max(one["score"], 0.0) if metric != "l2" else 1.0 / (1.0 + abs(one["score"]))
        votes[name] = votes.get(name, 0.0) + weight
        best[name] = max(best.get(name, -1e30), one["score"])
    total = sum(votes.values()) or 1.0
    ranking = [{"label": name, "vote": value / total, "best": best[name]}
               for name, value in votes.items()]
    ranking.sort(key=lambda row: (row["vote"], row["best"]), reverse=True)
    return {"labels": ranking, "neighbours": neighbours, "k": len(neighbours)}


def compare(physical, first, second, metric="cosine") -> dict:
    """Similarity between two stored vectors, or between one stored and one raw vector."""
    def tensor_of(value):
        if isinstance(value, torch.Tensor):
            return value
        if isinstance(value, list):
            return torch.as_tensor(value, dtype=torch.float32).flatten()
        record = find(physical, value["name"], value.get("kind")) if isinstance(value, dict) else \
            find(physical, value)
        if record is None:
            raise ValueError(f"no vector '{value}'")
        return vector_of(physical, record)
    a, b = tensor_of(first), tensor_of(second)
    if a.numel() != b.numel():
        raise ValueError(f"dimension mismatch: {a.numel()} vs {b.numel()}")
    if metric == "cosine":
        score = float(torch.dot(a / a.norm().clamp_min(1e-12),
                                b / b.norm().clamp_min(1e-12)))
    elif metric == "dot":
        score = float(torch.dot(a, b))
    elif metric == "l2":
        score = -float((a - b).norm())
    else:
        raise ValueError(f"unknown metric '{metric}'")
    return {"metric": metric, "score": score}


def contrastive_direction(positive, negative, normalize: bool = True) -> torch.Tensor:
    """Mean-difference steering direction: mean(positive) - mean(negative).

    Accepts tensors or sequences of 1-D vectors/lists. Optionally L2-normalizes the result."""
    def _as_matrix(values, side):
        if isinstance(values, torch.Tensor):
            mat = values.detach().float()
        else:
            rows = [torch.as_tensor(v, dtype=torch.float32).flatten() for v in (values or [])]
            if not rows:
                raise ValueError(f"contrastive_direction needs at least one {side} vector")
            mat = torch.stack(rows)
        if mat.ndim == 1:
            mat = mat.unsqueeze(0)
        if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
            raise ValueError(f"contrastive_direction needs non-empty 2-D {side} vectors")
        return mat

    pos = _as_matrix(positive, "positive")
    neg = _as_matrix(negative, "negative")
    if pos.shape[1] != neg.shape[1]:
        raise ValueError(f"dimension mismatch: positive {pos.shape[1]} vs negative {neg.shape[1]}")
    direction = pos.mean(dim=0) - neg.mean(dim=0)
    if normalize:
        direction = direction / direction.norm().clamp_min(1e-12)
    return direction


def export_json(physical, kind=None) -> dict:
    """A portable snapshot: metadata + the numbers, without the backend's file format."""
    rows = list_records(physical, kind=kind)
    return {"databank": physical.databank, "vectors": [
        {**{key: row.get(key) for key in _KIND_FIELDS},
         "vector": vector_of(physical, row).tolist()} for row in rows]}


def import_json(physical, payload) -> list:
    saved = []
    for one in (payload or {}).get("vectors") or []:
        saved.append(save(physical, VectorRecord(**{k: one[k] for k in _KIND_FIELDS
                                                    if k in one}, vector=one["vector"])))
    return saved


def record_from_dict(data: dict) -> VectorRecord:
    fields = {key: value for key, value in (data or {}).items() if key in _KIND_FIELDS}
    if "vector" not in (data or {}):
        raise ValueError("a vector record needs 'vector'")
    return VectorRecord(**fields, vector=data["vector"])


def as_public(meta: dict) -> dict:
    """The record as a UI should see it, without the physical address or the timestamps it did
    not ask for."""
    out = {key: meta.get(key) for key in
           ("id", "name", "kind", "label", "address", "alpha", "description", "tags",
            "metric", "model", "source", "pool", "pooling", "dim", "norm", "normalized",
            "created", "meta")}
    if not out.get("pooling"):
        out["pooling"] = str(out.get("pool") or "")
    return out


def vector_addresses(rows) -> list[str]:
    """Sorted unique socket addresses present in a list of vector records."""
    from matformer.utils.presentations.progress import natural_sort_key
    return sorted({r.get("address") for r in rows if r.get("address")}, key=natural_sort_key)


def store_info(physical, *, filename: Optional[str] = None, backend: Optional[str] = None) -> dict:
    """Summary metadata of a vector store, including actual databanks, kinds, labels and addresses."""
    rows = list_records(physical)
    spath = getattr(getattr(physical, "config", None), "filename", None) or getattr(physical, "filename", None) or filename
    be = backend or (physical._backend_name() if hasattr(physical, "_backend_name") else (
        "duckdb" if "duckdb" in type(physical).__name__.lower() else "lmdb"))
    try:
        banks = list(physical.list_databank())
    except Exception:
        banks = []
    return {
        "filename": spath or None,
        "backend": str(be).lower(),
        "databank": physical.databank,
        "databanks": banks or [physical.databank],
        "count": len(rows),
        "kinds": sorted({r.get("kind") for r in rows if r.get("kind")}),
        "labels": sorted({str(r.get("label")) for r in rows if r.get("label") is not None}),
        "addresses": vector_addresses(rows),
    }


def save_batch(
    physical,
    vectors,
    texts: list[str],
    *,
    address: str,
    kind: Optional[str] = None,
    label: Any = None,
    labels: Optional[list] = None,
    name_prefix: Optional[str] = None,
    names: Optional[list] = None,
    model: Optional[str] = None,
    pool: str = "mean",
    metric: Optional[str] = None,
    normalize: bool = True,
) -> list[dict]:
    """Save a batch of text-aligned embedding vectors into `physical`."""
    eff_labels = labels if labels is not None else ([label] * len(texts) if label is not None else None)
    prefix = name_prefix or "embedding"
    ts = int(time.time())
    return [
        save(physical, VectorRecord(
            name=names[i] if names else f"{prefix}-{ts}-{i}",
            vector=one.tolist() if hasattr(one, "tolist") else list(one),
            kind=kind or "embedding",
            label=eff_labels[i] if eff_labels and i < len(eff_labels) else None,
            address=address, description=texts[i][:300],
            model=model, pool=pool, pooling=pool,
            metric=metric or "cosine", normalize=normalize, meta={"text": texts[i]},
        ))
        for i, one in enumerate(vectors)
    ]
