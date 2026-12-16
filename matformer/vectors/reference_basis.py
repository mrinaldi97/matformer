from __future__ import annotations

import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from matformer.utils import env_variables as ENV
from matformer.utils import matformer_assets
from matformer.vectors import analysis as A


def _safe_stem(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name or "basis")).strip("_") or "basis"


def default_basis_dir(save_dir: Optional[str | Path] = None) -> Path:
    if save_dir is not None and str(save_dir).strip():
        return Path(os.path.expanduser(matformer_assets.expand(str(save_dir))))
    stores = matformer_assets.area("stores")
    if stores is not None:
        return Path(stores) / "reference_bases"
    root = ENV.assets_root()
    if root:
        return Path(root) / "stores" / "reference_bases"
    return Path("reference_bases")


@dataclass
class ReferenceBasis:
    basis_id: str
    name: str
    model_name: str
    address: str
    pooling: str
    n_components: int
    mean: torch.Tensor
    components: torch.Tensor
    explained_variance_ratio: list[float]
    n_samples: int
    dataset_desc: str
    created_at: str
    normalize: bool = False
    explained_variance: Optional[list[float]] = None
    sample_coords: Optional[torch.Tensor] = None
    sample_texts: Optional[list[str]] = None
    sample_labels: Optional[list[Optional[str]]] = None
    path: Optional[str] = None
    storage: str = "file"

    @property
    def dim(self) -> int:
        return int(self.mean.numel())

    def project(self, vectors: torch.Tensor) -> torch.Tensor:
        mat = torch.as_tensor(vectors, dtype=torch.float32)
        if mat.ndim == 1:
            mat = mat.unsqueeze(0)
        if mat.shape[1] != self.dim:
            raise ValueError(f"dimension mismatch: basis expects {self.dim}, got {mat.shape[1]}")
        if self.normalize:
            mat = mat / mat.norm(dim=1, keepdim=True).clamp_min(1e-12)
        return (mat - self.mean.float()) @ self.components.float().T

    def summary(self) -> dict[str, Any]:
        return {
            "basis_id": self.basis_id,
            "name": self.name,
            "model_name": self.model_name,
            "address": self.address,
            "pooling": self.pooling,
            "n_components": int(self.n_components),
            "dim": self.dim,
            "n_samples": int(self.n_samples),
            "normalize": bool(self.normalize),
            "explained_variance_ratio": list(self.explained_variance_ratio),
            "dataset_desc": self.dataset_desc,
            "created_at": self.created_at,
            "has_cloud": bool(self.sample_coords is not None and self.sample_coords.numel() > 0),
            "cloud_points": int(self.sample_coords.shape[0]) if self.sample_coords is not None else 0,
            "storage": self.storage,
            "path": self.path,
        }

    def to_artifact_parts(self) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        meta = {
            "schema": 1,
            "basis_id": self.basis_id,
            "name": self.name,
            "model_name": self.model_name,
            "address": self.address,
            "pooling": self.pooling,
            "n_components": int(self.n_components),
            "dim": self.dim,
            "explained_variance": self.explained_variance,
            "explained_variance_ratio": list(self.explained_variance_ratio),
            "n_samples": int(self.n_samples),
            "dataset_desc": self.dataset_desc,
            "created_at": self.created_at,
            "normalize": bool(self.normalize),
            "has_cloud": bool(self.sample_coords is not None and self.sample_coords.numel() > 0),
            "cloud_points": int(self.sample_coords.shape[0]) if self.sample_coords is not None else 0,
            "sample_texts": list(self.sample_texts) if self.sample_texts is not None else None,
            "sample_labels": list(self.sample_labels) if self.sample_labels is not None else None,
        }
        tensors: dict[str, torch.Tensor] = {
            "mean": self.mean.detach().cpu().float(),
            "components": self.components.detach().cpu().float(),
        }
        if self.sample_coords is not None:
            tensors["sample_coords"] = self.sample_coords.detach().cpu().float()
        return meta, tensors

    @classmethod
    def from_artifact_parts(
        cls,
        meta: dict[str, Any],
        tensors: dict[str, torch.Tensor],
        *,
        path: Optional[str] = None,
        storage: str = "store",
    ) -> "ReferenceBasis":
        return cls(
            basis_id=str(meta["basis_id"]),
            name=str(meta["name"]),
            model_name=str(meta.get("model_name") or ""),
            address=str(meta.get("address") or ""),
            pooling=str(meta.get("pooling") or "mean"),
            n_components=int(meta["n_components"]),
            mean=torch.as_tensor(tensors["mean"], dtype=torch.float32).flatten(),
            components=torch.as_tensor(tensors["components"], dtype=torch.float32),
            explained_variance=(list(meta["explained_variance"]) if meta.get("explained_variance") is not None else None),
            explained_variance_ratio=[float(v) for v in (meta.get("explained_variance_ratio") or [])],
            n_samples=int(meta.get("n_samples") or 0),
            dataset_desc=str(meta.get("dataset_desc") or ""),
            created_at=str(meta.get("created_at") or ""),
            normalize=bool(meta.get("normalize", False)),
            sample_coords=(torch.as_tensor(tensors["sample_coords"], dtype=torch.float32) if "sample_coords" in tensors and tensors["sample_coords"] is not None else None),
            sample_texts=(list(meta["sample_texts"]) if meta.get("sample_texts") is not None else None),
            sample_labels=(list(meta["sample_labels"]) if meta.get("sample_labels") is not None else None),
            path=path,
            storage=storage,
        )

    def to_payload(self) -> dict[str, Any]:
        meta, tensors = self.to_artifact_parts()
        return {"kind": "reference_basis", **meta, **tensors}

    @classmethod
    def from_payload(cls, raw: dict[str, Any], *, path: Optional[str] = None) -> "ReferenceBasis":
        tensors = {k: raw[k] for k in ("mean", "components", "sample_coords") if k in raw and raw[k] is not None}
        return cls.from_artifact_parts(raw, tensors, path=path, storage="file")


def _open_store_if_needed(store: Any, *, write: bool = False):
    if store is None:
        return None, False
    from matformer import vectors as V
    if hasattr(store, "save_reference_basis") and hasattr(store, "load_reference_basis"):
        if write and getattr(store, "readonly", False):
            return V.store(store, readonly=False), False
        return store, False
    return V.store(store, readonly=not write, auto_databank=True, prefer_activations=True), True


def fit_reference_basis(
    vectors: Any,
    *,
    name: str,
    address: str,
    pooling: str = "mean",
    n_components: int = 2,
    model_name: str = "",
    dataset_desc: str = "",
    normalize: bool = False,
    store: Any = None,
    save_dir: Optional[str | Path] = None,
    sample_limit: int = 500,
    texts: Optional[Sequence[str]] = None,
    labels: Optional[Sequence[Any]] = None,
) -> ReferenceBasis:
    k_dim = int(n_components or 2)
    if k_dim not in (2, 3):
        raise ValueError(f"n_components must be 2 or 3 (got {k_dim})")
    X = torch.as_tensor(vectors, dtype=torch.float32)
    if X.ndim != 2:
        raise ValueError(f"reference basis expects 2D vectors (N, D), got shape {tuple(X.shape)}")
    n_samples, dim = int(X.shape[0]), int(X.shape[1])
    if n_samples < k_dim or dim < k_dim:
        raise ValueError(f"need at least {k_dim} samples and {k_dim} dims (got {n_samples}x{dim})")
    if normalize:
        X = X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)

    mean = X.mean(dim=0)
    Xc = X - mean
    denom = max(n_samples - 1, 1)
    total_var = float((Xc * Xc).sum().item() / denom)
    if n_samples * dim <= ENV.SPECTRAL_MAX_ELEMENTS:
        _, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
        components = Vh[:k_dim].contiguous()
    else:
        q = min(k_dim + 4, min(n_samples, dim))
        _, S, V_mat = torch.pca_lowrank(Xc, q=q, center=False)
        components = V_mat[:, :k_dim].T.contiguous()
    explained_var = [float((s * s) / denom) for s in S[:k_dim]]
    explained_ratio = [(v / total_var) if total_var > 0.0 else 0.0 for v in explained_var]

    cap = max(0, int(sample_limit or 0))
    sample_coords: Optional[torch.Tensor] = None
    sample_texts: Optional[list[str]] = None
    sample_labels: Optional[list[Optional[str]]] = None
    if cap > 0:
        if n_samples <= cap:
            picked = list(range(n_samples))
        else:
            step = n_samples / cap
            picked = [min(n_samples - 1, int(i * step)) for i in range(cap)]
        sample_coords = (Xc[picked] @ components.T).contiguous()
        if texts is not None:
            sample_texts = [str(texts[i]) if i < len(texts) else "" for i in picked]
        if labels is not None:
            sample_labels = [(str(labels[i]) if i < len(labels) and labels[i] is not None else None) for i in picked]

    basis_id = f"{_safe_stem(name)}-{uuid.uuid4().hex[:8]}"
    created_at = datetime.now(timezone.utc).isoformat()
    basis = ReferenceBasis(
        basis_id=basis_id,
        name=str(name),
        model_name=str(model_name or ""),
        address=str(address or ""),
        pooling=str(pooling or "mean"),
        n_components=k_dim,
        mean=mean.contiguous(),
        components=components,
        explained_variance=explained_var,
        explained_variance_ratio=explained_ratio,
        n_samples=n_samples,
        dataset_desc=str(dataset_desc or ""),
        created_at=created_at,
        normalize=bool(normalize),
        sample_coords=sample_coords,
        sample_texts=sample_texts,
        sample_labels=sample_labels,
    )
    if store is not None:
        from matformer import vectors as V
        st_obj, owned = _open_store_if_needed(store, write=True)
        try:
            st_obj.save_reference_basis(basis)
            basis.storage = "store"
            basis.path = getattr(getattr(st_obj, "config", None), "filename", None)
        finally:
            if owned:
                V.close_store(st_obj)
    if save_dir is not None or store is None:
        folder = default_basis_dir(save_dir)
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{basis_id}.pt"
        torch.save(basis.to_payload(), str(target))
        if store is None:
            basis.storage = "file"
            basis.path = str(target)
    return basis


def fit_reference_basis_from_source(
    name: str,
    *,
    address: Optional[str] = None,
    pooling: str = "mean",
    n_components: int = 2,
    texts: Optional[Sequence[str]] = None,
    session: Any = None,
    store: Any = None,
    dataset_desc: str = "",
    normalize: bool = False,
    limit: int = 0,
    save_dir: Optional[str | Path] = None,
    save_in_store: Optional[bool] = None,
) -> ReferenceBasis:
    """Fit and persist a ReferenceBasis directly from live `texts`+`session` or from an open `store`."""
    if not name or not str(name).strip():
        raise ValueError("fit_reference_basis needs a non-empty 'name'")
    model_name, sample_texts, sample_labels, target_store = "", None, None, None

    if texts is not None:
        text_list = [str(t).strip() for t in texts if str(t).strip()]
        if not text_list:
            raise ValueError("texts must contain at least one non-empty string")
        if not address:
            raise ValueError("fit_reference_basis with texts needs 'address'")
        if session is None:
            from matformer.interface.commands.tasks import active_session
            session = active_session()
        model_name = str(getattr(session, "source", "") or "")
        vecs = A.embed_texts(session, text_list, address, pooling)
        chosen_addr, sample_texts = address, text_list
        desc = dataset_desc or f"live texts ({len(text_list)})"
        if save_in_store is True:
            target_store = store
    else:
        if store is None:
            raise ValueError("fit_reference_basis needs either 'texts' or an activation 'store'")
        addrs = list(store.available_addresses() or [])
        chosen_addr = address or (addrs[0] if addrs else None)
        if not chosen_addr:
            raise RuntimeError("store has no addresses to fit reference basis")
        try:
            mcfg = store.load_model_config()
            if isinstance(mcfg, dict):
                model_name = str(mcfg.get("name") or "")
        except Exception:
            model_name = ""
        _ids, vecs, metas, sample_texts = A.extract_activation_records(
            store, chosen_addr, start=0, limit=int(limit or 0), pool=pooling,
        )
        sample_labels = [A._label_value(m, "label") for m in metas]
        spath = getattr(getattr(store, "config", None), "filename", "") or ""
        desc = dataset_desc or f"store:{os.path.basename(spath)}[{store.databank}]"
        persist_in_store = (save_in_store is True) or (save_in_store is None and save_dir is None)
        if persist_in_store:
            target_store = store

    return fit_reference_basis(
        vecs, name=str(name), address=chosen_addr, pooling=pooling, n_components=n_components,
        model_name=model_name, dataset_desc=desc, normalize=normalize,
        store=target_store, save_dir=save_dir, texts=sample_texts, labels=sample_labels,
    )


def list_reference_bases(
    save_dir: Optional[str | Path] = None,
    *,
    store: Any = None,
    include_standalone: bool = True,
) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    if store is not None:
        from matformer import vectors as V
        st_obj, owned = _open_store_if_needed(store, write=False)
        try:
            for item in st_obj.list_reference_bases():
                by_id[str(item["basis_id"])] = item
        finally:
            if owned:
                V.close_store(st_obj)
    if include_standalone or store is None:
        folder = default_basis_dir(save_dir)
        if folder.is_dir():
            for p in sorted(folder.glob("*.pt")):
                try:
                    raw = torch.load(str(p), map_location="cpu", weights_only=False)
                    if isinstance(raw, dict) and raw.get("kind") == "reference_basis" and "basis_id" in raw:
                        summary = ReferenceBasis.from_payload(raw, path=str(p)).summary()
                        by_id.setdefault(str(summary["basis_id"]), summary)
                except Exception:
                    continue
    out = list(by_id.values())
    out.sort(key=lambda b: b.get("created_at", ""), reverse=True)
    return out


def load_reference_basis(
    basis_id_or_path: str | Path,
    save_dir: Optional[str | Path] = None,
    *,
    store: Any = None,
) -> ReferenceBasis:
    raw_arg = str(basis_id_or_path).strip()
    if not raw_arg:
        raise ValueError("load_reference_basis needs a basis_id or file path")
    if store is not None:
        from matformer import vectors as V
        st_obj, owned = _open_store_if_needed(store, write=False)
        try:
            try:
                return st_obj.load_reference_basis(raw_arg)
            except KeyError:
                pass
        finally:
            if owned:
                V.close_store(st_obj)
    expanded = Path(os.path.expanduser(matformer_assets.expand(raw_arg)))
    if expanded.is_file():
        raw = torch.load(str(expanded), map_location="cpu", weights_only=False)
        return ReferenceBasis.from_payload(raw, path=str(expanded))

    folder = default_basis_dir(save_dir)
    for cand in (folder / raw_arg, folder / f"{raw_arg}.pt"):
        if cand.is_file():
            raw = torch.load(str(cand), map_location="cpu", weights_only=False)
            return ReferenceBasis.from_payload(raw, path=str(cand))

    if folder.is_dir():
        for p in sorted(folder.glob("*.pt")):
            try:
                raw = torch.load(str(p), map_location="cpu", weights_only=False)
                if isinstance(raw, dict) and (raw.get("basis_id") == raw_arg or raw.get("name") == raw_arg):
                    return ReferenceBasis.from_payload(raw, path=str(p))
            except Exception:
                continue
    raise FileNotFoundError(f"reference basis '{basis_id_or_path}' not found")


def delete_reference_basis(
    basis_id: str,
    save_dir: Optional[str | Path] = None,
    *,
    store: Any = None,
) -> dict[str, Any]:
    target = str(basis_id).strip()
    removed_store = False
    if store is not None:
        from matformer import vectors as V
        st_obj, owned = _open_store_if_needed(store, write=True)
        try:
            try:
                st_obj.delete_reference_basis(target)
                removed_store = True
            except KeyError:
                removed_store = False
        finally:
            if owned:
                V.close_store(st_obj)
    removed_file = False
    folder = default_basis_dir(save_dir)
    for cand in (folder / target, folder / f"{target}.pt"):
        if cand.is_file():
            cand.unlink()
            removed_file = True
            break
    if not (removed_store or removed_file):
        raise KeyError(f"reference basis '{basis_id}' not found")
    return {"deleted": target, "from_store": removed_store, "from_file": removed_file}


def basis_to_reduction_state(basis: ReferenceBasis, *, show_cloud: bool = False) -> A.ReductionState:
    dim = basis.dim
    k_dim = int(basis.n_components)
    bounds: Optional[dict[str, float]] = None
    if basis.sample_coords is not None and basis.sample_coords.numel() > 0:
        sc = basis.sample_coords.float()
        mins = sc.min(dim=0).values
        maxs = sc.max(dim=0).values
        span = (maxs - mins).clamp_min(1e-3)
        pad = span * 0.1
        bounds = {
            "x_min": float((mins[0] - pad[0]).item()),
            "x_max": float((maxs[0] + pad[0]).item()),
            "y_min": float((mins[1] - pad[1]).item()),
            "y_max": float((maxs[1] + pad[1]).item()),
        }
        if k_dim == 3:
            bounds["z_min"] = float((mins[2] - pad[2]).item())
            bounds["z_max"] = float((maxs[2] + pad[2]).item())

    if show_cloud and basis.sample_coords is not None and basis.sample_coords.numel() > 0:
        coords = basis.sample_coords.detach().float().contiguous()
        m = int(coords.shape[0])
        vectors = (basis.mean.float().unsqueeze(0) + coords @ basis.components.float()).contiguous()
        ids: list[Any] = [f"ref-{i}" for i in range(m)]
        labels: list[Optional[str]] = (
            list(basis.sample_labels[:m]) if basis.sample_labels else ["reference"] * m
        )
        texts: list[str] = (
            list(basis.sample_texts[:m]) if basis.sample_texts else [f"ref #{i}" for i in range(m)]
        )
        metas: list[dict[str, Any]] = [{"reference": True, "basis_id": basis.basis_id} for _ in range(m)]
        shown_indices = list(range(m))
        total_points = m
    else:
        coords = torch.empty((0, k_dim), dtype=torch.float32)
        vectors = torch.empty((0, dim), dtype=torch.float32)
        ids = []
        labels = []
        texts = []
        metas = []
        shown_indices = []
        total_points = 0

    rid = f"basis-{basis.basis_id}-{uuid.uuid4().hex[:6]}"
    params: dict[str, Any] = {
        "n_components": k_dim,
        "metric": "euclidean",
        "normalize": bool(basis.normalize),
        "pooling": basis.pooling,
        "basis_id": basis.basis_id,
        "basis_name": basis.name,
        "show_cloud": bool(show_cloud),
        "dim": dim,
    }
    if bounds is not None:
        params["bounds"] = bounds

    state = A.ReductionState(
        reduction_id=rid,
        store_path=basis.path,
        backend="basis",
        databank=f"basis:{basis.name}",
        source_kind="reference_basis",
        address=basis.address or None,
        method="pca",
        n_components=k_dim,
        params=params,
        filter_spec={"reference_basis": basis.basis_id, "show_cloud": bool(show_cloud)},
        ids=ids,
        labels=labels,
        texts=texts,
        metas=metas,
        metadata_columns=(["reference"] if show_cloud else []),
        color_by=("reference" if show_cloud else None),
        vectors=vectors,
        coords=coords,
        normalize=bool(basis.normalize),
        mean=basis.mean.detach().float().contiguous(),
        components=basis.components.detach().float().contiguous(),
        explained_variance=basis.explained_variance,
        explained_variance_ratio=list(basis.explained_variance_ratio),
        reducer=None,
        total_points=total_points,
        shown_indices=shown_indices,
    )
    A.REDUCTIONS_BY_ID.put(rid, state)
    return state
