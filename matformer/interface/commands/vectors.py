"""Vector stores, activation stores and collection jobs, as command groups."""
from contextlib import nullcontext
from datetime import datetime
import json
import os

from matformer import vectors as V
from matformer.interface.commands.base import MatformerCommands
from matformer.interface.commands.command_utils import (
    active_model, active_session, is_server_mode, parse_lines, resolve_path_str, submit_python_job,
)
from matformer.matformer_registry import registry
from matformer.plugins.plugin_modules.save_activations import ActivationStore
from matformer.utils import env_variables as ENV
from matformer.utils.presentations.progress import natural_sort_key
from matformer.vectors import analysis as A, batch_project as BP, clustering as C, pooling as P, reference_basis as RB
from matformer.vectors.analysis import execute_reduce_job
from matformer.vectors.pooling import execute_vectorize_job


def _is_store(plugin) -> bool:
    return hasattr(plugin, "databank") and hasattr(plugin, "available_addresses") and hasattr(plugin, "flush")


def detect_store_backend(path=None, backend=None, store=None) -> str:
    if backend:
        return str(backend).lower()
    if store is not None:
        if hasattr(store, "_backend_name"):
            return str(store._backend_name()).lower()
        if "duckdb" in type(store).__name__.lower():
            return "duckdb"
    return "duckdb" if (path and str(path).lower().endswith(".duckdb")) else "lmdb"


def store_filename(store) -> str:
    return str(getattr(store, "filename", None) or getattr(getattr(store, "config", None), "filename", "") or "")


def store_databanks(store) -> list[str]:
    try:
        return list(store.list_databank())
    except Exception:
        return []


def _path(cmd, path: str, *, write: bool = False, allow_jobs_root: bool = False) -> str:
    """Resolve user path: server jail in server mode, asset/tilde expansion locally (preserving bare relative mocks)."""
    if is_server_mode(cmd):
        return resolve_path_str(cmd, path, write=write, allow_jobs_root=allow_jobs_root)
    text = str(path or "").strip()
    if not text or "://" in text:
        return text
    from matformer.utils import matformer_assets
    return os.path.expanduser(matformer_assets.expand(text))


def _spec(p: dict) -> dict:
    spec = dict(p.get("store") or {})
    for key in ("filename", "path", "backend", "databank", "readonly"):
        if key in p and key not in spec:
            spec[key] = p[key]
    if not (spec.get("filename") or spec.get("path")):
        raise ValueError("the call needs a vector store: {filename, backend, databank}")
    return spec


def _resolved_spec(cmd, p: dict, *, write: bool = False) -> dict:
    spec = _spec(p)
    resolved = _path(cmd, spec.get("filename") or spec.get("path"), write=write)
    spec["filename"] = resolved
    if "path" in spec:
        spec["path"] = resolved
    return spec


def _resolve_vector_store_arg(cmd, vector_store, *, write: bool = False):
    if vector_store is None:
        return None
    if isinstance(vector_store, str):
        return _path(cmd, vector_store, write=write)
    if isinstance(vector_store, dict) and (vector_store.get("filename") or vector_store.get("path")):
        vs = dict(vector_store)
        key = "filename" if vs.get("filename") else "path"
        vs[key] = _path(cmd, vs[key], write=write)
        return vs
    return vector_store


def _resolve_query(physical, vector, name, kind):
    if vector is not None:
        return vector
    record = V.find(physical, name, kind)
    if record is None:
        raise RuntimeError(f"no vector '{name}'")
    return V.vector_of(physical, record).tolist()


def _run_or_submit_reduce(
    physical, *, source_kind: str, store_path: str, backend: str, address=None, all_addresses: bool = False,
    start: int = 0, limit: int = 0, pool: str = "mean", kind=None, label=None, tag=None, ids=None,
    reduce_params: dict, force_recompute: bool = False, as_job: bool = False, name_hint: str = "reduce",
    flush_before_job: bool = False, lock=None,
) -> dict:
    if as_job:
        from matformer.interface.server import jobs
        with (lock if lock is not None else nullcontext()):
            if not store_path:
                raise RuntimeError("store.reduce(as_job=True) requires a file-backed store")
            if flush_before_job:
                physical.flush()
            spec = {
                "source_kind": source_kind,
                "store": {"filename": store_path, "backend": backend, "databank": physical.databank},
                "address": None if all_addresses else address, "all_addresses": bool(all_addresses),
                "start": start, "limit": limit, "ids": ids,
                **({"kind": kind, "label": label, "tag": tag} if source_kind == "vector" else {"pool": pool, "pooling": pool}),
                **reduce_params,
            }
        method = str(spec.get("method") or "pca").lower()
        job = jobs.submit_python_job(
            f"reduce-{method}-{name_hint}-{datetime.now():%H%M%S}",
            "matformer.interface.commands.vectors:execute_reduce_job", spec, gpus=0, kind="reduce", project="reduce",
        )
        return {
            "id": job.id, "job": job.id, "name": job.name, "status": job.status, "runtime": job.runtime,
            "result_path": os.path.join(job.runtime, "result.json"),
            "reduction_path": os.path.join(job.runtime, "reduction.pkl"), "as_job": True,
        }
    return A.run_reduction(
        physical, source_kind=source_kind, store_path=store_path, backend=backend,
        address=address, all_addresses=bool(all_addresses), start=start, limit=limit,
        pool=pool, kind=kind, label=label, tag=tag, ids=ids,
        force_recompute=bool(force_recompute), lock=lock, **reduce_params,
    )


@registry.register_commands("vectors", description="Vector records in an activation store")
class VectorCommands(MatformerCommands):
    namespace = "vectors"
    aliases = {"import": "import_"}
    rpc_aliases = {"vectors.import": "import_"}
    views = {
        "list": {"path": "vectors", "columns": ["name", "kind", "label", "address", "pooling", "dim"], "empty": "no vectors"},
        "nearest": {"path": "neighbours", "columns": ["name", "kind", "label", "score"], "empty": "no neighbours"},
    }

    def databanks(self, filename: str = None, path: str = None, backend: str = "lmdb", **request) -> dict:
        """List actual databanks present in a vector store file."""
        st = request.get("store") or {}
        target = filename or path or st.get("filename") or st.get("path")
        if not target:
            raise ValueError("vectors.databanks needs filename or store.filename")
        resolved = _path(self, target, write=False)
        be = detect_store_backend(resolved, backend or st.get("backend"))
        return {"filename": resolved, "backend": be, "databanks": V.list_databanks(resolved, backend=be)}

    def info(self, **request) -> dict:
        """Summary metadata of a vector store, including actual databanks."""
        spec = _resolved_spec(self, request, write=False)
        physical = V.store({**spec, "readonly": True})
        return V.store_info(physical, filename=spec.get("filename"),
                            backend=detect_store_backend(spec.get("filename"), spec.get("backend"), physical))

    def reduce(self, method: str = "pca", n_components: int = 2, start: int = 0, limit: int = 0,
               kind: str = None, label: str = None, tag: str = None, address: str = None,
               all_addresses: bool = False, ids: list = None, text_filter: str = None, label_filter=None,
               color_by: str = None, group_by_label: bool = False, max_points: int = None,
               perplexity: float = 30.0, n_neighbors: int = 15, min_dist: float = 0.1,
               metric: str = "euclidean", normalize: bool = False, seed: int = 42,
               force_recompute: bool = False, as_job: bool = False, **request) -> dict:
        """Project vector store records to 2D/3D (PCA, UMAP, t-SNE) as a Plot/Plot3D."""
        spec = _resolved_spec(self, request, write=False)
        physical = V.store({**spec, "readonly": True})
        chosen_addr = address
        if as_job and not all_addresses and not chosen_addr:
            avail = V.vector_addresses(V.list_records(physical))
            chosen_addr = avail[0] if avail else None
        rparams = dict(
            method=method, n_components=n_components, perplexity=perplexity, n_neighbors=n_neighbors,
            min_dist=min_dist, metric=metric, normalize=normalize, seed=seed, text_filter=text_filter,
            label_filter=label_filter, color_by=color_by, group_by_label=group_by_label, max_points=max_points,
        )
        return _run_or_submit_reduce(
            physical, source_kind="vector", store_path=store_filename(physical) or spec.get("filename"),
            backend=detect_store_backend(spec.get("filename"), spec.get("backend"), physical),
            address=chosen_addr, all_addresses=bool(all_addresses), start=start, limit=limit,
            kind=kind, label=label, tag=tag, ids=ids, reduce_params=rparams,
            force_recompute=force_recompute, as_job=as_job, name_hint=physical.databank or "vectors",
        )

    def word_embeddings(self, corpus, words, address: str = None, layer_socket: str = None,
                        case_sensitive: bool = False, whole_word: bool = True, text_column: str = "text",
                        batch_size: int = 16, limit: int = 0, aggregate_by_lemma: bool = False,
                        normalize: bool = True, name_prefix: str = "word", save: bool = True, **request) -> dict:
        """Extract contextual word embeddings in context, grouped by lemma."""
        socket = layer_socket or address
        if not socket:
            raise ValueError("vectors.word_embeddings needs address or layer_socket")
        if isinstance(corpus, str):
            corpus = _path(self, corpus, write=False)
        store_path, backend, databank = None, "lmdb", "vectors"
        if save and (request.get("store") or request.get("filename") or request.get("path")):
            spec = _resolved_spec(self, request, write=True)
            store_path, backend, databank = spec["filename"], spec.get("backend") or "lmdb", spec.get("databank") or "vectors"
        session = active_session()
        return P.extract_word_embeddings(
            session.model, corpus, words, layer_socket=socket, tokenizer=session.tokenizer,
            case_sensitive=case_sensitive, whole_word=whole_word, store_path=store_path, backend=backend,
            databank=databank, text_column=text_column, batch_size=batch_size, limit=limit,
            aggregate_by_lemma=aggregate_by_lemma, normalize=normalize,
            model_source=getattr(session, "source", None), name_prefix=name_prefix,
        )

    def save(self, name: str, vector: list = None, direction: list = None, record: dict = None,
             kind: str = None, label: str = None, address: str = None, alpha: float = None,
             description: str = None, tags: list = None, metric: str = None, model: str = None,
             pool: str = None, pooling: str = None, normalize: bool = None, meta: dict = None, **request) -> dict:
        """Store one vector record with optional metadata."""
        eff_pool = pooling or pool
        explicit = {k: v for k, v in dict(
            name=name, vector=vector, direction=direction, kind=kind, label=label, address=address,
            alpha=alpha, description=description, tags=tags, metric=metric, model=model,
            pool=eff_pool, pooling=eff_pool, normalize=normalize, meta=meta,
        ).items() if v is not None}
        data = {**request, **explicit, **(record or {})}
        if data.get("vector") is None and data.get("direction") is not None:
            data["vector"] = data["direction"]
        return {"vector": V.as_public(V.save(V.store(_resolved_spec(self, request, write=True)), V.record_from_dict(data)))}

    def pool(self, source_store, pooling: str = "mean", pool: str = None, kind: str = "embedding",
             label_key: str = "label", limit: int = 0, normalize: bool = None, name_prefix: str = "act",
             model: str = None, positions: list = None, **request) -> dict:
        """Pool an activation store into vector records saved in a destination vector store."""
        eff_pool = str(pool or pooling or "mean")
        src_in = {"filename": source_store} if isinstance(source_store, str) else dict(source_store or {})
        src_target = src_in.get("filename") or src_in.get("path")
        if not src_target:
            raise ValueError("vectors.pool needs source_store")
        dst_spec = _resolved_spec(self, request, write=True)
        vec_spec = {
            "filename": dst_spec["filename"], "backend": dst_spec.get("backend") or "lmdb",
            "databank": dst_spec.get("databank") or "vectors", "kind": kind or "embedding",
            "pool": eff_pool, "positions": positions, "limit": int(limit or 0), "name_prefix": name_prefix or "act",
            **({"normalize": bool(normalize)} if normalize is not None else {}),
        }
        src = V.store(_path(self, src_target, write=False), backend=src_in.get("backend"),
                      databank=src_in.get("databank"), readonly=True, auto_databank=True, prefer_activations=False)
        try:
            saved = P.pool_activation_store(src, vec_spec, label_key=label_key or "label", model_source=model)
        finally:
            V.close_store(src)
        return {"saved": saved, "pooling": eff_pool, "filename": vec_spec["filename"], "databank": vec_spec["databank"]}

    def list(self, kind: str = None, label: str = None, tag: str = None, address: str = None,
             limit: int = None, **request) -> dict:
        """Records in a store, optionally filtered by kind, label, tag or address."""
        physical = V.store(_resolved_spec(self, request, write=False))
        all_rows = V.list_records(physical)
        eff_kind = None if (not kind or str(kind).strip().lower() in ("all", "*")) else kind
        rows = (V.list_records(physical, kind=eff_kind, label=label, tag=tag, address=address)
                if any(x is not None for x in (eff_kind, label, tag, address)) else all_rows)
        total = len(rows)
        if limit is not None and int(limit) > 0:
            rows = rows[:int(limit)]
        return {
            "vectors": [V.as_public(row) for row in rows], "addresses": V.vector_addresses(all_rows),
            "databank": physical.databank, "databanks": store_databanks(physical) or [physical.databank],
            "filename": store_filename(physical) or None, "count": len(rows), "total": total,
        }

    def get(self, name: str, kind: str = None, **request) -> dict:
        """One record, whole: its metadata and the vector as a list of numbers."""
        physical = V.store(_resolved_spec(self, request, write=False))
        record = V.find(physical, name, kind)
        if record is None:
            raise RuntimeError(f"no vector '{name}'")
        return {"vector": V.as_public(record), "direction": V.vector_of(physical, record).tolist()}

    def delete(self, name: str, kind: str = None, **request) -> dict:
        """Hide a record (append-only store: a tombstone keeps the history)."""
        return {"deleted": V.delete(V.store({**_resolved_spec(self, request, write=True), "readonly": False}), name, kind)}

    def nearest(self, vector: list = None, name: str = None, k: int = 5, kind: str = None,
                search_kind: str = None, label: str = None, metric: str = "cosine", **request) -> dict:
        """Top-k neighbours of a raw vector or of a stored record."""
        physical = V.store(_resolved_spec(self, request, write=False))
        return {"neighbours": V.nearest(physical, _resolve_query(physical, vector, name, kind),
                                        k=k, kind=search_kind, label=label, metric=metric)}

    def classify(self, vector: list = None, name: str = None, k: int = 5, kind: str = None,
                 search_kind: str = None, filter_label: str = None, metric: str = "cosine", **request):
        """Label a vector by similarity to labelled prototypes/embeddings (top-k weighted vote)."""
        physical = V.store(_resolved_spec(self, request, write=False))
        return V.classify(physical, _resolve_query(physical, vector, name, kind),
                          k=k, kind=search_kind, label=filter_label, metric=metric)

    def compare(self, a, b, metric: str = "cosine", **request):
        """Cosine/dot/L2 between two records, or between a record and a raw vector."""
        return V.compare(V.store(_resolved_spec(self, request, write=False)), a, b, metric=metric)

    def export(self, path: str = None, kind: str = None, **request):
        """Portable JSON snapshot (metadata + numbers); writes `path` on the server when given."""
        payload = V.export_json(V.store(_resolved_spec(self, request, write=False)), kind=kind)
        if path:
            target = _path(self, path, write=True)
            with open(target, "w") as handle:
                json.dump(payload, handle)
            return {"path": target, "vectors": len(payload["vectors"])}
        return payload

    def import_(self, payload=None, path: str = None, **request) -> dict:
        """Load a snapshot from `payload` or from `path` (the server reads the file)."""
        if payload is None and path:
            with open(_path(self, path, write=False)) as handle:
                payload = json.load(handle)
        saved = V.import_json(V.store({**_resolved_spec(self, request, write=True), "readonly": False}), payload)
        return {"imported": len(saved), "vectors": [V.as_public(one) for one in saved]}

    def embed(self, texts: list = None, text: str = None, address: str = None, pool: str = None,
              pooling: str = None, save: bool = False, kind: str = None, label: str = None,
              labels: list = None, name_prefix: str = None, names: list = None, metric: str = None,
              normalize: bool = True, **request) -> dict:
        """Turn texts into pooled vectors at one socket, optionally saving them to a store."""
        texts = texts or ([text] if text else [])
        if not texts or not address:
            raise ValueError("vectors.embed needs texts and the socket address to read")
        session = active_session()
        eff_pool = str(pooling or pool or "mean")
        embeddings = A.embed_texts(session, texts, address, eff_pool, batch_size=len(texts))
        result = {"address": address, "dim": int(embeddings.shape[1]), "pooling": eff_pool,
                  "vectors": embeddings.tolist(), "texts": texts}
        if save:
            if not (request.get("store") or request.get("filename") or request.get("path")):
                raise ValueError("save=True needs a store")
            physical = V.store({**_resolved_spec(self, request, write=True), "readonly": False})
            saved = V.save_batch(
                physical, embeddings, texts, address=address, kind=kind, label=label, labels=labels,
                name_prefix=name_prefix, names=names, model=getattr(session, "source", None),
                pool=eff_pool, metric=metric, normalize=normalize,
            )
            result["saved"] = [V.as_public(one) for one in saved]
        return result

    def contrastive(self, name: str, address: str, positive_texts=None, negative_texts=None,
                    dataset_path: str = None, positive_column: str = None, negative_column: str = None,
                    text_column: str = "text", label_column: str = None, source_store=None,
                    positive_label: str = None, negative_label: str = None, label_key: str = "label",
                    pool: str = "mean", pooling: str = None, positions: list = None, alpha: float = 1.0,
                    normalize: bool = True, description: str = "", limit: int = 0,
                    batch_size: int = ENV.EMBED_BATCH_SIZE, apply: bool = False, mode: str = None,
                    **request) -> dict:
        """Compute and save a contrastive steering direction from prompts, a dataset, or a labelled store."""
        if not name or not address:
            raise ValueError("vectors.contrastive needs 'name' and socket 'address'")
        resolved_source = _resolve_vector_store_arg(self, source_store, write=False)
        if resolved_source is None and str(mode or "").strip().lower() == "store":
            resolved_source = _resolved_spec(self, request, write=False)
        store_spec = _resolved_spec(self, request, write=True)
        out = A.build_contrastive_vector(
            store_spec, name, address,
            positive_texts=parse_lines(positive_texts) or None, negative_texts=parse_lines(negative_texts) or None,
            dataset_path=_path(self, dataset_path, write=False) if dataset_path else None,
            positive_column=positive_column, negative_column=negative_column, text_column=text_column,
            label_column=label_column, source_store=resolved_source, positive_label=positive_label,
            negative_label=negative_label, label_key=label_key, pool=str(pooling or pool or "mean"),
            positions=positions, alpha=alpha, normalize=normalize, description=description,
            limit=limit, batch_size=batch_size, mode=mode,
            embed_fn=lambda chunk, addr, pl: self.embed(texts=chunk, address=addr, pool=pl, normalize=False)["vectors"],
        )
        if apply:
            from matformer.interface.commands.plugins import SteerCommands
            mounted = SteerCommands().apply(
                vector={**store_spec, "name": name, "kind": "steering"}, socket=address, alpha=float(alpha),
            )
            out["mounted"] = mounted.get("mounted", [])
        return out


@registry.register_commands("store", description="Activation stores of the loaded model")
class StoreCommands(MatformerCommands):
    namespace = "store"
    views = {
        "state": {"path": "stores", "columns": ["store", "backend", "databank", "sequences", "path"], "empty": "no activation stores"},
        "sequences": {"path": "rows", "empty": "no stored sequences"},
    }
    _values = staticmethod(ActivationStore._finite_values)

    def __init__(self) -> None:
        super().__init__()
        self.current = None
        self.detached = None

    # ── which store ─────────────────────────────────────────────────────────────────────────────
    def _stores(self):
        found = {}
        model = active_model(required=False)
        for plugin in (getattr(model, "plugins", {}) or {}).values():
            if _is_store(plugin) and not getattr(plugin, "_closed", False):
                found[getattr(plugin, "id", type(plugin).__name__)] = plugin
        own = getattr(model, "activation_store", None)
        if own is not None and not getattr(own, "_closed", False):
            found.setdefault("model.activation_store", own)
        if self.detached is not None:
            if getattr(self.detached, "_closed", False):
                self.detached = None
            else:
                found["detached"] = self.detached
        return found

    def _store(self, p):
        stores = self._stores()
        if not stores:
            raise RuntimeError("no activation store on this model: mount one with plugin.attach "
                               "(kind activation_store_lmdb/duckdb), or load a virtual model")
        chosen = (p or {}).get("store") or self.current
        if chosen and chosen in stores:
            return stores[chosen]
        if len(stores) == 1:
            return next(iter(stores.values()))
        raise RuntimeError(f"several stores are available ({', '.join(sorted(stores))}): choose one with store.use")

    def _store_ident(self, store, request: dict = None) -> str:
        return next((k for k, v in self._stores().items() if v is store),
                    (request or {}).get("store") or self.current or "store")

    def _state(self, store, ident, *, include_inspect: bool = False):
        try:
            model = store.load_model_config()
        except Exception:
            model = None
        banks = store_databanks(store)
        base = {
            "store": ident, "backend": type(store).__name__, "path": store_filename(store) or None,
            "databank": store.databank, "databanks": sorted(banks, key=natural_sort_key) if banks else [store.databank],
            "sequences": len(store), "addresses": sorted(list(store.available_addresses() or []), key=natural_sort_key),
            "model": (model or {}).get("name") if isinstance(model, dict) else None,
        }
        if include_inspect and hasattr(store, "inspect"):
            detail = store.inspect()
            base.update({
                "file_size_bytes": detail.get("file_size_bytes", 0), "databank_details": detail.get("databanks", []),
                "cluster_catalog_count": detail.get("cluster_catalog_count", 0),
                "reference_basis_count": detail.get("reference_basis_count", 0), "store_backend": detail.get("backend"),
            })
        return base

    def _store_action(self, request: dict, fn) -> dict:
        with self._lock:
            store = self._store(request)
            fn(store)
            return self._state(store, self._store_ident(store, request))

    def _open_target_store(self, *, path: str = None, backend: str = None, databank: str = None,
                           write: bool = False, request: dict = None):
        target = path or (request or {}).get("filename") or (request or {}).get("path")
        if target:
            opened = V.store(_path(self, target, write=write), backend=backend, databank=databank,
                             readonly=not write, must_exist=True, auto_databank=True, prefer_activations=True)
            if self.detached is not None and getattr(self.detached, "_closed", False):
                self.detached = opened
            return opened
        store = self._store(request or {})
        if write and getattr(store, "readonly", False):
            was_detached = store is self.detached
            opened = V.store(store, backend=backend, readonly=False)
            if was_detached:
                self.detached = opened
            return opened
        return store

    def _with_store(self, fn, *, databank: str = None, path: str = None, backend: str = None,
                    write: bool = False, request: dict = None):
        with self._lock:
            return fn(self._open_target_store(path=path, backend=backend, databank=databank,
                                              write=write, request=request))

    def databanks(self, filename: str = None, path: str = None, backend: str = "lmdb", **request) -> dict:
        """List actual databanks present in an activation store file (or the active store)."""
        target = filename or path
        if target:
            resolved = _path(self, target, write=False)
            be = detect_store_backend(resolved, backend)
            return {"filename": resolved, "backend": be, "databanks": V.list_databanks(resolved, backend=be)}
        with self._lock:
            store = self._store(request)
            return {"filename": store_filename(store) or None, "backend": type(store).__name__,
                    "databank": store.databank, "databanks": list(store.list_databank())}

    def info(self, **request) -> dict:
        """Detailed metadata for the selected activation store, including actual databanks."""
        with self._lock:
            store = self._store(request)
            return self._state(store, self._store_ident(store))

    def state(self) -> dict:
        """The stores this model owns: where they are, how many sequences, which addresses."""
        with self._lock:
            stores = self._stores()
            if not stores:
                return {"stores": [], "backend": None}
            rows = [self._state(one, ident) for ident, one in stores.items()]
            return {"stores": rows, "current": self.current if self.current in stores else rows[0]["store"]}

    def inspect(self, path: str = None, backend: str = None, filename: str = None, databank: str = None) -> dict:
        """Open a store file read-only (or inspect the active store) and return full summary metadata."""
        target = path or filename
        with self._lock:
            if target:
                resolved = _path(self, target, write=False)
                if not os.path.exists(resolved):
                    raise FileNotFoundError(resolved)
                if self.detached is not None:
                    V.close_store(self.detached)
                    self.detached = None
                self.detached = V.store(resolved, backend=backend, databank=databank, readonly=True,
                                        must_exist=True, auto_databank=True, prefer_activations=True, strict_bank=True)
                if self.current is None or self.current == "detached" or self.current not in self._stores():
                    self.current = "detached"
                store, ident = self.detached, "detached"
            else:
                store = self._store({})
                ident = self._store_ident(store)
            return self._state(store, ident, include_inspect=True)

    def open(self, filename: str = None, path: str = None, backend: str = None, databank: str = None) -> dict:
        """Alias for store.inspect: open a store file read-only for inspection."""
        return self.inspect(path=path, backend=backend, filename=filename, databank=databank)

    def forget(self) -> dict:
        """Close the store opened with store.inspect (idempotent)."""
        with self._lock:
            if self.detached is not None:
                V.close_store(self.detached)
            self.detached = None
            if self.current == "detached":
                self.current = None
        return {"msg": "detached store closed"}

    def use(self, store: str) -> dict:
        """Pick the store the read commands work on when a model holds more than one."""
        with self._lock:
            stores = self._stores()
            if store not in stores:
                raise RuntimeError(f"no store '{store}': see store.state")
            self.current = store
            return self._state(stores[store], store)

    def switch(self, databank: str, rewind: bool = False, **request) -> dict:
        """Make another databank active; rewind=True restarts replay at sequence 0 (evaluation)."""
        return self._store_action(request, lambda s: s.switch_databank(databank, rewind=rewind))

    def flush(self, **request) -> dict:
        """Write buffered batches in the store to disk so newly captured rows become visible."""
        return self._store_action(request, lambda s: s.flush())

    def close(self, **request) -> dict:
        """Flush and close the selected store cleanly and idempotently; the file stays on disk."""
        with self._lock:
            stores = self._stores()
            if not stores:
                self.detached, self.current = None, (None if self.current == "detached" else self.current)
                return {"msg": "activation store closed"}
            target = self._store(request)
            ident = next((k for k, v in stores.items() if v is target), None)
            V.close_store(target)
            if target is self.detached or ident == "detached":
                self.detached = None
            if ident and self.current == ident:
                self.current = None
            return {"msg": "activation store closed"}

    # ── reading & analysis ──────────────────────────────────────────────────────────────────────
    def summary(self, address: str, start: int = 0, limit: int = ENV.STORE_SUMMARY_LIMIT,
                force_recompute: bool = False, **request) -> dict:
        """Statistics of one address over a sample of sequences: distribution, norms, sparsity."""
        with self._lock:
            return self._store(request).summary(address, start=start, limit=limit, force_recompute=force_recompute)

    def histogram(self, address: str, bins: int = 40, start: int = 0, limit: int = ENV.STORE_SUMMARY_LIMIT,
                  mode: str = "values", pool: str = "mean", pooling: str = None, **request) -> dict:
        """Compute value or norm histogram over sampled activations at one address."""
        with self._lock:
            return A.compute_histogram(self._store(request), address=address, bins=bins, start=start,
                                       limit=limit, mode=mode, pool=str(pooling or pool or "mean"))

    def pooling_modes(self) -> dict:
        """List supported sequence pooling modes."""
        return {"modes": P.list_pooling_modes()}

    def reduce(self, address: str = None, start: int = 0, limit: int = 256, pool: str = "mean",
               pooling: str = None, method: str = "pca", n_components: int = 2, perplexity: float = 30.0,
               n_neighbors: int = 15, min_dist: float = 0.1, metric: str = "euclidean", normalize: bool = False,
               seed: int = 42, text_filter: str = None, label_filter=None, ids: list = None, color_by: str = None,
               group_by_label: bool = False, max_points: int = None, force_recompute: bool = False,
               as_job: bool = False, **request) -> dict:
        """Project store activations to 2D/3D via PCA, UMAP, or t-SNE as a Plot/Plot3D."""
        with self._lock:
            store = self._store(request)
            addrs = list(store.available_addresses() or [])
            chosen_addr = address or (addrs[0] if addrs else None)
            if not chosen_addr:
                raise RuntimeError("store has no addresses to reduce")
            spath = store_filename(store) or None
            backend = detect_store_backend(spath, None, store)
        rparams = dict(
            method=method, n_components=n_components, perplexity=perplexity, n_neighbors=n_neighbors,
            min_dist=min_dist, metric=metric, normalize=normalize, seed=seed, text_filter=text_filter,
            label_filter=label_filter, color_by=color_by, group_by_label=group_by_label, max_points=max_points,
        )
        return _run_or_submit_reduce(
            store, source_kind="activation", store_path=spath, backend=backend, address=chosen_addr,
            start=start, limit=limit, pool=str(pooling or pool or "mean"), ids=ids, reduce_params=rparams,
            force_recompute=force_recompute, as_job=as_job, name_hint=chosen_addr.split(".")[-1] or "store",
            flush_before_job=True, lock=self._lock,
        )

    def matrix(self, address: str, start: int = 0, limit: int = 256, method: str = "pca",
               n_neighbors: int = 15, **request) -> dict:
        """Backward-compatible 2D projection alias delegating to store.reduce."""
        return self.reduce(address=address, start=start, limit=limit, method=method,
                           n_components=2, n_neighbors=n_neighbors, **request)

    def save_reduction(self, name: str = None, path: str = None, reduction_id: str = None) -> dict:
        """Persist a cached reduction state to disk on the server."""
        rid = reduction_id or name
        if not rid:
            raise ValueError("store.save_reduction needs reduction_id or name")
        return A.save_reduction(rid, path=_path(self, path, write=True) if path else None, name=name)

    def load_reduction(self, path: str) -> dict:
        """Reload a previously saved reduction into the server cache."""
        return A.load_reduction(_path(self, path, write=False, allow_jobs_root=True))

    def inverse_project(self, reduction_id: str, coords: list, k: int = 5, top_dims: int = 10) -> dict:
        """Map 2D/3D reduced coordinates back to approximate model-space coordinates."""
        return A.inverse_project(reduction_id, coords, k=k, top_dims=top_dims)

    def centroid(self, reduction_id: str, ids: list = None, label=None, color_by: str = None, save_as: str = None,
                 vector_store=None, kind: str = "prototype", address: str = None, description: str = None) -> dict:
        """Compute reduced-space and model-space centroid for a selection/label, optionally saving it."""
        return A.compute_centroid(
            reduction_id, ids=ids, label=label, color_by=color_by, save_as=save_as,
            vector_store=_resolve_vector_store_arg(self, vector_store, write=True),
            kind=kind, address=address, description=description,
        )

    def export_selection(self, ids: list, output_path: str, format: str = "jsonl", filename: str = None,
                         backend: str = "lmdb", databank: str = None, assign_label=None,
                         label_column: str = "label", reduction_id: str = None, **request) -> dict:
        """Export selected scatter points / documents to JSONL or CSV, optionally tagging a label."""
        target = _path(self, output_path, write=True)
        store_obj, source_kind = None, "activation"
        if filename:
            store_obj = V.store(_path(self, filename, write=False), backend=backend, databank=databank,
                                readonly=True, auto_databank=True, prefer_activations=False)
            if store_obj.databank == "vectors":
                source_kind = "vector"
        elif not reduction_id:
            with self._lock:
                store_obj = self._store(request)
        return A.export_selection(ids, target, format=format, store=store_obj, source_kind=source_kind,
                                  reduction_id=reduction_id, assign_label=assign_label, label_column=label_column)

    def project_live(self, reduction_id: str, texts=None, dataset_path: str = None, text_column: str = "text",
                     label_column: str = None, aggregate_by_label: bool = False, socket: str = None,
                     pooling: str = "mean", vectors=None, labels: list = None, limit: int = 0,
                     batch_size: int = ENV.EMBED_BATCH_SIZE) -> dict:
        """Project new texts, vectors, or a small dataset into a frozen reduction space."""
        return A.project_live(
            reduction_id, texts=texts, dataset_path=_path(self, dataset_path, write=False) if dataset_path else None,
            text_column=text_column, label_column=label_column, aggregate_by_label=aggregate_by_label,
            socket=socket, pooling=pooling, vectors=vectors, labels=labels, limit=limit, batch_size=batch_size,
        )

    def trajectory(self, reduction_id: str, generation_id: str = None, vectors=None, tokens: list = None,
                   texts: list = None, force_recompute: bool = False, **request) -> dict:
        """Project a live or stored generation trajectory onto a frozen reduction space (cached)."""
        store_obj = None
        for opener in (
            (lambda: V.store({**_resolved_spec(self, request, write=False), "readonly": True}))
            if (request.get("filename") or request.get("path") or request.get("store")) else None,
            lambda: self._store(request),
        ):
            if opener is None or store_obj is not None:
                continue
            try:
                with self._lock:
                    store_obj = opener()
            except Exception:
                pass
        return A.project_trajectory(reduction_id, generation_id=generation_id, vectors=vectors, tokens=tokens,
                                    texts=texts, store=store_obj, force_recompute=force_recompute)

    def export_trajectory_gif(self, trajectory_id: str, output_path: str, fps: float = 2.0) -> dict:
        """Export a cached reduced generation trajectory as an animated GIF."""
        return A.export_trajectory_gif(trajectory_id, _path(self, output_path, write=True), fps=fps)

    def export(self, address: str, path: str = None, start: int = 0, limit: int = 256,
               pool: str = "mean", **request) -> dict:
        """Export sampled activations (pooled per sequence + metadata) to JSON for external analysis."""
        target = _path(self, path, write=True) if path else None
        with self._lock:
            return self._store(request).export_activations_json(address, target, start=start, limit=limit, pool=pool)

    def sequences(self, start: int = 0, limit: int = 100, **request) -> dict:
        """Metadata rows: {start, limit} -> one row per stored sequence."""
        with self._lock:
            return self._store(request).sequence_rows(start=start, limit=limit)

    def tensor(self, address: str, id: int = 0, max_values: int = 4000, **request) -> dict:
        """One sequence tensor, bounded by `max_values`."""
        with self._lock:
            return self._store(request).read_values(address, index=id, limit=max_values)

    def config(self, **request) -> dict:
        """The model configuration stamped in the store, when there is one."""
        with self._lock:
            return {"model": self._store(request).load_model_config()}

    # ── store management & sub-export ───────────────────────────────────────────────────────────
    def rows(self, databank: str = "default", offset: int = 0, limit: int = 200, search: str = "",
             label: str = None, address: str = None, path: str = None, backend: str = None, **request) -> dict:
        """List paginated sequence/vector rows in a store databank."""
        return self._with_store(lambda s: s.list_rows(databank, offset=offset, limit=limit, search=search,
                                                      label=label, address=address),
                                databank=databank, path=path, backend=backend, write=False, request=request)

    def row_detail(self, row_id, databank: str = "default", path: str = None, backend: str = None, **request) -> dict:
        """Return full metadata and stored fields for one row in a databank."""
        return self._with_store(lambda s: s.get_row(databank, row_id),
                                databank=databank, path=path, backend=backend, write=False, request=request)

    def delete_rows(self, row_ids: list, databank: str = "default", path: str = None,
                    backend: str = None, **request) -> dict:
        """Delete one or more rows from a store databank."""
        return self._with_store(lambda s: s.delete_rows(databank, row_ids),
                                databank=databank, path=path, backend=backend, write=True, request=request)

    def delete_bank(self, databank: str, path: str = None, backend: str = None, **request) -> dict:
        """Delete an entire databank from a store."""
        return self._with_store(lambda s: s.delete_bank(databank),
                                databank=databank, path=path, backend=backend, write=True, request=request)

    def export_subset(self, target_path: str = None, databanks=None, addresses=None, row_ids=None, labels=None,
                      search: str = "", target_databank: str = None, cluster_ids=None, catalog_uuid: str = None,
                      include_clusters: bool = True, path: str = None, backend: str = None, **request) -> dict:
        """Export a filtered subset of a store into a new store file or databank."""
        resolved_target = _path(self, target_path, write=True) if target_path else None
        return self._with_store(
            lambda s: s.export_subset(resolved_target, databanks=databanks, addresses=addresses, row_ids=row_ids,
                                      labels=labels, search=search, target_databank=target_databank,
                                      cluster_ids=cluster_ids, catalog_uuid=catalog_uuid,
                                      include_clusters=bool(include_clusters)),
            path=path, backend=backend, write=resolved_target is None, request=request,
        )

    def clone_bank(self, databank: str, new_name: str, include_clusters: bool = True, path: str = None,
                   backend: str = None, **request) -> dict:
        """Duplicate a databank under a new name within the same store."""
        return self._with_store(lambda s: s.clone_bank(databank, new_name, include_clusters=bool(include_clusters)),
                                databank=databank, path=path, backend=backend, write=True, request=request)

    # ── clustering ──────────────────────────────────────────────────────────────────────────────
    def _resolve_cluster_store(self, *, path: str = None, backend: str = None, state=None, catalog=None,
                               write: bool = False, request: dict = None):
        target = path or (request or {}).get("filename")
        if not target:
            try:
                return self._open_target_store(write=write, backend=backend, request=request)
            except Exception:
                pass
            target = getattr(state, "store_path", None) or getattr(catalog, "store_path", None)
            backend = backend or getattr(state, "backend", None)
        if not target or not os.path.exists(_path(self, target, write=False)):
            return None
        bank = getattr(state, "databank", None) or getattr(catalog, "databank", None) or None
        return self._open_target_store(path=target, backend=backend, databank=bank, write=write, request=request)

    def _with_cluster_store(self, fn, *, path=None, backend=None, state=None, catalog=None, write=False, request=None):
        with self._lock:
            st = self._resolve_cluster_store(path=path, backend=backend, state=state, catalog=catalog,
                                             write=write, request=request)
            return fn(st)

    def cluster_methods(self) -> dict:
        """List registered clustering algorithms and their option schemas."""
        return {"methods": C.list_clusterers()}

    def cluster_run(self, reduction_id: str, algorithm: str = "kmeans", params: dict = None,
                    save: bool = True, path: str = None, backend: str = None, **request) -> dict:
        """Run a clustering algorithm over a cached reduction and optionally persist the catalog."""
        state = A.get_reduction(reduction_id)
        catalog = C.cluster_reduction(state, algorithm=algorithm, params=params)
        saved = self._with_cluster_store(
            lambda st: C.save_catalog(catalog, store=st if save else None, persist=bool(save), ignore_os_err=True),
            path=path, backend=backend, state=state, catalog=catalog, write=bool(save), request=request,
        )
        return {"uuid": catalog.uuid, "saved": saved, "cluster_count": len(catalog.clusters), "catalog": catalog.to_dict()}

    def cluster_register(self, reduction_id: str, member_indices: list = None, label: str = "",
                         catalog_uuid: str = None, save: bool = True, path: str = None, backend: str = None,
                         member_ids: list = None, **request) -> dict:
        """Register a manual cluster selection into a new or existing cluster catalog."""
        state = A.get_reduction(reduction_id)
        catalog, entry, saved = self._with_cluster_store(
            lambda st: C.register_manual_cluster(state, member_indices=member_indices, member_ids=member_ids,
                                                 label=label, catalog_uuid=catalog_uuid, store=st, persist=bool(save)),
            path=path, backend=backend, state=state, write=bool(save), request=request,
        )
        return {"uuid": catalog.uuid, "saved": saved, "cluster": entry.to_dict(), "catalog": catalog.to_dict()}

    def cluster_list(self, databank: str = None, address: str = None, reduction_id: str = None,
                     path: str = None, backend: str = None, **request) -> dict:
        """List cluster catalogs from the target store and in-memory cache."""
        resolved_filter = _path(self, path, write=False) if path else None
        rows = self._with_cluster_store(
            lambda st: C.list_catalogs(store=st, store_path_filter=resolved_filter, databank=databank,
                                       address=address, reduction_id=reduction_id),
            path=path, backend=backend, write=False, request=request,
        )
        return {"catalogs": rows, "count": len(rows)}

    def cluster_get(self, catalog_uuid: str, path: str = None, backend: str = None,
                    with_members: bool = True, **request) -> dict:
        """Fetch a saved cluster catalog by uuid (pass with_members=False for compact cluster summaries)."""
        cat = self._with_cluster_store(lambda st: C.load_catalog(catalog_uuid, store=st),
                                       path=path, backend=backend, write=False, request=request)
        return {"uuid": cat.uuid, "catalog": cat.to_dict(with_members=with_members)}

    def cluster_rename(self, catalog_uuid: str, cluster_id: int, label: str,
                       path: str = None, backend: str = None, **request) -> dict:
        """Rename a cluster inside a catalog and persist the update."""
        def _rename(st):
            cat = C.load_catalog(catalog_uuid, store=st)
            entry = cat.set_label(int(cluster_id), str(label))
            C.save_catalog(cat, store=st)
            return {"uuid": cat.uuid, "cluster": entry.to_dict(), "catalog": cat.to_dict()}
        return self._with_cluster_store(_rename, path=path, backend=backend, write=True, request=request)

    def cluster_delete(self, catalog_uuid: str, cluster_id: int = None,
                       path: str = None, backend: str = None, **request) -> dict:
        """Delete one cluster from a catalog, or delete the entire catalog when cluster_id is omitted."""
        cached = C.CLUSTER_CATALOGS.get(str(catalog_uuid))
        return self._with_cluster_store(lambda st: C.delete_catalog(catalog_uuid, store=st, cluster_id=cluster_id),
                                        path=path, backend=backend, catalog=cached, write=True, request=request)

    def cluster_export(self, catalog_uuid: str, max_examples: int = 10, fmt: str = "json", path: str = None,
                       store_path: str = None, backend: str = None, **request) -> dict:
        """Export cluster summaries and sample texts from a catalog as JSON or CSV."""
        def _prep(st):
            cat = C.load_catalog(catalog_uuid, store=st)
            eff_st = st or self._resolve_cluster_store(path=store_path, backend=backend, catalog=cat,
                                                       write=False, request=request)
            return cat, *C.resolve_member_metadata(cat, store=eff_st)
        cat, texts_by_id, labels_by_id = self._with_cluster_store(
            _prep, path=store_path, backend=backend, write=False, request=request,
        )
        return C.export_clusters(cat, texts_by_id, labels_by_id, max_examples=max_examples, fmt=fmt,
                                 path=_path(self, path, write=True) if path else None)

    def cluster_import(self, catalog_uuid: str, path: str = None, content=None, fmt: str = "json",
                       strict_uuid: bool = False, store_path: str = None, backend: str = None, **request) -> dict:
        """Import cluster labels from a file or payload into an existing catalog."""
        if path is None and content is None:
            raise ValueError("cluster_import needs 'path' or 'content'")
        payload_or_path = _path(self, path, write=False) if path is not None else content
        def _imp(st):
            cat = C.load_catalog(catalog_uuid, store=st)
            res = C.import_cluster_labels(cat, payload_or_path, fmt=fmt if path is None else None, strict_uuid=strict_uuid)
            C.save_catalog(cat, store=st)
            return res
        return self._with_cluster_store(_imp, path=store_path, backend=backend, write=True, request=request)

    # ── geometry, batch projections, top-activating examples & reference PCA basis ──────────────
    def geometry(self, reduction_id: str) -> dict:
        """Compute high-D representation geometry on the original pooled activations of a cached reduction."""
        return A.compute_geometry_stats(A.get_reduction(reduction_id))

    def linear_probe(self, reduction_id: str = None, pos_label=None, neg_label=None, reg: float = 1.0,
                     address: str = None, addresses=None, pool: str = "mean", pooling: str = None,
                     start: int = 0, limit: int = 256, ids: list = None, color_by: str = None,
                     text_filter: str = None, label_filter=None, with_direction: bool = False,
                     save_vector_name: str = None, vector_store=None, **request) -> dict:
        """Fit a 5-fold CV Ridge linear probe on high-D pooled activations (from a reduction or store addresses)."""
        if pos_label is None or str(pos_label) == "":
            raise ValueError("store.linear_probe requires 'pos_label'")
        vs = _resolve_vector_store_arg(self, vector_store, write=True) if save_vector_name else vector_store
        if reduction_id and not address and not addresses:
            return A.fit_linear_probe(A.get_reduction(reduction_id), pos_label, neg_label=neg_label, reg=reg,
                                      with_direction=bool(with_direction), save_vector_name=save_vector_name,
                                      vector_store=vs)
        with self._lock:
            return A.fit_linear_probe_on_store(
                self._store(request), address=address, pos_label=pos_label, neg_label=neg_label,
                addresses=addresses, reg=reg, pool=str(pooling or pool or "mean"), start=start, limit=limit,
                ids=ids, color_by=color_by, text_filter=text_filter, label_filter=label_filter,
                with_direction=bool(with_direction), save_vector_name=save_vector_name, vector_store=vs,
            )

    def neighbors(self, reduction_id: str, index: int = None, item_id=None, k: int = 10,
                  metric: str = "cosine") -> dict:
        """Find the k nearest neighbors of a point in the original high-D activation space of a cached reduction."""
        return A.highd_neighbors(A.get_reduction(reduction_id), index=index, item_id=item_id, k=k, metric=metric)

    def group_overlay(self, reduction_id: str, indices: list = None, ids: list = None,
                      scheme: str = "single", name: str = "selection") -> dict:
        """Build a Plot overlay highlighting selected points on a cached reduction."""
        return A.group_overlay(A.get_reduction(reduction_id), indices=indices, ids=ids, scheme=scheme, name=name)

    def batch_project(self, addresses="*", methods=None, dims=None, poolings=None, output_dir: str = None,
                      export_mode: str = "both", fmt: str = "png", dpi: int = 200, width_cm: float = 19.0,
                      height_cm: float = 11.5, databank: str = None, color_by: str = None, normalize: bool = False,
                      limit: int = None, backend: str = None, path: str = None, filename: str = None,
                      as_job: bool = True, **request) -> dict:
        """Run a grid of 2D/3D projections across addresses, methods, and poolings."""
        st = request.get("store") or {}
        target = path or filename or st.get("filename") or st.get("path")
        if target:
            store_path = _path(self, target, write=False)
            eff_backend, eff_bank = detect_store_backend(store_path, backend), databank or "default"
        else:
            with self._lock:
                store = self._store(request)
                store_path = store_filename(store)
                if not store_path:
                    raise RuntimeError("store.batch_project requires a file-backed store")
                store.flush()
                eff_backend, eff_bank = detect_store_backend(store_path, backend, store), databank or store.databank or "default"
        resolved_out = _path(self, output_dir or f"$STORE_ASSETS/batch_projections/{datetime.now():%Y%m%d-%H%M%S}", write=True)
        spec = {
            "store_path": store_path, "backend": eff_backend, "databank": eff_bank, "addresses": addresses,
            "methods": methods if methods is not None else ["pca"], "dims": dims if dims is not None else [2],
            "poolings": poolings if poolings is not None else ["mean"], "output_dir": resolved_out,
            "export_mode": export_mode, "fmt": fmt, "dpi": int(dpi or 200),
            "width_cm": float(width_cm or 19.0), "height_cm": float(height_cm or 11.5),
            "color_by": color_by, "normalize": bool(normalize), "limit": limit,
        }
        if as_job:
            return submit_python_job(
                f"batch-project-{datetime.now():%H%M%S}", "matformer.vectors.batch_project:execute_job",
                spec, kind="batch_project", project="analysis",
                extra={"output_dir": resolved_out, "manifest_path": os.path.join(resolved_out, "manifest.json")},
            )
        return BP.execute_job(spec)

    def _top_activating_common(self, channel, direction, vector_store, vector_name, sae_path, latent, k, bottom_k, score_mode) -> dict:
        return dict(channel=channel, direction=direction, vector_store=_resolve_vector_store_arg(self, vector_store, write=False),
                    vector_name=vector_name, sae_path=_path(self, sae_path, write=False) if sae_path else sae_path,
                    latent=latent, k=k, bottom_k=bottom_k, score_mode=score_mode)

    def top_activating(self, address: str = None, channel: int = None, direction: list = None, vector_store=None,
                       vector_name: str = None, sae_path: str = None, latent: int = None, k: int = 20,
                       bottom_k: int = 0, score_mode: str = "max", databank: str = "default", label_filter=None,
                       search: str = "", limit_scan: int = None, path: str = None, filename: str = None,
                       backend: str = None, **request) -> dict:
        """Find top/bottom activating sequences in an activation store for a channel, direction, or SAE latent."""
        from matformer.interpretability.top_activating import top_activating_from_store
        common = self._top_activating_common(channel, direction, vector_store, vector_name, sae_path, latent, k, bottom_k, score_mode)
        with self._lock:
            store = self._open_target_store(path=path or filename, backend=backend, databank=databank, write=False, request=request)
            addrs = list(store.available_addresses() or [])
            chosen_addr = address or (addrs[0] if addrs else None)
            if not chosen_addr:
                raise RuntimeError("store has no addresses to scan")
            return top_activating_from_store(store, chosen_addr, databank=databank, label_filter=label_filter,
                                             search=search, limit_scan=limit_scan, **common)

    def top_activating_live(self, texts, socket: str = None, address: str = None, channel: int = None,
                            direction: list = None, vector_store=None, vector_name: str = None,
                            sae_path: str = None, latent: int = None, k: int = 20, bottom_k: int = 0,
                            score_mode: str = "max", batch_size: int = ENV.EMBED_BATCH_SIZE,
                            labels: list = None) -> dict:
        """Find top/bottom activating examples by running live texts through the loaded model."""
        from matformer.interpretability.top_activating import top_activating_from_texts
        target_socket = socket or address
        if not target_socket:
            raise ValueError("store.top_activating_live needs 'socket' or 'address'")
        common = self._top_activating_common(channel, direction, vector_store, vector_name, sae_path, latent, k, bottom_k, score_mode)
        text_list = parse_lines(texts) if isinstance(texts, str) else list(texts or [])
        return top_activating_from_texts(active_session(), text_list, target_socket,
                                         batch_size=batch_size, labels=labels, **common)

    def _optional_basis_store(self, *, path: str = None, backend: str = None, write: bool = False, request: dict = None):
        target = path or (request or {}).get("filename")
        if target:
            return self._open_target_store(path=target, backend=backend, write=write, request=request)
        try:
            return self._open_target_store(write=write, backend=backend, request=request)
        except Exception:
            return None

    def _with_basis_store(self, fn, *, save_dir: str = None, path: str = None, backend: str = None,
                          write: bool = False, request: dict = None):
        resolved_save = _path(self, save_dir, write=write) if save_dir else None
        with self._lock:
            return fn(resolved_save, self._optional_basis_store(path=path, backend=backend, write=write, request=request))

    def fit_reference_basis(self, name: str, address: str = None, pooling: str = "mean", n_components: int = 2,
                            databank: str = "default", texts=None, dataset_desc: str = "", normalize: bool = False,
                            path: str = None, limit: int = 0, save_dir: str = None, save_in_store: bool = None,
                            backend: str = None, **request) -> dict:
        """Fit and persist a reusable PCA reference basis from live texts or a stored activation bank."""
        if not name or not str(name).strip():
            raise ValueError("store.fit_reference_basis needs a non-empty 'name'")
        resolved_save = _path(self, save_dir, write=True) if save_dir else None
        with (self._lock if texts is None else nullcontext()):
            if texts is not None:
                with self._lock:
                    st = self._optional_basis_store(path=path, backend=backend, write=True, request=request) if save_in_store is True else None
            else:
                persist = (save_in_store is True) or (save_in_store is None and resolved_save is None)
                st = self._open_target_store(path=path, backend=backend, databank=databank, write=persist, request=request)
            basis = RB.fit_reference_basis_from_source(
                name, address=address, pooling=pooling, n_components=n_components,
                texts=parse_lines(texts) if texts is not None else None, store=st, dataset_desc=dataset_desc,
                normalize=normalize, limit=limit, save_dir=resolved_save, save_in_store=save_in_store,
            )
        return {"basis_id": basis.basis_id, "basis": basis.summary(), "path": basis.path}

    def list_reference_bases(self, save_dir: str = None, path: str = None, backend: str = None, **request) -> dict:
        """List saved PCA reference bases from disk and/or the target store."""
        bases = self._with_basis_store(lambda sd, st: RB.list_reference_bases(save_dir=sd, store=st),
                                       save_dir=save_dir, path=path, backend=backend, write=False, request=request)
        return {"bases": bases, "count": len(bases)}

    def open_reference_basis(self, basis_id: str, show_cloud: bool = False, save_dir: str = None, path: str = None,
                             backend: str = None, **request) -> dict:
        """Load a saved PCA reference basis as an active reduction state for live/trajectory projection."""
        basis = self._with_basis_store(lambda sd, st: RB.load_reference_basis(basis_id, save_dir=sd, store=st),
                                       save_dir=save_dir, path=path, backend=backend, write=False, request=request)
        return {**RB.basis_to_reduction_state(basis, show_cloud=bool(show_cloud)).to_payload(cached=False),
                "basis": basis.summary()}

    def delete_reference_basis(self, basis_id: str, save_dir: str = None, path: str = None,
                               backend: str = None, **request) -> dict:
        """Delete a saved PCA reference basis from disk and/or the target store."""
        return self._with_basis_store(lambda sd, st: RB.delete_reference_basis(basis_id, save_dir=sd, store=st),
                                      save_dir=save_dir, path=path, backend=backend, write=True, request=request)


@registry.register_commands("collect", description="Collection jobs and store pooling")
class CollectCommands(MatformerCommands):
    namespace = "collect"

    def start(self, cfg: list = None, model: str = None, device: str = None, vectorize: dict = None,
              label_key: str = None, name: str = None, project: str = None, overrides: list = None,
              task: str = None) -> dict:
        """Queue a forward collection job over an existing config with activation store plugins."""
        from matformer.interface.server import jobs
        if not cfg:
            raise ValueError("collect.start needs the config files (they define data and plugins)")
        name = name or f"collect-{datetime.now():%H%M%S}"
        vectorize = dict(vectorize or {})
        if vectorize.get("enabled"):
            target = vectorize.get("filename") or vectorize.get("path")
            if not target:
                raise ValueError("vectorize.enabled needs vectorize.filename")
            vectorize["filename"] = _path(self, target, write=True)
        spec = {"mode": "run", "cfg": cfg, "model": model, "device": device, "task": task or "forward",
                "overrides": overrides, "vectorize": vectorize, "label_key": label_key or "label"}
        job = jobs.submit_task(spec, name=name, project=project or "collect")
        return {"job": job.id, "name": name, "vectorize": vectorize}

    def vectorize(self, store: dict = None, vectorize: dict = None, label_key: str = None, model: str = None,
                  as_job: bool = None, name: str = None, project: str = None) -> dict:
        """Pool an existing activation store into vectors (runs as a background job in server mode)."""
        store, vector = dict(store or {}), dict(vectorize or {})
        store_target, vec_target = store.get("filename") or store.get("path"), vector.get("filename") or vector.get("path")
        if not store_target or not vec_target:
            raise ValueError("collect.vectorize needs store.filename and vectorize.filename")
        store["filename"] = _path(self, store_target, write=False)
        vector["filename"] = _path(self, vec_target, write=True)
        spec = {"store": store, "vectorize": vector, "label_key": label_key or "label", "model": model}
        use_job = bool(as_job) if as_job is not None else is_server_mode(self)
        if use_job:
            try:
                job_name = name or f"vectorize-{datetime.now():%H%M%S}"
                entry = "matformer.interface.commands.vectors:execute_vectorize_job"
                try:
                    res = submit_python_job(job_name, entry, spec, kind="vectorize", project=project or "collect",
                                            extra={"file": vector["filename"], "databank": vector.get("databank")})
                    return {k: res[k] for k in ("job", "name", "file", "databank")}
                except (TypeError, AttributeError):
                    from matformer.interface.server import jobs
                    job = jobs.submit_python_job(entry, spec, name=job_name, project=project or "collect")
                    return {"job": job.id, "name": job.name, "file": vector["filename"], "databank": vector.get("databank")}
            except Exception:
                if as_job is True:
                    raise
        return execute_vectorize_job(spec)
