
"""
A Matformer hook to store activations into a database.
This can be very useful for things such as mechanistic interpretability studies or model debug. 

"""

import json
import os
from dataclasses import dataclass
import numpy as np
try:
    import duckdb          # only the DuckDB activation store needs it
except ImportError:
    duckdb = None
import copy
import torch
import torch.distributed as dist
from pathlib import Path
from matformer.matformer_registry import registry
from matformer.dataclasses.tensors_dataclasses import PaddedTensor, UnpaddedTensor,NormalTensor
from matformer.plugins.plugin_classes import Plugin, PluginConfig
from matformer.utils import env_variables as ENV
from matformer.utils.presentations.progress import natural_sort_key
from collections import defaultdict
import atexit
@registry.register_dataclass("plugin", "activation_cache", default=True)
@dataclass
class ActivationCacheConfig(PluginConfig):
    move_to_cpu: bool = False
@registry.register("plugin", "activation_cache", "default", requires=["torch"])
class ActivationCache(Plugin):
    def __init__(self, config, model_config, cache):
        super().__init__(config, model_config, cache)
        self.config = config
        self.cache = cache
        self.move_to_cpu = config.move_to_cpu
        self.cache.storage.setdefault('activation_cache', {})
    def forward(self, x, *args, **kwargs):
        self.cache.storage['activation_cache'][self.socket.address] = \
            self._off_graph(x) if self.move_to_cpu else x
        # The store writes one metadata row per sequence: whatever the dataset put on the batch
        # (a contrastive pair id, a label, a source) travels with the activations it describes.
        metadata = getattr(x, "attributes", {}).get("metadata") if hasattr(x, "attributes") else None
        if metadata is not None:
            self.cache.storage['metadata_cache'] = metadata
        return None

    @staticmethod
    def _off_graph(x):
        """A detached CPU copy of an activation, whatever its container. A tensor kept for later must
        not hold the step's graph alive, and `deepcopy` refuses a non-leaf tensor -- which is what a
        plugin's own output is (an SAE's latents, for one)."""
        from dataclasses import replace

        def to_cpu(mapping):
            return {k: (v.detach().to("cpu") if isinstance(v, torch.Tensor) else v)
                    for k, v in mapping.items()}
        if isinstance(x, torch.Tensor):
            return x.detach().to("cpu")
        if hasattr(x, "tensor"):
            return replace(x, tensor=x.tensor.detach().to("cpu"),
                           following_attributes=to_cpu(getattr(x, "following_attributes", {})),
                           attributes=to_cpu(getattr(x, "attributes", {})))
        return x

import atexit, json
from dataclasses import dataclass, asdict
from typing import ClassVar

import torch

from matformer.dataclasses.tensors_dataclasses import PaddedTensor, UnpaddedTensor
from matformer.plugins.plugin_classes import Plugin, PluginConfig


@dataclass
class ActivationStoreBaseConfig(PluginConfig):
    filename: str = "activations"
    databank: str = "default"     # which set of tables to read/write
    flush_every: int = 8          # batches per write
    preload: bool = True          # read the needed addresses into RAM once, then serve from memory
    readonly: bool = False        # True for replay-only runs: no writer lock, so several processes can read the same file
    # One store file per sweep point: what a point caches depends on the point itself (which
    # addresses, which data), and two writers into one store would tangle it beyond recovery.
    # A `readonly` store is an input instead, so it keeps the name it was given.
    _sweep_scoped: ClassVar[list] = ["filename"]


def _samples(tdc):
    """Per-sample CPU views of ONE device->host copy, padding removed."""
    t = tdc.tensor.detach().cpu()
    if isinstance(tdc, UnpaddedTensor):
        cs = tdc.cu_seqlens.cpu().tolist()
        return [t[a:b] for a, b in zip(cs, cs[1:])]
    if isinstance(tdc, PaddedTensor):
        return [r[k] for r, k in zip(t, ~tdc.padding_mask.cpu())]
    return [t]   # NormalTensor


class ActivationStore(Plugin):
    """Backend-independent activation store. Subclasses implement the `_primitives` below."""

    def __init__(self, config, model_config=None, cache=None):
        super().__init__(config, model_config, cache)
        self.cache, self.flush_every, self.preload = cache, config.flush_every, config.preload
        self._preloaded, self._positions, self._closed = {}, {}, False
        self._dist_merged = False
        is_dist = (
            not getattr(config, "readonly", False)
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
        )
        self._dist_rank = int(dist.get_rank()) if is_dist else 0
        self._dist_world_size = int(dist.get_world_size()) if is_dist else 1
        self._dist_sharded = bool(is_dist)
        self._logical_filename = None
        open_cfg = config
        if self._dist_sharded:
            self._logical_filename = _resolve_store_filename(config.filename, readonly=False)
            if self._dist_rank > 0:
                open_cfg = copy.copy(config)
                open_cfg.filename = self._shard_filename(self._dist_rank)
        self._open(open_cfg)
        if self._dist_sharded:
            config.filename = self._logical_filename
        # Stamp the model config once; an existing store is never overwritten
        if model_config is not None and (not self._dist_sharded or self._dist_rank == 0) and self._load_model_config() is None:
            cfg = model_config.asdict() if hasattr(model_config, "asdict") else asdict(model_config)
            self._save_model_config(json.dumps(cfg, default=str))
        try:
            self._activate(config.databank)
        except Exception:
            self._closed = True
            try:
                self._close()
            except Exception:
                pass
            raise
        atexit.register(self.close)     # the unflushed tail must never be lost

    def _shard_filename(self, rank: int) -> str:
        base = self._logical_filename or _resolve_store_filename(self.config.filename, readonly=False)
        return f"{base}.rank{rank}.part"

    def _merge_shard(self, shard_path: str) -> None:
        raise NotImplementedError

    def sync(self) -> None:
        """Flush local rows and, under multi-GPU writes, merge all rank shards into rank 0's store."""
        self.flush()
        if not self._dist_sharded or self._dist_merged:
            return
        self._dist_merged = True
        if self._dist_rank > 0:
            self._close()
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        if self._dist_rank == 0:
            cur_bank = self.databank
            for rank in range(1, self._dist_world_size):
                shard = self._shard_filename(rank)
                if os.path.exists(shard):
                    self._merge_shard(shard)
            self._activate(cur_bank)
            self._preloaded.clear()
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

    # ---------- backend primitives ----------
    def _open(self, config): raise NotImplementedError
    def _close(self): raise NotImplementedError
    def _select_databank(self, name): raise NotImplementedError        # create if missing
    def list_databank(self): raise NotImplementedError
    def _count(self): raise NotImplementedError                        # next free sequence id
    def _write(self, seq_rows, act_rows): raise NotImplementedError    # (id, meta_json|None), (sid, address, dtype, shape, raw)
    def _read(self, addresses, ids=None): raise NotImplementedError    # {address: {sid: tensor}}
    def available_addresses(self): raise NotImplementedError
    def metadata(self, ids): raise NotImplementedError
    def _load_model_config(self): raise NotImplementedError            # json str or None
    def _save_model_config(self, text): raise NotImplementedError

    # ---------- management & cluster primitives ----------
    def _backend_name(self) -> str: return "unknown"
    def _bank_addresses(self, databank: str) -> list[str]: raise NotImplementedError
    def _bank_row_count(self, databank: str) -> int: raise NotImplementedError
    def _bank_iter_meta(self, databank: str): raise NotImplementedError
    def _bank_slice_meta(self, databank: str, offset: int, limit: int) -> list[tuple[int, object]]:
        out = []
        for idx, item in enumerate(self._bank_iter_meta(databank)):
            if idx < offset:
                continue
            if len(out) >= limit:
                break
            out.append(item)
        return out
    def _bank_row_meta(self, databank: str, sid: int) -> tuple[bool, object]: raise NotImplementedError
    def _bank_row_tensor_info(self, databank: str, sid: int) -> dict[str, dict]: raise NotImplementedError
    def _bank_has_address(self, databank: str, sid: int, address: str) -> bool: raise NotImplementedError
    def _bank_read(self, databank: str, addresses, ids=None): raise NotImplementedError
    def _bank_delete_rows(self, databank: str, row_ids: list[int]) -> tuple[int, int]: raise NotImplementedError
    def _bank_drop(self, databank: str) -> None: raise NotImplementedError
    def _clusters_put(self, catalog_uuid: str, payload_json: str) -> None: raise NotImplementedError
    def _clusters_get(self, catalog_uuid: str): raise NotImplementedError
    def _clusters_list_raw(self) -> list[str]: raise NotImplementedError
    def _clusters_delete(self, catalog_uuid: str) -> bool: raise NotImplementedError
    def _artifact_put(self, kind: str, key: str, meta_json: str, blob: bytes) -> None: raise NotImplementedError
    def _artifact_get(self, kind: str, key: str): raise NotImplementedError
    def _artifact_list_meta(self, kind: str) -> list[tuple[str, str]]: raise NotImplementedError
    def _artifact_delete(self, kind: str, key: str) -> bool: raise NotImplementedError

    # ---------- databanks ----------
    def _activate(self, name):
        self._select_databank(name)
        self.databank, self.next_id = name, self._count()
        self.n_batches, self.seq_rows, self.act_rows = 0, [], []
        self.position = self._positions.get(name, 0)

    def switch_databank(self, name, rewind=False):
        """Make `name` the active databank (created empty if new). Each databank remembers its own replay
        position; rewind=True restarts it from sequence 0 (use it for evaluation)."""
        if name != self.databank:
            self.flush()
            self._positions[self.databank] = self.position
            self._activate(name)
        if rewind:
            self.position = 0

    def __len__(self):
        return self.next_id

    # ---------- writing ----------
    @staticmethod
    def _encode(sid, address, row):
        row = row.contiguous()
        raw = row.flatten().view(torch.uint8).numpy().tobytes()      # native dtype bytes (bfloat16 ok)
        return (sid, address, str(row.dtype), list(row.shape), raw)

    def forward(self, x, *args, **kwargs):
        acts = self.cache.storage.get('activation_cache', {})
        metas = self.cache.storage.get('metadata_cache')
        if not acts:
            return None
        # A socket can carry a tensor without a batch dimension (the final projection, a scalar
        # readout): there is no sequence to key it to, so that step is not a batch to store.
        batch_size = getattr(x, "batch_size", None)
        if batch_size is None and hasattr(x, "__len__"):
            t = getattr(x, "tensor", x)
            if not isinstance(t, torch.Tensor) or t.ndim >= 2:
                batch_size = len(x)
        if not batch_size:
            return None
        ids = range(self.next_id, self.next_id + batch_size)
        self.seq_rows += [
            (i, json.dumps(metas[k]) if (metas and k < len(metas) and metas[k] is not None) else None)
            for k, i in enumerate(ids)
        ]
        for address, tdc in acts.items():
            self.act_rows += [self._encode(i, address, row) for i, row in zip(ids, _samples(tdc))]
        self.next_id += batch_size
        self.n_batches += 1
        if self.n_batches % self.flush_every == 0:
            self.flush()
        return None

    def flush(self):
        if not (self.seq_rows or self.act_rows):
            return
        self._write(self.seq_rows, self.act_rows)
        self.seq_rows, self.act_rows = [], []
        self._preloaded = {k: v for k, v in self._preloaded.items() if k[0] != self.databank}   # stale now

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self._dist_sharded:
                self.sync()
            else:
                self.flush()
        finally:
            try:
                if not self._dist_sharded or self._dist_rank == 0:
                    self._close()
            finally:
                import sys
                vec_mod = sys.modules.get("matformer.vectors")
                if vec_mod is not None and hasattr(vec_mod, "evict_store"):
                    vec_mod.evict_store(self)

    # ---------- reading ----------
    @staticmethod
    def _decode(dtype, shape, blob):
        dtype = getattr(torch, dtype.removeprefix("torch."))          # "torch.bfloat16" -> torch.bfloat16
        return torch.frombuffer(bytearray(blob), dtype=dtype).reshape(shape)

    def fetch_all(self, ids, addresses=None):
        """Fetch sequences `ids` -> ({address: PaddedTensor}, n_fetched). `addresses`: str, list, or None (all)."""
        self.flush()                                                   # make pending rows visible
        ids = [i for i in ids if i < len(self)]
        addresses = [addresses] if isinstance(addresses, str) else (addresses or self.available_addresses())
        addresses = tuple(sorted(addresses))
        if not ids:
            return {}, 0
        if self.preload:
            key = (self.databank, addresses)
            if key not in self._preloaded:
                self._preloaded[key] = self._read(addresses)          # one scan of the whole databank
            data = self._preloaded[key]
        else:
            data = self._read(addresses, ids)
        for a in addresses:
            missing = set(ids) - data.get(a, {}).keys()
            if missing:
                raise KeyError(f"Address '{a}' is missing {len(missing)} of the {len(set(ids))} requested sequences")
        return {a: PaddedTensor.from_rows([data[a][i] for i in ids]) for a in addresses}, len(ids)

    def fetch(self, address, ids):
        return self.fetch_all(ids, address)[0][address]

    def load_model_config(self):
        text = self._load_model_config()
        return json.loads(text) if text else None

    @staticmethod
    def _finite_values(tensor: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        tensor = tensor.float()
        data = tensor.reshape(-1) if valid_mask is None else tensor[valid_mask]
        return data[torch.isfinite(data)]

    def summary(
        self,
        address: str,
        start: int = 0,
        limit: int = ENV.STORE_SUMMARY_LIMIT,
        force_recompute: bool = False,
    ) -> dict:
        """Cached summary statistics (mean/std/quantiles/norms/sparsity) over sampled sequences."""
        from matformer.vectors import analysis as A

        spath = getattr(getattr(self, "config", None), "filename", None)
        cache_key = (os.path.abspath(spath) if spath else id(self),
                     self.databank, address, int(start), int(limit), len(self))
        if not force_recompute:
            cached = A.SUMMARY_CACHE.get(cache_key)
            if cached is not None:
                return {**cached, "cached": True}
        ids = list(range(int(start), min(int(start) + int(limit), len(self))))
        if not ids:
            raise RuntimeError(f"the store has {len(self)} sequences: nothing to read")
        batch = self.fetch(address, ids)
        tensor = (batch.tensor if hasattr(batch, "tensor") else batch).detach().cpu()
        raw_mask = getattr(batch, "padding_mask", None)
        mask = None if raw_mask is None else (~raw_mask).cpu()
        values = self._finite_values(tensor, mask)
        if values.numel() == 0:
            return {"address": address, "sequences": len(ids), "empty": True, "cached": False}
        flat = tensor.float()
        norms = ((flat * mask.unsqueeze(-1)).flatten(1) if mask is not None
                 else flat.reshape(len(ids), -1)).norm(dim=1)
        result = {
            "address": address, "sequences": len(ids), "tokens": int(values.numel()),
            "shape": list(tensor.shape[1:]), "dtype": str(tensor.dtype),
            "mean": float(values.mean()), "std": float(values.std()),
            "abs_mean": float(values.abs().mean()), "min": float(values.min()),
            "max": float(values.max()), "sparsity": float((values == 0).float().mean()),
            "norms": {"mean": float(norms.mean()),
                      "std": float(norms.std()) if norms.numel() > 1 else 0.0,
                      "min": float(norms.min()), "max": float(norms.max())},
            "quantiles": dict(zip(["p1", "p5", "p50", "p95", "p99"], A.safe_quantiles(values))),
            "per_sequence_norms": norms.tolist(), "ids": ids, "cached": False,
        }
        A.SUMMARY_CACHE.put(cache_key, result)
        return result

    def read_values(self, address: str, index: int = 0, start: int = 0, limit: int = 4000) -> dict:
        """Return bounded finite scalar values for one stored sequence tensor."""
        batch = self.fetch(address, [int(index)])
        tensor = batch.tensor if hasattr(batch, "tensor") else batch
        mask = getattr(batch, "padding_mask", None)
        values = self._finite_values(tensor.cpu(), None if mask is None else (~mask).cpu())
        s = max(0, int(start))
        cut = min(values.numel(), s + max(0, int(limit)))
        return {
            "address": address, "id": int(index), "shape": list(tensor.shape),
            "dtype": str(tensor.dtype), "total_values": int(values.numel()),
            "truncated": values.numel() > cut, "values": values[s:cut].tolist(),
        }

    def sequence_rows(self, start: int = 0, limit: int = 100) -> dict:
        """Return paginated sequence metadata rows for the active databank."""
        total = len(self)
        ids = list(range(int(start), min(int(start) + int(limit), total)))
        metas = self.metadata(ids) if ids else []
        rows = [
            ({"id": sid, **{str(k): v for k, v in meta.items()}} if isinstance(meta, dict)
             else ({"id": sid, "meta": meta} if meta is not None else {"id": sid}))
            for sid, meta in zip(ids, metas)
        ]
        return {"rows": rows, "total": total}

    def export_activations_json(
        self,
        address: str,
        path: str | None = None,
        *,
        start: int = 0,
        limit: int = 256,
        pool: str = "mean",
    ) -> dict:
        """Export pooled per-sequence activations and metadata as a JSON dict or file."""
        from matformer.vectors.pooling import pool_tensor

        ids = list(range(int(start), min(int(start) + int(limit), len(self))))
        if not ids:
            raise RuntimeError(f"the store has {len(self)} sequences: nothing to export")
        batch = self.fetch(address, ids)
        metas = self.metadata(ids) if hasattr(self, "metadata") else [None] * len(ids)
        tensor = batch.tensor if hasattr(batch, "tensor") else batch
        mask, cu = getattr(batch, "padding_mask", None), getattr(batch, "cu_seqlens", None)
        eff_pool = str(pool or "mean")
        pooled = pool_tensor(
            tensor.detach().cpu(), mask.detach().cpu() if mask is not None else None,
            cu.tolist() if cu is not None else None, pool=eff_pool,
        )
        payload = {
            "address": address, "pool": eff_pool, "dim": int(pooled.shape[1]),
            "records": [{"id": sid, "meta": m, "vector": vec.tolist()} for sid, m, vec in zip(ids, metas, pooled)],
        }
        if path:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            return {"path": path, "records": len(payload["records"]), "dim": payload["dim"]}
        return payload

    # ---------- management, subset export & clusters ----------
    def _require_writable(self):
        if getattr(self, "readonly", False):
            raise PermissionError("activation store is open read-only")

    def _resolve_databank(self, databank=None, *, fallback_default: bool = False) -> str:
        avail = self.list_databank()
        if databank is None:
            if self.databank and (not avail or self.databank in avail):
                return self.databank
            if avail:
                return avail[0]
            return "default"
        if databank in avail:
            return databank
        if fallback_default and databank == "default" and self.databank and self.databank in avail:
            return self.databank
        clean = re.sub(r"\W", "_", str(databank))
        if clean in avail:
            return clean
        raise ValueError(f"Databank '{databank}' not found (available: {avail})")

    @staticmethod
    def _flatten_meta(raw) -> dict:
        if not isinstance(raw, dict):
            return {}
        out = {}
        nested = raw.get("meta")
        if isinstance(nested, dict):
            inner = nested.get("metadata")
            if isinstance(inner, dict):
                out.update({str(k): v for k, v in inner.items()})
            out.update({str(k): v for k, v in nested.items() if k != "metadata"})
        top_inner = raw.get("metadata")
        if isinstance(top_inner, dict):
            for k, v in top_inner.items():
                out.setdefault(str(k), v)
        for k, v in raw.items():
            if k not in ("meta", "metadata"):
                out[str(k)] = v
        return out

    @staticmethod
    def _extract_text(flat: dict) -> str:
        for k in ("text", "original_text", "content", "prompt", "sentence", "cumulative_text", "description"):
            v = flat.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
        return ""

    @staticmethod
    def _extract_label(flat: dict):
        for k in ("label", "labels", "lemma", "group", "kind"):
            v = flat.get(k)
            if v is not None:
                return v[0] if isinstance(v, (list, tuple)) and v else v
        return None

    @staticmethod
    def _path_size_bytes(path) -> int:
        if not path:
            return 0
        p = Path(path)
        if p.is_file():
            return int(p.stat().st_size)
        if p.is_dir():
            return sum(int(f.stat().st_size) for f in p.rglob("*") if f.is_file())
        return 0

    def inspect(self) -> dict:
        if not getattr(self, "readonly", False):
            self.flush()
        catalogs = self.list_cluster_catalogs()
        cluster_banks = {c.get("databank") for c in catalogs if c.get("databank")}
        banks_info = []
        for bank in self.list_databank():
            sample_keys = set()
            for sid, raw_meta in self._bank_slice_meta(bank, 0, 20):
                flat = self._flatten_meta(raw_meta)
                for k in flat:
                    if not str(k).startswith("_"):
                        sample_keys.add(str(k))
            banks_info.append({
                "name": bank,
                "row_count": int(self._bank_row_count(bank)),
                "addresses": list(self._bank_addresses(bank)),
                "sample_meta_keys": sorted(sample_keys),
                "has_clusters": bank in cluster_banks,
            })
        store_path = getattr(getattr(self, "config", None), "filename", None)
        return {
            "path": store_path,
            "backend": self._backend_name(),
            "file_size_bytes": self._path_size_bytes(store_path),
            "databanks": banks_info,
            "cluster_catalog_count": len(catalogs),
            "reference_basis_count": len(self.list_reference_bases()),
        }

    def _match_rows(self, bank, search_q, label_q, addr_q):
        matched = []
        for sid, raw_meta in self._bank_iter_meta(bank):
            flat = self._flatten_meta(raw_meta)
            if label_q is not None:
                lbl = self._extract_label(flat)
                if lbl is None or str(lbl).lower() != label_q:
                    continue
            if search_q:
                txt = self._extract_text(flat)
                hay = txt if txt else (json.dumps(raw_meta, default=str) if raw_meta is not None else "")
                if search_q not in hay.lower() and search_q != str(sid):
                    continue
            if addr_q and not self._bank_has_address(bank, sid, addr_q):
                continue
            matched.append((sid, raw_meta))
        return matched

    def list_rows(self, databank=None, *, offset: int = 0, limit: int = 200,
                  search: str = "", label=None, address=None) -> dict:
        if not getattr(self, "readonly", False):
            self.flush()
        bank = self._resolve_databank(databank, fallback_default=True)
        off = max(0, int(offset))
        lim = max(0, int(limit))
        search_q = str(search or "").strip().lower()
        label_q = None if label is None else str(label).lower()
        addr_q = str(address).strip() if address else None

        if not search_q and label_q is None and not addr_q:
            total = int(self._bank_row_count(bank))
            page_items = self._bank_slice_meta(bank, off, lim) if lim > 0 else []
        else:
            matched = self._match_rows(bank, search_q, label_q, addr_q)
            total = len(matched)
            page_items = matched[off:off + lim] if lim > 0 else []

        rows = []
        for sid, raw_meta in page_items:
            flat = self._flatten_meta(raw_meta)
            text = self._extract_text(flat)
            preview = text[:160] + ("..." if len(text) > 160 else "")
            tinfo = self._bank_row_tensor_info(bank, sid)
            addrs = list(tinfo.keys())
            num_tokens = next((v.get("num_tokens") for v in tinfo.values() if v.get("num_tokens") is not None), None)
            rows.append({
                "id": int(sid),
                "text_preview": preview,
                "label": self._extract_label(flat),
                "addresses": addrs,
                "num_tokens": num_tokens,
                "meta_keys": sorted(k for k in flat if not str(k).startswith("_")),
            })
        return {
            "databank": bank,
            "rows": rows,
            "total": total,
            "offset": off,
            "limit": lim,
        }

    def get_row(self, databank, row_id, *, include_tensors: bool = True) -> dict:
        if not getattr(self, "readonly", False):
            self.flush()
        bank = self._resolve_databank(databank, fallback_default=True)
        sid = int(row_id)
        exists, raw_meta = self._bank_row_meta(bank, sid)
        if not exists:
            raise KeyError(f"row {sid} not found in databank '{bank}'")
        flat = self._flatten_meta(raw_meta)
        tensors = self._bank_row_tensor_info(bank, sid) if include_tensors else {}
        return {
            "databank": bank,
            "id": sid,
            "text": self._extract_text(flat),
            "label": self._extract_label(flat),
            "meta": raw_meta,
            "addresses": list(tensors.keys()),
            "tensors": tensors,
        }

    def delete_rows(self, databank, row_ids: list) -> dict:
        self._require_writable()
        self.flush()
        bank = self._resolve_databank(databank, fallback_default=True)
        ids = sorted({int(i) for i in (row_ids or [])})
        del_rows, del_tensors = self._bank_delete_rows(bank, ids)
        self._preloaded = {k: v for k, v in self._preloaded.items() if k[0] != bank}
        if bank == self.databank:
            self.next_id = self._count()
        return {
            "databank": bank,
            "deleted_rows": int(del_rows),
            "deleted_tensors": int(del_tensors),
            "remaining_rows": int(self._bank_row_count(bank)),
        }

    def delete_bank(self, databank: str) -> dict:
        self._require_writable()
        self.flush()
        bank = self._resolve_databank(databank)
        self._bank_drop(bank)
        self._preloaded = {k: v for k, v in self._preloaded.items() if k[0] != bank}
        self._positions.pop(bank, None)
        deleted_catalogs = 0
        for cat in self.list_cluster_catalogs(databank=bank):
            if self._clusters_delete(str(cat["uuid"])):
                deleted_catalogs += 1
        remaining = self.list_databank()
        if bank == self.databank:
            if remaining:
                self._activate(remaining[0])
            else:
                self.databank = None
                self.next_id = 0
        return {
            "deleted": bank,
            "remaining_databanks": remaining,
            "deleted_catalogs": deleted_catalogs,
        }

    def save_cluster_catalog(self, catalog) -> dict:
        import uuid as _uuid
        self._require_writable()
        data = catalog.to_dict() if hasattr(catalog, "to_dict") else dict(catalog)
        cid = str(data.get("uuid") or _uuid.uuid4())
        data["uuid"] = cid
        if not data.get("store_path"):
            data["store_path"] = getattr(getattr(self, "config", None), "filename", None)
        self._clusters_put(cid, json.dumps(data, default=str))
        return {
            "uuid": cid,
            "databank": str(data.get("databank") or ""),
            "address": data.get("address"),
            "cluster_count": len(data.get("clusters") or []),
        }

    def list_cluster_catalogs(self, databank=None, address=None) -> list[dict]:
        out = []
        for raw in self._clusters_list_raw():
            try:
                data = json.loads(raw)
            except Exception:
                continue
            if databank is not None and str(data.get("databank") or "") != str(databank):
                continue
            if address is not None and data.get("address") != address:
                continue
            clusters = data.get("clusters") or []
            out.append({
                "uuid": str(data.get("uuid") or ""),
                "store_path": data.get("store_path"),
                "databank": str(data.get("databank") or ""),
                "address": data.get("address"),
                "reduction_id": data.get("reduction_id"),
                "method": str(data.get("method") or ""),
                "n_components": int(data.get("n_components") or 2),
                "pooling": str(data.get("pooling") or ""),
                "algorithm": str(data.get("algorithm") or ""),
                "params": dict(data.get("params") or {}),
                "created_at": str(data.get("created_at") or ""),
                "cluster_count": len(clusters),
                "total_members": sum(len(c.get("member_indices") or []) for c in clusters),
                "clusters": [
                    {
                        "id": int(c["id"]),
                        "label": str(c.get("label") or ""),
                        "source": str(c.get("source") or "auto"),
                        "size": len(c.get("member_indices") or []),
                    }
                    for c in clusters
                ],
            })
        out.sort(key=lambda item: item.get("created_at", ""), reverse=True)
        return out

    def load_cluster_catalog(self, catalog_uuid: str) -> dict:
        raw = self._clusters_get(str(catalog_uuid))
        if raw is None:
            raise KeyError(f"cluster catalog '{catalog_uuid}' not found")
        return json.loads(raw)

    def delete_cluster_catalog(self, catalog_uuid: str) -> dict:
        self._require_writable()
        if not self._clusters_delete(str(catalog_uuid)):
            raise KeyError(f"cluster catalog '{catalog_uuid}' not found")
        return {"deleted": str(catalog_uuid)}

    # ---------- named tensor/vector artifacts & reference bases ----------
    @staticmethod
    def _pack_tensors(tensors: dict | None) -> bytes:
        import io
        if not tensors:
            return b""
        clean = {
            str(k): torch.as_tensor(v).detach().cpu().contiguous()
            for k, v in tensors.items() if v is not None
        }
        if not clean:
            return b""
        buf = io.BytesIO()
        torch.save(clean, buf)
        return buf.getvalue()

    @staticmethod
    def _unpack_tensors(blob: bytes | memoryview | bytearray | None) -> dict[str, torch.Tensor]:
        import io
        if not blob:
            return {}
        data = bytes(blob)
        if not data:
            return {}
        loaded = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        return dict(loaded) if isinstance(loaded, dict) else {}

    def save_artifact(self, kind: str, key: str, meta: dict, tensors: dict | None = None) -> dict:
        self._require_writable()
        k_kind, k_key = str(kind).strip(), str(key).strip()
        if not k_kind or not k_key:
            raise ValueError("save_artifact needs non-empty kind and key")
        meta_doc = {**dict(meta or {}), "kind": k_kind, "key": k_key}
        self._artifact_put(k_kind, k_key, json.dumps(meta_doc, default=str), self._pack_tensors(tensors))
        return meta_doc

    def load_artifact(self, kind: str, key: str) -> tuple[dict, dict[str, torch.Tensor]]:
        row = self._artifact_get(str(kind).strip(), str(key).strip())
        if row is None:
            raise KeyError(f"artifact ({kind!r}, {key!r}) not found")
        meta_json, blob = row
        return (json.loads(meta_json) if meta_json else {}), self._unpack_tensors(blob)

    def list_artifacts(self, kind: str) -> list[dict]:
        out = []
        for key, meta_json in self._artifact_list_meta(str(kind).strip()):
            try:
                doc = json.loads(meta_json) if meta_json else {}
            except Exception:
                doc = {}
            doc.setdefault("key", key)
            out.append(doc)
        out.sort(key=lambda item: item.get("created_at", ""), reverse=True)
        return out

    def delete_artifact(self, kind: str, key: str) -> dict:
        self._require_writable()
        k_kind, k_key = str(kind).strip(), str(key).strip()
        if not self._artifact_delete(k_kind, k_key):
            raise KeyError(f"artifact ({k_kind!r}, {k_key!r}) not found")
        return {"deleted": k_key, "kind": k_kind}

    def save_reference_basis(self, basis) -> dict:
        meta, tensors = basis.to_artifact_parts()
        store_path = getattr(getattr(self, "config", None), "filename", None)
        meta["store_path"] = store_path
        meta["storage"] = "store"
        saved = self.save_artifact("reference_basis", basis.basis_id, meta, tensors)
        return saved

    def list_reference_bases(self, address: str = None) -> list[dict]:
        store_path = getattr(getattr(self, "config", None), "filename", None)
        out = []
        for meta in self.list_artifacts("reference_basis"):
            if address is not None and meta.get("address") != address:
                continue
            item = {k: v for k, v in meta.items() if k not in ("key", "kind", "sample_texts", "sample_labels")}
            item["store_path"] = store_path
            item["storage"] = "store"
            out.append(item)
        return out

    def load_reference_basis(self, basis_id: str):
        from matformer.vectors.reference_basis import ReferenceBasis
        target = str(basis_id).strip()
        store_path = getattr(getattr(self, "config", None), "filename", None)
        try:
            meta, tensors = self.load_artifact("reference_basis", target)
        except KeyError:
            matched_key = next(
                (m.get("key") or m.get("basis_id") for m in self.list_artifacts("reference_basis")
                 if m.get("basis_id") == target or m.get("name") == target),
                None,
            )
            if not matched_key:
                raise KeyError(f"reference basis '{basis_id}' not found in store")
            meta, tensors = self.load_artifact("reference_basis", str(matched_key))
        return ReferenceBasis.from_artifact_parts(meta, tensors, path=store_path, storage="store")

    def delete_reference_basis(self, basis_id: str) -> dict:
        return self.delete_artifact("reference_basis", str(basis_id).strip())

    def clone_bank(self, databank: str, new_name: str, *, include_clusters: bool = True) -> dict:
        return self.export_subset(None, databanks=[databank], target_databank=new_name, include_clusters=include_clusters)

    def export_subset(
        self,
        target_path: str | None = None,
        *,
        databanks=None,
        addresses=None,
        row_ids=None,
        labels=None,
        search: str = "",
        target_databank: str | None = None,
        cluster_ids=None,
        catalog_uuid=None,
        include_clusters: bool = True,
    ) -> dict:
        if not getattr(self, "readonly", False):
            self.flush()
        own_path = _resolve_store_filename(self.config.filename, readonly=True)
        resolved_target = _resolve_store_filename(target_path, readonly=False) if target_path else own_path
        same_store = resolved_target == own_path
        if same_store:
            self._require_writable()
            if not target_databank:
                raise ValueError("exporting into the same store requires a target databank")
        elif os.path.exists(resolved_target) and os.path.getsize(resolved_target) > 0:
            raise FileExistsError(f"target activation store already exists: {resolved_target}")

        selected_catalog = None
        cluster_member_ids = None
        wanted_cids = None
        if cluster_ids is not None:
            wanted_cids = {int(c) for c in ([cluster_ids] if isinstance(cluster_ids, int) else cluster_ids)}
            if catalog_uuid is not None:
                try:
                    selected_catalog = self.load_cluster_catalog(str(catalog_uuid))
                except KeyError:
                    from matformer.vectors.clustering import CLUSTER_CATALOGS
                    mem = CLUSTER_CATALOGS.get(str(catalog_uuid))
                    if mem is None:
                        raise
                    selected_catalog = mem.to_dict()
            else:
                avail_cats = [json.loads(r) for r in self._clusters_list_raw()]
                if len(avail_cats) == 1:
                    selected_catalog = avail_cats[0]
                else:
                    raise ValueError("cluster_ids filter requires catalog_uuid when store has != 1 catalog")
            cluster_member_ids = set()
            for entry in selected_catalog.get("clusters") or []:
                if int(entry["id"]) in wanted_cids:
                    for mid in entry.get("member_ids") or []:
                        cluster_member_ids.add(mid)
                        cluster_member_ids.add(str(mid))
            if databanks is None and selected_catalog.get("databank"):
                databanks = [selected_catalog["databank"]]

        if databanks is None:
            banks = self.list_databank()
        else:
            raw_banks = [databanks] if isinstance(databanks, str) else list(databanks)
            banks = [self._resolve_databank(b) for b in raw_banks]
        if not banks:
            raise ValueError("no databanks to export")
        if target_databank and len(banks) != 1:
            raise ValueError("a target databank name needs exactly one source databank")
        dst_of = {b: target_databank or b for b in banks}
        existing = set(self.list_databank()) if same_store else set()
        clash = [d for d in dst_of.values() if d in existing]
        if clash:
            raise ValueError(f"databank already exists in the store: {clash[0]}")
        search_q = str(search or "").strip().lower()

        wanted_addrs = None if addresses is None else set([addresses] if isinstance(addresses, str) else addresses)
        wanted_row_ids = None if row_ids is None else {int(i) for i in row_ids}
        wanted_labels = None if labels is None else {str(l).lower() for l in ([labels] if isinstance(labels, str) else labels)}

        if same_store:
            target = self
        else:
            cfg_cls = type(self.config)
            target_cfg = cfg_cls(filename=resolved_target, databank=dst_of[banks[0]], readonly=False, preload=False)
            target = type(self)(target_cfg, model_config=None, cache=None)
        prev_bank = self.databank
        created: list[str] = []
        id_maps: dict[str, dict[int, int]] = {}
        bank_stats: dict[str, dict] = {}
        total_rows = 0
        copied_catalogs = 0
        try:
            mc = self._load_model_config()
            if mc and not same_store:
                target._save_model_config(mc)
            for bank in banks:
                avail_addrs = self._bank_addresses(bank)
                sel_addrs = [a for a in avail_addrs if wanted_addrs is None or a in wanted_addrs]
                kept: list[tuple[int, object]] = []
                for sid, raw_meta in (self._match_rows(bank, search_q, None, None) if search_q else self._bank_iter_meta(bank)):
                    if wanted_row_ids is not None and sid not in wanted_row_ids:
                        continue
                    flat = self._flatten_meta(raw_meta)
                    if cluster_member_ids is not None:
                        rec_name = flat.get("name")
                        if sid not in cluster_member_ids and str(sid) not in cluster_member_ids and (
                            rec_name is None or str(rec_name) not in cluster_member_ids
                        ):
                            continue
                    if wanted_labels is not None:
                        lbl = self._extract_label(flat)
                        if lbl is None or str(lbl).lower() not in wanted_labels:
                            continue
                    kept.append((sid, raw_meta))

                created.append(dst_of[bank])
                target.switch_databank(dst_of[bank])
                old_to_new: dict[int, int] = {}
                new_sid = 0
                for start in range(0, len(kept), 128):
                    chunk = kept[start:start + 128]
                    old_ids = [sid for sid, _ in chunk]
                    data = self._bank_read(bank, sel_addrs, old_ids) if sel_addrs else {}
                    seq_batch, act_batch = [], []
                    for old_sid, raw_meta in chunk:
                        if wanted_addrs is not None and sel_addrs:
                            if not any(old_sid in data.get(a, {}) for a in sel_addrs):
                                continue
                        meta_out = raw_meta
                        if isinstance(raw_meta, dict):
                            meta_out = {**raw_meta, "_source_id": old_sid}
                        seq_batch.append((new_sid, json.dumps(meta_out) if meta_out is not None else None))
                        for a in sel_addrs:
                            tensor = data.get(a, {}).get(old_sid)
                            if tensor is not None:
                                act_batch.append(target._encode(new_sid, a, tensor))
                        old_to_new[old_sid] = new_sid
                        new_sid += 1
                    if seq_batch or act_batch:
                        target._write(seq_batch, act_batch)
                target.next_id = target._count()
                id_maps[bank] = old_to_new
                bank_stats[dst_of[bank]] = {"rows": new_sid, "addresses": sel_addrs}
                total_rows += new_sid

            if include_clusters:
                all_cats = {}
                for raw in self._clusters_list_raw():
                    cat = json.loads(raw)
                    all_cats[str(cat.get("uuid"))] = cat
                if selected_catalog is not None:
                    all_cats[str(selected_catalog.get("uuid"))] = selected_catalog
                for cid, cat in all_cats.items():
                    cbank = str(cat.get("databank") or "")
                    if cbank not in id_maps:
                        continue
                    id_map = id_maps[cbank]
                    remapped_entries = []
                    for entry in cat.get("clusters") or []:
                        if wanted_cids is not None and selected_catalog is not None and cid == str(selected_catalog.get("uuid")):
                            if int(entry["id"]) not in wanted_cids:
                                continue
                        new_mids = []
                        new_midxs = []
                        for mid in entry.get("member_ids") or []:
                            if isinstance(mid, int) and mid in id_map:
                                mapped = id_map[mid]
                                new_mids.append(mapped)
                                new_midxs.append(mapped)
                        if new_mids:
                            remapped_entries.append({
                                **entry,
                                "member_ids": new_mids,
                                "member_indices": new_midxs,
                                "size": len(new_mids),
                            })
                    if remapped_entries:
                        remapped_cat = {
                            **cat,
                            "databank": dst_of[cbank],
                            "store_path": resolved_target,
                            "clusters": remapped_entries,
                        }
                        if same_store:
                            remapped_cat["uuid"] = None
                        target.save_cluster_catalog(remapped_cat)
                        copied_catalogs += 1
            target.flush()
        except Exception:
            if same_store:
                self.flush()
                for d in created:
                    if d in self.list_databank():
                        self._bank_drop(d)
            raise
        finally:
            if same_store:
                if prev_bank in self.list_databank():
                    self.switch_databank(prev_bank)
            else:
                target.close()

        return {
            "path": resolved_target,
            "backend": self._backend_name(),
            "databanks": bank_stats,
            "total_rows": total_rows,
            "cluster_catalogs": copied_catalogs,
            "file_size_bytes": self._path_size_bytes(resolved_target),
        }


def convert(src, dst, databank="default", step=256):
    """Copy one databank between stores of any backend (e.g. old DuckDB file -> new LMDB file)."""
    dst.switch_databank(databank)
    addrs = tuple(src.available_addresses())
    for s in range(0, len(src), step):
        ids = list(range(s, min(s + step, len(src))))
        data = src._read(addrs, ids)
        metas = src.metadata(ids)
        dst._write([(i, json.dumps(m) if m else None) for i, m in zip(ids, metas)],
                   [dst._encode(i, a, data[a][i]) for a in addrs for i in ids])
    dst.next_id = dst._count()
    if dst.load_model_config() is None and src._load_model_config():
        dst._save_model_config(src._load_model_config())

#DUCKDB
import re
from dataclasses import dataclass
from collections import defaultdict

from matformer.matformer_registry import registry
#from matformer.activation_store import ActivationStore, ActivationStoreBaseConfig   # adjust the import path


@registry.register_dataclass("plugin", "activation_store_duckdb")
@dataclass
class ActivationDuckDBStoreConfig(ActivationStoreBaseConfig):
    filename: str = "activations.duckdb"
    threads: int = 23
    memory_limit: str = "350GB"


@registry.register_dataclass("activation_store", "duckdb", default=True)
@dataclass
class ActivationStoreConfig(ActivationDuckDBStoreConfig):
    pass    # distinct class, so it gets its own _matformer_category/_variant


def _resolve_store_filename(filename: str, *, readonly: bool = False) -> str:
    from matformer.utils import matformer_assets
    expanded = os.path.abspath(os.path.expanduser(matformer_assets.expand(str(filename))))
    if not readonly:
        parent = os.path.dirname(expanded)
        if parent:
            os.makedirs(parent, exist_ok=True)
    return expanded


@registry.register("activation_store", "duckdb", "default", requires=["torch", "duckdb"])
@registry.register("plugin", "activation_store_duckdb", "default", requires=["torch", "duckdb"])
class ActivationDuckDBStore(ActivationStore):
    def _open(self, config):
        if duckdb is None:
            raise ImportError("The DuckDB activation store requires 'duckdb': pip install 'matformer[interpretability]'")
        self.readonly = config.readonly
        filename = _resolve_store_filename(config.filename, readonly=config.readonly)
        config.filename = filename
        # read_only connections take a shared lock: several replay processes may open the same
        # file at once, but (like LMDB readonly) nothing can be created nor written.
        self.con = duckdb.connect(filename, read_only=config.readonly)
        for q in (f"PRAGMA threads={config.threads}",
                  f"PRAGMA memory_limit='{config.memory_limit}'",
                  "SET preserve_insertion_order=true"):
            self.con.execute(q)
        if not config.readonly:
            self.con.execute("CREATE TABLE IF NOT EXISTS model_config (config JSON)")

    def _close(self):
        self.con.close()

    def _select_databank(self, name):
        # "default" keeps the original table names, so old DBs open unchanged
        suffix = "" if name == "default" else "__" + re.sub(r"\W", "_", name)
        self.t_act, self.t_seq = f"activation_store{suffix}", f"sequence{suffix}"
        if self.readonly:
            avail = self.list_databank()
            if name not in avail and re.sub(r"\W", "_", name) not in avail:
                raise ValueError(f"Databank '{name}' not found (available: {avail})")
            return    # the databank must already exist: a read-only store cannot create it
        self.con.execute(f"CREATE TABLE IF NOT EXISTS {self.t_seq} (id BIGINT, meta JSON)")
        self.con.execute(f"CREATE TABLE IF NOT EXISTS {self.t_act} "
                         "(sequence_id BIGINT, address VARCHAR, dtype VARCHAR, shape INTEGER[], data BLOB)")

    def list_databank(self):
        names = [r[0] for r in self.con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE 'activation_store%'").fetchall()]
        banks = ["default" if n == "activation_store" else n.removeprefix("activation_store__") for n in names]
        return sorted(banks, key=natural_sort_key)

    def _count(self):
        return self.con.execute(f"SELECT coalesce(max(id) + 1, 0) FROM {self.t_seq}").fetchone()[0]

    def _write(self, seq_rows, act_rows):
        for table, rows, n_cols in ((self.t_seq, seq_rows, 2), (self.t_act, act_rows, 5)):
            if rows:
                placeholders = ", ".join(["?"] * n_cols)
                self.con.executemany(f"INSERT INTO {table} VALUES ({placeholders})", rows)

    def _merge_shard(self, shard_path: str) -> None:
        escaped = shard_path.replace("'", "''")
        self.con.execute(f"ATTACH '{escaped}' AS _mf_shard (READ_ONLY)")
        try:
            rows = self.con.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_catalog = '_mf_shard' AND table_name LIKE 'activation_store%'"
            ).fetchall()
            banks = ["default" if n == "activation_store" else n.removeprefix("activation_store__") for (n,) in rows]
            for bank in sorted(banks, key=natural_sort_key):
                self._select_databank(bank)
                offset = int(self._count())
                self.con.execute(
                    f"INSERT INTO {self.t_seq} SELECT id + ?, meta FROM _mf_shard.{self.t_seq}",
                    [offset],
                )
                self.con.execute(
                    f"INSERT INTO {self.t_act} SELECT sequence_id + ?, address, dtype, shape, data "
                    f"FROM _mf_shard.{self.t_act}",
                    [offset],
                )
        finally:
            self.con.execute("DETACH _mf_shard")
        for extra in (shard_path, shard_path + ".wal"):
            if os.path.exists(extra):
                try:
                    os.remove(extra)
                except OSError:
                    pass

    def _read(self, addresses, ids=None):
        where, params = "address IN (SELECT unnest(?))", [list(addresses)]
        if ids is not None:
            where, params = "sequence_id IN (SELECT unnest(?)) AND " + where, [list(set(ids))] + params
        out = defaultdict(dict)
        for address, sid, dtype, shape, blob in self.con.execute(
                f"SELECT address, sequence_id, dtype, shape, data FROM {self.t_act} WHERE {where}", params).fetchall():
            out[address][sid] = self._decode(dtype, shape, blob)
        return out

    def available_addresses(self):
        return sorted((r[0] for r in self.con.execute(f"SELECT DISTINCT address FROM {self.t_act}").fetchall()),
                      key=natural_sort_key)

    def metadata(self, ids):
        ids = list(ids)
        if not ids:
            return []
        by_id = dict(self.con.execute(f"SELECT id, meta FROM {self.t_seq} WHERE id IN (SELECT unnest(?))", [ids]).fetchall())
        return [json.loads(by_id[i]) if by_id.get(i) else None for i in ids]

    def _load_model_config(self):
        row = self.con.execute("SELECT config FROM model_config").fetchone()
        return row[0] if row else None

    def _save_model_config(self, text):
        self.con.execute("INSERT INTO model_config VALUES (?)", [text])

    def _backend_name(self) -> str:
        return "duckdb"

    @staticmethod
    def _bank_tables(databank: str) -> tuple[str, str]:
        suffix = "" if databank == "default" else "__" + re.sub(r"\W", "_", databank)
        return f"activation_store{suffix}", f"sequence{suffix}"

    def _bank_addresses(self, databank: str) -> list[str]:
        t_act, _ = self._bank_tables(databank)
        return sorted((r[0] for r in self.con.execute(f"SELECT DISTINCT address FROM {t_act}").fetchall()),
                      key=natural_sort_key)

    def _bank_row_count(self, databank: str) -> int:
        _, t_seq = self._bank_tables(databank)
        return int(self.con.execute(f"SELECT count(*) FROM {t_seq}").fetchone()[0])

    def _bank_iter_meta(self, databank: str):
        _, t_seq = self._bank_tables(databank)
        for sid, raw in self.con.execute(f"SELECT id, meta FROM {t_seq} ORDER BY id").fetchall():
            yield int(sid), (json.loads(raw) if raw else None)

    def _bank_slice_meta(self, databank: str, offset: int, limit: int) -> list[tuple[int, object]]:
        _, t_seq = self._bank_tables(databank)
        rows = self.con.execute(f"SELECT id, meta FROM {t_seq} ORDER BY id LIMIT ? OFFSET ?", [int(limit), int(offset)]).fetchall()
        return [(int(sid), (json.loads(raw) if raw else None)) for sid, raw in rows]

    def _bank_row_meta(self, databank: str, sid: int) -> tuple[bool, object]:
        _, t_seq = self._bank_tables(databank)
        row = self.con.execute(f"SELECT meta FROM {t_seq} WHERE id = ?", [int(sid)]).fetchone()
        if row is None:
            return False, None
        return True, (json.loads(row[0]) if row[0] else None)

    def _bank_row_tensor_info(self, databank: str, sid: int) -> dict[str, dict]:
        t_act, _ = self._bank_tables(databank)
        rows = self.con.execute(
            f"SELECT address, dtype, shape FROM {t_act} WHERE sequence_id = ?", [int(sid)]
        ).fetchall()
        info = {}
        for addr, dtype, shape in rows:
            shp = list(shape or [])
            num_tokens = int(shp[0]) if len(shp) >= 2 else (1 if len(shp) == 1 else None)
            info[str(addr)] = {"shape": shp, "dtype": str(dtype), "num_tokens": num_tokens}
        return {k: info[k] for k in sorted(info, key=natural_sort_key)}

    def _bank_has_address(self, databank: str, sid: int, address: str) -> bool:
        t_act, _ = self._bank_tables(databank)
        row = self.con.execute(
            f"SELECT 1 FROM {t_act} WHERE sequence_id = ? AND address = ? LIMIT 1", [int(sid), str(address)]
        ).fetchone()
        return row is not None

    def _bank_read(self, databank: str, addresses, ids=None):
        t_act, _ = self._bank_tables(databank)
        where, params = "address IN (SELECT unnest(?))", [list(addresses)]
        if ids is not None:
            where, params = "sequence_id IN (SELECT unnest(?)) AND " + where, [list(set(ids))] + params
        out = defaultdict(dict)
        for address, sid, dtype, shape, blob in self.con.execute(
                f"SELECT address, sequence_id, dtype, shape, data FROM {t_act} WHERE {where}", params).fetchall():
            out[address][int(sid)] = self._decode(dtype, shape, blob)
        return out

    def _bank_delete_rows(self, databank: str, row_ids: list[int]) -> tuple[int, int]:
        if not row_ids:
            return 0, 0
        t_act, t_seq = self._bank_tables(databank)
        del_rows = int(self.con.execute(
            f"SELECT count(*) FROM {t_seq} WHERE id IN (SELECT unnest(?))", [row_ids]
        ).fetchone()[0])
        del_tensors = int(self.con.execute(
            f"SELECT count(*) FROM {t_act} WHERE sequence_id IN (SELECT unnest(?))", [row_ids]
        ).fetchone()[0])
        self.con.execute(f"DELETE FROM {t_seq} WHERE id IN (SELECT unnest(?))", [row_ids])
        self.con.execute(f"DELETE FROM {t_act} WHERE sequence_id IN (SELECT unnest(?))", [row_ids])
        return del_rows, del_tensors

    def _bank_drop(self, databank: str) -> None:
        t_act, t_seq = self._bank_tables(databank)
        self.con.execute(f"DROP TABLE IF EXISTS {t_act}")
        self.con.execute(f"DROP TABLE IF EXISTS {t_seq}")

    def _has_clusters_table(self) -> bool:
        row = self.con.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name = 'cluster_catalogs'"
        ).fetchone()
        return bool(row and row[0])

    def _clusters_put(self, catalog_uuid: str, payload_json: str) -> None:
        self.con.execute("CREATE TABLE IF NOT EXISTS cluster_catalogs (uuid VARCHAR PRIMARY KEY, payload JSON)")
        self.con.execute("INSERT OR REPLACE INTO cluster_catalogs VALUES (?, ?)", [catalog_uuid, payload_json])

    def _clusters_get(self, catalog_uuid: str):
        if not self._has_clusters_table():
            return None
        row = self.con.execute("SELECT payload FROM cluster_catalogs WHERE uuid = ?", [catalog_uuid]).fetchone()
        return row[0] if row else None

    def _clusters_list_raw(self) -> list[str]:
        if not self._has_clusters_table():
            return []
        return [r[0] for r in self.con.execute("SELECT payload FROM cluster_catalogs").fetchall() if r[0]]

    def _clusters_delete(self, catalog_uuid: str) -> bool:
        if not self._has_clusters_table():
            return False
        existed = self.con.execute("SELECT 1 FROM cluster_catalogs WHERE uuid = ?", [catalog_uuid]).fetchone() is not None
        if existed:
            self.con.execute("DELETE FROM cluster_catalogs WHERE uuid = ?", [catalog_uuid])
        return existed

    def _has_artifacts_table(self) -> bool:
        row = self.con.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name = 'artifacts'"
        ).fetchone()
        return bool(row and row[0])

    def _artifact_put(self, kind: str, key: str, meta_json: str, blob: bytes) -> None:
        self.con.execute(
            "CREATE TABLE IF NOT EXISTS artifacts (kind VARCHAR, key VARCHAR, meta JSON, data BLOB, PRIMARY KEY (kind, key))"
        )
        self.con.execute(
            "INSERT OR REPLACE INTO artifacts VALUES (?, ?, ?, ?)",
            [kind, key, meta_json, bytes(blob or b"")],
        )

    def _artifact_get(self, kind: str, key: str):
        if not self._has_artifacts_table():
            return None
        row = self.con.execute(
            "SELECT meta, data FROM artifacts WHERE kind = ? AND key = ?", [kind, key]
        ).fetchone()
        return (row[0], bytes(row[1]) if row[1] is not None else b"") if row else None

    def _artifact_list_meta(self, kind: str) -> list[tuple[str, str]]:
        if not self._has_artifacts_table():
            return []
        rows = self.con.execute(
            "SELECT key, meta FROM artifacts WHERE kind = ?", [kind]
        ).fetchall()
        return [(str(k), str(m) if m is not None else "{}") for k, m in rows]

    def _artifact_delete(self, kind: str, key: str) -> bool:
        if not self._has_artifacts_table():
            return False
        existed = self.con.execute(
            "SELECT 1 FROM artifacts WHERE kind = ? AND key = ?", [kind, key]
        ).fetchone() is not None
        if existed:
            self.con.execute("DELETE FROM artifacts WHERE kind = ? AND key = ?", [kind, key])
        return existed


# lmdb
import json, re, struct
from collections import defaultdict
from dataclasses import dataclass

import lmdb

from matformer.matformer_registry import registry
#from matformer.activation_store import ActivationStore, ActivationStoreBaseConfig


@registry.register_dataclass("plugin", "activation_store_lmdb")
@dataclass
class ActivationLMDBStoreConfig(ActivationStoreBaseConfig):
    filename: str = "activations.lmdb"
    preload: bool = False         # point reads are cheap: no need to hold the databank in RAM
    map_size: int = 1 << 42       # max size in bytes (4 TB); sparse, so it costs nothing until used


@registry.register_dataclass("activation_store", "lmdb")
@dataclass
class ActivationStoreLMDBConfig(ActivationLMDBStoreConfig):
    pass


def _key(sid, address=b""):
    return struct.pack(">Q", sid) + address           # big-endian: byte order == numeric order


@registry.register("activation_store", "lmdb", "default", requires=["torch", "lmdb"])
@registry.register("plugin", "activation_store_lmdb", "default", requires=["torch", "lmdb"])
class ActivationLMDBStore(ActivationStore):
    """Layout: one sub-db per databank and kind. act__<name>: key = sid(8B) + address, value = header + raw bytes.
    seq__<name>: key = sid, value = meta json. model_config: the stamped model config."""

    def _open(self, config):
        self.readonly = config.readonly
        filename = _resolve_store_filename(config.filename, readonly=config.readonly)
        config.filename = filename
        self.env = lmdb.open(filename, subdir=False, readonly=config.readonly, max_dbs=256,
                             map_size=config.map_size, readahead=False, meminit=False)
        self.cfg_db = self.env.open_db(b"model_config", create=not config.readonly)

    def _close(self):
        if not self.readonly:                 # a read-only env has nothing to flush and sync() would fail
            self.env.sync()
        self.env.close()

    def _select_databank(self, name):
        clean = re.sub(r"\W", "_", name)
        create = not self.readonly
        try:
            self.act_db = self.env.open_db(f"act__{clean}".encode(), create=create)
            self.seq_db = self.env.open_db(f"seq__{clean}".encode(), create=create)
        except lmdb.NotFoundError as exc:
            avail = self.list_databank()
            raise ValueError(f"Databank '{name}' not found (available: {avail})") from exc

    def list_databank(self):
        with self.env.begin() as txn:                  # sub-db names are the keys of the main db
            banks = [k.decode().removeprefix("act__") for k, _ in txn.cursor() if k.startswith(b"act__")]
        return sorted(banks, key=natural_sort_key)

    def _count(self):
        with self.env.begin(db=self.seq_db) as txn:
            cur = txn.cursor()
            return struct.unpack(">Q", cur.key())[0] + 1 if cur.last() else 0

    # value = 2-byte header length + json [dtype, shape] + raw bytes
    @staticmethod
    def _pack(dtype, shape, raw):
        head = json.dumps([dtype, shape]).encode()
        return struct.pack(">H", len(head)) + head + raw

    def _unpack(self, value):
        n = struct.unpack(">H", value[:2])[0]
        dtype, shape = json.loads(bytes(value[2:2 + n]))
        return self._decode(dtype, shape, value[2 + n:])      # _decode copies: the buffer dies with the txn

    def _write(self, seq_rows, act_rows):
        seq = sorted((_key(i), (m or "null").encode()) for i, m in seq_rows)
        act = sorted((_key(sid, a.encode()), self._pack(dt, shape, raw)) for sid, a, dt, shape, raw in act_rows)
        with self.env.begin(write=True) as txn:               # one atomic transaction per flush
            txn.cursor(self.seq_db).putmulti(seq)
            txn.cursor(self.act_db).putmulti(act)

    def _merge_shard(self, shard_path: str) -> None:
        src_env = lmdb.open(shard_path, subdir=False, readonly=True, lock=False, max_dbs=256, readahead=False)
        try:
            with src_env.begin() as txn:
                banks = [k.decode().removeprefix("act__") for k, _ in txn.cursor() if k.startswith(b"act__")]
            for bank in sorted(banks, key=natural_sort_key):
                self._select_databank(bank)
                offset = int(self._count())
                clean = re.sub(r"\W", "_", bank)
                src_seq = src_env.open_db(f"seq__{clean}".encode(), create=False)
                src_act = src_env.open_db(f"act__{clean}".encode(), create=False)
                seq_items, act_items = [], []
                with src_env.begin() as stxn:
                    for k, v in stxn.cursor(db=src_seq):
                        new_sid = struct.unpack(">Q", k[:8])[0] + offset
                        seq_items.append((struct.pack(">Q", new_sid), bytes(v)))
                    for k, v in stxn.cursor(db=src_act):
                        new_sid = struct.unpack(">Q", k[:8])[0] + offset
                        act_items.append((struct.pack(">Q", new_sid) + bytes(k[8:]), bytes(v)))
                if seq_items or act_items:
                    with self.env.begin(write=True) as dtxn:
                        if seq_items:
                            dtxn.cursor(self.seq_db).putmulti(seq_items)
                        if act_items:
                            dtxn.cursor(self.act_db).putmulti(act_items)
        finally:
            src_env.close()
        for extra in (shard_path, shard_path + "-lock"):
            if os.path.exists(extra):
                try:
                    os.remove(extra)
                except OSError:
                    pass

    def _read(self, addresses, ids=None):
        out = defaultdict(dict)
        with self.env.begin(db=self.act_db, buffers=True) as txn:
            if ids is None:                                    # full scan; values of other addresses are never touched
                wanted = set(addresses)
                for k, v in txn.cursor():
                    address = bytes(k[8:]).decode()
                    if address in wanted:
                        out[address][struct.unpack(">Q", k[:8])[0]] = self._unpack(v)
            else:                                              # point lookups
                for sid in set(ids):
                    for a in addresses:
                        v = txn.get(_key(sid, a.encode()))
                        if v is not None:
                            out[a][sid] = self._unpack(v)
        return out

    def available_addresses(self):
        with self.env.begin(db=self.act_db, buffers=True) as txn:
            cur = txn.cursor()
            if not cur.first():
                return []
            first, addresses = bytes(cur.key()[:8]), []
            for k in cur.iternext(values=False):
                if bytes(k[:8]) != first:
                    break
                addresses.append(bytes(k[8:]).decode())
            return sorted(addresses, key=natural_sort_key)

    def metadata(self, ids):
        with self.env.begin(db=self.seq_db) as txn:
            return [json.loads(txn.get(_key(i)) or b"null") for i in ids]

    def _load_model_config(self):
        with self.env.begin(db=self.cfg_db) as txn:
            v = txn.get(b"config")
            return v.decode() if v else None

    def _save_model_config(self, text):
        with self.env.begin(db=self.cfg_db, write=True) as txn:
            txn.put(b"config", text.encode())

    def _backend_name(self) -> str:
        return "lmdb"

    def _open_bank_dbs(self, databank: str):
        clean = re.sub(r"\W", "_", databank)
        try:
            act_db = self.env.open_db(f"act__{clean}".encode(), create=False)
            seq_db = self.env.open_db(f"seq__{clean}".encode(), create=False)
            return act_db, seq_db
        except lmdb.NotFoundError as exc:
            raise ValueError(f"Databank '{databank}' not found (available: {self.list_databank()})") from exc

    def _bank_addresses(self, databank: str) -> list[str]:
        act_db, _ = self._open_bank_dbs(databank)
        with self.env.begin(db=act_db, buffers=True) as txn:
            cur = txn.cursor()
            if not cur.first():
                return []
            first, addresses = bytes(cur.key()[:8]), []
            for k in cur.iternext(values=False):
                if bytes(k[:8]) != first:
                    break
                addresses.append(bytes(k[8:]).decode())
            return sorted(addresses, key=natural_sort_key)

    def _bank_row_count(self, databank: str) -> int:
        _, seq_db = self._open_bank_dbs(databank)
        with self.env.begin(db=seq_db) as txn:
            return int(txn.stat(seq_db)["entries"])

    def _bank_iter_meta(self, databank: str):
        _, seq_db = self._open_bank_dbs(databank)
        with self.env.begin(db=seq_db, buffers=True) as txn:
            for k, v in txn.cursor():
                yield struct.unpack(">Q", k)[0], json.loads(bytes(v) or b"null")

    def _bank_slice_meta(self, databank: str, offset: int, limit: int) -> list[tuple[int, object]]:
        _, seq_db = self._open_bank_dbs(databank)
        rows = []
        with self.env.begin(db=seq_db, buffers=True) as txn:
            cur = txn.cursor()
            if not cur.first():
                return []
            skipped = 0
            while skipped < offset:
                if not cur.next():
                    return []
                skipped += 1
            for k, v in cur.iternext():
                if len(rows) >= limit:
                    break
                rows.append((struct.unpack(">Q", k)[0], json.loads(bytes(v) or b"null")))
        return rows

    def _bank_row_meta(self, databank: str, sid: int) -> tuple[bool, object]:
        _, seq_db = self._open_bank_dbs(databank)
        with self.env.begin(db=seq_db) as txn:
            v = txn.get(_key(sid))
            if v is None:
                return False, None
            return True, json.loads(v or b"null")

    def _bank_row_tensor_info(self, databank: str, sid: int) -> dict[str, dict]:
        act_db, _ = self._open_bank_dbs(databank)
        prefix = _key(sid)
        info = {}
        with self.env.begin(db=act_db, buffers=True) as txn:
            cur = txn.cursor()
            if cur.set_range(prefix):
                for k, v in cur.iternext():
                    if bytes(k[:8]) != prefix:
                        break
                    addr = bytes(k[8:]).decode()
                    n = struct.unpack(">H", v[:2])[0]
                    dtype, shape = json.loads(bytes(v[2:2 + n]))
                    num_tokens = int(shape[0]) if len(shape) >= 2 else (1 if len(shape) == 1 else None)
                    info[addr] = {"shape": list(shape), "dtype": str(dtype), "num_tokens": num_tokens}
        return {k: info[k] for k in sorted(info, key=natural_sort_key)}

    def _bank_has_address(self, databank: str, sid: int, address: str) -> bool:
        act_db, _ = self._open_bank_dbs(databank)
        with self.env.begin(db=act_db, buffers=True) as txn:
            return txn.get(_key(sid, str(address).encode())) is not None

    def _bank_read(self, databank: str, addresses, ids=None):
        act_db, _ = self._open_bank_dbs(databank)
        out = defaultdict(dict)
        with self.env.begin(db=act_db, buffers=True) as txn:
            if ids is None:
                wanted = set(addresses)
                for k, v in txn.cursor():
                    address = bytes(k[8:]).decode()
                    if address in wanted:
                        out[address][struct.unpack(">Q", k[:8])[0]] = self._unpack(v)
            else:
                for sid in set(ids):
                    for a in addresses:
                        v = txn.get(_key(sid, a.encode()))
                        if v is not None:
                            out[a][sid] = self._unpack(v)
        return out

    def _bank_delete_rows(self, databank: str, row_ids: list[int]) -> tuple[int, int]:
        if not row_ids:
            return 0, 0
        act_db, seq_db = self._open_bank_dbs(databank)
        del_rows, del_tensors = 0, 0
        with self.env.begin(write=True) as txn:
            for sid in row_ids:
                prefix = _key(sid)
                if txn.delete(prefix, db=seq_db):
                    del_rows += 1
                cur = txn.cursor(act_db)
                if cur.set_range(prefix):
                    while True:
                        k = cur.key()
                        if not k or bytes(k[:8]) != prefix:
                            break
                        if cur.delete():
                            del_tensors += 1
                        else:
                            break
        return del_rows, del_tensors

    def _bank_drop(self, databank: str) -> None:
        act_db, seq_db = self._open_bank_dbs(databank)
        with self.env.begin(write=True) as txn:
            txn.drop(act_db, delete=True)
            txn.drop(seq_db, delete=True)

    def _clusters_put(self, catalog_uuid: str, payload_json: str) -> None:
        db = self.env.open_db(b"clusters", create=True)
        with self.env.begin(db=db, write=True) as txn:
            txn.put(catalog_uuid.encode(), payload_json.encode())

    def _clusters_get(self, catalog_uuid: str):
        try:
            db = self.env.open_db(b"clusters", create=False)
        except lmdb.NotFoundError:
            return None
        with self.env.begin(db=db) as txn:
            v = txn.get(catalog_uuid.encode())
            return v.decode() if v is not None else None

    def _clusters_list_raw(self) -> list[str]:
        try:
            db = self.env.open_db(b"clusters", create=False)
        except lmdb.NotFoundError:
            return []
        with self.env.begin(db=db) as txn:
            return [v.decode() for _, v in txn.cursor()]

    def _clusters_delete(self, catalog_uuid: str) -> bool:
        try:
            db = self.env.open_db(b"clusters", create=False)
        except lmdb.NotFoundError:
            return False
        with self.env.begin(db=db, write=True) as txn:
            return bool(txn.delete(catalog_uuid.encode()))

    def _artifact_put(self, kind: str, key: str, meta_json: str, blob: bytes) -> None:
        meta_db = self.env.open_db(b"artifacts_meta", create=True)
        data_db = self.env.open_db(b"artifacts_data", create=True)
        full_key = f"{kind}\x00{key}".encode()
        with self.env.begin(write=True) as txn:
            txn.put(full_key, meta_json.encode(), db=meta_db)
            txn.put(full_key, bytes(blob or b""), db=data_db)

    def _artifact_get(self, kind: str, key: str):
        try:
            meta_db = self.env.open_db(b"artifacts_meta", create=False)
            data_db = self.env.open_db(b"artifacts_data", create=False)
        except lmdb.NotFoundError:
            return None
        full_key = f"{kind}\x00{key}".encode()
        with self.env.begin() as txn:
            meta_b = txn.get(full_key, db=meta_db)
            if meta_b is None:
                return None
            data_b = txn.get(full_key, db=data_db) or b""
            return meta_b.decode(), bytes(data_b)

    def _artifact_list_meta(self, kind: str) -> list[tuple[str, str]]:
        try:
            meta_db = self.env.open_db(b"artifacts_meta", create=False)
        except lmdb.NotFoundError:
            return []
        prefix = f"{kind}\x00".encode()
        out = []
        with self.env.begin(db=meta_db) as txn:
            cur = txn.cursor()
            if cur.set_range(prefix):
                for k, v in cur.iternext():
                    if not k.startswith(prefix):
                        break
                    out.append((k[len(prefix):].decode(), v.decode()))
        return out

    def _artifact_delete(self, kind: str, key: str) -> bool:
        try:
            meta_db = self.env.open_db(b"artifacts_meta", create=False)
            data_db = self.env.open_db(b"artifacts_data", create=False)
        except lmdb.NotFoundError:
            return False
        full_key = f"{kind}\x00{key}".encode()
        with self.env.begin(write=True) as txn:
            removed = bool(txn.delete(full_key, db=meta_db))
            txn.delete(full_key, db=data_db)
            return removed


def list_store_databanks(filename: str, backend: str = "lmdb") -> list[str]:
    filename = _resolve_store_filename(filename, readonly=True)
    backend = str(backend or "lmdb").lower()
    if backend == "lmdb":
        env = lmdb.open(filename, subdir=False, readonly=True, max_dbs=256, lock=False, readahead=False)
        try:
            with env.begin() as txn:
                banks = [k.decode().removeprefix("act__") for k, _ in txn.cursor() if k.startswith(b"act__")]
            return sorted(banks, key=natural_sort_key)
        finally:
            env.close()
    if backend == "duckdb":
        if duckdb is None:
            raise ImportError("The DuckDB activation store requires 'duckdb': pip install 'matformer[interpretability]'")
        con = duckdb.connect(filename, read_only=True)
        try:
            names = [r[0] for r in con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_name LIKE 'activation_store%'").fetchall()]
            banks = ["default" if n == "activation_store" else n.removeprefix("activation_store__") for n in names]
            return sorted(banks, key=natural_sort_key)
        finally:
            con.close()
    raise ValueError(f"Unknown activation store backend '{backend}'")
