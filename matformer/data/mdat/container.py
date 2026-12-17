from __future__ import annotations

import json
import math
import os
import queue
import shutil
import struct
import threading
import time
from bisect import bisect_right
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from tqdm import tqdm
except:
    pass
from torch.utils.data import IterableDataset

from .mdat import MDat
from .mdat_common import (
    DatasetMissesStrategy,
    DatasetNotFound,
    MDatAlreadyPresent,
    MDatIsReadOnly,
    MDatNotFound,
    MDatNotShuffled,
    NameAlreadyUsed,
    RandomPermutator,
    TooManyDatasets,
    TransformFunctionNotFound,
    is_mdat_catalog_folder,
    json_dumps_bytes,
    sanify_name,
)
from .sql_database import DatabaseManager
from .strategy import PretokenizationStrategy
from .transforms import TransformFunction, resolve_transform_source
from matformer.utils import env_variables as env

MDAT_ROOT_ENV = 'MATFORMER_MDAT_ROOT'


class _ShuffleFileReader:
    """Owns the read handle on the active view's shuffle pointer file."""

    def __init__(self, path: str, struct_format: str):
        self.path = path
        self.struct_format = struct_format
        self.struct_size = struct.calcsize(struct_format)
        self._f = None

    def _ensure_open(self):
        if self._f is None:
            self._f = open(self.path, 'rb')

    def seek_document(self, index: int):
        self._ensure_open()
        self._f.seek(index * self.struct_size)

    def read_pair(self) -> Optional[tuple]:
        self._ensure_open()
        data = self._f.read(self.struct_size)
        if not data or len(data) < self.struct_size:
            return None
        return struct.unpack(self.struct_format, data)

    def read_pair_at(self, index: int) -> Optional[tuple]:
        """Random-access read of pointer at `index` without disturbing the sequential cursor."""
        self._ensure_open()
        data = os.pread(self._f.fileno(), self.struct_size, index * self.struct_size)
        if not data or len(data) < self.struct_size:
            return None
        return struct.unpack(self.struct_format, data)

    def close(self):
        if self._f is not None:
            try:
                self._f.close()
            except Exception:
                pass
            self._f = None


class MDatContainer(IterableDataset):
    DB_FILENAME = 'mdat_container.db'
    LEGACY_DB_FILENAME = 'mdat.db'  # will be removed
    DEFAULT_DSMAP_BITS = env.MDAT_DEFAULT_DSMAP_BITS

    # Directory structure:
    DATASETS_DIR = 'datasets'
    SHUFFLING_DIR = 'shuffling'
    VIEWS_DIR = 'views'
    PRETOK_DIR = 'pretok'
    FUNCTIONS_DIR = 'functions'

    _linked_container_cache: Dict[str, 'MDatContainer'] = {}

    def __init__(self) -> None:
        self._cached_length = None
        self.manifest: Dict[str, Any] = {}
        self.loaded_datasets: Dict[str, MDat] = {}
        self.pretok_strategies: Dict[str, Any] = {}
        self.readonly: bool = False
        self.current_strategy = None
        self.total_documents = 0
        self.total_tokens = None
        self.total_chunks = None
        self.total_divided_chunks = None
        self.chunk_multiplier = 1
        self._shuffle_reader: Optional[_ShuffleFileReader] = None
        self._active_view_shuffled = False
        self._current_doc_index: Optional[int] = None
        self._pending_partials: List[tuple] = []
        self._pending_docs: List[int] = []
        self._prefetch_error: Optional[BaseException] = None
        self.wants_metadata: bool = False
        self.label_column: Optional[str] = None
        self.label_resolver = None
        self.token_label_column: Optional[str] = None
        self.extra_columns: List[str] = []
        self.emit_modality_mask: bool = False

    @property
    def loaded_submdats(self) -> Dict[str, MDat]:
        return self.loaded_datasets

    @loaded_submdats.setter
    def loaded_submdats(self, value: Dict[str, MDat]) -> None:
        self.loaded_datasets = value

    def _get_manifest_attr(self, key: str, default: Any = None) -> Any:
        return self.manifest.get(key, default)

    def _set_manifest_attr(self, key: str, value: Any, save: bool = False) -> None:
        self.manifest[key] = value
        if save:
            self.db.update_manifest(self.manifest)

    @classmethod
    def load_dataset(cls, path: str, shuffle: bool = False,
                     ds_view: Optional[str] = None, distributed: bool = False,
                     readonly: bool = False, create_if_not_existent: bool = False,
                     batch_size: Optional[int] = None,
                     prefetch_buffer: int = env.MDAT_PREFETCH_BUFFER) -> 'MDatContainer':
        instance = cls()
        instance._set_paths(path)
        instance.readonly = readonly
        instance._cached_length = None
        instance.dist = None
        instance.batch_size = batch_size
        instance.prefetch_buffer = prefetch_buffer
        if instance._container_db_path() is not None:
            instance.db = DatabaseManager(instance.db_path)
            instance.db.connect()
            instance.manifest = instance.db.get_manifest()
            instance.pretok_strategies = {}
            if distributed:
                instance._set_distributed_training()
            else:
                instance.dist = False
                instance.world_size = 1
                instance.rank_size = 0
            instance.set_view(ds_view if ds_view is not None else 'default')
            if shuffle and not instance._active_view_shuffled:
                struct_format = instance.shuffle(instance.current_view)
                instance.db.update_view_row(instance.current_view, {'shuffle_struct_format': struct_format})
                instance._active_view_shuffled = True
            instance.check_linked_datasets()
            instance.set_iteration_modality('document', with_meta=True)
        else:
            if create_if_not_existent:
                return cls.create_new(path=path, overwrite=False)
            raise MDatNotFound(f"MDat container not found at {path}")
        return instance

    @classmethod
    def load_catalog(cls, path: str, readonly: bool = False) -> 'MDatContainer':
        """
        Open only the catalog of a container/dataset folder: no views, no
        storage (LMDB) environments. Used for linked datasets.
        """
        instance = cls()
        instance._set_paths(path)
        instance.readonly = readonly
        instance.dist = False
        instance.world_size = 1
        instance.rank_size = 0
        db_path = instance._container_db_path()
        if db_path is None:
            raise MDatNotFound(f"No container catalog found at {path}")
        instance.db = DatabaseManager(db_path)
        instance.db.connect()
        instance.manifest = instance.db.get_manifest()
        instance.current_view = None
        instance._active_view = None
        instance._active_view_shuffled = False
        instance.batch_size = None
        instance.prefetch_buffer = 0
        return instance

    @classmethod
    def create_new(cls, path: str, overwrite: bool = False,
                   dsmap_bits: int = None, modalities: Optional[list] = None) -> 'MDatContainer':
        if dsmap_bits is None:
            dsmap_bits = cls.DEFAULT_DSMAP_BITS
        modalities = ['text'] if modalities is None else list(modalities)

        instance = cls()
        instance._set_paths(path)
        instance.readonly = False

        if instance.dataset_exists():
            if not overwrite:
                raise MDatAlreadyPresent(f"Container already exists at {path}")
            else:
                shutil.rmtree(instance.mdat_path)

        instance._create_directory_structure()

        instance.db = DatabaseManager(instance.db_path)
        instance.db.connect()
        instance.db._initialize_db()
        instance.db.create_manifest(dsmap_bits, modalities)
        instance.db.add_view('default')

        return cls.load_dataset(path, readonly=False)

    def _container_db_path(self) -> Optional[str]:
        new_path = os.path.join(self.mdat_path, self.DB_FILENAME)
        if os.path.exists(new_path):
            return new_path
        legacy_path = os.path.join(self.mdat_path, self.LEGACY_DB_FILENAME)
        if os.path.exists(legacy_path):
            return legacy_path
        return None

    def _set_paths(self, path: str) -> None:
        self.mdat_path = path
        resolved = self._container_db_path()
        self.db_path = resolved if resolved is not None else os.path.join(path, self.DB_FILENAME)
        self.pretok_path = os.path.join(path, self.PRETOK_DIR)
        self.dataset_path = os.path.join(path, self.DATASETS_DIR)
        self.views_path = os.path.join(path, self.VIEWS_DIR)
        self.shuffling_path = os.path.join(path, self.SHUFFLING_DIR)
        self.functions_path = os.path.join(path, self.FUNCTIONS_DIR)

    def dataset_exists(self) -> bool:
        """Check if a container catalog exists at this path."""
        return self._container_db_path() is not None

    def close(self):
        """Release all resources: shuffle reader, LMDB storage/pretok environments
        (ref-counted) and the catalog connection. After close() the same
        folder can be reopened writable in the same process."""
        self.stop_prefetch()
        for sbm in list(getattr(self, 'loaded_submdats', {}).values()):
            if sbm is not None:
                try:
                    sbm._close_storage_dbs(_type='all')
                except Exception:
                    pass
        self.loaded_submdats = {}
        reader = getattr(self, '_shuffle_reader', None)
        if reader is not None:
            reader.close()
            self._shuffle_reader = None
        if getattr(self, 'db', None) is not None:
            try:
                if self.db.conn is not None:
                    self.db.conn.close()
            except Exception:
                pass
            self.db.conn = None
        resolved = os.path.realpath(getattr(self, 'mdat_path', ''))
        if MDatContainer._linked_container_cache.get(resolved) is self:
            del MDatContainer._linked_container_cache[resolved]

    def _create_directory_structure(self) -> None:
        os.makedirs(self.mdat_path, exist_ok=True)
        os.makedirs(self.dataset_path, exist_ok=True)
        os.makedirs(self.shuffling_path, exist_ok=True)
        os.makedirs(self.views_path, exist_ok=True)
        os.makedirs(self.pretok_path, exist_ok=True)
        os.makedirs(self.functions_path, exist_ok=True)

    def __getitem__(self, dataset_name: str) -> MDat:
        if hasattr(self, 'loaded_datasets') and dataset_name in self.loaded_datasets:
            return self.loaded_datasets[dataset_name]
        raise DatasetNotFound(f"Dataset '{dataset_name}' not found or not loaded in the current view.")

    def get_current_document(self) -> Any:
        return self.current_document

    def _set_distributed_training(self) -> None:
        try:
            import torch.distributed as dist
            torch_dist_available = True
        except Exception:
            torch_dist_available = False
        if torch_dist_available and dist.is_available() and dist.is_initialized():
            self.dist = True
            self.world_size = dist.get_world_size()
            self.rank_size = dist.get_rank()
        else:
            self.dist = False
            self.world_size = 1
            self.rank_size = 0

    # ---------------------------------------------------- datasets loading
    # LEGACY_INTERNAL_COMPAT: internal datasets (folder under <container>/datasets/)
    # are kept for standalone mini-containers and legacy containers.
    def _ensure_loaded(self, name: str) -> MDat:
        ds = self.loaded_datasets.get(name)
        if ds is None:
            self._load_dataset_entry(name)
            ds = self.loaded_datasets[name]
        return ds

    def _load_dataset_entry(self, name: str) -> None:
        row = self.db.get_dataset_row(name)
        if row.get('source_rel_path'):
            self.loaded_datasets[name] = self._load_linked_dataset(name, row)
        else:
            self.loaded_datasets[name] = MDat.load_dataset(self, name)

    def _populate_datasets(self) -> None:
        self.total_documents = self._view_expected_documents(self.current_view)
        view_data = self.db.ask_view(view=self.current_view, keys=['preserved_datasets', 'partial_datasets'])
        for ds_id in view_data['preserved_datasets'] + view_data['partial_datasets']:
            name = self.db.get_dsmap(key='id', value=ds_id)
            if self.loaded_datasets.get(name) is not None:
                continue
            self._load_dataset_entry(name)

    # LEGACY_INTERNAL_COMPAT: prefer MDat.create_standalone() + container.link_dataset()
    def add_dataset(self, dataset_name: str, compression_levels: Optional[Dict] = None, map_sizes: Optional[Dict] = None,
                    db_types: Optional[List[str]] = None, data_type: str = 'text', data_key: str = 'text',
                    modality: str = 'text', hybrid_data: Optional[List] = None,
                    columns: Optional[List[Any]] = None,
                    reshuffle: bool = False, round_robin_insertion: bool = False, reshuffle_at_the_end: bool = False,
                    raw: bool = False) -> MDat:
        if self.readonly:
            raise MDatIsReadOnly
        self._check_dsmap_capacity()
        if dataset_name in self.list_datasets():
            raise NameAlreadyUsed(f"Dataset name '{dataset_name}' already used")
        is_raw = bool(raw) or data_key is None
        self.loaded_datasets[dataset_name] = None
        new = MDat.create_dataset(self, dataset_name=dataset_name,
                                  compression_levels=compression_levels or {},
                                  map_sizes=map_sizes or {},
                                  db_types=(['meta'] if is_raw else ['meta', 'data']) if db_types is None else db_types,
                                  data_type='raw' if is_raw else data_type,
                                  data_key=None if is_raw else data_key,
                                  modality=modality, hybrid_data=hybrid_data or [],
                                  columns=columns, raw=is_raw)
        self.loaded_datasets[dataset_name] = new
        return new

    def _check_dsmap_capacity(self):
        max_datasets = 255 if self._get_manifest_attr('dsmap_bits', 8) == 8 else 65535
        if self.db.get_dsmap('max_id') >= max_datasets:
            raise TooManyDatasets

    def list_datasets(self) -> List[str]:
        return list(self.db.get_dsmap(key='name').keys())

    def get_dataset(self, dataset_name: str) -> MDat:
        if dataset_name in self.loaded_datasets:
            return self.loaded_datasets[dataset_name]
        raise DatasetNotFound(f"Dataset '{dataset_name}' is not loaded")

    # Legacy compatibility aliases
    list_submdat = list_datasets
    get_submdat = get_dataset
    add_submdat = add_dataset
    _load_submdat = _load_dataset_entry
    _populate_submdat = _populate_datasets

    # ---------------------------------------------------- linked datasets
    def link_dataset(self, path: str, alias: str = None) -> Dict[str, Any]:
        if self.readonly:
            raise MDatIsReadOnly
        resolved = os.path.realpath(path)
        if not is_mdat_catalog_folder(resolved):
            raise MDatNotFound(f"No dataset catalog (mdat_container.db / mdat.db) found at {path}")
        ext = self._open_linked_container(resolved)
        ext_names = ext.list_datasets()
        if len(ext_names) != 1:
            raise ValueError(f"{path} is not a standalone dataset folder ({len(ext_names)} datasets found). Use a folder created with MDat.create_standalone().")
        ext_name = ext_names[0]
        alias = sanify_name(alias or ext_name)
        if alias in self.list_datasets():
            raise NameAlreadyUsed(f"Dataset name '{alias}' already used in this container")
        self._check_dsmap_capacity()

        ext_row = ext.db.get_dataset_row(ext_name)
        uuid = ext_row.get('uuid')
        if not uuid:
            import uuid as uuid_lib
            uuid = uuid_lib.uuid4().hex
            ext.db.update_dataset_row(ext_row['ds_map_id'], {'uuid': uuid})
        stored_rel = self._store_relative_link(resolved)
        local_id = self.db.add_dataset_link(
            alias, stored_rel, uuid=uuid,
            data_type=ext_row.get('data_type'), modality=ext_row.get('modality'),
            data_key=ext_row.get('data_key'),
            document_number=ext_row.get('document_number') or 0,
            generation=ext_row.get('generation') or 0,
            default_transform_fn=ext_row.get('default_transform_fn'),
        )
        self._mirror_linked_dataset(local_id, ext, ext_name)
        self._update_default_view(local_id)
        self._refresh_active_view()
        return self.db.get_dataset_row(local_id)

    def relink_dataset(self, alias: str, new_path: str) -> Dict[str, Any]:
        """Update the relative link of an existing linked dataset after moving its folder."""
        if self.readonly:
            raise MDatIsReadOnly
        row = self.db.get_dataset_row(alias)
        if not row:
            raise DatasetNotFound(f"Dataset '{alias}' not found in this container")
        if not row.get('source_rel_path'):
            raise ValueError(f"'{alias}' is an internal dataset, not a linked dataset.")
        resolved = os.path.realpath(new_path)
        if not is_mdat_catalog_folder(resolved):
            raise MDatNotFound(f"No dataset catalog found at {new_path}")
        ext = self._open_linked_container(resolved)
        ext_names = ext.list_datasets()
        if len(ext_names) != 1:
            raise ValueError(f"{new_path} is not a standalone dataset folder ({len(ext_names)} datasets found).")
        ext_name = ext_names[0]
        ext_row = ext.db.get_dataset_row(ext_name)
        stored_rel = self._store_relative_link(resolved)
        old_ds = self.loaded_datasets.pop(alias, None)
        if old_ds is not None:
            old_ds._close_storage_dbs(_type='all')
        self.db.update_dataset_row(row['ds_map_id'], {
            'source_rel_path': stored_rel,
            'uuid': ext_row.get('uuid') or row.get('uuid'),
            'document_number': ext_row.get('document_number') or 0,
            'generation': ext_row.get('generation') or 0,
        })
        self._mirror_linked_dataset(row['ds_map_id'], ext, ext_name)
        self._refresh_active_view()
        return self.db.get_dataset_row(row['ds_map_id'])

    def unlink_dataset(self, alias: str, auto_repair: bool = False) -> None:
        if self.readonly:
            raise MDatIsReadOnly
        row = self.db.get_dataset_row(alias)
        if not row:
            raise DatasetNotFound(f"Dataset '{alias}' not found in this container")
        if not row.get('source_rel_path'):
            raise ValueError(f"'{alias}' is an internal dataset. Use remove_dataset(..., delete_data=True) instead.")
        ds = self.loaded_datasets.pop(alias, None)
        if ds is not None:
            ds._close_storage_dbs(_type='all')
        self.db.remove_dataset(row['ds_map_id'])
        self._refresh_active_view()
        if auto_repair:
            self.repair()
        else:
            print(f"Unlinked dataset '{alias}'. Shuffle files/views that referenced it are now invalid: run repair() to rebuild them.")

    def remove_dataset(self, dataset_name: str, delete_data: bool = False, auto_repair: bool = False) -> None:
        if self.readonly:
            raise MDatIsReadOnly
        row = self.db.get_dataset_row(dataset_name)
        if not row:
            raise DatasetNotFound(f"Dataset '{dataset_name}' not found in this container")
        if row.get('source_rel_path'):
            self.unlink_dataset(dataset_name, auto_repair=auto_repair)
            return
        ds = self.loaded_datasets.pop(dataset_name, None)
        if ds is not None:
            ds._close_storage_dbs(_type='all')
        if delete_data:
            shutil.rmtree(os.path.join(self.dataset_path, dataset_name), ignore_errors=True)
            for strategy in self.list_strategies():
                shutil.rmtree(os.path.join(self.pretok_path, strategy, dataset_name), ignore_errors=True)
        self.db.remove_dataset(row['ds_map_id'])
        self._refresh_active_view()
        if auto_repair:
            self.repair()
        else:
            print(f"Removed dataset '{dataset_name}' from the container. Views/shuffle files referencing it are invalid: run repair().")

    remove_submdat = remove_dataset

    def summary(self, *, check_files: bool = False) -> Dict[str, Any]:
        """Structured container health & statistics summary (datasets, views, strategies, desyncs, link issues)."""
        strategy_names = self.list_strategies()
        datasets = []
        strategy_stats = []
        missing_pretok = []
        missing_storage = []
        for row in self.db.list_datasets():
            ds_id = row['ds_map_id']
            name = row['name']
            info = self.db.get_dataset_info(ds_id) or {}
            loaded = self.loaded_datasets.get(name)
            if check_files and loaded is None:
                try:
                    loaded = self._ensure_loaded(name)
                except Exception:
                    loaded = None
            missing_map = loaded.missing_pretok_files() if loaded is not None else {}
            strats = []
            for s in strategy_names:
                st = self.db.get_strategy_datasets(s, ds_id)
                if st:
                    strats.append(s)
                    strategy_stats.append({
                        'dataset': name,
                        'strategy': s,
                        'tokens': st.get('total_tokens'),
                        'chunks': st.get('total_chunks'),
                        'transform_fn': st.get('transform_fn'),
                        'finalized_at': st.get('finalized_at'),
                        'missing_files': missing_map.get(s, []),
                    })
            for s, files in missing_map.items():
                missing_pretok.append((name, s, files))
            if loaded is not None:
                for role in getattr(loaded, 'missing_storage', []) or []:
                    missing_storage.append((name, role))
            datasets.append({
                'name': name,
                'documents': self._live_document_number(ds_id),
                'raw_bytes': int(info.get('raw_data_bytes') or 0),
                'linked': bool(row.get('source_rel_path')),
                'raw': row.get('data_type') in ('"raw"', 'raw'),
                'source_rel_path': row.get('source_rel_path'),
                'strategies': strats,
                'default_transform_fn': row.get('default_transform_fn'),
                'active_transform_fn': loaded.active_transform_fn if loaded is not None else row.get('default_transform_fn'),
            })
        views = []
        for v in self.list_views():
            vrow = self.db.get_view_row(v) or {}
            totals = self.db.get_view_totals(view_name=v) or {}
            views.append({
                'name': v,
                'documents': self._view_expected_documents(v),
                'raw_bytes': int(totals.get('bytes_criteria') or 0),
                'shuffled': bool(vrow.get('shuffle_struct_format')),
                'shuffle_valid': self.view_is_shuffled_valid(v),
                'active': v == getattr(self, 'current_view', None),
            })
        active_strat = self.current_strategy.strategy_name if self.current_strategy else None
        strategy_details = []
        for s in strategy_names:
            srow = self.db.get_strategy_row(s) or {}
            strategy_details.append({
                'strategy': s,
                'tokenizer': srow.get('tokenizer_name') or srow.get('tokenizer_type') or '',
                'chunk_size': srow.get('chunk_size'),
                'splitter': srow.get('splitter_class') or '',
                'transform_fn': srow.get('transform_fn'),
                'active': s == active_strat,
            })
        return {
            'path': self.mdat_path,
            'readonly': self.readonly,
            'active_view': getattr(self, 'current_view', None),
            'datasets': datasets,
            'views': views,
            'strategies': strategy_names,
            'strategy_details': strategy_details,
            'strategy_stats': strategy_stats,
            'transforms': [t['name'] for t in self.list_transform_fns()],
            'link_issues': self.check_linked_datasets(verbose=False),
            'desynced': self.desynced_strategies(),
            'missing_pretok': missing_pretok,
            'missing_storage': missing_storage,
        }

    def inspect_columns(self, dataset: Optional[str] = None, sample_n: int = 10) -> List[str]:
        names = self.list_datasets()
        target = dataset if (dataset and dataset in names) else (names[0] if names else None)
        if not target:
            return []
        entry = self._ensure_loaded(target)
        cols: List[str] = []
        col_specs = getattr(entry, 'column_specs', None) or {}
        if col_specs:
            cols.extend('text' if col == 'data' else str(col) for col in col_specs)
        elif not getattr(entry, 'raw_missing', False):
            cols.append('text')
        for idx in range(min(max(int(sample_n or 0), 0), len(entry))):
            try:
                doc = entry._compose_return(key=idx, wanted_from_dbs=['meta'], wanted_from_strategy=[])
            except Exception:
                break
            meta = doc.get('meta')
            if isinstance(meta, dict):
                for key, val in meta.items():
                    if key == 'meta' and isinstance(val, dict):
                        cols.extend(str(k) for k in val)
                    else:
                        cols.append(str(key))
        return list(dict.fromkeys(c for c in cols if c))

    def prepare_dataset(
        self,
        dataset_name: str,
        source: str,
        dataset_type: str = 'jsonl',
        *,
        data_key: str = 'text',
        strategy: Optional[str] = None,
        strategy_dict: Optional[Dict[str, Any]] = None,
        shuffle: bool = True,
        parallel: bool = True,
        num_processes: Optional[int] = None,
        raw: bool = False,
        transform_fn: Optional[str] = None,
        progress_bar: bool = True,
    ) -> Dict[str, Any]:
        if self.readonly:
            raise MDatIsReadOnly("preparing a dataset requires a writable container")
        entry = self._ensure_loaded(dataset_name)
        ing = entry.ingest(
            dataset_type, source,
            data_key=None if raw else data_key, progress_bar=progress_bar, raw=raw,
        )
        if strategy and strategy_dict is not None and strategy not in self.list_strategies():
            self.register_strategy(strategy, strategy_dict)
        if strategy:
            entry.pretokenize(
                strategy, parallel=parallel, num_processes=num_processes,
                progress_bar=progress_bar, transform_fn=transform_fn,
            )
        did_shuffle = False
        if shuffle and len(entry) > 0:
            self.shuffle(getattr(self, 'current_view', None) or 'default')
            did_shuffle = True
        return {
            'dataset': dataset_name,
            'document_number': ing['document_number'],
            'rows_inserted': ing['rows_inserted'],
            'strategy': strategy,
            'shuffled': did_shuffle,
        }

    def batch_import(
        self,
        folder: str,
        *,
        data_key: str = 'text',
        pattern: str = '*.jsonl',
        recursive: bool = False,
        compression: int = 0,
        progress_bar: bool = True,
    ) -> Dict[str, Any]:
        import glob as glob_module
        if self.readonly:
            raise MDatIsReadOnly("batch_import requires a writable container")
        files = sorted(glob_module.glob(
            os.path.join(folder, '**', pattern) if recursive else os.path.join(folder, pattern),
            recursive=recursive,
        ))
        imported: List[str] = []
        skipped: List[str] = []
        for fp in files:
            name = os.path.splitext(os.path.basename(fp))[0]
            if name in self.list_datasets():
                print(f"  [skip] dataset '{name}' already exists")
                skipped.append(name)
                continue
            entry = self.add_dataset(name, compression_levels={'data': compression, 'meta': compression})
            if entry.ingest('jsonl', fp, data_key=data_key, progress_bar=progress_bar):
                imported.append(name)
        if getattr(self, 'current_view', None):
            self.set_view(self.current_view)
        return {'imported': imported, 'skipped': skipped, 'total': len(files)}

    # linked infrastructure
    def _store_relative_link(self, dataset_path: str) -> str:
        env_root = env.mdat_root()
        if env_root:
            env_root = os.path.realpath(env_root)
            if dataset_path.startswith(env_root + os.sep):
                return os.path.relpath(dataset_path, env_root)
        try:
            return os.path.relpath(dataset_path, os.path.realpath(self.mdat_path))
        except ValueError:
            return dataset_path

    def _resolve_linked_path(self, stored: str) -> str:
        candidates = []
        if os.path.isabs(stored):
            candidates.append(stored)
        else:
            env_root = env.mdat_root()
            if env_root:
                candidates.append(os.path.join(env_root, stored))
            candidates.append(os.path.join(self.mdat_path, stored))
            assets = env.assets_root()
            if assets:
                candidates.append(os.path.join(assets, stored))
                candidates.append(os.path.join(assets, 'mdat', stored))
        for candidate in candidates:
            if is_mdat_catalog_folder(candidate):
                return os.path.realpath(candidate)
        raise MDatNotFound(
            f"Linked dataset not found. Tried: {[os.path.realpath(c) for c in candidates]}. "
            f"(Set ${MDAT_ROOT_ENV} or call relink_dataset() if the dataset moved.)")

    def _open_linked_container(self, resolved_path: str) -> 'MDatContainer':
        cached = MDatContainer._linked_container_cache.get(resolved_path)
        if cached is not None and getattr(cached, 'db', None) is not None and cached.db.conn is not None:
            return cached
        ext = MDatContainer.load_catalog(resolved_path, readonly=False)
        MDatContainer._linked_container_cache[resolved_path] = ext
        return ext

    def _load_linked_dataset(self, alias: str, row: Dict[str, Any]) -> MDat:
        resolved = self._resolve_linked_path(row['source_rel_path'])
        ext = self._open_linked_container(resolved)
        ext_name = ext.list_datasets()[0]
        ds = MDat.from_external(self, alias=alias, row=ext.db.get_dataset_row(ext_name),
                                external_root=resolved, external_db=ext.db, external_name=ext_name,
                                external_container=ext)
        self._mirror_linked_dataset(row['ds_map_id'], ext, ext_name)
        return ds

    def _mirror_linked_dataset(self, local_id: int, ext: 'MDatContainer', ext_name: str):
        ext_id = ext.db.get_dsmap(key='name', value=ext_name)
        c = self.db.connect().cursor()
        c.execute("DELETE FROM submdat_database WHERE submdat_id=?", (local_id,))
        for dbs in ext.db.get_dataset_databases(ext_id):
            mirrored_db_id = self.db.upsert_mirrored_database_ref(dbs, owner_id=local_id)
            self.db.link_dataset_database(local_id, mirrored_db_id,
                                          raw_data_bytes=dbs.get('raw_data_bytes') or 0,
                                          is_data=dbs['is_data'], is_meta=dbs['is_meta'],
                                          is_extra=dbs['is_extra'])
        for tf in self.db.list_transform_functions():
            ext.db.upsert_transform_function(
                tf['name'], tf['kind'], tf['source'], tf.get('description'), tf.get('created_at'))
        for tf in ext.db.list_transform_functions():
            self.db.upsert_transform_function(
                tf['name'], tf['kind'], tf['source'], tf.get('description'), tf.get('created_at'))
        ext_row_live = ext.db.get_dataset_row(ext_id) or {}
        self.db.update_dataset_row(local_id, {'default_transform_fn': ext_row_live.get('default_transform_fn')})
        c.execute("DELETE FROM pretok_strategy_coverage WHERE submdat_id=?", (local_id,))
        for strategy_name in self.db.list_strategies():
            row = self.db.get_strategy_row(strategy_name)
            if row:
                ext.db.upsert_strategy_row(row)
        for strategy_name in ext.db.list_strategies():
            strategy_row = ext.db.get_strategy_row(strategy_name)
            stats = ext.db.get_strategy_datasets(strategy_name, ext_id)
            if not stats:
                continue
            self.db.upsert_strategy_row(strategy_row)
            self.db.upsert_strategy_dataset(strategy_name, local_id, stats)
            for precomp in ext.db.get_strategy_precomp(strategy_name=strategy_name, submdat_id=ext_id):
                self.db.set_strategy_dataset_precomp(strategy_name, local_id, precomp['multiplier'], precomp['precomputed_length'])
            for coverage in ext.db.get_strategy_coverage(strategy_name, ext_id):
                self.db.add_strategy_coverage(strategy_name, local_id,
                                              coverage['start'], coverage['end'])
            for sdb in ext.db.get_strategy_dbs(strategy_name, ext_id):
                mirrored_db_id = self.db.upsert_mirrored_database_ref(sdb, owner_id=local_id)
                self.db.upsert_mirrored_strategy_db(mirrored_db_id, strategy_name, local_id, sdb)

    def _iter_linked_rows(self):
        for row in self.db.list_submdats():
            if row.get('source_rel_path'):
                yield row

    def check_linked_datasets(self, verbose: bool = True) -> Dict[str, List[str]]:
        """
        Compare every linked dataset's live state (generation, document count)
        with the mirror taken at link/refresh time. Prints a warning when a
        container is stale (its shuffle files / views may be invalid) and
        returns {alias: [issues]}.
        """
        issues: Dict[str, List[str]] = {}
        for row in self._iter_linked_rows():
            alias = row['name']
            try:
                ext = self._open_linked_container(self._resolve_linked_path(row['source_rel_path']))
                ext_row = ext.db.get_submdat_row(ext.list_submdat()[0])
            except MDatNotFound as e:
                issues[alias] = [str(e)]
                continue
            mirrored_gen = row.get('generation') or 0
            live_gen = ext_row.get('generation') or 0
            mirrored_docs = row.get('document_number') or 0
            live_docs = ext_row.get('document_number') or 0
            if live_gen != mirrored_gen or live_docs != mirrored_docs:
                issues[alias] = [f"linked dataset changed: {live_docs} documents now vs {mirrored_docs} recorded "
                                 f"(generation {mirrored_gen} -> {live_gen})"]
        if issues and verbose:
            print("=" * 70)
            print("WARNING: this container is OUT OF SYNC with one or more linked datasets:")
            for alias, problem in issues.items():
                print(f"  - {alias}: {'; '.join(problem)}")
            print("Shuffle files, views and distributed precomputes that involve them may be invalid.")
            print("Fix with: container.repair()  (syncs mirrors and reshuffles views)")
            print("If documents were appended, also run `sync --strategy NAME` (or container.sync_strategy()).")
            print("=" * 70)
        return issues

    def sync_linked_datasets(self) -> Dict[str, Any]:
        """Refresh mirrors and recorded generation/document counts of all
        linked datasets. Returns {alias: 'ok'|'missing'}."""
        status = {}
        for row in self._iter_linked_rows():
            alias = row['name']
            try:
                resolved = self._resolve_linked_path(row['source_rel_path'])
            except MDatNotFound:
                status[alias] = 'missing'
                continue
            ext = self._open_linked_container(resolved)
            ext_name = ext.list_submdat()[0]
            ext_row = ext.db.get_submdat_row(ext_name)
            self._mirror_linked_dataset(row['ds_map_id'], ext, ext_name)
            self.db.update_submdat_row(row['ds_map_id'], {
                'document_number': ext_row.get('document_number') or 0,
                'generation': ext_row.get('generation') or 0,
            })
            status[alias] = 'ok'
        return status

    def repair(self, reshuffle_views: bool = True) -> List[str]:
        if self.readonly:
            raise MDatIsReadOnly
        prev_view = getattr(self, 'current_view', None)
        self.sync_linked_datasets()
        self.db.connect().execute("DELETE FROM pretok_strategy_view_distributed_length")
        reshuffled = []
        if reshuffle_views:
            for view_name in self.list_views():
                if self.db.get_view_row(view_name).get('shuffle_struct_format'):
                    expected = self._view_expected_documents(view_name)
                    if expected <= 0:
                        shuffle_file = os.path.join(self.shuffling_path, f'{view_name}.mdat')
                        if os.path.exists(shuffle_file):
                            os.remove(shuffle_file)
                        self.db.update_view_row(view_name, {
                            'shuffle_struct_format': None,
                            'shuffle_document_number': 0,
                        })
                        print(f"View '{view_name}' now has 0 documents: dropped stale shuffle file.")
                        continue
                    self.set_view(view_name)
                    struct_format = self.shuffle(view_name)
                    self.db.update_view_row(view_name, {'shuffle_struct_format': struct_format})
                    reshuffled.append(view_name)
        target_view = prev_view if prev_view in self.list_views() else 'default'
        self.set_view(target_view)
        print(f"Repair done. Reshuffled views: {reshuffled or 'none'}")
        return reshuffled

    # ---------------------------------------------------- views and shuffling
    def _live_document_number(self, submdat_id):
        """Documents currently in a dataset, read from the dataset's own catalog
        for linked datasets (the local mirror can be older than the folder)."""
        row = self.db.get_submdat_row(int(submdat_id))
        stored = row.get('source_rel_path')
        if stored:
            try:
                ext = self._open_linked_container(self._resolve_linked_path(stored))
                ext_row = ext.db.get_submdat_row(ext.list_submdat()[0])
                return int(ext_row.get('document_number') or 0)
            except MDatNotFound:
                pass
        return int(row.get('document_number') or 0)

    def _view_expected_documents(self, view_name):
        """Documents a view should contain right now. Preserved (whole) datasets
        follow their live row count; partial selections are fixed windows and do
        not grow when their dataset grows."""
        rows = self.db.ask_view(view=view_name, keys=['preserved_submdats', 'partial_submdats'])
        total = 0
        for sbm_id in rows['preserved_submdats']:
            total += self._live_document_number(sbm_id)
        for sbm_id in rows['partial_submdats']:
            info = self.db.get_view_submdat(view_name=view_name, submdat_id=sbm_id)
            total += int((info or {}).get('document_number') or 0)
        return total

    def _shuffle_file_documents(self, view_name, struct_format):
        path = os.path.join(self.shuffling_path, f'{view_name}.mdat')
        if not os.path.exists(path):
            return None
        return os.path.getsize(path) // struct.calcsize(struct_format)

    def view_is_shuffled_valid(self, view_name):
        """A shuffle file is valid only while it has exactly one pointer per
        document the view currently selects. Appending to a preserved dataset
        (or to the default view) makes every file that includes it stale."""
        meta = self.db.get_view_row(view_name)
        if not meta or not meta.get('shuffle_struct_format'):
            return False
        struct_format = meta['shuffle_struct_format']
        expected = self._view_expected_documents(view_name)
        file_count = self._shuffle_file_documents(view_name, struct_format)
        recorded = meta.get('shuffle_document_number')
        if recorded is None:
            recorded = file_count
        return file_count == expected and recorded == expected

    def _refresh_active_view(self):
        """Re-read the active view's totals and shuffle validity after its
        inventory changed (dataset linked, unlinked, removed or appended)."""
        view = getattr(self, 'current_view', None)
        if not view:
            return
        self.len = self._view_expected_documents(view)
        self._active_view_shuffled = self.view_is_shuffled_valid(view)
        self._populate_submdat()

    def _on_dataset_changed(self, submdat_id):
        """Called after documents were appended to a dataset: invalidate the
        active view's shuffle state and the distributed precomputes of every
        view that contains it."""
        if getattr(self, 'current_view', None):
            self._active_view_shuffled = self.view_is_shuffled_valid(self.current_view)
            if getattr(self, 'current_strategy', None) is not None:
                self._strategy_desynced = self.desynced_strategies()
        self.db.connect().execute(
            "DELETE FROM pretok_strategy_view_distributed_length WHERE view_name IN "
            "(SELECT view_name FROM view_submdat WHERE submdat_id=?)", (submdat_id,))
        self.db.connect().commit()
        self._cached_length = None

    def desynced_strategies(self):
        """Pretokenization gaps across the datasets of the active view:
        [(dataset, strategy, start, end), ...]. Empty means the view is synced.

        Partial selections only reference the original doc ids their shuffle
        file uses: appending above that point does not desync them, exactly as
        appending to a dataset cannot invalidate a fixed-size window of it.
        """
        out = []
        view = getattr(self, 'current_view', None)
        if view is None:
            submdat_ids = list(self.db.get_dsmap(key='id').keys())
            limits = {}
        else:
            ids = self.db.ask_view(view=view, keys=['preserved_submdats', 'partial_submdats'])
            submdat_ids = ids['preserved_submdats'] + ids['partial_submdats']
            limits = {}
            for sbm_id in ids['partial_submdats']:
                info = self.db.get_view_submdat(view_name=view, submdat_id=sbm_id) or {}
                limits[sbm_id] = int(info.get('max_document_number') or 0)
        ds_map = self.db.get_dsmap(key='id')
        for sbm_id in submdat_ids:
            name = ds_map[sbm_id]
            sbm = self._ensure_loaded(name)
            limit = limits.get(sbm_id)
            for strategy, start, end in sbm.desynced_strategies():
                if limit is not None:
                    end = min(end, limit)
                    if end <= start:
                        continue
                out.append((name, strategy, start, end))
        return out

    def sync_strategy(self, strategy_name, dataset=None, parallel=True, num_processes=None,
                      batch_size=env.MDAT_PRETOK_BATCH_SIZE, compression=0):
        if self.readonly:
            raise MDatIsReadOnly
        names = [dataset] if dataset else self.list_datasets()
        results = []
        for name in names:
            ds = self._ensure_loaded(name)
            if not ds.config_db.get_strategy_datasets(strategy_name, ds.config_id):
                continue
            result = ds.sync_strategy(strategy_name, parallel=parallel,
                                      num_processes=num_processes, batch_size=batch_size,
                                      compression_level=compression)
            results.append((name, result))
            if ds.linked:
                ext = getattr(ds, 'external_container', None)
                if ext is not None:
                    self._mirror_linked_dataset(ds.dataset_id, ext, ds.external_name)
        self._refresh_active_view()
        self._strategy_desynced = self.desynced_strategies()
        return results

    def shuffle(self, view_name=None):
        if self.readonly:
            raise MDatIsReadOnly
        view_name = view_name or getattr(self, 'current_view', None) or 'default'

        partial_ids = self.db.ask_view(view=view_name, keys='partial_datasets')
        preserved_ids = self.db.ask_view(view=view_name, keys='preserved_datasets')
        assert len(partial_ids) + len(preserved_ids) > 0, "You are trying to shuffle an empty view."
        terminate_early = len(partial_ids) > 0
        all_selected_ids = sorted(partial_ids + preserved_ids)
        mapping = {k: v for k, v in enumerate(all_selected_ids)}

        ds_map = self.db.get_dsmap(key='id')
        totlen = 0
        cu_dslens = [0]
        selected_lengths = []
        for i in range(len(all_selected_ids)):
            L = len(self._ensure_loaded(ds_map[mapping[i]]))
            totlen += L
            selected_lengths.append(L)
            cu_dslens.append(totlen)
        if totlen == 0:
            raise ValueError(f"Cannot shuffle view '{view_name}': 0 documents across selected datasets.")
        maxlen = max(selected_lengths) if selected_lengths else 0

        doc_id_type = 'B' if maxlen <= 255 else 'H' if maxlen <= 65535 else 'I' if maxlen <= 4294967295 else 'Q'
        ds_id_type = 'B' if self._get_manifest_attr('dsmap_bits', 8) == 8 else 'H'
        struct_format = ds_id_type + doc_id_type

        os.makedirs(self.shuffling_path, exist_ok=True)
        shuffle_path = os.path.join(self.shuffling_path, f'{view_name}.mdat')

        permutator = RandomPermutator(totlen)
        max_used = {}

        involved = [self._ensure_loaded(ds_map[ds_id]) for ds_id in all_selected_ids]
        saved_wanted = [(ds, ds.default_wanted_from_dbs, ds.default_wanted_from_strategy, ds.default_raw)
                        for ds in involved]
        for ds in involved:
            ds.set_default_wanted(from_dbs=['data'], from_strategy=[])
        try:
            terminators = {}
            def _term_done(_id):
                accL, accB, limit, crit = terminators[_id]
                if crit == 'L':
                    return accL >= limit
                if crit == 'B':
                    return accB >= limit
                raise ValueError(f"Unknown terminator criterion: {crit}")

            if terminate_early:
                for ds_id in all_selected_ids:
                    sel_info = self.db.get_view_dataset(view_name=view_name, submdat_id=ds_id)
                    if ds_id in preserved_ids:
                        criteria = 'L'
                        terminator = len(self._ensure_loaded(ds_map[ds_id]))
                    else:
                        bc = sel_info.get('bytes_criteria')
                        dn = sel_info.get('document_number')
                        if bc is not None and bc > 0:
                            criteria, terminator = 'B', int(bc)
                        elif dn is not None and dn > 0:
                            criteria, terminator = 'L', int(dn)
                        else:
                            print(f"View '{view_name}': no usable criterion for dataset {ds_map[ds_id]}, skipping it")
                            continue
                    terminators[ds_id] = (0, 0, terminator, criteria)

            with open(shuffle_path, 'wb') as f:
                pbar = tqdm(range(totlen))
                for idx in pbar:
                    permuted_idx = permutator(idx)
                    loc_id = bisect_right(cu_dslens, permuted_idx) - 1
                    global_id = mapping[loc_id]
                    doc_id = permuted_idx - cu_dslens[loc_id]
                    if terminate_early:
                        if all(_term_done(k) for k in terminators):
                            break
                        if global_id not in terminators or _term_done(global_id):
                            continue
                        accL, accB, term, crit = terminators[global_id]
                        accL += 1
                        if crit == 'B':
                            accB += len(self._ensure_loaded(ds_map[global_id]).raw_bytes(doc_id))
                        terminators[global_id] = (accL, accB, term, crit)
                        postfix = {}
                        doc_terms = [t for t in terminators.values() if t[3] == 'L']
                        byte_terms = [t for t in terminators.values() if t[3] == 'B']
                        if doc_terms:
                            postfix['docs'] = f"{sum(t[0] for t in doc_terms)}/{sum(t[2] for t in doc_terms)}"
                        if byte_terms:
                            postfix['MB'] = f"{sum(t[1] for t in byte_terms)/(1024**2):.1f}/{sum(t[2] for t in byte_terms)/(1024**2):.1f}"
                        pbar.set_postfix(postfix)
                    max_used[global_id] = max(max_used.get(global_id, 0), doc_id + 1)
                    f.write(struct.pack(struct_format, global_id, doc_id))

            if terminate_early:
                for ds_id, (accL, accB, term, crit) in terminators.items():
                    if ds_id in preserved_ids:
                        ds_info = self.db.get_dataset_info(submdat_id=ds_id)
                        update_dict = {'document_number': ds_info.get('document_number'),
                                       'bytes_criteria': ds_info.get('raw_data_bytes')}
                    else:
                        update_dict = {'document_number': accL, 'bytes_criteria': accB}
                    self.db.update_view_dataset(view_name=view_name, submdat_id=ds_id, data=update_dict)
        finally:
            for ds, dbs, strat, raw in saved_wanted:
                ds.set_default_wanted(from_dbs=dbs, from_strategy=strat, raw=raw)

        for ds_id in all_selected_ids:
            self.db.update_view_dataset(view_name, ds_id,
                                        {'max_document_number': max_used.get(ds_id, 0)})
        written = self._shuffle_file_documents(view_name, struct_format) or 0
        self.db.update_view_row(view_name, {"shuffle_struct_format": struct_format,
                                            "shuffle_document_number": written})
        reader = getattr(self, '_shuffle_reader', None)
        if reader is not None:
            reader.close()
            self._shuffle_reader = None
        if view_name == getattr(self, '_active_view', None):
            self._active_view_shuffled = True
            self._refresh_active_view()
        return struct_format

    def _update_default_view(self, submdat_id):
        submdat_info = self.db.get_submdat_info(submdat_id=submdat_id)
        self.db.link_submdat_view(submdat_id=submdat_id, view_name='default', is_skipped=0, is_partial=0, is_preserved=1,
                                  document_number=submdat_info.get('document_number'),
                                  bytes_criteria=submdat_info.get('raw_data_bytes'))

    def register_new_view(self, view_dict, default_action: Optional[str] = None):
        view_name = view_dict.get('view_name')
        selection = dict(view_dict.get('selection', {}))
        shuffle = bool(view_dict.get('shuffle', False))
        default_action = default_action or view_dict.get('default_action')
        if self.readonly and shuffle:
            raise MDatIsReadOnly("shuffling a new view requires a writable container")

        if view_name in self.db.list_views():
            raise NameAlreadyUsed(f"View '{view_name}' already exists. Remove it first with remove_view().")

        all_datasets = list(self.list_datasets())
        if default_action in ('skipped', 'preserved'):
            for name in all_datasets:
                selection.setdefault(name, default_action)
        name_to_id = {name: self.db.get_dsmap(key='name', value=name) for name in all_datasets}

        if set(all_datasets) != set(selection.keys()):
            raise ValueError("Selection must include all available datasets")

        targets = {}
        partial_submdats = []
        skipped_submdats = []
        preserved_submdats = []
        submdat_bytes_decided = []
        for name, value in selection.items():
            ds_id = name_to_id[name]
            if isinstance(value, str):
                sval = value.strip().lower()
                if sval == 'skipped':
                    skipped_submdats.append(name)
                elif sval == 'preserved':
                    preserved_submdats.append(name)
                elif sval[-1].upper() in ('K', 'M', 'G', 'T'):
                    submdat_bytes_decided.append(ds_id)
                    mult = {'K': 1024, 'M': 1024**2, 'G': 1024**3, 'T': 1024**4}[sval[-1].upper()]
                    targets[ds_id] = int(float(sval[:-1]) * mult)
                    partial_submdats.append(name)
                else:
                    raise ValueError(f"Invalid selection value for '{name}': {value}")
            elif isinstance(value, (int, float)):
                targets[ds_id] = value
                partial_submdats.append(name)
            else:
                raise ValueError(f"Unsupported selection type for '{name}': {type(value)}")

        # Create view in database
        self.db.add_view(view_name)
        ds_map = self.db.get_dsmap(key='name')

        for sbm in all_datasets:
            ds_id = ds_map[sbm]
            bytes_criteria = 0
            partial_doc_number = 0

            if sbm in skipped_submdats:
                doc_number = 0
                bytes_criteria = 0
            elif sbm in preserved_submdats:
                doc_number = len(self._ensure_loaded(sbm))
                bytes_criteria = self.db.get_submdat_info(ds_id)['raw_data_bytes']
            elif ds_id in targets:
                val = targets[ds_id]
                if ds_id in submdat_bytes_decided:
                    partial_doc_number = 0
                    bytes_criteria = int(val)
                elif isinstance(val, int):
                    partial_doc_number = val
                elif isinstance(val, float):
                    partial_doc_number = int(len(self._ensure_loaded(sbm)) * val)
                else:
                    raise ValueError(f"Unexpected target value for {sbm}: {val}")

                doc_number = partial_doc_number
            else:
                raise ValueError(f"Unexpected missing selection for submdat: {sbm}")

            self.db.link_submdat_view(
                ds_id, view_name,
                sbm in skipped_submdats,
                sbm in partial_submdats,
                sbm in preserved_submdats,
                doc_number,
                bytes_criteria
            )

        if partial_submdats:
            if not shuffle:
                print("Partial selections detected; shuffling enforced for random document selection.")
            shuffle = True

        shuffle_struct_format = self.shuffle(view_name) if shuffle else None
        self.db.update_view_row(view_name, {"shuffle_struct_format": shuffle_struct_format})
        return self.db.get_view_row(view_name)

    def remove_view(self, view_name):
        if self.readonly:
            raise MDatIsReadOnly
        if view_name == 'default':
            raise ValueError("The 'default' view cannot be removed")
        self.db.remove_view(view_name)
        shuffle_file = os.path.join(self.shuffling_path, f'{view_name}.mdat')
        if os.path.exists(shuffle_file):
            os.remove(shuffle_file)
        if getattr(self, 'current_view', None) == view_name:
            self.set_view('default')

    def _get_shuffle_reader(self) -> _ShuffleFileReader:
        """Lazily open the pointer-file reader of the active view."""
        reader = getattr(self, '_shuffle_reader', None)
        if reader is not None:
            return reader
        active = getattr(self, '_active_view', None)
        if not active:
            raise MDatNotShuffled("No active view set. Call set_view().")
        view_meta = self.db.get_view_row(active)
        if not view_meta:
            raise ValueError(f"View '{active}' not registered")
        struct_format = view_meta.get('shuffle_struct_format')
        if not struct_format:
            raise MDatNotShuffled(
                f"View '{active}' is not shuffled. Fix: ds.shuffle('{active}') "
                f"(or load_dataset(..., shuffle=True), or in the mdat shell: `shuffle {active}`).")
        if not self.view_is_shuffled_valid(active):
            raise MDatNotShuffled(
                f"View '{active}' has a stale shuffle file: documents were appended after it was "
                f"built ({self._shuffle_file_documents(active, struct_format)} pointers, "
                f"{self._view_expected_documents(active)} documents selected now). "
                f"Fix: shuffle('{active}') or repair().")
        self._shuffle_reader = _ShuffleFileReader(
            os.path.join(self.shuffling_path, f'{active}.mdat'), struct_format)
        return self._shuffle_reader

    def _reset_document_pointer(self):
        """Reset document index and file pointer."""
        self._seek_document_pointer(0)

    def _seek_document_pointer(self, index):
        """Go to document index inside the shuffle file (if the view has one)."""
        self.document_index = index
        reader = getattr(self, '_shuffle_reader', None)
        if reader is None and getattr(self, '_active_view_shuffled', False):
            reader = self._get_shuffle_reader()
        if reader is not None:
            print("Seeking into shuffle file...")
            reader.seek_document(index)

    def set_view(self, view_name):
        """Set the active view (stopping prefetch and closing the previous shuffle reader)."""
        self.stop_prefetch()
        reader = getattr(self, '_shuffle_reader', None)
        if reader is not None:
            reader.close()
            self._shuffle_reader = None

        if view_name is None:
            raise ValueError("A valid view name must be provided")

        view_meta = self.db.get_view_row(view_name)
        if not view_meta:
            raise ValueError(f"View '{view_name}' not found")

        self._active_view = view_name
        self.current_view = view_name
        self.document_index = 0
        self._strategy_desynced = None
        expected = self._view_expected_documents(view_name)
        self.len = expected
        self._active_view_shuffled = self.view_is_shuffled_valid(view_name)
        if view_meta.get('shuffle_struct_format') and not self._active_view_shuffled:
            print("=" * 70)
            print(f"WARNING: view '{view_name}' has a STALE shuffle file "
                  f"({self._shuffle_file_documents(view_name, view_meta['shuffle_struct_format'])} "
                  f"pointers, {expected} documents selected now).")
            print("Documents were appended: run `repair`/`shuffle` before training on this view.")
            print("=" * 70)
        self._populate_submdat()

    # ------------------------------------------------ distributed precompute
    def precompute_chunks_distributed(self, num_workers=env.MDAT_DIST_PRECOMPUTE_WORKERS):
        """
        Precompute chunk counts for distributed training.

        Args:
            num_workers: Number of workers to precompute for (should be highly composite)
        """
        original_modality = self.current_iteration_modality
        self.set_iteration_modality('chunks')

        worker_chunk_counts = [0] * num_workers
        self.__iter__(with_prefetch=False)
        doc_index = 0

        with tqdm(total=len(self)) as pbar:
            try:
                while True:
                    doc = next(self)
                    worker_id = doc_index % num_workers
                    num_chunks = len(doc['object']['chunks'])
                    chunks_yielded = math.ceil(num_chunks / self.chunk_multiplier) if num_chunks > 0 else 0
                    worker_chunk_counts[worker_id] += chunks_yielded
                    doc_index += 1
                    pbar.update(1)
            except StopIteration:
                pass

        self.set_iteration_modality(original_modality)

        self.db._store_distributed_precomputed_length(
            view_name=self.current_view,
            strategy_name=self.current_strategy.strategy_name,
            chunk_multiplier=self.chunk_multiplier,
            num_workers=num_workers,
            worker_chunk_counts=worker_chunk_counts
        )

        return {
            'num_workers': num_workers,
            'total_chunks': sum(worker_chunk_counts),
            'min_chunks': min(worker_chunk_counts),
            'max_chunks': max(worker_chunk_counts)
        }

    # ------------------------------------------------------ prefetch & loading
    def _load_doc_at(self, doc_idx: int, shuffled: bool = True):
        """Random-access load of document at global view index `doc_idx`."""
        ds_map = self.db.get_dsmap(key='id')
        if shuffled:
            pair = self._get_shuffle_reader().read_pair_at(doc_idx)
            if pair is None:
                return None
            ds_id, local_doc_id = pair
            return self.loaded_datasets[ds_map[ds_id]][local_doc_id]
        current_pos = 0
        for ds_id in sorted(ds_map.keys()):
            name = ds_map[ds_id]
            if name in self.loaded_datasets:
                ds_len = len(self.loaded_datasets[name])
                if doc_idx < current_pos + ds_len:
                    return self.loaded_datasets[name][doc_idx - current_pos]
                current_pos += ds_len
        return None

    def _count_doc_chunks(self, doc_idx: int, start_step: int = 0) -> int:
        """Count remaining chunk windows for document `doc_idx` from `start_step` by reading only `chunks` LMDB."""
        if self.current_strategy is None:
            return 1
        ds_map = self.db.get_dsmap(key='id')
        if self._active_view_shuffled:
            pair = self._get_shuffle_reader().read_pair_at(doc_idx)
            if pair is None:
                return 0
            ds_id, local_doc_id = pair
            ds = self.loaded_datasets[ds_map[ds_id]]
        else:
            ds, local_doc_id = None, 0
            pos = 0
            for ds_id in sorted(ds_map.keys()):
                name = ds_map[ds_id]
                if name in self.loaded_datasets:
                    L = len(self.loaded_datasets[name])
                    if doc_idx < pos + L:
                        ds, local_doc_id = self.loaded_datasets[name], doc_idx - pos
                        break
                    pos += L
            if ds is None:
                return 0
        if 'chunks' not in ds.pretok_db:
            return 1
        chunks = self.current_strategy._retrieve_from_storage(ds.pretok_db['chunks'][local_doc_id], 'chunks')
        remaining_base = max(0, len(chunks) - int(start_step))
        return math.ceil(remaining_base / self.chunk_multiplier) if remaining_base > 0 else 0

    def start_prefetch(self, max_prefetch=env.MDAT_PREFETCH_BUFFER, shuffled=True):
        if getattr(self, "_prefetch_thread", None) is not None:
            return

        self._assert_strategy_synced()
        if shuffled and not getattr(self, '_active_view_shuffled', None):
            raise MDatNotShuffled(
                f"View '{getattr(self, 'current_view', None)}' is not shuffled: training/iteration requires "
                "a shuffled view. Fix: ds.shuffle(view) on a writable container, or in the mdat shell: `shuffle <view>`.")

        self.prefetch_index = self.document_index
        self._prefetch_error = None

        if shuffled:
            self._get_shuffle_reader().seek_document(self.prefetch_index)

        ds_map = self.db.get_dsmap(key='id')

        self._prefetch_queue = queue.Queue(max_prefetch)
        self._prefetch_stop = threading.Event()

        def _prefetch_loop():
            while not self._prefetch_stop.is_set():
                if self._prefetch_queue.full():
                    time.sleep(0.001)
                    continue
                try:
                    doc, next_index, loaded_idx = self._load_next_document_inner(ds_map, self.prefetch_index, shuffled)
                    self.prefetch_index = next_index
                    self._prefetch_queue.put((next_index, loaded_idx, doc))
                except StopIteration:
                    self._prefetch_queue.put(None)
                    return
                except Exception as e:
                    self._prefetch_error = e
                    self._prefetch_queue.put(None)
                    return

        t = threading.Thread(target=_prefetch_loop, daemon=True)
        t.start()
        print(f"Prefetch thread {t} started with queue size {max_prefetch}. Increase or decrease this value according to your RAM to improve performance.")
        self._prefetch_thread = t

    def stop_prefetch(self):
        if getattr(self, "_prefetch_thread", None) is None:
            return

        self._prefetch_stop.set()

        queue_ = getattr(self, "_prefetch_queue", None)
        if queue_ is not None:
            while True:
                try:
                    queue_.get_nowait()
                except queue.Empty:
                    break

        self._prefetch_thread.join(timeout=2.0)
        self._prefetch_thread = None
        self._prefetch_queue = None

    def _assert_strategy_synced(self):
        gaps = getattr(self, '_strategy_desynced', None)
        if not gaps:
            return
        if getattr(self, 'current_iteration_modality', None) in (
                'tokens', 'chunks', 'chunked_tokens', 'chunked_features', 'chunked_for_recurrence'):
            raise MDatNotShuffled(
                f"Strategy '{getattr(getattr(self, 'current_strategy', None), 'strategy_name', None)}' "
                f"is DESYNCED with appended documents ({gaps}). Fix: "
                "`sync --strategy NAME` (or container.sync_strategy()) before iterating.")

    def load_next_document(self, shuffled=True):
        self._assert_strategy_synced()
        if shuffled and not getattr(self, '_active_view_shuffled', None):
            raise MDatNotShuffled(
                f"View '{getattr(self, 'current_view', None)}' is not shuffled. "
                "Fix: ds.shuffle(view) on a writable container, or in the mdat shell: `shuffle <view>`.")

        if not hasattr(self, 'document_index'):
            self.document_index = 0

        # Drain any unseen docs below the watermark assigned after a world_size change
        if self._pending_docs:
            doc_idx = self._pending_docs.pop(0)
            doc = self._load_doc_at(doc_idx, shuffled=shuffled)
            if doc is not None:
                self._current_doc_index = doc_idx
                return doc

        if getattr(self, "_prefetch_queue", None) is not None:
            while True:
                try:
                    from_queue = self._prefetch_queue.get(timeout=env.MDAT_PREFETCH_TIMEOUT)
                    if from_queue is None:
                        err = self._prefetch_error
                        self.stop_prefetch()
                        if err is not None:
                            self._prefetch_error = None
                            raise err
                        raise StopIteration
                    next_index, loaded_idx, doc = from_queue
                    self.document_index = next_index
                    self._current_doc_index = loaded_idx
                    return doc
                except queue.Empty:
                    if self._prefetch_thread is None or not self._prefetch_thread.is_alive():
                        err = self._prefetch_error
                        self.stop_prefetch()
                        if err is not None:
                            self._prefetch_error = None
                            raise err
                        raise RuntimeError("Prefetch thread died unexpectedly.")
        else:
            ds_map = self.db.get_dsmap(key='id')
            if shuffled:
                self._get_shuffle_reader()
            current_document, self.document_index, self._current_doc_index = self._load_next_document_inner(
                ds_map, self.document_index, shuffled
            )
            return current_document

    def _load_next_document_inner(self, ds_map, local_document_index, shuffled=True):
        if shuffled:
            reader = self._get_shuffle_reader()
            while True:
                pair = reader.read_pair()
                if pair is None:
                    raise StopIteration
                if self.dist and local_document_index % self.world_size != self.rank_size:
                    local_document_index += 1
                    continue
                ds_id, doc_id = pair
                loaded_idx = local_document_index
                current_document = self.loaded_datasets[ds_map[ds_id]][doc_id]
                return current_document, local_document_index + 1, loaded_idx
        while True:
            current_pos = 0
            found = False
            for ds_id in sorted(ds_map.keys()):
                ds_name = ds_map[ds_id]
                if ds_name in self.loaded_datasets:
                    ds_len = len(self.loaded_datasets[ds_name])
                    if local_document_index < current_pos + ds_len:
                        if self.dist and local_document_index % self.world_size != self.rank_size:
                            local_document_index += 1
                            found = True
                            break
                        doc_id = local_document_index - current_pos
                        current_document = self.loaded_datasets[ds_name][doc_id]
                        return current_document, local_document_index + 1, local_document_index
                    current_pos += ds_len
            if not found:
                raise StopIteration

    # --------------------------------------------------------------- strategies
    def deregister_strategy(self, strategy_name: str, delete_files: bool = False) -> None:
        """
        Deregister a strategy from this container (its per-dataset stats and
        precomputes go with it). With delete_files=True the strategy's
        pretokenization folders under this container are deleted as well.
        Linked datasets keep their own copy of the strategy: it reappears at
        the next sync if it is still applied there.
        Args:
            strategy_name: Strategy name to remove
        """
        if self.readonly:
            raise MDatIsReadOnly
        self.db.remove_strategy(strategy_name)
        if delete_files:
            shutil.rmtree(os.path.join(self.pretok_path, strategy_name), ignore_errors=True)

    def register_strategy(self, strategy_name: str, strategy_dict: Dict[str, Any]) -> None:
        """
        Register a new strategy in this container.
        Args:
            strategy_name: Name of strategy
            strategy_dict: Strategy configuration
        """
        if self.readonly:
            raise MDatIsReadOnly
        strategy_name = sanify_name(strategy_name)
        if strategy_name in self.list_strategies():
            raise NameAlreadyUsed(f"Strategy '{strategy_name}' already registered")
        strategy = PretokenizationStrategy.from_dict(self.db, self.pretok_path, self.functions_path, strategy_name, strategy_dict)
        strategy.save()
        # Every linked dataset keeps its own manifest, because its bytes and its pretokenization
        # bookkeeping live in the external folder. Copy the definition before anyone pretokenizes.
        row = self.db.get_strategy_row(strategy_name)
        for submdat in self.db.list_submdats():
            if not submdat.get('source_rel_path'):
                continue
            try:
                ext = self._open_linked_container(self._resolve_linked_path(submdat['source_rel_path']))
                ext.db.upsert_strategy_row(row)
            except Exception as problem:
                print(f"WARNING: cannot copy strategy '{strategy_name}' to linked dataset "
                      f"'{submdat['name']}': {problem}")

    def strategies(self):
        return self.list_strategies()  # shortcut

    def list_views(self):
        return self.db.list_views()

    def list_strategies(self):
        return list(self.db.list_strategies())

    # --------------------------------------------------------- transform fns
    def register_transform_fn(self, name: str, source: Any, kind: str = "auto",
                              description: str = "") -> Dict[str, Any]:
        if self.readonly:
            raise MDatIsReadOnly
        clean_name = sanify_name(name)
        if not clean_name:
            raise ValueError("Transform function name is required.")
        detected_kind, resolved_src = resolve_transform_source(source, kind=kind)
        # Validate compilation upfront so bad Jinja2/Python fails immediately
        TransformFunction(name=clean_name, kind=detected_kind, source=resolved_src, description=description).compile()
        self.db.upsert_transform_function(clean_name, detected_kind, resolved_src, description=description)
        saved = self.db.get_transform_function(clean_name)
        for ds in self.loaded_datasets.values():
            if ds is not None:
                ds._compiled_transforms.pop(clean_name, None)
        for submdat in self.db.list_submdats():
            if not submdat.get('source_rel_path'):
                continue
            try:
                ext = self._open_linked_container(self._resolve_linked_path(submdat['source_rel_path']))
                ext.db.upsert_transform_function(
                    saved['name'], saved['kind'], saved['source'],
                    saved.get('description'), saved.get('created_at'))
            except Exception as problem:
                print(f"WARNING: cannot copy transform '{clean_name}' to linked dataset "
                      f"'{submdat['name']}': {problem}")
        return saved

    def remove_transform_fn(self, name: str) -> None:
        if self.readonly:
            raise MDatIsReadOnly
        if not self.db.get_transform_function(name):
            raise TransformFunctionNotFound(f"Transform function '{name}' is not registered.")
        self.db.remove_transform_function(name)
        for ds in self.loaded_datasets.values():
            if ds is not None:
                ds._compiled_transforms.pop(name, None)
                if ds._temp_transform_fn == name:
                    ds._temp_transform_fn = None

    def list_transform_fns(self) -> List[Dict[str, Any]]:
        return self.db.list_transform_functions()

    def get_transform_fn(self, name: str) -> Optional[Dict[str, Any]]:
        return self.db.get_transform_function(name) or None

    def set_default_transform_fn(self, dataset_name: str, fn_name: Optional[str]) -> Optional[str]:
        return self._ensure_loaded(dataset_name).set_default_transform_fn(fn_name)

    def set_transform_fn(self, dataset_name: str, fn_name: Optional[str]) -> Optional[str]:
        return self._ensure_loaded(dataset_name).set_transform_fn(fn_name)

    def preview_transform(self, dataset_name: str, fn_name: Optional[str] = None,
                          key: int = 0, source: Any = None, kind: str = "auto") -> Any:
        return self._ensure_loaded(dataset_name).preview_transform(
            fn_name=fn_name, key=key, source=source, kind=kind)

    # ------------------------------------------------------------ state dict
    def get_state_dict(self) -> Dict[str, Any]:
        """JSON-serializable pointers to resume mid-epoch at single-chunk granularity."""
        return {
            "version": 2,
            "iteration_modality": getattr(self, "current_iteration_modality", "document"),
            "document_index": int(getattr(self, "document_index", 0)),
            "current_doc_index": getattr(self, "_current_doc_index", None),
            "current_chunk_step": int(getattr(self, "current_chunk_step", 0)),
            "_iteration_count": int(getattr(self, "_iteration_count", 0)),
            "_recurrent_doc_indices": list(getattr(self, "_recurrent_doc_indices", [])),
            "_recurrent_steps": list(getattr(self, "_recurrent_steps", [])),
            "_pending_partials": [[int(d), int(s)] for d, s in getattr(self, "_pending_partials", [])],
            "_pending_docs": [int(d) for d in getattr(self, "_pending_docs", [])],
            "_max_iterations": getattr(self, "_max_iterations", None),
            "_cached_length": getattr(self, "_cached_length", None),
            "saved_world_size": 1 if not self.dist else int(self.world_size),
            "saved_rank": 0 if not self.dist else int(self.rank_size),
        }

    def restore_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Restore iteration state from a single-rank dict or a {'per_rank': [...]} multi-rank dict."""
        if not state_dict:
            return
        if "per_rank" in state_dict:
            self.restore_distributed_state_dict(state_dict["per_rank"])
            return
        saved_world = int(state_dict.get("saved_world_size") or 1)
        cur_world = int(self.world_size) if self.dist else 1
        if saved_world != cur_world:
            self.restore_distributed_state_dict([state_dict])
            return
        self.document_index = int(state_dict.get("document_index", 0))
        self._current_doc_index = state_dict.get("current_doc_index")
        if self._current_doc_index is not None:
            self._current_doc_index = int(self._current_doc_index)
        self.current_chunk_step = int(state_dict.get("current_chunk_step", 0))
        self._iteration_count = int(state_dict.get("_iteration_count", 0))
        rec_indices = state_dict.get("_recurrent_doc_indices")
        rec_steps = state_dict.get("_recurrent_steps") or []
        self._pending_partials = [(int(d), int(s)) for d, s in (state_dict.get("_pending_partials") or [])]
        self._pending_docs = [int(d) for d in (state_dict.get("_pending_docs") or [])]
        if rec_indices and self.batch_size and len(rec_indices) != self.batch_size:
            for d, s in zip(rec_indices, rec_steps):
                if d is None:
                    continue
                d_int, s_int = int(d), int(s)
                if s_int == 0:
                    self._pending_docs.append(d_int)
                else:
                    self._pending_partials.append((d_int, s_int))
            for attr in ("_recurrent_doc_indices", "_recurrent_documents", "_recurrent_steps"):
                if hasattr(self, attr):
                    delattr(self, attr)
        elif rec_indices:
            self._recurrent_doc_indices = [None if x is None else int(x) for x in rec_indices]
            self._recurrent_steps = [int(x) for x in rec_steps]
        else:
            if hasattr(self, "_recurrent_doc_indices"):
                del self._recurrent_doc_indices
            if hasattr(self, "_recurrent_documents"):
                del self._recurrent_documents
            if hasattr(self, "_recurrent_steps"):
                del self._recurrent_steps
        max_it = state_dict.get("_max_iterations")
        self._max_iterations = None if max_it is None else int(max_it)
        cached_len = state_dict.get("_cached_length")
        self._cached_length = None if cached_len is None else int(cached_len)
        self._resumed_remaining_length = None
        self._skip_reinit = True

    def restore_distributed_state_dict(self, per_rank: List[Dict[str, Any]]) -> None:
        """Restore across arbitrary world_size changes (W_old -> W_new) with zero data loss and zero duplication."""
        if not per_rank:
            return
        cur_world = int(self.world_size) if self.dist else 1
        cur_rank = int(self.rank_size) if self.dist else 0
        saved_world = int(per_rank[0].get("saved_world_size") or len(per_rank))

        if saved_world == cur_world and len(per_rank) == cur_world:
            self.restore_state_dict(per_rank[cur_rank])
            return

        # Build rank_doc_idx[r_old] = document_index for each old rank
        rank_doc_idx: Dict[int, int] = {}
        for i, st in enumerate(per_rank):
            r = int(st.get("saved_rank", i))
            rank_doc_idx[r] = int(st.get("document_index", 0))
        for r in range(saved_world):
            rank_doc_idx.setdefault(r, 0)
        watermark = max(rank_doc_idx.values(), default=0)

        # Collect all unfinished mid-document (doc_idx, chunk_step) across old ranks
        partial_map: Dict[int, int] = {}
        unseen_set = set()
        for st in per_rank:
            for d, s in (st.get("_pending_partials") or []):
                partial_map[int(d)] = int(s)
            for d in (st.get("_pending_docs") or []):
                unseen_set.add(int(d))
            cdi = st.get("current_doc_index")
            cstep = int(st.get("current_chunk_step", 0))
            if cdi is not None and cstep > 0:
                partial_map[int(cdi)] = cstep
            rec_ids = st.get("_recurrent_doc_indices") or []
            rec_steps = st.get("_recurrent_steps") or []
            for d, s in zip(rec_ids, rec_steps):
                if d is None:
                    continue
                d_int, s_int = int(d), int(s)
                if s_int == 0:
                    unseen_set.add(d_int)
                else:
                    partial_map[d_int] = s_int

        # Unseen docs below watermark: every d < watermark not yet reached by its old owner rank
        for d in range(watermark):
            owner = d % saved_world
            if d >= rank_doc_idx[owner]:
                unseen_set.add(d)
        # Never duplicate a doc already tracked as partial
        unseen_set.difference_update(partial_map.keys())

        all_partials = sorted(partial_map.items())
        all_unseen = sorted(unseen_set)

        # Deterministic round-robin assignment across new ranks
        my_partials = [item for i, item in enumerate(all_partials) if i % cur_world == cur_rank]
        my_unseen = [d for i, d in enumerate(all_unseen) if i % cur_world == cur_rank]

        self.document_index = watermark
        self._current_doc_index = None
        self.current_chunk_step = 0
        self._iteration_count = 0
        self._pending_partials = my_partials
        self._pending_docs = my_unseen
        self._cached_length = None
        for attr in ("_recurrent_documents", "_recurrent_doc_indices", "_recurrent_steps"):
            if hasattr(self, attr):
                delattr(self, attr)

        resumed_budget = self._compute_resumed_max_iterations(
            watermark, all_partials, all_unseen, cur_world,
            already_done=sum(int(st.get("_iteration_count", 0)) for st in per_rank),
        )
        self._resumed_remaining_length = resumed_budget
        self._max_iterations = resumed_budget if self.dist else None
        self._skip_reinit = True

    def remaining_length(self) -> int:
        if getattr(self, "_skip_reinit", False):
            if getattr(self, "_resumed_remaining_length", None) is not None:
                return max(0, int(self._resumed_remaining_length) - int(getattr(self, "_iteration_count", 0)))
            if getattr(self, "_max_iterations", None) is not None:
                return max(0, int(self._max_iterations) - int(getattr(self, "_iteration_count", 0)))
            return max(0, len(self) - int(getattr(self, "_iteration_count", 0)))
        return len(self)

    def _compute_resumed_max_iterations(self, watermark: int, all_partials: List[tuple],
                                        all_unseen: List[int], cur_world: int,
                                        already_done: int) -> int:
        total_docs = int(self.total_documents or 0)
        rem_docs = max(0, total_docs - watermark)
        is_chunked = self.current_iteration_modality in (
            'chunked_tokens', 'chunked_features', 'chunked_for_recurrence'
        )
        if not is_chunked:
            counts = [0] * cur_world
            for i, _ in enumerate(all_unseen):
                counts[i % cur_world] += 1
            for r in range(cur_world):
                # Count integers d in [watermark, total_docs) with d % cur_world == r
                if rem_docs > 0:
                    first = watermark + ((r - watermark) % cur_world)
                    if first < total_docs:
                        counts[r] += 1 + (total_docs - 1 - first) // cur_world
            return max(counts) if counts else 0

        # Chunked modalities: exact scan when remaining docs fit within env limit
        pending_chunks = [0] * cur_world
        for i, (d, s) in enumerate(all_partials):
            pending_chunks[i % cur_world] += self._count_doc_chunks(d, start_step=s)
        for i, d in enumerate(all_unseen):
            pending_chunks[i % cur_world] += self._count_doc_chunks(d, start_step=0)

        if rem_docs <= env.MDAT_EXACT_RESUME_SCAN_LIMIT:
            for d in range(watermark, total_docs):
                pending_chunks[d % cur_world] += self._count_doc_chunks(d, start_step=0)
            return max(pending_chunks) if pending_chunks else 0

        # Large-corpus O(1) safe upper bound: never truncates a real chunk
        total_chunks = int(self.total_divided_chunks or 0)
        rem_total = max(0, total_chunks - already_done)
        max_doc_chunks = 0
        if self.current_strategy is not None:
            for row in self.db.list_datasets():
                st = self.db.get_strategy_datasets(self.current_strategy.strategy_name, row['ds_map_id'])
                if st and st.get('max_chunks_per_doc'):
                    max_doc_chunks = max(max_doc_chunks, math.ceil(int(st['max_chunks_per_doc']) / self.chunk_multiplier))
        max_pending = max(pending_chunks) if pending_chunks else 0
        return math.ceil(rem_total / max(cur_world, 1)) + max_pending + max_doc_chunks

    # ------------------------------------------------------------- iteration
    def __iter__(self, with_prefetch=True):
        self.stop_prefetch()
        resuming = getattr(self, '_skip_reinit', False)
        self.current_document = None

        if not resuming:
            self.current_chunk_step = 0
            self.document_index = 0
            self._current_doc_index = None
            self._iteration_count = 0
            self._pending_partials = []
            self._pending_docs = []
            self._resumed_remaining_length = None
            for attr in ('_max_iterations', '_recurrent_documents', '_recurrent_doc_indices', '_recurrent_steps'):
                if hasattr(self, attr):
                    delattr(self, attr)
            if getattr(self, '_active_view_shuffled', False):
                self._get_shuffle_reader().seek_document(0)
            if with_prefetch and self.prefetch_buffer:
                self.start_prefetch(max_prefetch=self.prefetch_buffer, shuffled=self._active_view_shuffled)
        else:
            print("MDAT is resuming training from external logic.")
            print("Document index: ", self.document_index)
            print("Chunk step: ", self.current_chunk_step)
            print("Max iterations: ", getattr(self, '_max_iterations', None))
            print("Iteration count: ", self._iteration_count)
            # Rehydrate mid-document state if we saved mid-document
            if self._current_doc_index is not None and self.current_chunk_step > 0:
                self.current_document = self._load_doc_at(
                    self._current_doc_index, shuffled=self._active_view_shuffled
                )
            # Rehydrate recurrent cells from lightweight saved indices
            if (getattr(self, 'current_iteration_modality', None) == 'chunked_for_recurrence'
                    and getattr(self, '_recurrent_doc_indices', None)):
                self._recurrent_documents = [
                    self._load_doc_at(idx, shuffled=self._active_view_shuffled) if idx is not None else None
                    for idx in self._recurrent_doc_indices
                ]
            self._seek_document_pointer(self.document_index)
            if with_prefetch and self.prefetch_buffer:
                self.start_prefetch(max_prefetch=self.prefetch_buffer, shuffled=self._active_view_shuffled)
        return self

    def _chunk_payload_key(self, document) -> Optional[str]:
        if document is None:
            return None
        if self.current_iteration_modality == 'chunked_features' and 'chunked_features' in document:
            return 'chunked_features'
        if 'chunked_tokens' in document:
            return 'chunked_tokens'
        if 'chunked_features' in document:
            return 'chunked_features'
        return None

    def _get_next_chunk_from_document(self, document, chunk_step):
        """Extract the next chunk window (chunk_multiplier base chunks) plus optional aligned slices.
        Returns: (chunk, next_chunk_step, has_more_chunks, extras_dict)
        """
        payload_key = self._chunk_payload_key(document)
        if payload_key is None:
            return None, 0, False, {}
        chunks_list = document[payload_key]
        total_chunks = len(chunks_list)
        if chunk_step >= total_chunks:
            return None, 0, False, {}
        end_step = min(chunk_step + self.chunk_multiplier, total_chunks)
        selected_chunks = chunks_list[chunk_step:end_step]
        new_chunk_step = end_step

        first = selected_chunks[0] if selected_chunks else None
        is_continuous = isinstance(first, np.ndarray) and first.ndim >= 2
        if is_continuous:
            chunk = np.concatenate(selected_chunks, axis=0)
            if getattr(self, 'max_seq_len', None) is not None and chunk.shape[0] > self.max_seq_len:
                print(f"WARNING: A sequence is longer than max length ({chunk.shape[0]} > {self.max_seq_len}) and it's truncated")
                chunk = chunk[:self.max_seq_len]
        else:
            chunk = np.concatenate(selected_chunks).tolist() if len(selected_chunks) > 1 else list(selected_chunks[0])
            if getattr(self, 'max_seq_len', None) is not None and len(chunk) > self.max_seq_len:
                print(f"WARNING: A sequence is longer than max length ({len(chunk)} > {self.max_seq_len}) and it's truncated")
                chunk = chunk[:self.max_seq_len]

        aligned: Dict[str, Any] = {}
        chunk_len = chunk.shape[0] if is_continuous else len(chunk)
        for src_key, dst_key in (('chunked_modality_ids', 'token_modality_ids'), ('chunked_labels', 'token_labels')):
            if src_key in document and document[src_key]:
                sel = document[src_key][chunk_step:end_step]
                flat = [v for part in sel for v in part]
                aligned[dst_key] = flat[:chunk_len]

        has_more_chunks = new_chunk_step < total_chunks
        return chunk, new_chunk_step, has_more_chunks, aligned

    def _extract_doc_label(self, doc):
        """Extract and resolve document-level label if label_column is configured.
        Returns (has_label, mapped_value, should_skip_doc)."""
        if not self.label_column or not isinstance(doc, dict):
            return False, None, False
        if self.label_resolver is not None and self.label_resolver.config.task == 'token-level':
            return False, None, False
        meta = doc.get('meta') if isinstance(doc.get('meta'), dict) else doc
        raw_val = meta.get(self.label_column) if isinstance(meta, dict) else None
        if raw_val is None and self.label_column in doc:
            raw_val = doc.get(self.label_column)
        if self.label_resolver is None:
            return raw_val is not None, raw_val, False
        mapped = self.label_resolver.map_label(raw_val)
        if mapped is None and self.label_resolver.classification_labels:
            return False, None, True
        return mapped is not None, mapped, False

    def _doc_modality_info(self, doc):
        ds_name = doc.get('dataset_name') if isinstance(doc, dict) else None
        ds = self.loaded_datasets.get(ds_name) if ds_name else None
        mod = 'text'
        if ds is not None:
            raw_mod = (ds.row or {}).get('modality')
            if isinstance(raw_mod, str):
                try:
                    mod = json.loads(raw_mod)
                except ValueError:
                    mod = raw_mod
            elif raw_mod:
                mod = raw_mod
        if isinstance(mod, list):
            mod = mod[0] if mod else 'text'
        return str(mod)

    def _build_modality_mask(self, doc_modality: str, doc: Any) -> List[bool]:
        raw_mods = self.manifest.get('modalities', '["text"]')
        mods = json.loads(raw_mods) if isinstance(raw_mods, str) else list(raw_mods or ['text'])
        meta = doc.get('meta') if isinstance(doc, dict) and isinstance(doc.get('meta'), dict) else {}
        if isinstance(meta.get('modality_mask'), list):
            return [bool(v) for v in meta['modality_mask']]
        present = {doc_modality}
        ds_name = doc.get('dataset_name') if isinstance(doc, dict) else None
        ds = self.loaded_datasets.get(ds_name) if ds_name else None
        if ds is not None and isinstance(doc, dict):
            for spec in ds.column_specs.values():
                if spec.modality and spec.name in doc:
                    present.add(spec.modality)
        return [m in present for m in mods]

    def __next__(self):
        if getattr(self, '_skip_reinit', False):
            self._skip_reinit = False
        if not hasattr(self, '_iteration_count'):
            self._iteration_count = 0
        if self.dist:
            if not hasattr(self, '_max_iterations') or self._max_iterations is None:
                self._max_iterations = len(self)
            if self._iteration_count >= self._max_iterations:
                raise StopIteration
        result = None
        is_same_document = False
        aligned_extras: Dict[str, Any] = {}
        doc_label_pair = (False, None)

        try:
            active_doc = None
            if self.current_iteration_modality in ['document', 'text', 'raw', 'tokens', 'chunks']:
                while True:
                    self.current_document = self.load_next_document(shuffled=self._active_view_shuffled)
                    has_lbl, lbl_val, skip = self._extract_doc_label(self.current_document)
                    if skip:
                        continue
                    doc_label_pair = (has_lbl, lbl_val)
                    active_doc = self.current_document
                    if self.current_iteration_modality == 'text' and isinstance(active_doc, dict) and 'data' in active_doc:
                        result = active_doc['data']
                    elif self.current_iteration_modality == 'raw' and isinstance(active_doc, dict) and 'raw' in active_doc:
                        result = active_doc['raw']
                    else:
                        result = active_doc
                    break

            elif self.current_iteration_modality in ('chunked_tokens', 'chunked_features'):
                if not hasattr(self, 'current_chunk_step'):
                    self.current_chunk_step = 0
                    self.current_document = None

                while True:
                    payload_key = self._chunk_payload_key(self.current_document)
                    is_document_exhausted = (
                        self.current_document is None
                        or payload_key is None
                        or self.current_chunk_step >= len(self.current_document[payload_key])
                    )

                    if is_document_exhausted:
                        if self._pending_partials:
                            doc_idx, saved_step = self._pending_partials.pop(0)
                            self.current_document = self._load_doc_at(doc_idx, shuffled=self._active_view_shuffled)
                            self._current_doc_index = doc_idx
                            self.current_chunk_step = saved_step
                            is_same_document = saved_step > 0
                        else:
                            self.current_document = self.load_next_document(shuffled=self._active_view_shuffled)
                            self.current_chunk_step = 0
                            is_same_document = False
                        has_lbl, lbl_val, skip = self._extract_doc_label(self.current_document)
                        if skip:
                            self.current_document = None
                            self._current_doc_index = None
                            self.current_chunk_step = 0
                            continue
                    else:
                        is_same_document = True
                        has_lbl, lbl_val, _ = self._extract_doc_label(self.current_document)

                    result, next_step, has_more, aligned_extras = self._get_next_chunk_from_document(
                        self.current_document, self.current_chunk_step
                    )
                    if result is not None:
                        active_doc = self.current_document
                        doc_label_pair = (has_lbl, lbl_val)
                        if has_more:
                            self.current_chunk_step = next_step
                        else:
                            # Document finished: clear active doc so state_dict points cleanly to next doc
                            self.current_document = None
                            self._current_doc_index = None
                            self.current_chunk_step = 0
                        break
                    self.current_document = None
                    self._current_doc_index = None
                    self.current_chunk_step = 0

            elif self.current_iteration_modality == 'chunked_for_recurrence':
                if not hasattr(self, '_recurrent_documents'):
                    self._recurrent_documents = [None] * self.batch_size
                    self._recurrent_doc_indices = [None] * self.batch_size
                    self._recurrent_steps = [0] * self.batch_size
                    for i in range(self.batch_size):
                        if self._pending_partials:
                            doc_idx, saved_step = self._pending_partials.pop(0)
                            self._recurrent_documents[i] = self._load_doc_at(doc_idx, shuffled=self._active_view_shuffled)
                            self._recurrent_doc_indices[i] = doc_idx
                            self._recurrent_steps[i] = saved_step
                        else:
                            try:
                                self._recurrent_documents[i] = self.load_next_document(shuffled=self._active_view_shuffled)
                                self._recurrent_doc_indices[i] = self._current_doc_index
                                self._recurrent_steps[i] = 0
                            except StopIteration:
                                break

                document_cell_index = self._iteration_count % self.batch_size
                current_document = self._recurrent_documents[document_cell_index]
                current_chunk_step = self._recurrent_steps[document_cell_index]

                payload_key = self._chunk_payload_key(current_document)
                is_document_exhausted = (
                    current_document is None
                    or payload_key is None
                    or current_chunk_step >= len(current_document[payload_key])
                )

                if is_document_exhausted:
                    if self._pending_partials:
                        doc_idx, saved_step = self._pending_partials.pop(0)
                        self._recurrent_documents[document_cell_index] = self._load_doc_at(doc_idx, shuffled=self._active_view_shuffled)
                        self._recurrent_doc_indices[document_cell_index] = doc_idx
                        self._recurrent_steps[document_cell_index] = saved_step
                        is_same_document = saved_step > 0
                    else:
                        self._recurrent_documents[document_cell_index] = self.load_next_document(shuffled=self._active_view_shuffled)
                        self._recurrent_doc_indices[document_cell_index] = self._current_doc_index
                        self._recurrent_steps[document_cell_index] = 0
                        is_same_document = False
                else:
                    is_same_document = current_chunk_step > 0

                while True:
                    doc = self._recurrent_documents[document_cell_index]
                    has_lbl, lbl_val, skip = self._extract_doc_label(doc)
                    if not skip:
                        result, new_step, has_more, aligned_extras = self._get_next_chunk_from_document(
                            doc, self._recurrent_steps[document_cell_index]
                        )
                        if result is not None:
                            active_doc = doc
                            doc_label_pair = (has_lbl, lbl_val)
                            if has_more:
                                self._recurrent_steps[document_cell_index] = new_step
                            else:
                                self._recurrent_documents[document_cell_index] = None
                                self._recurrent_doc_indices[document_cell_index] = None
                                self._recurrent_steps[document_cell_index] = 0
                            break
                    if self._pending_partials:
                        doc_idx, saved_step = self._pending_partials.pop(0)
                        self._recurrent_documents[document_cell_index] = self._load_doc_at(doc_idx, shuffled=self._active_view_shuffled)
                        self._recurrent_doc_indices[document_cell_index] = doc_idx
                        self._recurrent_steps[document_cell_index] = saved_step
                        is_same_document = saved_step > 0
                    else:
                        self._recurrent_documents[document_cell_index] = self.load_next_document(shuffled=self._active_view_shuffled)
                        self._recurrent_doc_indices[document_cell_index] = self._current_doc_index
                        self._recurrent_steps[document_cell_index] = 0
                        is_same_document = False

            else:
                raise ValueError(f"Unknown iteration modality: {self.current_iteration_modality}")

            doc_modality = self._doc_modality_info(active_doc)
            return_dict: Dict[str, Any] = {"object": result, "modality": doc_modality}

            if 'token_labels' in aligned_extras:
                return_dict['labels'] = aligned_extras['token_labels']
            elif doc_label_pair[0]:
                return_dict['labels'] = doc_label_pair[1]

            if 'token_modality_ids' in aligned_extras:
                return_dict['token_modality_ids'] = aligned_extras['token_modality_ids']
            if self.emit_modality_mask and active_doc is not None:
                return_dict['modality_mask'] = self._build_modality_mask(doc_modality, active_doc)

            if self.extra_columns and isinstance(active_doc, dict):
                extras_out = {}
                for col in self.extra_columns:
                    if col in active_doc:
                        extras_out[col] = active_doc[col]
                if extras_out:
                    return_dict['extra_columns'] = extras_out

            if self.wants_metadata and isinstance(active_doc, dict):
                meta_out = {}
                if isinstance(active_doc.get('meta'), dict):
                    meta_out.update(active_doc['meta'])
                for k, v in active_doc.items():
                    if k not in ('chunked_tokens', 'chunked_features', 'chunked_modality_ids', 'chunked_labels'):
                        meta_out[k] = v
                return_dict['metadata'] = meta_out

            self._iteration_count += 1
            if self.dist:
                return_dict["worker_has_finished"] = None
                self._last_item = result
            if self.current_iteration_modality == 'chunked_for_recurrence':
                return_dict["is_same_document"] = is_same_document
            return return_dict

        except StopIteration:
            if self.dist:
                self._iteration_count += 1
                if self.current_iteration_modality == 'chunked_for_recurrence':
                    return {"object": [0], "worker_has_finished": True, "modality": "text", "is_same_document": False}
                return {"object": [0], "worker_has_finished": True, "modality": "text"}
            raise

    def set_iteration_modality(self, modality, with_meta=False, return_raw=False, add_special_tokens=True,
                               extra_columns: Optional[List[str]] = None,
                               label_column: Optional[str] = None,
                               label_resolver=None,
                               token_label_column: Optional[str] = None,
                               emit_modality_mask: bool = False):
        supported_modalities = (
            'document', 'text', 'raw', 'tokens', 'chunked_tokens', 'chunked_features',
            'strategy_default', 'chunks', 'chunked_for_recurrence',
        )
        if modality not in supported_modalities:
            raise ValueError(f"Unsupported modality: {modality!r} (expected one of {supported_modalities})")
        self.current_iteration_modality = modality
        if modality in ('document', 'text'):
            wanted_from_strategy = []
            wanted_from_dbs = ['data']
            self.len = self.total_documents
            if modality == 'text' and not with_meta and not label_column and not extra_columns and not emit_modality_mask:
                return_raw = True
        elif modality == 'raw':
            wanted_from_strategy = []
            wanted_from_dbs = ['raw']
            self.len = self.total_documents
            if not with_meta and not label_column and not extra_columns and not emit_modality_mask:
                return_raw = True
        elif modality == 'tokens':
            wanted_from_strategy = ['tokens']
            wanted_from_dbs = []
            self.len = self.total_documents
        elif modality == 'chunks':
            wanted_from_strategy = ['chunks']
            wanted_from_dbs = []
            self.len = self.total_documents
        elif modality in ('chunked_tokens', 'chunked_features', 'chunked_for_recurrence'):
            wanted_from_strategy = ['chunked_features'] if modality == 'chunked_features' else ['chunked_tokens']
            wanted_from_dbs = []
            self.len = self.total_divided_chunks
            if modality == 'chunked_for_recurrence':
                assert self.batch_size is not None
        elif modality == 'strategy_default':
            wanted_from_strategy = ['strategy_default']
            wanted_from_dbs = []
            self.len = 0

        self.wants_metadata = bool(with_meta)
        self.label_column = label_column
        self.label_resolver = label_resolver
        self.token_label_column = token_label_column
        self.extra_columns = list(extra_columns or [])
        self.emit_modality_mask = bool(emit_modality_mask)

        if (with_meta or label_column or emit_modality_mask) and modality != 'raw' and 'meta' not in wanted_from_dbs:
            wanted_from_dbs.append('meta')
        for col in self.extra_columns:
            if col not in wanted_from_dbs:
                wanted_from_dbs.append(col)
        if token_label_column and 'chunked_labels' not in wanted_from_strategy:
            wanted_from_strategy.append('chunked_labels')

        for ds in self.loaded_datasets.values():
            ds.set_default_wanted(from_dbs=wanted_from_dbs, from_strategy=wanted_from_strategy,
                                  raw=return_raw, add_special_tokens=add_special_tokens)

    def get_iteration_modality(self):
        return self.current_iteration_modality

    def set_strategy(self, strategy_name, max_seq_len=None):
        self.current_strategy = PretokenizationStrategy.from_dict(db=self.db, strategy_name=strategy_name,
                                                                  pretok_path=self.pretok_path,
                                                                  functions_path=self.functions_path)
        if max_seq_len is not None:
            base_chunk_size = self.current_strategy.chunk_size
            if base_chunk_size is not None:
                assert max_seq_len % base_chunk_size == 0, \
                    f"max_seq_len {max_seq_len} must be a multiple of the strategy base chunk size {base_chunk_size}"
                self.chunk_multiplier = (max_seq_len // base_chunk_size)
                self.max_seq_len = max_seq_len
        else:
            self.max_seq_len = self.current_strategy.chunk_size
            self.chunk_multiplier = 1
        self.total_chunks = 0
        self.total_tokens = 0
        self.total_divided_chunks = 0
        preserved_ids = self.db.ask_view(view=self.current_view, keys='preserved_datasets')
        partial_ids = self.db.ask_view(view=self.current_view, keys='partial_datasets')
        used_datasets = preserved_ids + partial_ids
        ds_map = self.db.get_dsmap(key='id')
        covered = 0
        missed = []
        for ds_id in used_datasets:
            ds = self[ds_map[ds_id]]
            try:
                ds._attach_strategy(strategy_name)
                strategy_stats = self.db.get_strategy_datasets(strategy_name, ds_id)
                self.total_chunks += strategy_stats.get('total_chunks', 0)
                self.total_tokens += strategy_stats.get('total_tokens', 0)
                if 'chunks' in self.current_strategy.returns:
                    precomp = self.db.get_strategy_precomp(
                        strategy_name=strategy_name,
                        submdat_id=ds_id,
                        view_name=None if ds_id in preserved_ids else self.current_view,
                        multiplier=self.chunk_multiplier)
                    if precomp:
                        self.total_divided_chunks += precomp[0].get('precomputed_length', 0)
                covered += 1
            except DatasetMissesStrategy:
                missed.append(ds_map[ds_id])
            except FileNotFoundError:
                self.current_strategy = None
                raise
            except Exception as e:
                print(f"Error accumulating stats for dataset {ds_map[ds_id]} with strategy {strategy_name}: {e}")
        if missed:
            print(f"Datasets not pretokenized with strategy '{strategy_name}' (excluded from this strategy): {missed}")
        self._strategy_desynced = self.desynced_strategies()
        if self._strategy_desynced:
            print(f"WARNING: strategy '{strategy_name}' is DESYNCED with appended documents: "
                  f"{self._strategy_desynced}. Run `sync --strategy {strategy_name}` before training.")
        if covered == 0:
            print(f"No dataset of view '{self.current_view}' is pretokenized with '{strategy_name}'.")
            self.current_strategy = None

    # ---------------------------------------------------------------- export
    def export_view(self, output_file, view='default', wanted='document', data_field_name='text',
                    with_meta=True, limiter=None, format='jsonl'):
        if format not in ('jsonl', 'txt'):
            raise ValueError(f"Unsupported export format {format!r}; choose 'jsonl' or 'txt'.")
        self.set_view(view)
        self._reset_document_pointer()
        self.set_iteration_modality('document' if format == 'txt' else wanted,
                                    with_meta=False if format == 'txt' else with_meta)

        counter = 0
        try:
            if format == 'txt':
                with open(output_file, "w", encoding="utf-8") as f:
                    for wrapped in self:
                        if limiter is not None and counter >= limiter:
                            break
                        item = wrapped['object']
                        data = item['data'] if isinstance(item, dict) else item
                        if isinstance(data, bytes):
                            data = data.decode("utf-8", errors="replace")
                        f.write(str(data).replace("\n", " ") + "\n")
                        counter += 1
            else:
                with open(output_file, "wb") as f:
                    for wrapped in tqdm(self):
                        if limiter is not None and counter >= limiter:
                            break
                        item = wrapped['object']
                        if wanted == 'raw' and isinstance(item, dict):
                            data = item
                        elif wanted == 'text' and isinstance(item, str):
                            data = {data_field_name: item}
                            if with_meta and 'metadata' in wrapped:
                                data["meta"] = wrapped['metadata']
                        else:
                            data = {
                                "group": item.get('dataset_name') or item.get('submdat_name'),
                                data_field_name: item['data']
                            }
                            if with_meta:
                                meta = {k: v for k, v in item.items() if k not in ('dataset_name', 'submdat_name', 'data')}
                                data["meta"] = meta
                        f.write(json_dumps_bytes(data))
                        f.write(b"\n")
                        counter += 1
        finally:
            self.stop_prefetch()
        return counter

    def get_distributed_length_before_training(self, num_devices=1):
        if self.current_view is None:
            raise ValueError("No active view: call set_view() before asking for the distributed length.")
        if self.current_iteration_modality in ('chunked_tokens', 'chunked_features', 'chunked_for_recurrence'):
            if self.current_strategy is None:
                raise ValueError("No strategy set: call set_strategy() before asking for the distributed length "
                                 "(distributed lengths are defined on chunked iterations).")
            try:
                max_len = 0
                for w in range(num_devices):
                    w_len = self.db.get_worker_length_distributed(
                        target_num_workers=num_devices, target_worker_id=w,
                        view_name=self.current_view, strategy_name=self.current_strategy.strategy_name,
                        chunk_multiplier=self.chunk_multiplier)
                    if w_len > max_len:
                        max_len = w_len
                return max_len
            except ValueError:
                return self._estimated_worker_length(f"for {num_devices} workers", num_workers=num_devices)
        return math.ceil(int(self.len or 0) / max(int(num_devices or 1), 1))

    def _estimated_worker_length(self, note: str = "", num_workers: Optional[int] = None) -> int:
        workers = max(int(num_workers or getattr(self, "world_size", 1) or 1), 1)
        total = int(self.total_divided_chunks or self.len or 0)
        length = math.ceil(total / workers) if total else 0
        print(f"WARNING: no precomputed distributed length for view '{self.current_view}', strategy "
              f"'{getattr(self.current_strategy, 'strategy_name', None)}', multiplier "
              f"{self.chunk_multiplier}{', ' + note if note else ''}: estimating {length} windows per "
              f"worker from a total of {total}.")
        return length

    def __len__(self):
        if self.dist:
            if self.current_iteration_modality in ('chunked_tokens', 'chunked_features', 'chunked_for_recurrence'):
                if self._cached_length is not None:
                    return self._cached_length
                import torch
                import torch.distributed as dist
                try:
                    this_worker_length = self.db.get_worker_length_distributed(
                        target_num_workers=self.world_size, target_worker_id=self.rank_size,
                        view_name=self.current_view, strategy_name=self.current_strategy.strategy_name,
                        chunk_multiplier=self.chunk_multiplier)
                    if dist.is_initialized():
                        from matformer.utils.gpu import accelerator
                        dev = accelerator.collective_device("cpu", backend=dist.get_backend())
                        length_tensor = torch.tensor([this_worker_length], dtype=torch.long, device=dev)
                        dist.all_reduce(length_tensor, op=dist.ReduceOp.MAX)
                        self._cached_length = int(length_tensor.item())
                        return self._cached_length
                    self._cached_length = max(
                        self.db.get_worker_length_distributed(
                            target_num_workers=self.world_size, target_worker_id=w,
                            view_name=self.current_view, strategy_name=self.current_strategy.strategy_name,
                            chunk_multiplier=self.chunk_multiplier)
                        for w in range(self.world_size)
                    )
                    return self._cached_length
                except ValueError:
                    total_docs = int(self.total_documents or 0)
                    if total_docs <= env.MDAT_EXACT_RESUME_SCAN_LIMIT:
                        if dist.is_initialized():
                            from matformer.utils.gpu import accelerator
                            my_len = sum(
                                self._count_doc_chunks(d)
                                for d in range(self.rank_size, total_docs, self.world_size)
                            )
                            dev = accelerator.collective_device("cpu", backend=dist.get_backend())
                            t = torch.tensor([my_len], dtype=torch.long, device=dev)
                            dist.all_reduce(t, op=dist.ReduceOp.MAX)
                            self._cached_length = int(t.item())
                        else:
                            self._cached_length = max(
                                (sum(self._count_doc_chunks(d) for d in range(w, total_docs, self.world_size))
                                 for w in range(self.world_size)),
                                default=0,
                            )
                        return self._cached_length
                    self._cached_length = self._estimated_worker_length(f"for worker {self.rank_size}")
                    return self._cached_length
            return math.ceil(int(self.len or 0) / max(int(self.world_size or 1), 1))
        return self.len

    def create_range_view(self, new_view_name: str, source_view: str = 'default',
                          start: int = 0, end: int = None) -> dict:
        """
        Create a new view slicing [start, end) documents from source_view's
        shuffle file, preserving their order (no re-shuffling). This is the
        building block of the "partition" feature and of head views.

        Per-multiplier iteration lengths for the new (partial) datasets are
        estimated proportionally from the source precomputes and stored as
        view precomputes, so chunked modalities get a usable len().

        Args:
            new_view_name: Name for the new view.
            source_view: View to slice from (must be shuffled).
            start: First document index (inclusive, default 0).
            end: Last document index (exclusive, None = to the end).
        """
        if self.readonly:
            raise MDatIsReadOnly("creating a range view requires a writable container")
        source_meta = self.db.get_view_row(source_view)
        if not source_meta:
            raise ValueError(f"Source view '{source_view}' not found.")
        struct_format = source_meta.get('shuffle_struct_format')
        if not struct_format:
            raise MDatNotShuffled(
                f"Source view '{source_view}' has no shuffle file, cannot slice it. "
                "Fix: shuffle it first (ds.shuffle('view'), or in the shell: `shuffle view`).")

        source_total = self.db.get_view_totals(view_name=source_view)['document_number']
        start = max(int(start or 0), 0)
        end = source_total if end is None else min(int(end), source_total)
        if end <= start:
            raise ValueError(f"Empty range [{start}, {end}) for view '{source_view}' ({source_total} documents).")
        if new_view_name in self.db.list_views():
            raise NameAlreadyUsed(f"View '{new_view_name}' already exists.")

        source_shuffle_path = os.path.join(self.shuffling_path, f'{source_view}.mdat')
        new_shuffle_path = os.path.join(self.shuffling_path, f'{new_view_name}.mdat')
        os.makedirs(self.shuffling_path, exist_ok=True)
        struct_size = struct.calcsize(struct_format)

        self.db.add_view(new_view_name)
        doc_counts = {}  # submdat_id -> documents selected in the window
        max_used = {}
        with open(source_shuffle_path, 'rb') as src, open(new_shuffle_path, 'wb') as dst:
            src.seek(start * struct_size)
            for _ in tqdm(range(end - start), desc=f"Building range view '{new_view_name}'"):
                raw = src.read(struct_size)
                if not raw:
                    break  # source file shorter than expected; stop cleanly
                dst.write(raw)
                submdat_id, doc_id = struct.unpack(struct_format, raw)
                doc_counts[submdat_id] = doc_counts.get(submdat_id, 0) + 1
                max_used[submdat_id] = max(max_used.get(submdat_id, 0), doc_id + 1)
        selected_total = sum(doc_counts.values())

        # Datasets appearing in the window are "partial"; the others "skipped"
        for sbm_id in set(self.db.get_dsmap(key='id').keys()):
            if sbm_id in doc_counts:
                self.db.link_submdat_view(submdat_id=sbm_id, view_name=new_view_name,
                                          is_skipped=0, is_partial=1, is_preserved=0,
                                          document_number=doc_counts[sbm_id], bytes_criteria=0)
                self.db.update_view_submdat(new_view_name, sbm_id,
                                            {'max_document_number': max_used.get(sbm_id, 0)})
            else:
                self.db.link_submdat_view(submdat_id=sbm_id, view_name=new_view_name,
                                          is_skipped=1, is_partial=0, is_preserved=0,
                                          document_number=0, bytes_criteria=0)

        # Proportional view precomputed lengths for every strategy/multiplier
        # the source datasets have (so len() works in chunked modalities)
        precomp_rows = []
        for strategy_name in self.list_strategies():
            for sbm_id, docs_selected in doc_counts.items():
                sbm_total = (self.db.get_submdat_row(sbm_id).get('document_number') or 0)
                for precomp in self.db.get_strategy_precomp(strategy_name=strategy_name, submdat_id=sbm_id):
                    estimate = math.ceil((precomp['precomputed_length'] or 0) * docs_selected / max(sbm_total, 1))
                    precomp_rows.append((strategy_name, new_view_name, sbm_id,
                                         precomp['multiplier'], estimate))
        self.db.set_strategy_view_precomp_many(precomp_rows)

        self.db.update_view_row(new_view_name, {
            'shuffle_struct_format': struct_format,
            'shuffle_document_number': self._shuffle_file_documents(new_view_name, struct_format)})
        print(f"Range view '{new_view_name}': {selected_total} documents from '{source_view}'[{start}:{end}].")
        return self.db.get_view_row(new_view_name)

    def ensure_range_view(self, source_view: str, start: int = None, end: int = None) -> str:
        """Return the name of a range view slicing [start, end) of source_view,
        creating it on first use (deterministic name). Used by the
        partition_start/partition_end data configuration."""
        view_name = f"{source_view}_p{start if start is not None else 0}_{end if end is not None else 'end'}"
        if view_name not in self.db.list_views():
            self.create_range_view(view_name, source_view=source_view, start=start or 0, end=end)
        return view_name

    def create_head_view(self, n: int, new_view_name: str, source_view: str = 'default') -> dict:
        """New view with the first n documents of source_view (see create_range_view)."""
        return self.create_range_view(new_view_name, source_view=source_view, start=0, end=n)

    @staticmethod
    def parse_selection(spec: Any) -> Dict[str, Any]:
        if isinstance(spec, dict):
            return dict(spec)
        out: Dict[str, Any] = {}
        for pair in str(spec).split(","):
            if "=" not in pair:
                raise ValueError(f"bad selection item '{pair}' (expected name=value)")
            k, v = pair.split("=", 1)
            k, v = k.strip(), v.strip()
            if v.lower() in ("preserved", "skipped"):
                out[k] = v.lower()
            else:
                for cast in (int, float):
                    try:
                        out[k] = cast(v)
                        break
                    except ValueError:
                        pass
                else:
                    out[k] = v
        return out

    def create_view(
        self,
        name: str,
        mode: str = "all",
        *,
        datasets: Optional[Any] = None,
        selection: Optional[Any] = None,
        count: Optional[int] = None,
        start: Optional[int] = None,
        end: Optional[int] = None,
        source: Optional[str] = None,
        action: str = "preserved",
        auto_shuffle: bool = True,
        activate: bool = False,
    ) -> Dict[str, Any]:
        if self.readonly:
            raise MDatIsReadOnly("creating a view requires a writable container")
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("View name is required.")
        src = str(source or "").strip() or getattr(self, "current_view", None) or "default"

        if mode in ("head", "range"):
            vrow = self.db.get_view_row(src)
            if not vrow:
                raise ValueError(f"Source view '{src}' not found.")
            if not vrow.get("shuffle_struct_format"):
                if not auto_shuffle:
                    raise ValueError(f"Source view '{src}' must be shuffled before slicing.")
                self.shuffle(src)
            if mode == "head":
                if count is None or int(count) <= 0:
                    raise ValueError("count must be a positive integer for mode='head'.")
                row = self.create_head_view(int(count), clean_name, source_view=src)
                info: Dict[str, Any] = {"view": clean_name, "mode": "head", "count": int(count), "source": src, "row": row}
            else:
                s_idx = int(start or 0)
                e_idx = None if end in (None, "") else int(end)
                row = self.create_range_view(clean_name, source_view=src, start=s_idx, end=e_idx)
                info = {"view": clean_name, "mode": "range", "start": s_idx, "end": e_idx, "source": src, "row": row}
        elif selection is not None:
            sel_dict = self.parse_selection(selection)
            row = self.register_new_view({"view_name": clean_name, "selection": sel_dict, "shuffle": bool(auto_shuffle)})
            info = {"view": clean_name, "mode": "selection", "selection": sel_dict, "shuffle": bool(auto_shuffle), "row": row}
        else:
            all_ds = self.list_datasets()
            if not all_ds:
                raise ValueError("No datasets in container.")
            if datasets in (None, ""):
                picked: List[str] = []
            elif isinstance(datasets, (list, tuple, set)):
                picked = [str(x).strip() for x in datasets if str(x).strip()]
            else:
                picked = [p.strip() for p in str(datasets).split(",") if p.strip()]
            selected = set(picked) if picked else set(all_ds)
            unknown = selected - set(all_ds)
            if unknown:
                raise DatasetNotFound(f"Unknown dataset(s): {sorted(unknown)} (available: {all_ds})")
            parsed_action = self.parse_selection(f"x={action or 'preserved'}")["x"]
            sel_dict = {d: (parsed_action if d in selected else "skipped") for d in all_ds}
            row = self.register_new_view({"view_name": clean_name, "selection": sel_dict, "shuffle": bool(auto_shuffle)})
            info = {
                "view": clean_name, "mode": "all",
                "selected": len(selected), "total": len(all_ds),
                "shuffle": bool(auto_shuffle), "row": row,
            }

        if activate:
            self.set_view(clean_name)
        info["active"] = bool(activate)
        return info

    def __str__(self):
        stringa = ""
        stringa += ("\n---- Matformer Dataset Container ----")
        for k in self.manifest.keys():
            stringa += (f"\n{k}: {self.manifest[k]}")
        stringa += (f"\n Current strategy: {self.current_strategy}")
        stringa += (f"\n Total documents: {self.total_documents}")
        stringa += (f"\n Total tokens: {self.total_tokens}")
        stringa += (f"\n Total chunks: {self.total_chunks}")
        stringa += (f"\n Total divided chunks: {self.total_divided_chunks}")
        stringa += (f"\n Current iteration modality: {self.current_iteration_modality}")
        stringa += (f"\n Datasets: {self.list_submdat()}")
        return stringa


MatformerDataset = MDatContainer
