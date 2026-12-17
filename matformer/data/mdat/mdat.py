"""MDat: a single dataset — raw data (LMDB stores) + pretokenization strategies.

An MDat can live in two ways:

* **internal** to a container (MDatContainer): its folder is
  ``<container>/datasets/<name>`` and all its rows live in the container
  catalog;
* **standalone**: ``MDat.create_standalone(path)`` makes a self-contained
  dataset folder (``mdat.db`` + ``datasets/`` + ``pretok/`` + ``shuffling/``).
  Physically the folder is a minimal container holding exactly this one
  dataset ("its own stupid container"), so a standalone dataset is immediately
  shufflable, viewable and trainable on its own; at the same time any number
  of other containers can ``link_dataset()`` it.

When a container loads a linked dataset it builds an MDat bound to the host
container, but reading *configuration* (storage databases, strategy stats)
goes through the dataset's own catalog (``config_db``/``config_id``), while
``submdat_path``/``pretok_base_path`` point inside the external folder.

A *generation* counter is bumped whenever the document set changes; adding a
pretokenization strategy does NOT bump it (that is harmless for containers
that already link the dataset).
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import random
import uuid as uuid_lib
from typing import Any, Dict, List, Optional

import numpy as np

from matformer.utils.presentations.progress import progress

from matformer.utils.env_variables import (
    MDAT_CHECKPOINT_EVERY,
    MDAT_INGEST_MAP_MULTIPLIER,
    MDAT_LMDB_BATCH_SIZE,
    MDAT_MAP_SIZE_HEADROOM,
    MDAT_MAX_PRECOMPUTED_MULTIPLIER,
    MDAT_MIN_DOC_BYTES,
    MDAT_MIN_MAP_SIZE,
    MDAT_PEEK_CHARS,
    MDAT_PRETOK_BATCH_SIZE,
    MDAT_PRETOK_DISK_MULTIPLIER,
    MDAT_PRETOK_MAP_SIZE,
    MDAT_STORAGE_MAP_SIZE,
)
from .lmdb_store import LMDBDataset
from .mdat_common import (
    ColumnSpec,
    DatasetAlreadyExists,
    DatasetMissesStrategy,
    DatasetNotFound,
    MDatIsReadOnly,
    MissingTransformFunction,
    RandomPermutator,
    TransformFunctionNotFound,
    decode_column_value,
    encode_column_value,
    is_mdat_catalog_folder,
    json_dumps_bytes,
    json_loads,
    sanify_name,
    utc_now_iso,
)
from .preprocessing import AtlasIterator, CSVIterator, HuggingFaceIterator, JSONIterator, LMDBIterator
from .strategy import (PretokenizationStrategy, PretokenizationWorker,
                       init_pretokenization_worker, process_documents_batch)
from .transforms import TransformFunction, resolve_transform_source

# Compatibility aliases (canonical definitions live in matformer.utils.env_variables)
DEFAULT_PRETOK_MAP_SIZE = MDAT_PRETOK_MAP_SIZE
DEFAULT_BATCH_SIZE = MDAT_LMDB_BATCH_SIZE
MAX_PRECOMPUTED_MULTIPLIER = MDAT_MAX_PRECOMPUTED_MULTIPLIER


class MDat:
    def __init__(self) -> None:
        self.current_strategy = None
        self.default_wanted_from_dbs = None
        self.default_wanted_from_strategy = None
        self.storage_db: Dict[str, LMDBDataset] = {}
        self.pretok_db: Dict[str, LMDBDataset] = {}
        self.column_specs: Dict[str, ColumnSpec] = {}
        self.default_map_size = MDAT_STORAGE_MAP_SIZE
        self.linked = False
        self.raw_missing = False
        self.default_raw = False
        self.default_add_special_tokens = True
        self._temp_transform_fn = None
        self._compiled_transforms: Dict[str, TransformFunction] = {}

    # ------------------------------------------------------------- binding
    def _bind(self, container: 'MDatContainer', dataset_name: str,
              folder_name: str = None, storage_root: str = None,
              config_db=None, config_id: int = None, row: Dict[str, Any] = None) -> None:
        from .container import MDatContainer
        if not isinstance(container, MDatContainer):
            raise TypeError(f"container must be an MDatContainer, got {type(container)}")
        self.container = container
        self.db = container.db
        self.mdat_path = container.mdat_path
        self.readonly = container.readonly
        self.name = dataset_name
        self.folder_name = folder_name or dataset_name
        self.storage_root_path = storage_root or container.mdat_path
        self.dataset_path = os.path.join(self.storage_root_path, container.DATASETS_DIR, self.folder_name)
        self.pretok_base_path = os.path.join(self.storage_root_path, container.PRETOK_DIR)
        self.config_db = config_db or container.db
        self.config_id = config_id
        self.row = row if row is not None else {}

    @property
    def submdat_name(self):
        return self.name

    @submdat_name.setter
    def submdat_name(self, value):
        self.name = value

    @property
    def submdat_id(self):
        return self.dataset_id

    @submdat_id.setter
    def submdat_id(self, value):
        self.dataset_id = value

    @property
    def submdat_path(self):
        return self.dataset_path

    @submdat_path.setter
    def submdat_path(self, value):
        self.dataset_path = value

    @property
    def mdat(self):
        return self.container

    def __str__(self):
        info = f"MDat: {self.name}, Documents: {self.len}"
        if self.current_strategy is not None:
            strategy_stats = self.config_db.get_strategy_datasets(self.current_strategy.strategy_name, self.config_id)
            if strategy_stats:
                info += f" Tokens: {strategy_stats['total_tokens']} Chunks: {strategy_stats['total_chunks']}"
        gaps = self.desynced_strategies() if isinstance(getattr(self, 'config_id', None), int) else []
        if gaps:
            info += f" DESYNCED: {gaps} (run sync_strategy)"
        return info

    # LEGACY_INTERNAL_COMPAT: load_dataset/create_dataset serve standalone datasets
    # (one dataset in its own mini-container) and legacy internal datasets of a container.
    @classmethod
    def load_dataset(cls, container: 'MDatContainer', dataset_name: str) -> 'MDat':
        instance = cls()
        instance._bind(container, dataset_name)
        if instance.name not in instance.container.list_datasets():
            raise DatasetNotFound(f"Dataset '{dataset_name}' is not registered in the container")
        if not os.path.isdir(instance.dataset_path):
            if not instance.pretokenized_strategies():
                raise FileNotFoundError(f"{instance.name} is registered but its folder is missing at {instance.dataset_path}.")
            instance.raw_missing = True
        else:
            instance.raw_missing = False
        instance.row = instance.config_db.get_dataset_row(dataset_name)
        instance.dataset_id = instance.config_db.get_dsmap(key='name', value=dataset_name)
        instance.config_id = instance.dataset_id
        instance.len = instance.row['document_number'] or 0
        instance.set_default_wanted()
        instance._load_storage_dbs()
        instance._check_missing_on_disk()
        return instance

    @classmethod
    def from_external(cls, container: 'MDatContainer', alias: str, row: Dict[str, Any],
                      external_root: str, external_db, external_name: str,
                      external_container=None) -> 'MDat':
        instance = cls()
        instance._bind(container, alias,
                       folder_name=external_name, storage_root=external_root,
                       config_db=external_db, config_id=row['ds_map_id'], row=row)
        instance.dataset_id = container.db.get_dsmap(key='name', value=alias)
        instance.linked = True
        instance.raw_missing = not os.path.isdir(instance.dataset_path)
        instance.external_container = external_container
        instance.external_name = external_name
        instance.len = row['document_number'] or 0
        instance.set_default_wanted()
        instance._load_storage_dbs()
        instance._check_missing_on_disk()
        return instance

    # ------------------------------------------------------ identity & staleness
    @property
    def uuid(self) -> str:
        row = self.config_db.get_dataset_row(self.config_id)
        identity = row.get('uuid')
        if not identity:
            identity = uuid_lib.uuid4().hex
            self.config_db.update_dataset_row(self.config_id, {'uuid': identity})
        return identity

    @property
    def generation(self) -> int:
        row = self.config_db.get_dataset_row(self.config_id)
        return int(row.get('generation') or 0)

    def _after_data_change(self):
        self.config_db.bump_generation(self.config_id)
        if self.linked:
            live = self.config_db.get_dataset_row(self.config_id)
            self.container.db.update_dataset_row(self.dataset_id, {
                'document_number': live.get('document_number') or 0,
                'generation': live.get('generation') or 0,
            })
            ext = getattr(self, 'external_container', None)
            if ext is not None:
                self.container._mirror_linked_dataset(self.dataset_id, ext, self.external_name)
        self.container._update_default_view(self.dataset_id)
        on_change = getattr(self.container, '_on_dataset_changed', None)
        if on_change is not None:
            on_change(self.dataset_id)

    # ----------------------------------------------------------- storage dbs
    def _check_writable(self):
        if self.readonly or (self.linked and self.container.readonly):
            raise MDatIsReadOnly(f"Dataset '{self.name}' is read-only"
                                 + (" (linked dataset in a read-only container)" if self.linked else ""))

    def _open_lmdb(self, path, comp_level, map_size, b_size=None, create=False):
        return LMDBDataset.open(
            path,
            compressed=comp_level > 0,
            readonly=False if create else self.readonly,
            compression_level=comp_level,
            map_size=math.ceil(map_size),
            batch_size=b_size or MDAT_LMDB_BATCH_SIZE,
        )

    def _load_map_size(self, db_info):
        info = self.config_db.get_storage_db_info(db_info['id'])
        disk_size = info.get('disk_size')
        declared = int(info.get('map_size') or 0)
        size = self.default_map_size if not isinstance(disk_size, int) or disk_size <= 1 else disk_size * MDAT_MAP_SIZE_HEADROOM
        size = max(size, declared)
        forced = getattr(self, '_forced_map_size', None)
        return max(size, forced) if forced else size

    def pretokenized_strategies(self) -> list:
        base = self.pretok_base_path
        if not os.path.isdir(base):
            return []
        return [one for one in sorted(os.listdir(base))
                if os.path.isdir(os.path.join(base, one, self.folder_name))]

    def _load_storage_dbs(self, batch_size=None):
        old = dict(self.storage_db)
        new_dbs = {}
        reused = set()
        self.column_specs = {}
        try:
            for dbs in self.config_db.get_dataset_databases(self.config_id):
                db_type = _role_of(dbs)
                extra = dbs.get('extra_data')
                if isinstance(extra, str):
                    try:
                        parsed = json.loads(extra)
                    except ValueError:
                        parsed = None
                    if isinstance(parsed, dict) and 'column_spec' in parsed:
                        spec = ColumnSpec.from_dict(parsed['column_spec'])
                        self.column_specs[spec.storage] = spec
                db_path = os.path.join(self.dataset_path, db_type) + '.dat'
                if not os.path.exists(db_path):
                    self.missing_storage = getattr(self, 'missing_storage', []) + [db_type]
                    continue
                abs_path = os.path.abspath(db_path)
                existing = old.get(db_type)
                if (existing is not None and not getattr(existing, '_closed', False)
                        and os.path.abspath(existing.path) == abs_path
                        and existing.compression_level == dbs['compression_level']):
                    new_dbs[db_type] = existing
                    reused.add(db_type)
                else:
                    new_dbs[db_type] = self._open_lmdb(db_path, dbs['compression_level'],
                                                       self._load_map_size(dbs), b_size=batch_size)
        except Exception:
            for db_type, db in new_dbs.items():
                if db_type not in reused:
                    db.close()
            raise
        self.storage_db = new_dbs
        for db_type, db in old.items():
            if db_type not in reused:
                db.close()

    def _create_storage_db(self, db_type, compression_level, map_size=None, disk_size=None, extra_data=None, batch_size=None):
        path = os.path.join(self.dataset_path, db_type) + '.dat'
        size = map_size or self.default_map_size
        db_pointer = self._open_lmdb(path, compression_level, size, b_size=batch_size, create=True)
        db_id = self.config_db.add_database(_type='LMDB', compression_level=compression_level,
                                            map_size=size, disk_size=disk_size, extra_data=extra_data)
        return db_pointer, db_id

    def missing_pretok_files(self, strategy_name: str = None) -> Dict[str, List[str]]:
        """Check catalog-registered pretokenizations whose .dat files were removed from disk."""
        names = [strategy_name] if strategy_name else self.config_db.list_strategies()
        missing: Dict[str, List[str]] = {}
        for sname in names:
            if not self.config_db.get_strategy_datasets(sname, self.config_id):
                continue
            sdbs = self.config_db.get_strategy_dbs(sname, self.config_id)
            absent = []
            for sdb in sdbs:
                db_name = _pretok_role_of(sdb)
                db_path = os.path.join(self.pretok_base_path, sname, self.folder_name, db_name + '.dat')
                if not os.path.exists(db_path):
                    absent.append(db_name)
            if not sdbs:
                folder = os.path.join(self.pretok_base_path, sname, self.folder_name)
                if not os.path.isdir(folder):
                    absent.append('(folder)')
            if absent:
                missing[sname] = absent
        return missing

    def _check_missing_on_disk(self) -> None:
        self.missing_pretok = self.missing_pretok_files()
        if getattr(self, 'missing_storage', None):
            print(f"WARNING: dataset '{self.name}' is missing storage file(s) on disk: {self.missing_storage}.")
        if self.missing_pretok:
            detail = ", ".join(f"{s} ({'/'.join(f)})" for s, f in self.missing_pretok.items())
            print(f"WARNING: dataset '{self.name}' has pretokenization(s) missing on disk: {detail}. "
                  "Other strategies and raw data remain usable; accessing a missing strategy will fail.")

    def _load_pretok_dbs(self, strategy, batch_size=None):
        sdbs = self.config_db.get_strategy_dbs(strategy, self.config_id)
        missing = []
        for sdb in sdbs:
            db_name = _pretok_role_of(sdb)
            db_path = os.path.join(self.pretok_base_path, strategy, self.folder_name, db_name + '.dat')
            if not os.path.exists(db_path):
                missing.append(db_path)
        if missing:
            raise FileNotFoundError(
                f"Pretokenization '{strategy}' for dataset '{self.name}' is missing file(s) on disk: "
                f"{missing}. Re-run pretokenization or choose another strategy."
            )
        old = dict(self.pretok_db)
        new_dbs = {}
        reused = set()
        try:
            for sdb in sdbs:
                db_name = _pretok_role_of(sdb)
                db_path = os.path.join(self.pretok_base_path, strategy, self.folder_name, db_name + '.dat')
                abs_path = os.path.abspath(db_path)
                existing = old.get(db_name)
                if (existing is not None and not getattr(existing, '_closed', False)
                        and os.path.abspath(existing.path) == abs_path
                        and existing.compression_level == sdb['compression_level']):
                    new_dbs[db_name] = existing
                    reused.add(db_name)
                else:
                    new_dbs[db_name] = self._open_lmdb(db_path, sdb['compression_level'],
                                                       self._load_map_size(sdb), b_size=batch_size)
        except Exception:
            for db_name, db in new_dbs.items():
                if db_name not in reused:
                    db.close()
            raise
        self.pretok_db = new_dbs
        for db_name, db in old.items():
            if db_name not in reused:
                db.close()

    def _create_pretok_dbs(self, strategy, compression_level, map_size, batch_size=None):
        if map_size is None:
            raise ValueError("map_size must be specified when creating a new strategy's storage DB")
        pretok_folder = os.path.join(self.pretok_base_path, strategy, self.folder_name)
        os.makedirs(pretok_folder, exist_ok=True)
        self._close_storage_dbs(_type='pretok')
        strategy_row = self.config_db.get_strategy_row(strategy)
        db_names = json.loads(strategy_row['required_databases']) if isinstance(strategy_row.get('required_databases'), str) else (strategy_row.get('required_databases') or [])
        for db_name in db_names:
            db_path = os.path.join(pretok_folder, db_name + '.dat')
            self.pretok_db[db_name] = self._open_lmdb(db_path, compression_level, map_size, b_size=batch_size, create=True)
            db_id = self.config_db.add_database(_type='LMDB', compression_level=compression_level,
                                                map_size=map_size, disk_size=None, extra_data=None)
            is_tokens = 1 if db_name == 'tokens' else 0
            is_chunks = 1 if db_name == 'chunks' else 0
            is_extra = json.dumps(db_name) if db_name not in ('tokens', 'chunks') else None
            self.config_db.add_strategy_db(database_id=db_id, strategy_name=strategy, submdat_id=self.config_id,
                                           datatype=None, is_tokens=is_tokens, is_chunks=is_chunks,
                                           is_extra=is_extra, is_complete=0)

    def _close_storage_dbs(self, _type='storage'):
        if _type in ('storage', 'all'):
            for db in self.storage_db.values():
                db.close()
            self.storage_db = {}
        if _type in ('pretok', 'all'):
            for db in getattr(self, 'pretok_db', {}).values():
                db.close()
            self.pretok_db = {}

    # -------------------------------------------------------------- creation
    # LEGACY_INTERNAL_COMPAT: creating an internal dataset inside a shared container
    @classmethod
    def create_dataset(cls, container: 'MDatContainer', dataset_name: str = None,
                       compression_levels: Dict[str, int] = None, map_sizes: Dict[str, int] = None,
                       overwrite: bool = False, db_types: List[str] = None,
                       data_type: str = 'text', data_key: str = 'text',
                       modality: str = 'text',
                       hybrid_data: List = None,
                       columns: List[Any] = None,
                       submdat_name: str = None,
                       raw: bool = False) -> 'MDat':
        dataset_name = dataset_name or submdat_name
        if not dataset_name:
            raise ValueError("dataset_name is required")
        if raw or data_key is None:
            raw = True
            data_key = None
            data_type = 'raw'
        compression_levels = compression_levels or {}
        map_sizes = map_sizes or {}
        parsed_specs = [ColumnSpec.from_dict(c) for c in (columns or [])]
        spec_by_role = {spec.storage: spec for spec in parsed_specs}
        if db_types is None:
            db_types = ['meta'] if raw else ['meta', 'data']
        else:
            db_types = list(db_types)
        for role in spec_by_role:
            if role not in db_types:
                db_types.append(role)
        instance = cls()
        instance._bind(container, dataset_name)
        if instance.readonly:
            raise MDatIsReadOnly
        if instance.name in instance.container.list_datasets():
            if instance.container.get_dataset(instance.name) is not None:
                raise DatasetAlreadyExists(f"Dataset '{dataset_name}' already exists")
        if os.path.isdir(instance.dataset_path):
            raise FileExistsError("Dataset folder is present but not registered in the container")
        instance.dataset_id = instance.config_db.add_dataset(dataset_name)
        instance.config_id = instance.dataset_id

        os.makedirs(instance.dataset_path, exist_ok=True)
        for db_type in db_types:
            try:
                spec = spec_by_role.get(db_type)
                extra_data = json.dumps({'column_spec': spec.to_dict()}) if spec is not None else None
                db_pointer, db_id = instance._create_storage_db(
                    db_type, compression_level=compression_levels.get(db_type, 0),
                    map_size=map_sizes.get(db_type), extra_data=extra_data)
                is_data = 1 if db_type == 'data' else 0
                is_meta = 1 if db_type == 'meta' else 0
                is_extra = json.dumps(db_type) if db_type not in ('data', 'meta') else None
                instance.config_db.link_dataset_database(instance.config_id, db_id, raw_data_bytes=0,
                                                         is_data=is_data, is_meta=is_meta, is_extra=is_extra)
                instance.storage_db[db_type] = db_pointer
            except Exception as e:
                instance.config_db.remove_dataset(instance.config_id)
                raise e

        manifest = {
            "name": dataset_name,
            "modality": json.dumps(modality),
            "data_key": data_key,
            "document_number": 0,
            "errors_counters": json.dumps({}),
            "data_type": json.dumps(data_type),
        }
        instance.config_db.update_dataset_row(instance.config_id, manifest)
        instance.container._update_default_view(instance.dataset_id)

        instance._close_storage_dbs()
        return cls.load_dataset(container, dataset_name)

    # ------------------------------------------------------- standalone API
    @classmethod
    def create_standalone(cls, path: str, name: str = None,
                          compression_levels: Dict[str, int] = None, map_sizes: Dict[str, int] = None,
                          db_types: List[str] = None, data_type: str = 'text',
                          data_key: str = 'text', modality: str = 'text',
                          columns: List[Any] = None, modalities: List[str] = None,
                          raw: bool = False) -> 'MDat':
        from .container import MDatContainer
        if raw or data_key is None:
            raw = True
            data_key = None
            data_type = 'raw'
        if db_types is None:
            db_types = ['meta'] if raw else ['meta', 'data']
        name = sanify_name(name or os.path.basename(os.path.normpath(os.path.abspath(path))))
        mod_list = list(modalities) if modalities is not None else [modality]
        for c in (columns or []):
            spec = ColumnSpec.from_dict(c)
            if spec.modality and spec.modality not in mod_list:
                mod_list.append(spec.modality)
        container = MDatContainer.create_new(path, modalities=mod_list)
        return container.add_dataset(name, compression_levels=compression_levels or {},
                                     map_sizes=map_sizes or {}, db_types=list(db_types),
                                     data_type=data_type, data_key=data_key, modality=modality,
                                     columns=columns, raw=raw)

    @classmethod
    def from_file(cls, path: str, source: str, dataset_type: str = 'jsonl', *,
                  name: str = None, data_key: str = 'text', modality: str = 'text',
                  compression: int = 0, columns: List[Any] = None,
                  strategy_name: str = None, strategy_dict: Dict[str, Any] = None,
                  shuffle: bool = True, parallel: bool = False, progress_bar: bool = False,
                  raw: bool = False, transform_fn: str = None) -> 'MDat':
        """One-step helper: create a standalone MDat, ingest a file, optionally pretokenize and shuffle."""
        comp = {'data': compression, 'meta': compression} if compression else {}
        ds = cls.create_standalone(path, name=name, compression_levels=comp,
                                   data_key=None if raw else data_key, modality=modality,
                                   columns=columns, raw=raw)
        ds.ingest(dataset_type, source, data_key=None if raw else data_key,
                  progress_bar=progress_bar, raw=raw)
        if strategy_name is not None:
            if strategy_dict is not None and strategy_name not in ds.container.list_strategies():
                ds.container.register_strategy(strategy_name, strategy_dict)
            ds.pretokenize(strategy_name, parallel=parallel, progress_bar=progress_bar,
                           transform_fn=transform_fn)
        if shuffle and len(ds) > 0:
            ds.shuffle('default')
        return ds

    @classmethod
    def open_standalone(cls, path: str, readonly: bool = False) -> 'MDat':
        from .container import MDatContainer
        container = MDatContainer.load_dataset(path, readonly=readonly)
        names = container.list_datasets()
        if len(names) != 1:
            raise ValueError(f"{path} is not a standalone dataset folder (contains {len(names)} datasets)")
        return container[names[0]]

    def shuffle(self, view_name: str = 'default'):
        """(Standalone use) shuffle one of this dataset's own views."""
        return self.container.shuffle(view_name)

    def register_new_view(self, view_dict):
        """(Standalone use) register a view on this dataset's own container."""
        return self.container.register_new_view(view_dict)

    def set_iteration_modality(self, *args, **kwargs):
        """(Standalone use) configure iteration on this dataset's container."""
        return self.container.set_iteration_modality(*args, **kwargs)

    def set_training_strategy(self, strategy_name: str, max_seq_len: int = None):
        """(Standalone use) full container-side strategy setup (totals, multipliers)."""
        return self.container.set_strategy(strategy_name, max_seq_len=max_seq_len)

    def __iter__(self, with_prefetch: bool = True):
        """(Standalone use) iterate this dataset through its own container."""
        return self.container.__iter__(with_prefetch=with_prefetch)

    def __next__(self):
        return self.container.__next__()

    # ------------------------------------------------------------ transforms
    @property
    def is_raw(self) -> bool:
        row = self.row or {}
        if row.get('data_type') == '"raw"' or row.get('data_type') == 'raw':
            return True
        if 'data' not in self.storage_db:
            return 'meta' in self.storage_db
        if self.len > 0 and len(self.storage_db['data']) == 0 and 'meta' in self.storage_db:
            return True
        return False

    @property
    def default_transform_fn(self) -> Optional[str]:
        if not hasattr(self, '_cached_default_transform_fn'):
            row = self.config_db.get_dataset_row(self.config_id) or {}
            self._cached_default_transform_fn = row.get('default_transform_fn') or None
        return self._cached_default_transform_fn

    @property
    def active_transform_fn(self) -> Optional[str]:
        if self._temp_transform_fn is not None:
            return self._temp_transform_fn
        return self.default_transform_fn

    def _lookup_transform_row(self, fn_name: str) -> Optional[Dict[str, Any]]:
        row = self.config_db.get_transform_function(fn_name)
        if not row and self.container.db is not self.config_db:
            row = self.container.db.get_transform_function(fn_name)
        return row or None

    def _get_compiled_transform(self, fn_name: str) -> TransformFunction:
        row = self._lookup_transform_row(fn_name)
        if not row:
            raise TransformFunctionNotFound(f"Transform function '{fn_name}' is not registered in this MDAT.")
        cached = self._compiled_transforms.get(fn_name)
        if cached is not None and cached.source == row['source'] and cached.kind == row['kind']:
            return cached
        tf = TransformFunction(
            name=row['name'],
            kind=row['kind'],
            source=row['source'],
            description=row.get('description') or '',
        )
        tf.compile()
        self._compiled_transforms[fn_name] = tf
        return tf

    def _resolve_transform(self, override: Optional[str] = None):
        name = override if override is not None else self.active_transform_fn
        if not name:
            return None, None
        return name, self._get_compiled_transform(name)

    def register_transform_fn(self, name: str, source: Any, kind: str = "auto", description: str = ""):
        res = self.container.register_transform_fn(name, source, kind=kind, description=description)
        self._compiled_transforms.pop(sanify_name(name), None)
        return res

    def set_default_transform_fn(self, fn_name: Optional[str]) -> Optional[str]:
        self._check_writable()
        if fn_name is not None:
            self._get_compiled_transform(fn_name)
        self.config_db.update_dataset_row(self.config_id, {'default_transform_fn': fn_name})
        self._cached_default_transform_fn = fn_name or None
        if self.linked:
            self.container.db.update_dataset_row(self.dataset_id, {'default_transform_fn': fn_name})
        self.row = self.config_db.get_dataset_row(self.config_id) or self.row
        return fn_name

    def set_transform_fn(self, fn_name: Optional[str]) -> Optional[str]:
        if fn_name is not None:
            self._get_compiled_transform(fn_name)
        self._temp_transform_fn = fn_name
        return fn_name

    def _read_raw_dict(self, key: int) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if 'meta' in self.storage_db:
            loaded = json_loads(self.storage_db['meta'][key])
            if isinstance(loaded, dict):
                out.update(loaded)
            else:
                out['value'] = loaded
        if 'data' in self.storage_db and len(self.storage_db['data']) > key:
            data_key = (self.row or {}).get('data_key') or 'text'
            if data_key not in out:
                raw_bytes = self.storage_db['data'][key]
                try:
                    out[data_key] = raw_bytes.decode('utf-8')
                except UnicodeDecodeError:
                    out[data_key] = raw_bytes
        for role, spec in self.column_specs.items():
            if role in self.storage_db and spec.name not in out and len(self.storage_db[role]) > key:
                out[spec.name] = decode_column_value(spec, self.storage_db[role][key], base_dir=self.dataset_path)
        return out

    def preview_transform(self, fn_name: Optional[str] = None, key: int = 0,
                          source: Any = None, kind: str = "auto") -> Any:
        raw_dict = self._read_raw_dict(int(key))
        if source is not None:
            detected_kind, resolved_src = resolve_transform_source(source, kind=kind)
            tf = TransformFunction(name=fn_name or "_preview", kind=detected_kind, source=resolved_src)
            return tf(raw_dict)
        _name, tf = self._resolve_transform(override=fn_name)
        if tf is None:
            raise MissingTransformFunction(
                f"No transform function specified or active for dataset '{self.name}'."
            )
        return tf(raw_dict)

    # ------------------------------------------------------------- reading
    def set_default_wanted(self, from_dbs: list = None, from_strategy: list = None, raw: bool = False, add_special_tokens=True):
        """
        Set the default elements returned by __getitem__:
            from_dbs: db names to return; "meta" is parsed as a dictionary,
                      anything else is returned raw; "full" returns everything.
            from_strategy: strategy outputs to return ('tokens', 'chunks',
                         'chunked_tokens', ...); "full" returns all of them.
        """
        self.default_wanted_from_dbs = ['full'] if from_dbs is None else from_dbs
        self.default_wanted_from_strategy = [] if from_strategy is None else from_strategy
        self.default_raw = raw
        self.default_add_special_tokens = add_special_tokens

    def __getitem__(self, key):
        return self._compose_return(key=key, wanted_from_dbs=self.default_wanted_from_dbs,
                                    wanted_from_strategy=self.default_wanted_from_strategy,
                                    raw=self.default_raw)

    def raw_bytes(self, key: int) -> bytes:
        """The raw stored document bytes (decompressed), bypassing composition."""
        if 'data' in self.storage_db and len(self.storage_db['data']) > key:
            return self.storage_db['data'][key]
        return self.storage_db['meta'][key]

    def _compose_return(self, key: int, wanted_from_dbs: list, wanted_from_strategy: list, raw: bool = False,
                        add_special_tokens: bool = True, strategy_name=None, on_the_fly_mode=True,
                        max_seq_len=None, decode_strings=True, transform_fn: Optional[str] = None):
        composed = {'dataset_name': self.name, 'key': key}
        wanted_from_dbs = wanted_from_dbs or []
        if isinstance(wanted_from_dbs, str):
            wanted_from_dbs = [wanted_from_dbs]
        full = 'full' in wanted_from_dbs
        tf_name, tf_obj = self._resolve_transform(override=transform_fn)
        has_data_row = 'data' in self.storage_db and len(self.storage_db['data']) > key

        def _resolve_text():
            if tf_obj is not None:
                val = tf_obj(self._read_raw_dict(key))
                if not decode_strings and isinstance(val, str):
                    return val.encode('utf-8')
                return val
            if has_data_row:
                return self.storage_db['data'][key].decode('utf-8') if decode_strings else self.storage_db['data'][key]
            raise MissingTransformFunction(
                f"Dataset '{self.name}' is stored in raw format and has no transform function set. "
                "Register one with register_transform_fn() and activate it via "
                "set_default_transform_fn() or set_transform_fn()."
            )

        if full:
            if 'meta' in self.storage_db:
                composed.update(json_loads(self.storage_db['meta'][key]))
            if tf_obj is not None:
                composed['data'] = _resolve_text()
                composed['transform_fn'] = tf_name
            elif has_data_row:
                composed['data'] = self.storage_db['data'][key]
            for role, spec in self.column_specs.items():
                if role in self.storage_db:
                    composed[spec.name] = decode_column_value(spec, self.storage_db[role][key], base_dir=self.dataset_path)
        else:
            if 'raw' in wanted_from_dbs:
                raw_dict = self._read_raw_dict(key)
                if raw and len(wanted_from_dbs) == 1:
                    return raw_dict
                composed['raw'] = raw_dict
            if 'data' in wanted_from_dbs:
                text = _resolve_text()
                if tf_name is not None:
                    composed['transform_fn'] = tf_name
                if raw and len(wanted_from_dbs) == 1:
                    return text
                composed['data'] = text
            if 'meta' in wanted_from_dbs and 'meta' in self.storage_db:
                composed['meta'] = json_loads(self.storage_db['meta'][key])
                if tf_name is not None:
                    composed['transform_fn'] = tf_name
            for role in wanted_from_dbs:
                if role in ('data', 'meta', 'full', 'raw'):
                    continue
                if role in self.storage_db:
                    spec = self.column_specs.get(role)
                    val = (decode_column_value(spec, self.storage_db[role][key], base_dir=self.dataset_path)
                           if spec is not None else self.storage_db[role][key])
                    if raw and len(wanted_from_dbs) == 1:
                        return val
                    composed[spec.name if spec is not None else role] = val
        if self.current_strategy is not None and wanted_from_strategy:
            composed.update(self.current_strategy(key=key, cache_dict=self.pretok_db, max_seq_len=max_seq_len,
                                                  wanted_from_strategy=wanted_from_strategy,
                                                  add_special_tokens=add_special_tokens))
        return composed

    def get_generator(self, progress_bar=False, wanted_from_dbs='full', wanted_from_strategy=None, raw=False,
                      randomize=False, seed=27, start=0, end=None):
        """
        Generator over the elements of this dataset.
        Args:
            progress_bar: show a tqdm progress bar
            wanted_from_dbs / wanted_from_strategy / raw: composition of each item
                (same semantics as set_default_wanted)
            randomize: iterate in randomized order (deterministic per seed)
            start / end: optional half-open key range (used to pretokenize only
                the rows an append added)
        """
        end = self.len if end is None else min(int(end), self.len)
        start = max(int(start), 0)
        permutator = RandomPermutator(max_len=end - start, seed=seed) if randomize else None
        iterator = progress(range(start, end), desc=self.name, unit="doc") if progress_bar else range(start, end)
        for key in iterator:
            if permutator is not None:
                key = start + permutator(key - start)
            yield self._compose_return(key=key, wanted_from_dbs=wanted_from_dbs,
                                       wanted_from_strategy=wanted_from_strategy, raw=raw)

    def __len__(self):
        return self.len

    def get_row(self) -> Dict[str, Any]:
        return self.config_db.get_dataset_row(self.name if not self.linked else self.config_id)

    def get_current_strategy(self):
        return self.current_strategy

    def info(self) -> Dict[str, Any]:
        row = self.get_row() or {}
        strategies = [
            {
                "strategy": s,
                "tokens": st.get("total_tokens"),
                "chunks": st.get("total_chunks"),
                "transform_fn": st.get("transform_fn"),
                "finalized_at": st.get("finalized_at"),
            }
            for s in self.config_db.list_strategies()
            if (st := self.config_db.get_strategy_datasets(s, self.config_id))
        ]
        return {
            "name": self.name,
            "kind": "linked" if self.linked else "internal",
            "raw": self.is_raw,
            "default_transform_fn": self.default_transform_fn,
            "active_transform_fn": self.active_transform_fn,
            "documents": len(self),
            "generation": self.generation,
            "uuid": str(self.uuid),
            "modality": row.get("modality"),
            "storage": sorted(self.storage_db.keys()),
            "folder": str(self.dataset_path),
            "columns": [
                {"name": spec.name, "kind": spec.kind, "dtype": str(spec.dtype or ""), "shape": str(spec.shape or "")}
                for spec in (self.column_specs or {}).values()
            ],
            "strategies": strategies,
        }

    def inspect_document(
        self,
        key: int,
        *,
        include_chunks: bool = True,
        strategy_name: Optional[str] = None,
        transform_fn: Optional[str] = None,
        raw: bool = False,
    ) -> Dict[str, Any]:
        key_int = int(key)
        if raw:
            return self._read_raw_dict(key_int)
        d = self._compose_return(
            key=key_int, wanted_from_dbs=["full"], wanted_from_strategy=[],
            transform_fn=transform_fn,
        )
        data = d.get("data")
        if isinstance(data, bytes):
            data = data.decode("utf-8", errors="replace")
        fields = {k: v for k, v in d.items() if k not in ("data", "dataset_name", "key")}
        chunks_strategy = strategy_name or (
            self.container.current_strategy.strategy_name
            if getattr(self.container, "current_strategy", None) is not None else None
        )
        chunks = None
        chunks_error = None
        if include_chunks and chunks_strategy:
            try:
                self._attach_strategy(chunks_strategy)
                ct = self._compose_return(
                    key=key_int, wanted_from_dbs=[], wanted_from_strategy=["chunked_tokens"]
                ).get("chunked_tokens") or []
                chunks = [list(c) for c in ct]
            except Exception:
                chunks_error = f"strategy '{chunks_strategy}': not pretokenized for dataset '{self.name}'"
        return {
            "dataset": self.name,
            "key": key_int,
            "data": data,
            "fields": fields,
            "strategy": chunks_strategy,
            "chunks": chunks,
            "chunks_error": chunks_error,
        }

    def peek(
        self,
        *,
        keys: Optional[List[int]] = None,
        key: Optional[int] = None,
        n: int = 3,
        offset: Optional[int] = None,
        chunks: bool = False,
        meta: bool = False,
        raw: bool = False,
        strategy_name: Optional[str] = None,
        transform_fn: Optional[str] = None,
        preview_chars: int = MDAT_PEEK_CHARS,
    ) -> List[Dict[str, Any]]:
        if chunks:
            sname = strategy_name or (
                self.container.current_strategy.strategy_name
                if getattr(self.container, "current_strategy", None) is not None else None
            )
            if not sname:
                raise ValueError("Select or activate a strategy first to inspect chunks.")
            self._attach_strategy(sname)
        if keys is not None:
            selected_keys = [int(k) for k in keys]
        elif key is not None:
            selected_keys = [int(key)]
        elif offset is not None:
            selected_keys = list(range(int(offset), min(int(offset) + int(n), len(self))))
        else:
            selected_keys = sorted(random.sample(range(len(self)), min(int(n), len(self))))

        def _compact_json(obj: Any) -> tuple[int, str]:
            rendered = json.dumps(obj, ensure_ascii=False, default=str)
            n_b = len(rendered.encode("utf-8", errors="replace"))
            txt = rendered.replace("\n", "\\n")
            if preview_chars and len(txt) > preview_chars:
                txt = txt[: max(0, preview_chars - 1)] + "…"
            return n_b, txt

        rows: List[Dict[str, Any]] = []
        for k in selected_keys:
            if chunks:
                doc = self._compose_return(key=k, wanted_from_dbs=["meta"], wanted_from_strategy=["chunked_tokens"])
                ct = doc.get("chunked_tokens", [])
                first = list(ct[0]) if ct else []
                row_out: Dict[str, Any] = {
                    "key": k,
                    "chunks": len(ct),
                    "document": (
                        f"{len(ct)} chunks · first {len(first)} tok · "
                        f"{' '.join(str(t) for t in first[:10])}{' …' if len(first) > 10 else ''}"
                    ),
                }
                if meta:
                    row_out["meta"] = str(doc.get("meta", {}))[:preview_chars]
                rows.append(row_out)
            elif raw:
                n_bytes, preview = _compact_json(self._read_raw_dict(k))
                rows.append({"key": k, "bytes": n_bytes, "document": preview})
            else:
                doc = self._compose_return(
                    key=k, wanted_from_dbs=["full"], wanted_from_strategy=[], transform_fn=transform_fn
                )
                data = doc.get("data")
                if isinstance(data, bytes):
                    n_bytes, preview = len(data), data[:preview_chars].decode("utf-8", errors="replace")
                elif isinstance(data, str):
                    n_bytes, preview = len(data.encode("utf-8", errors="replace")), data[:preview_chars]
                elif self.column_specs:
                    n_bytes, parts = 0, []
                    for spec in self.column_specs.values():
                        val = doc.get(spec.name)
                        if hasattr(val, "shape") and hasattr(val, "dtype"):
                            n_bytes += int(val.numel() * val.element_size()) if hasattr(val, "numel") else int(getattr(val, "nbytes", 0))
                            parts.append(f"{spec.name}:tensor({val.dtype},{list(val.shape)})")
                        elif isinstance(val, bytes):
                            n_bytes += len(val)
                            parts.append(f"{spec.name}:bytes({len(val)})")
                        elif val is not None:
                            sval = str(val)
                            n_bytes += len(sval.encode("utf-8", errors="replace"))
                            parts.append(f"{spec.name}:{sval[:80]}")
                    preview = " | ".join(parts)
                elif self.is_raw:
                    raw_fields = {mk: mv for mk, mv in doc.items() if mk not in ("dataset_name", "key")}
                    n_bytes, preview = _compact_json(raw_fields)
                else:
                    n_bytes, preview = 0, ""
                row_out = {"key": k, "bytes": n_bytes, "document": preview.replace("\n", " ⏎ ")}
                if meta:
                    m = {
                        mk: mv for mk, mv in doc.items()
                        if mk not in ("data", "dataset_name", "key") and mk not in self.column_specs
                    }
                    row_out["meta"] = str(m)[:preview_chars]
                rows.append(row_out)
        return rows

    # ----------------------------------------------------- direct row editing
    def _persist_storage_state(self, data_delta: int = 0, meta_delta: int = 0,
                               role_deltas: Dict[str, int] = None) -> None:
        deltas = {'data': int(data_delta), 'meta': int(meta_delta)}
        if role_deltas:
            for role, delta in role_deltas.items():
                deltas[role] = deltas.get(role, 0) + int(delta)
        for dbs in self.config_db.get_dataset_databases(self.config_id):
            role = _role_of(dbs)
            update = {}
            path = os.path.join(self.dataset_path, role) + '.dat'
            if os.path.exists(path):
                update['disk_size'] = os.path.getsize(path)
            if role in self.storage_db:
                update['map_size'] = int(self.storage_db[role].map_size)
            if role in deltas:
                update['raw_data_bytes'] = max(0, int(dbs.get('raw_data_bytes') or 0) + deltas[role])
            if update:
                self.config_db.update_dataset_database(
                    submdat_id=self.config_id, database_id=dbs['id'], data=update)

    def _invalidate_pretokenization(self) -> None:
        for strategy_name in self.config_db.list_strategies():
            if not self.config_db.get_strategy_datasets(strategy_name, self.config_id):
                continue
            self.config_db.set_strategy_coverage(strategy_name, self.config_id, [])
            self.config_db.clear_strategy_dataset_precomp(strategy_name, self.config_id)
            self.config_db.update_strategy_dataset(strategy_name, self.config_id, {
                'total_tokens': 0, 'max_tokens_per_doc': 0, 'total_chunks': 0,
                'max_chunks_per_doc': 0, 'processed_docs': 0,
            })

    def _encode_record(self, record, data_column):
        if not isinstance(record, dict):
            raise TypeError(f"An mdat row must be a dict, got {type(record)}")
        payload = dict(record)
        data = None
        if 'data' in self.storage_db and data_column is not None and data_column in payload:
            data = payload.pop(data_column)
            if isinstance(data, str):
                data = data.encode('utf-8')
            if not isinstance(data, bytes):
                raise TypeError(f"Column '{data_column}' must be str or bytes to be stored as raw data, "
                                f"got {type(data)}")
        extras: Dict[str, bytes] = {}
        for role, spec in self.column_specs.items():
            if role not in self.storage_db:
                continue
            src_key = spec.source_key if spec.source_key in payload else (spec.name if spec.name in payload else None)
            if src_key is not None:
                raw_val = payload.pop(src_key)
                extras[role] = encode_column_value(spec, raw_val, base_dir=self.dataset_path)
        try:
            serialized = json_dumps_bytes(payload)
        except Exception as exc:
            raise TypeError(f"Metadata for an mdat row is not JSON serializable: {exc}") from exc
        return data, payload, serialized, extras

    def _write_one(self, record, data_column='text', key=None):
        self._check_writable()
        is_new = key is None or int(key) >= self.len
        key = int(self.len) if key is None else int(key)
        if key < 0:
            raise ValueError("Row keys must be non-negative")
        has_data_db = 'data' in self.storage_db
        has_meta_db = 'meta' in self.storage_db
        if not self.storage_db:
            raise RuntimeError(f"Dataset '{self.name}' has no writable storage databases")
        if has_data_db and not self.column_specs and data_column is not None and data_column not in record and is_new:
            raise ValueError(f"Column '{data_column}' is missing from the new row "
                             f"(keys: {sorted(record)})")
        data, payload, serialized, extras = self._encode_record(record, data_column)
        role_deltas: Dict[str, int] = {}

        def _old_len(role: str) -> int:
            if is_new or role not in self.storage_db:
                return 0
            try:
                return len(self.storage_db[role][key])
            except IndexError:
                return 0

        if has_data_db and data is not None:
            role_deltas['data'] = len(data) - _old_len('data')
            self.storage_db['data'].write(data, key=key)
        if has_meta_db:
            role_deltas['meta'] = len(serialized) - _old_len('meta')
            self.storage_db['meta'].write(serialized, key=key)
        for role, raw_bytes in extras.items():
            role_deltas[role] = len(raw_bytes) - _old_len(role)
            self.storage_db[role].write(raw_bytes, key=key)
        self.len = max(self.len, key + 1)
        return key, role_deltas, is_new

    def commit_storage_changes(self, data_delta: int = 0, meta_delta: int = 0,
                               invalidate_pretokenization: bool = False,
                               role_deltas: Dict[str, int] = None) -> None:
        for db in self.storage_db.values():
            db.sync_length()
        self.config_db.update_dataset_row(self.config_id, {'document_number': int(self.len)})
        self._persist_storage_state(data_delta, meta_delta, role_deltas=role_deltas)
        if invalidate_pretokenization:
            self._invalidate_pretokenization()
        self._after_data_change()
        refresh = getattr(self.container, '_refresh_active_view', None)
        if refresh is not None:
            refresh()

    def write_document(self, record, data_column='text', key=None):
        key, role_deltas, is_new = self._write_one(record, data_column, key)
        self.commit_storage_changes(role_deltas=role_deltas, invalidate_pretokenization=not is_new)
        return key

    def update_document(self, key, record, data_column='text'):
        if int(key) >= self.len:
            raise IndexError(f"Row {key} does not exist (len={self.len}); use write_document to append")
        return self.write_document(record, data_column=data_column, key=key)

    def update_rows(self, rows, data_column='text'):
        items = rows.items() if isinstance(rows, dict) else rows
        total_deltas: Dict[str, int] = {}
        keys = []
        for key, record in items:
            key = int(key)
            if key < 0 or key >= self.len:
                raise IndexError(f"Row {key} does not exist (len={self.len})")
            key, row_deltas, _ = self._write_one(record, data_column, key=key)
            for role, delta in row_deltas.items():
                total_deltas[role] = total_deltas.get(role, 0) + delta
            keys.append(key)
        if keys:
            self.commit_storage_changes(role_deltas=total_deltas, invalidate_pretokenization=True)
        return keys

    def delete_documents(self, keys, compact=True) -> int:
        if not compact:
            raise NotImplementedError("Only compact deletion is supported: mdat keys are sequential")
        self._check_writable()
        old_len = int(self.len)
        selected = sorted({int(key) for key in keys if 0 <= int(key) < old_len})
        if not selected:
            return 0
        role_deltas: Dict[str, int] = {}
        for role, db in self.storage_db.items():
            removed_bytes = 0
            for key in selected:
                try:
                    removed_bytes += len(db[key])
                except IndexError:
                    pass
            role_deltas[role] = -removed_bytes
            db.delete_many(selected, compact=True)
        self.len = old_len - len(selected)
        self.commit_storage_changes(role_deltas=role_deltas, invalidate_pretokenization=True)
        return len(selected)

    # ------------------------------------------------------------- strategies
    def _attach_strategy(self, strategy_name: str, add: bool = False, compression_level: int = 0,
                         map_size: int = MDAT_PRETOK_MAP_SIZE, batch_size: int = MDAT_LMDB_BATCH_SIZE):
        if len(self.config_db.get_strategy_datasets(strategy_name=strategy_name, submdat_id=self.config_id)) == 0:
            if not add:
                raise DatasetMissesStrategy(f"Dataset '{self.name}' has no pretokenization '{strategy_name}'")
            self._check_writable()
            print(f"Adding {strategy_name} to {self.name}")
            self.config_db.add_strategy_dataset(strategy_name, self.config_id)
            pretok_folder = os.path.join(self.pretok_base_path, strategy_name, self.folder_name)
            os.makedirs(pretok_folder, exist_ok=True)
            self.current_strategy = PretokenizationStrategy(
                db=self.config_db, strategy_name=strategy_name,
                pretok_path=self.pretok_base_path, functions_path=self.container.functions_path)
            self._create_pretok_dbs(strategy_name, compression_level=compression_level,
                                    map_size=map_size, batch_size=batch_size)
        else:
            container_strategy = self.container.current_strategy
            if container_strategy is not None and container_strategy.strategy_name == strategy_name:
                self.current_strategy = container_strategy
            else:
                self.current_strategy = PretokenizationStrategy(
                    db=self.config_db, strategy_name=strategy_name,
                    pretok_path=self.pretok_base_path, functions_path=self.container.functions_path)
            self._load_pretok_dbs(strategy_name)

    def set_strategy(self, *args, **kwargs):
        return self._attach_strategy(*args, **kwargs)

    def add_strategy_end(self, strategy_name: str, stats: Dict[str, Any]):
        self._check_writable()
        map_sizes = {role: int(db.map_size) for role, db in self.pretok_db.items()}
        for db in self.pretok_db.values():
            db.close()
        self.pretok_db = {}
        self._persist_strategy_stats(strategy_name, stats, finalize=True)

        pretok_folder = os.path.join(self.pretok_base_path, strategy_name, self.folder_name)
        for sdb in self.config_db.get_strategy_dbs(strategy_name, self.config_id):
            db_name = _pretok_role_of(sdb)
            db_file = os.path.join(pretok_folder, f"{db_name}.dat")
            if os.path.exists(db_file):
                upd = {'disk_size': os.path.getsize(db_file)}
                if db_name in map_sizes:
                    upd['map_size'] = map_sizes[db_name]
                self.config_db.update_strategy_db(database_id=sdb['db_id'], data=upd)
            else:
                print(f"Missing pretokenization database: {db_file}")

        if self.linked:
            ext = getattr(self, 'external_container', None)
            if ext is not None:
                self.container._mirror_linked_dataset(self.dataset_id, ext, self.external_name)

    def _persist_strategy_stats(self, strategy_name, stats, finalize=False):
        data = {
            'total_tokens': stats.get('total_tokens', 0),
            'max_tokens_per_doc': stats.get('max_tokens_per_doc', 0),
            'total_chunks': stats.get('total_chunks', 0),
            'max_chunks_per_doc': stats.get('max_chunks_per_doc', 0),
            'processed_docs': stats.get('processed_docs', 0),
        }
        if 'transform_fn' in stats:
            data['transform_fn'] = stats['transform_fn']
        if finalize:
            data['finalized_at'] = utc_now_iso()
        self.config_db.update_strategy_dataset(strategy_name, self.config_id, data)
        for multiplier, precomp_len in enumerate(stats.get('precomputed_lengths', [])):
            if precomp_len > 0:
                self.config_db.set_strategy_dataset_precomp(
                    strategy_name, self.config_id, multiplier, precomp_len)

    def _flush_pretok_dbs(self):
        for db in self.pretok_db.values():
            db.sync_length()

    # ------------------------------------------------------------ coverage
    @staticmethod
    def _merge_ranges(ranges):
        """Canonical (sorted, non-overlapping, adjacent-merged) half-open ranges."""
        out = []
        for start, end in sorted((int(s), int(e)) for s, e in ranges if int(e) > int(s)):
            if out and start <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], end))
            else:
                out.append((start, end))
        return out

    def _coverage_ranges(self, strategy_name, materialize=False):
        """Rows this strategy has durably pretokenized. Old datasets that predate
        coverage rows are inferred from their finalized stats; materialize=True
        writes that inference to the catalog (needed before extending it)."""
        rows = self.config_db.get_strategy_coverage(strategy_name, self.config_id)
        if rows:
            return self._merge_ranges([(r['start'], r['end']) for r in rows])
        stats = self.config_db.get_strategy_submdats(strategy_name, self.config_id)
        processed = int((stats or {}).get('processed_docs') or 0)
        if processed > 0:
            inferred = [(0, processed)]
            if materialize:
                self.config_db.set_strategy_coverage(strategy_name, self.config_id, inferred)
            return inferred
        return []

    def _missing_ranges(self, strategy_name, total=None, materialize=False):
        total = int(self.len if total is None else total)
        missing, cursor = [], 0
        for start, end in self._coverage_ranges(strategy_name, materialize=materialize):
            if start > cursor:
                missing.append((cursor, min(start, total)))
            cursor = max(cursor, end)
            if cursor >= total:
                break
        if cursor < total:
            missing.append((cursor, total))
        return [(s, e) for s, e in missing if e > s]

    def _add_coverage(self, strategy_name, start, end):
        if end <= start:
            return
        ranges = self._coverage_ranges(strategy_name, materialize=True)
        ranges.append((start, end))
        self.config_db.set_strategy_coverage(strategy_name, self.config_id,
                                             self._merge_ranges(ranges))

    def desynced_strategies(self):
        """Pretokenization gaps introduced by appends: one (strategy, start, end)
        tuple per missing range. Empty when every strategy covers every row."""
        total = int((self.config_db.get_submdat_row(self.config_id) or {}).get('document_number') or 0)
        out = []
        for strategy_name in self.config_db.list_strategies():
            if not self.config_db.get_strategy_submdats(strategy_name, self.config_id):
                continue
            for start, end in self._missing_ranges(strategy_name, total):
                out.append((strategy_name, start, end))
        return out

    # ---------------------------------------------------------- pretokenization
    def pretokenize(self, strategy_name, progress_bar=True, compression_level=0,
                    chunking_strict_checks=False, parallel=True, num_processes=None,
                    batch_size=MDAT_PRETOK_BATCH_SIZE, map_size=MDAT_PRETOK_MAP_SIZE,
                    disk_size_multiplier=MDAT_PRETOK_DISK_MULTIPLIER,
                    checkpoint_every=MDAT_CHECKPOINT_EVERY, resume=False,
                    transform_fn: Optional[str] = None):
        if resume:
            return self.sync_strategy(
                strategy_name, progress_bar=progress_bar, compression_level=compression_level,
                chunking_strict_checks=chunking_strict_checks, parallel=parallel,
                num_processes=num_processes, batch_size=batch_size,
                disk_size_multiplier=disk_size_multiplier, checkpoint_every=checkpoint_every,
                transform_fn=transform_fn)
        total = int((self.config_db.get_dataset_row(self.config_id) or {}).get('document_number') or 0)
        return self._pretokenize_ranges(
            strategy_name, ranges=[(0, total)], merge_stats=False,
            progress_bar=progress_bar, compression_level=compression_level,
            chunking_strict_checks=chunking_strict_checks, parallel=parallel,
            num_processes=num_processes, batch_size=batch_size, map_size=map_size,
            disk_size_multiplier=disk_size_multiplier, checkpoint_every=checkpoint_every,
            transform_fn=transform_fn)

    def sync_strategy(self, strategy_name, progress_bar=True, compression_level=0,
                      chunking_strict_checks=False, parallel=True, num_processes=None,
                      batch_size=MDAT_PRETOK_BATCH_SIZE,
                      disk_size_multiplier=MDAT_PRETOK_DISK_MULTIPLIER,
                      checkpoint_every=MDAT_CHECKPOINT_EVERY,
                      transform_fn: Optional[str] = None):
        self._check_writable()
        existing = self.config_db.get_strategy_datasets(strategy_name, self.config_id)
        if not existing:
            raise DatasetMissesStrategy(
                f"Dataset '{self.name}' has no pretokenization '{strategy_name}'")
        effective_tf = transform_fn if transform_fn is not None else existing.get('transform_fn')
        total = int((self.config_db.get_dataset_row(self.config_id) or {}).get('document_number') or 0)
        self.len = total
        missing = self._missing_ranges(strategy_name, total, materialize=True)
        if not missing:
            return {'strategy': strategy_name, 'ranges': [], 'processed_docs': 0, 'transform_fn': effective_tf}
        print(f"Syncing '{strategy_name}' on '{self.name}': {missing}")
        result = self._pretokenize_ranges(
            strategy_name, ranges=missing, merge_stats=True,
            progress_bar=progress_bar, compression_level=compression_level,
            chunking_strict_checks=chunking_strict_checks, parallel=parallel,
            num_processes=num_processes, batch_size=batch_size, map_size=None,
            disk_size_multiplier=disk_size_multiplier, checkpoint_every=checkpoint_every,
            transform_fn=effective_tf)
        result['ranges'] = missing
        return result

    def _pretokenize_ranges(self, strategy_name, ranges, merge_stats,
                            progress_bar=True, compression_level=0,
                            chunking_strict_checks=False, parallel=True, num_processes=None,
                            batch_size=MDAT_PRETOK_BATCH_SIZE, map_size=MDAT_PRETOK_MAP_SIZE,
                            disk_size_multiplier=MDAT_PRETOK_DISK_MULTIPLIER,
                            checkpoint_every=MDAT_CHECKPOINT_EVERY,
                            transform_fn: Optional[str] = None):
        self._check_writable()
        strat_row = self.config_db.get_strategy_row(strategy_name) or {}
        effective_tf = transform_fn or strat_row.get('transform_fn') or self.active_transform_fn
        if effective_tf is not None:
            self._get_compiled_transform(effective_tf)
        elif self.is_raw and 'data' in (json.loads(strat_row['wants_from_db']) if isinstance(strat_row.get('wants_from_db'), str) else (strat_row.get('wants_from_db') or ['data'])):
            raise MissingTransformFunction(
                f"Cannot pretokenize raw dataset '{self.name}' with strategy '{strategy_name}': "
                "no transform function is configured. Register one with register_transform_fn() "
                "and set a default with set_default_transform_fn() or pass transform_fn=..."
            )
        max_multiplier = MDAT_MAX_PRECOMPUTED_MULTIPLIER
        ds_info = self.config_db.get_dataset_info(submdat_id=self.config_id) or {}
        data_disk_size = int(ds_info.get('raw_data_bytes') or 0)
        if not data_disk_size:
            data_disk_size = sum(int(d.get('raw_data_bytes') or 0)
                                 for d in self.config_db.get_dataset_databases(self.config_id))
        inferred_map_size = data_disk_size * disk_size_multiplier if data_disk_size else map_size
        if inferred_map_size:
            inferred_map_size = max(inferred_map_size, MDAT_MIN_MAP_SIZE)
            print(f"Original data size is {data_disk_size}. A multiplier of {disk_size_multiplier} is used to initialize the pretokenization storage dataset(s). If this value ({inferred_map_size}) is too large, you'll get memory errors; if too small, pretokenization will not fit the database. Adjust disk_size_multiplier in case of problems.")
        self._attach_strategy(strategy_name, add=True, compression_level=compression_level,
                              map_size=inferred_map_size or MDAT_PRETOK_MAP_SIZE)
        strategy = self.current_strategy

        stats = {
            'total_tokens': 0, 'max_tokens_per_doc': 0,
            'total_chunks': 0, 'max_chunks_per_doc': 0,
            'processed_docs': 0,
            'precomputed_lengths': [0] * (max_multiplier + 1),
            'transform_fn': effective_tf,
        }
        if merge_stats:
            existing = self.config_db.get_strategy_datasets(strategy_name, self.config_id) or {}
            for field in ('total_tokens', 'max_tokens_per_doc', 'total_chunks',
                          'max_chunks_per_doc', 'processed_docs'):
                stats[field] = int(existing.get(field) or 0)
            for precomp in self.config_db.get_strategy_precomp(
                    strategy_name=strategy_name, submdat_id=self.config_id):
                multiplier = int(precomp['multiplier'])
                if 0 <= multiplier <= max_multiplier:
                    stats['precomputed_lengths'][multiplier] = int(precomp['precomputed_length'] or 0)
            self._coverage_ranges(strategy_name, materialize=True)
        else:
            self.config_db.set_strategy_coverage(strategy_name, self.config_id, [])
            self.config_db.clear_strategy_dataset_precomp(strategy_name, self.config_id)
            total_now = int((self.config_db.get_dataset_row(self.config_id) or {}).get('document_number') or 0)
            for db in self.pretok_db.values():
                if len(db) > total_now:
                    db.delete_many(range(total_now, len(db)), compact=False)

        progress_start = None

        def checkpoint(upto):
            nonlocal progress_start
            if progress_start is not None and upto > progress_start:
                self._flush_pretok_dbs()
                self._persist_strategy_stats(strategy_name, stats, finalize=False)
                self._add_coverage(strategy_name, progress_start, upto)
            progress_start = upto

        def make_generator(start, end):
            return self.get_generator(
                progress_bar=False,
                wanted_from_dbs=strategy.wants_from_db,
                raw=strategy.wants_raw, start=start, end=end)

        strategy._initialize_components()
        worker = PretokenizationWorker(strategy, chunking_strict_checks, max_multiplier)
        pool, workers = None, 1
        if parallel:
            workers = num_processes or mp.cpu_count()
            context = mp.get_context("spawn")
            pool = context.Pool(
                processes=workers,
                initializer=init_pretokenization_worker,
                initargs=(strategy.manifest, self.pretok_base_path,
                          self.container.functions_path, strategy_name,
                          chunking_strict_checks, max_multiplier))

        def process_batch(batch):
            sub_batches = [batch[i:i + batch_size] for i in range(0, len(batch), batch_size)]
            results = (pool.map(process_documents_batch, sub_batches) if pool is not None
                       else [worker.process(sub_batch) for sub_batch in sub_batches])
            db_batches = {db_name: [] for db_name in strategy.returns}
            for worker_db_data, worker_stats in results:
                stats['total_tokens'] += worker_stats['total_tokens']
                stats['total_chunks'] += worker_stats['total_chunks']
                stats['processed_docs'] += worker_stats['processed_docs']
                stats['max_tokens_per_doc'] = max(stats['max_tokens_per_doc'],
                                                  worker_stats['max_tokens_per_doc'])
                stats['max_chunks_per_doc'] = max(stats['max_chunks_per_doc'],
                                                  worker_stats['max_chunks_per_doc'])
                stats['precomputed_lengths'] = (
                    np.array(stats['precomputed_lengths'])
                    + np.array(worker_stats['precomputed_lengths'])).tolist()
                for db_name in strategy.returns:
                    if db_name in worker_db_data:
                        db_batches[db_name].extend(worker_db_data[db_name])
            for db_name, key_data_pairs in db_batches.items():
                if key_data_pairs:
                    self.pretok_db[db_name].write_batch_with_keys(key_data_pairs)

        pool_failed = False
        prev_temp_tf = self._temp_transform_fn
        if effective_tf is not None:
            self._temp_transform_fn = effective_tf
        try:
            for range_start, range_end in ranges:
                progress_start = range_start
                processed_since_checkpoint = 0
                batch = []
                upto = range_start
                pbar = progress(total=max(range_end - range_start, 0), desc="Pretokenizing",
                                unit="doc", disable=not progress_bar)
                try:
                    for offset, doc in enumerate(make_generator(range_start, range_end)):
                        key = range_start + offset
                        batch.append((key, doc))
                        if len(batch) >= batch_size * workers:
                            process_batch(batch)
                            processed_since_checkpoint += len(batch)
                            upto = batch[-1][0] + 1
                            pbar.update(len(batch))
                            batch = []
                            if checkpoint_every and processed_since_checkpoint >= checkpoint_every:
                                checkpoint(upto)
                                processed_since_checkpoint = 0
                    if batch:
                        process_batch(batch)
                        upto = batch[-1][0] + 1
                        pbar.update(len(batch))
                finally:
                    pbar.close()
                checkpoint(upto)
        except BaseException:
            pool_failed = True
            raise
        finally:
            self._temp_transform_fn = prev_temp_tf
            if pool is not None:
                if pool_failed:
                    pool.terminate()
                else:
                    pool.close()
                pool.join()

        self.add_strategy_end(strategy_name=strategy_name, stats=stats)
        return {'strategy': strategy_name, 'processed_docs': stats['processed_docs'],
                'total_tokens': stats['total_tokens'], 'total_chunks': stats['total_chunks'],
                'transform_fn': effective_tf}

    # ------------------------------------------------------------------ ingest
    @staticmethod
    def _ingest_logger(logger):
        if logger:
            return logger

        class PrintLogger:
            def warning(self, message):
                print("Warning: ", message)

            def error(self, message):
                print("Error: ", message)

            def info(self, message):
                print("Info: ", message)

        return PrintLogger()

    def _build_iterator(self, dataset_type, dataset_path, dataset_args, dataset_config,
                        progress_bar, logger_fn, skip=0):
        inferred_map_size = None
        if dataset_type == 'jsonl':
            generator_fn = JSONIterator(json_path=dataset_path, dataset_args=dataset_args,
                                        progress_bar=progress_bar, logger=logger_fn, skip=skip)
            file_size = os.path.getsize(dataset_path)
            inferred_map_size = max(MDAT_MIN_MAP_SIZE, file_size * MDAT_INGEST_MAP_MULTIPLIER)
        elif dataset_type == 'csv':
            generator_fn = CSVIterator(dataset_path, dataset_args=dataset_args,
                                       progress_bar=progress_bar, logger=logger_fn, skip=skip)
            file_size = os.path.getsize(dataset_path)
            inferred_map_size = max(MDAT_MIN_MAP_SIZE, file_size * MDAT_INGEST_MAP_MULTIPLIER)
        elif dataset_type == 'lmdb':
            generator_fn = LMDBIterator(dataset_path, dataset_args=dataset_args,
                                        progress_bar=progress_bar, logger=logger_fn, skip=skip)
        elif dataset_type == 'hf':
            generator_fn = HuggingFaceIterator(dataset_path=dataset_path, logger=logger_fn,
                                               dataset_args=dataset_args, dataset_config=dataset_config,
                                               dataset_split=(dataset_args or {}).get('split', 'train'),
                                               progress_bar=progress_bar, skip=skip)
        elif dataset_type == 'atlas':
            generator_fn = AtlasIterator(path=dataset_path, dataset_args=dataset_args,
                                         progress_bar=progress_bar, logger=logger_fn, skip=skip)
        elif dataset_type in ('sqlite', 'files'):
            raise NotImplementedError(f"Dataset type '{dataset_type}' is not implemented")
        else:
            raise ValueError(f"Unsupported dataset type: {dataset_type}")
        return generator_fn, inferred_map_size

    def _write_documents(self, generator_fn, data_key, logger_fn, start_key,
                         do_transform=False, do_filtering=False, checkpoint_every=None,
                         on_checkpoint=None, min_doc_bytes=None):
        """Write documents yielded by generator_fn under consecutive keys from start_key."""
        errors_counters = {
            'hasDataError': 0,
            'generatorReturnedNone': 0,
            'missingDataKey': 0,
            'data<=10': 0,
        }
        has_data_db = 'data' in self.storage_db and data_key is not None
        has_meta_db = 'meta' in self.storage_db
        has_extras = bool(self.column_specs)
        min_bytes = (0 if (not has_data_db or has_extras) else MDAT_MIN_DOC_BYTES) if min_doc_bytes is None else int(min_doc_bytes)
        role_bytes: Dict[str, int] = {role: 0 for role in self.storage_db}
        written = 0
        consumed = 0
        for local_i, item in enumerate(generator_fn):
            consumed = local_i + 1
            if item is None:
                errors_counters['generatorReturnedNone'] += 1
                continue
            item = dict(item)
            data = None
            if has_data_db:
                if data_key in item:
                    data = item.pop(data_key)
                elif 'raw_content' in item:
                    data = item.pop('raw_content')
                elif not has_extras:
                    logger_fn.warning(f"Data key '{data_key}' not found in item {local_i}. Item has keys {item.keys()}")
                    errors_counters['missingDataKey'] += 1
                    continue
                if data is not None:
                    if isinstance(data, str):
                        data = data.encode('utf-8')
                    if not isinstance(data, bytes):
                        logger_fn.warning(f"Data is of type {type(data)} but it should be either string or bytes")
                        errors_counters['missingDataKey'] += 1
                        continue
                    if min_bytes > 0 and len(data) <= min_bytes:
                        logger_fn.warning(f"Data is smaller than {min_bytes} bytes. Skipping")
                        errors_counters['data<=10'] += 1
                        continue
                item.pop('raw_content', None)

            extra_encoded: Dict[str, bytes] = {}
            extra_failed = False
            for role, spec in self.column_specs.items():
                if role not in self.storage_db:
                    continue
                src_key = spec.source_key if spec.source_key in item else (spec.name if spec.name in item else None)
                if src_key is None:
                    continue
                try:
                    extra_encoded[role] = encode_column_value(spec, item.pop(src_key), base_dir=self.dataset_path)
                except Exception as e:
                    logger_fn.error(f"Encoding extra column '{spec.name}' for item {start_key + written} failed: {e}")
                    errors_counters['hasDataError'] += 1
                    extra_failed = True
                    break
            if extra_failed:
                continue

            if do_filtering:
                logger_fn.warning("Filter functions not implemented")

            key = start_key + written
            try:
                serialized = json_dumps_bytes(item) if has_meta_db else b''
            except Exception as e:
                logger_fn.error(f'Serialization of metadata for item {key} failed: {e}')
                errors_counters['hasDataError'] += 1
                continue
            try:
                if has_data_db and data is not None:
                    self.storage_db['data'].write(data, key=key)
                    role_bytes['data'] += len(data)
                if has_meta_db:
                    self.storage_db['meta'].write(serialized, key=key)
                    role_bytes['meta'] += len(serialized)
                for role, raw_bytes in extra_encoded.items():
                    self.storage_db[role].write(raw_bytes, key=key)
                    role_bytes[role] += len(raw_bytes)
            except Exception as e:
                logger_fn.error(f"Error writing item {key}: {e}")
                errors_counters['hasDataError'] += 1
                continue

            written += 1
            if checkpoint_every and on_checkpoint and written % checkpoint_every == 0:
                for db in self.storage_db.values():
                    db.sync_length()
                on_checkpoint(written, role_bytes, errors_counters, consumed)
        self._last_write_role_bytes = role_bytes
        return written, role_bytes.get('data', 0), role_bytes.get('meta', 0), errors_counters, consumed

    def ingest(self, dataset_type, dataset_path, dataset_args=None, data_key='text',
               modality='text', logger=False, progress_bar=True, do_transform=False,
               do_filtering=False, dataset_config='', append=False, resume=False,
               checkpoint_every=MDAT_CHECKPOINT_EVERY, min_doc_bytes=None, raw=False):
        dataset_args = {} if dataset_args is None else dataset_args
        self._check_writable()
        if raw or data_key is None or (isinstance(data_key, str) and not data_key.strip()):
            raw = True
            data_key = None
            self.config_db.update_dataset_row(self.config_id, {
                'data_key': None,
                'data_type': json.dumps('raw'),
            })
            self.row = self.config_db.get_dataset_row(self.config_id) or self.row
        logger_fn = self._ingest_logger(logger)

        if not self.storage_db:
            raise RuntimeError(f"Databases are not loaded for dataset {self.name}")

        row = self.config_db.get_dataset_row(self.config_id)
        old_docs = int(row.get('document_number') or 0)
        start_key = old_docs if append else 0
        source_skip = 0
        log_id = None
        resumed_rows = 0
        resumed_consumed = 0
        operation = 'append' if append else 'ingest'
        if resume:
            pending = self.config_db.get_resumable_ingestion(self.config_id, dataset_path)
            if pending:
                start_key = int(pending['start_key']) + int(pending['rows_inserted'])
                resumed_rows = int(pending['rows_inserted'])
                source_skip = int(pending.get('source_consumed') or pending['rows_inserted'])
                resumed_consumed = source_skip
                log_id = pending['id']
                operation = pending['operation']
                print(f"Resuming {operation} of {dataset_path} at row {start_key} "
                      f"({source_skip} source documents skipped).")
            else:
                print(f"No interrupted ingestion found for {dataset_path}; starting from the beginning.")

        base_raw = {
            _role_of(d): (int(d.get('raw_data_bytes') or 0) if (append or resume) else 0)
            for d in self.config_db.get_dataset_databases(self.config_id)
        }
        try:
            base_errors = json.loads(row.get('errors_counters') or '{}') if (append or resume) else {}
        except (TypeError, ValueError):
            base_errors = {}
        base_errors = {k: int(v or 0) for k, v in base_errors.items()}

        generator_fn, inferred_map_size = self._build_iterator(
            dataset_type, dataset_path, dataset_args, dataset_config,
            progress_bar, logger_fn, skip=source_skip)

        if inferred_map_size:
            map_size = inferred_map_size
            if append or resume:
                existing_disk = sum(
                    (self.config_db.get_storage_db_info(d['id']) or {}).get('disk_size') or 0
                    for d in self.config_db.get_dataset_databases(self.config_id)
                    if d.get('disk_size'))
                map_size = max(inferred_map_size, int(existing_disk * MDAT_MAP_SIZE_HEADROOM))
            print(f"Inferred size of the input file: {inferred_map_size}. Reloading the DB with the appropriate size.")
            self._forced_map_size = map_size
            self._close_storage_dbs(_type='storage')
            self._load_storage_dbs()
            self._forced_map_size = None

        if log_id is None:
            log_id = self.config_db.add_ingestion_log(
                self.config_id, operation, dataset_path, start_key, 0, status='running')

        def persist_progress(written, role_bytes, errors, consumed, final=False):
            documents_number = start_key + written
            self.len = documents_number
            merged_errors = dict(base_errors)
            for key, value in errors.items():
                merged_errors[key] = merged_errors.get(key, 0) + int(value or 0)
            self.config_db.update_dataset_row(self.config_id, {
                'document_number': documents_number,
                'errors_counters': json.dumps(merged_errors)})
            for dbs in self.config_db.get_dataset_databases(self.config_id):
                role = _role_of(dbs)
                db_path = os.path.join(self.dataset_path, f'{role}.dat')
                update = {}
                if os.path.exists(db_path):
                    update['disk_size'] = os.path.getsize(db_path)
                if role in self.storage_db:
                    update['map_size'] = int(self.storage_db[role].map_size)
                if role in role_bytes:
                    update['raw_data_bytes'] = base_raw.get(role, 0) + role_bytes[role]
                if update:
                    self.config_db.update_dataset_database(
                        submdat_id=self.config_id, database_id=dbs['id'], data=update)
            self.config_db.update_ingestion_log(
                log_id, {'rows_inserted': resumed_rows + written,
                         'source_consumed': resumed_consumed + consumed,
                         'status': 'complete' if final else 'running'})

        written, raw_data_bytes, raw_meta_bytes, errors_counters, consumed = self._write_documents(
            generator_fn, data_key, logger_fn, start_key=start_key,
            do_transform=do_transform, do_filtering=do_filtering,
            checkpoint_every=checkpoint_every,
            on_checkpoint=persist_progress, min_doc_bytes=min_doc_bytes)

        final_role_bytes = getattr(self, '_last_write_role_bytes', {'data': raw_data_bytes, 'meta': raw_meta_bytes})
        persist_progress(written, final_role_bytes, errors_counters, consumed, final=True)
        documents_number = start_key + written
        self.len = documents_number

        for db in self.storage_db.values():
            db.sync_length()
        self._after_data_change()
        return {
            'document_number': documents_number,
            'rows_inserted': written,
            'errors_counters': json.dumps(errors_counters),
        }

    def append(self, dataset_type, dataset_path, dataset_args=None, data_key=None,
               logger=False, progress_bar=True, do_transform=False,
               do_filtering=False, dataset_config='', resume=False,
               checkpoint_every=MDAT_CHECKPOINT_EVERY, min_doc_bytes=None, raw=False):
        if getattr(self, 'raw_missing', False):
            raise RuntimeError("The raw storage of this dataset is not available here; append where it lives.")
        row = self.config_db.get_dataset_row(self.config_id) or {}
        if raw or self.is_raw:
            data_key = None
            raw = True
        else:
            data_key = data_key or (row.get('data_key') or 'text')
        return self.ingest(dataset_type, dataset_path, dataset_args=dataset_args or {},
                           data_key=data_key, logger=logger,
                           progress_bar=progress_bar, do_transform=do_transform,
                           do_filtering=do_filtering, dataset_config=dataset_config,
                           append=True, resume=resume,
                           checkpoint_every=checkpoint_every, min_doc_bytes=min_doc_bytes,
                           raw=raw)

    # Legacy compatibility aliases
    load_submdat = load_dataset
    create_submdat = create_dataset
    pretokenize_submdat = pretokenize
    convert_to_submdat = ingest
    append_to_submdat = append

    def ingestion_history(self, limit=100):
        """The append/ingestion log of this dataset (newest first)."""
        return self.config_db.get_ingestion_log(self.config_id, limit=limit)


_is_mdat_catalog_folder = is_mdat_catalog_folder


class MDatWriter:
    """Small streaming writer for the data/meta databases of an mdat.
    It is the mdat analogue of ``open("file.jsonl", "a")``: the common case is
    a path pointing at a standalone dataset (created on first write), a data
    column (default ``text``) and a loop::

        with mdat_writer("corpus.mdat", data_column="text") as md:
            for document in documents:
                md.write(document)

    The data column goes to the raw ``data`` database, every other field to
    ``meta``. If the path is a multi-dataset container, pass ``dataset=NAME``;
    a missing dataset is created when ``create=True``.

    ``keys_only=True`` (or ``data_column=None``) stores only metadata, creating
    no data database: this is what the annotation "keys only" output uses.
    ``write(record, key=N)`` overwrites an existing row and invalidates every
    pretokenization strategy; ``delete(keys)`` compacts the databases so keys
    remain sequential.
    """

    def __init__(self, path, data_column='text', dataset=None, create=True,
                 compression_levels=None, map_sizes=None, keys_only=False,
                 modality='text', name=None, columns=None, raw=False):
        self.path = path
        self.dataset = dataset
        self.create = create
        self.raw = bool(raw)
        self.keys_only = bool(keys_only) or self.raw or data_column is None
        self.data_column = None if self.keys_only else data_column
        self.compression_levels = compression_levels or {}
        self.map_sizes = map_sizes or {}
        self.modality = modality
        self.name = name
        self.columns = list(columns) if columns else None
        self.container = None
        self.mdat = None
        self._role_deltas: Dict[str, int] = {}
        self._invalidate = False
        self._written = 0
        self._closed = False
        self._open_target()

    def _open_target(self):
        from .container import MDatContainer
        path = os.path.abspath(self.path)
        db_types = ['meta'] if self.keys_only else ['meta', 'data']
        if self.dataset is not None:
            if os.path.isdir(path) and is_mdat_catalog_folder(path):
                self.container = MDatContainer.load_dataset(path, readonly=False)
            elif self.create:
                self.container = MDatContainer.create_new(path)
            else:
                raise FileNotFoundError(f"No mdat container at {path}")
            if self.dataset in self.container.list_datasets():
                self.mdat = self.container[self.dataset] if self.dataset in self.container.loaded_datasets \
                    else self.container._ensure_loaded(self.dataset)
            elif self.create:
                self.mdat = self.container.add_dataset(
                    self.dataset,
                    compression_levels=self.compression_levels,
                    map_sizes=self.map_sizes,
                    db_types=db_types,
                    data_type='raw' if self.raw else 'text',
                    data_key=None if self.raw else (self.data_column or 'text'),
                    modality=self.modality,
                    columns=self.columns,
                    raw=self.raw)
            else:
                raise DatasetNotFound(f"Dataset '{self.dataset}' is not in {path}")
        else:
            if os.path.isdir(path) and is_mdat_catalog_folder(path):
                self.mdat = MDat.open_standalone(path, readonly=False)
                self.container = self.mdat.container
            elif self.create:
                self.mdat = MDat.create_standalone(
                    path, name=self.name,
                    compression_levels=self.compression_levels,
                    map_sizes=self.map_sizes,
                    db_types=db_types,
                    data_type='raw' if self.raw else 'text',
                    data_key=None if self.raw else (self.data_column or 'text'),
                    modality=self.modality,
                    columns=self.columns,
                    raw=self.raw)
                self.container = self.mdat.container
            else:
                raise FileNotFoundError(f"No standalone mdat at {path}")

    def write(self, record, key=None) -> int:
        if self._closed:
            raise RuntimeError("MDatWriter is closed")
        key, role_deltas, is_new = self.mdat._write_one(
            record, data_column=self.data_column, key=key)
        for role, delta in role_deltas.items():
            self._role_deltas[role] = self._role_deltas.get(role, 0) + delta
        if not is_new:
            self._invalidate = True
        self._written += 1
        return key

    def update(self, key, record) -> int:
        if int(key) >= self.mdat.len:
            raise IndexError(f"Row {key} does not exist (len={self.mdat.len})")
        self._invalidate = True
        return self.write(record, key=key)

    def edit(self, rows) -> int:
        items = rows.items() if isinstance(rows, dict) else rows
        count = 0
        for key, record in items:
            self.update(key, record)
            count += 1
        return count

    def delete(self, keys, compact=True) -> int:
        count = self.mdat.delete_documents(keys, compact=compact)
        self._written += count
        return count

    def flush(self) -> None:
        if self._closed:
            return
        self.mdat.commit_storage_changes(
            role_deltas=self._role_deltas,
            invalidate_pretokenization=self._invalidate)
        self._role_deltas = {}
        self._invalidate = False

    def close(self) -> None:
        if self._closed:
            return
        self.flush()
        self._closed = True
        if self.container is not None:
            self.container.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class MDatReader:
    """Iterate the rows of an mdat without loading it into memory.

    Reading a normal dataset yields its metadata fields plus the data column::

        with mdat_reader("corpus.mdat") as md:
            for row in md:
                print(row)

    ``keys_only=True`` yields only metadata (no raw data is read). ``include_key``
    adds the sequential row key to each record, which is what annotation needs
    to write results keyed by the source row.
    """

    def __init__(self, path, dataset=None, data_column=None, keys_only=False,
                 include_key=False, readonly=True, transform_fn=None):
        from .container import MDatContainer
        self.path = path
        self.dataset = dataset
        self.keys_only = keys_only
        self.include_key = include_key
        self.readonly = readonly
        self.transform_fn = transform_fn
        self.container = None
        self.mdat = None
        self._open_target()
        if transform_fn is not None:
            self.mdat.set_transform_fn(transform_fn)
        row = self.mdat.get_row() or {}
        self.data_column = data_column or row.get('data_key') or 'text'
        self.has_data = 'data' in self.mdat.storage_db and len(self.mdat.storage_db['data']) > 0 and not keys_only
        self._index = 0
        self._length = int(self.mdat.len)
        self._decode = json_loads

    def _open_target(self):
        from .container import MDatContainer
        path = os.path.abspath(self.path)
        if self.dataset is not None:
            self.container = MDatContainer.load_dataset(path, readonly=self.readonly)
            self.mdat = self.container[self.dataset] if self.dataset in self.container.loaded_datasets \
                else self.container._ensure_loaded(self.dataset)
        else:
            self.mdat = MDat.open_standalone(path, readonly=self.readonly)
            self.container = self.mdat.container

    def __iter__(self):
        return self

    def __len__(self):
        return self._length

    def __next__(self):
        if self._index >= self._length:
            raise StopIteration
        key = self._index
        self._index += 1
        row = {}
        meta_db = self.mdat.storage_db.get('meta')
        if meta_db is not None:
            row.update(self._decode(meta_db[key]))
        if self.has_data:
            data = self.mdat.storage_db['data'][key]
            try:
                row[self.data_column] = data.decode('utf-8')
            except UnicodeDecodeError:
                row[self.data_column] = data
        elif not self.keys_only and (self.transform_fn is not None or (self.mdat.is_raw and self.mdat.active_transform_fn)):
            _tf_name, tf = self.mdat._resolve_transform(override=self.transform_fn)
            if tf is not None:
                row[self.data_column] = tf(self.mdat._read_raw_dict(key))
        if not self.keys_only:
            for role, spec in self.mdat.column_specs.items():
                if role in self.mdat.storage_db:
                    try:
                        row[spec.name] = decode_column_value(
                            spec, self.mdat.storage_db[role][key], base_dir=self.mdat.dataset_path
                        )
                    except IndexError:
                        pass
        if self.include_key:
            row['key'] = key
        return row

    def close(self) -> None:
        if self.container is not None:
            self.container.close()
            self.container = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def mdat_writer(path, data_column='text', dataset=None, create=True, **kwargs) -> MDatWriter:
    """Open an mdat for streaming writes (see MDatWriter)."""
    return MDatWriter(path, data_column=data_column, dataset=dataset, create=create, **kwargs)


def mdat_reader(path, dataset=None, data_column=None, keys_only=False,
                include_key=False, readonly=True, transform_fn=None) -> MDatReader:
    """Open an mdat for streaming reads (see MDatReader)."""
    return MDatReader(path, dataset=dataset, data_column=data_column, keys_only=keys_only,
                      include_key=include_key, readonly=readonly, transform_fn=transform_fn)


def _role_of(dbs_row) -> str:
    """Storage-db role name ('data', 'meta' or the extra name)."""
    if dbs_row['is_data']:
        return 'data'
    if dbs_row['is_meta']:
        return 'meta'
    if dbs_row['is_extra'] and isinstance(dbs_row['is_extra'], str):
        return json.loads(dbs_row['is_extra'])
    return 'extra'


def _pretok_role_of(sdb_row) -> str:
    """Pretokenization-db role name ('tokens', 'chunks' or the extra name)."""
    if sdb_row['is_tokens'] == 1:
        return 'tokens'
    if sdb_row['is_chunks'] == 1:
        return 'chunks'
    if sdb_row['is_extra'] and isinstance(sdb_row['is_extra'], str):
        return json.loads(sdb_row['is_extra'])
    return 'extra'


# Backward compatibility
SubMdat = MDat


# Backward compatibility with the old monolithic mdat.py: everything that used
# to be importable from this module still is, resolved lazily so that there is
# no circular import between mdat.py and container.py.
_LAZY_CONTAINER_NAMES = ('MDatContainer', 'MatformerDataset')
_LAZY_MODULE_NAMES = {
    'DatabaseManager': '.sql_database',
    'LMDBDataset': '.lmdb_store',
    'PretokenizationStrategy': '.strategy',
    'PretokenizationWorker': '.strategy',
    'process_documents_batch': '.strategy',
    'init_pretokenization_worker': '.strategy',
    'JSONIterator': '.preprocessing',
    'LMDBIterator': '.preprocessing',
    'HuggingFaceIterator': '.preprocessing',
    'AtlasIterator': '.preprocessing',
}


def __getattr__(name):
    if name in _LAZY_CONTAINER_NAMES:
        from . import container
        return getattr(container, name)
    if name in _LAZY_MODULE_NAMES:
        import importlib
        module = importlib.import_module(_LAZY_MODULE_NAMES[name], __package__)
        return getattr(module, name)
    from . import mdat_common
    if hasattr(mdat_common, name):
        return getattr(mdat_common, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
