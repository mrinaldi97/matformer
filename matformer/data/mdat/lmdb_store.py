"""LMDB-backed key/value storage used by mdats (datasets) and pretokenization caches.

Compression backend is chosen via the USE_ZLIB environment variable
(zstandard by default). Keys are stored as decimal strings; ``length`` tracks
one past the largest key ever written and is persisted under ``__len__``.
"""
from __future__ import annotations

import os
import math
import threading
from typing import Dict

import lmdb

from matformer.utils.env_variables import (
    LMDB_MAX_READERS,
    MDAT_COMPRESSION_RETRIES,
    MDAT_LMDB_BATCH_SIZE,
    MDAT_LMDB_DEFAULT_MAP_SIZE,
    USE_ZLIB,
)
from .mdat_common import json_dumps_bytes, sanify_name

if USE_ZLIB:
    import zlib
    def compress_func(data, level):
        return zlib.compress(data, level)
    def decompress_func(data):
        return zlib.decompress(data)
    COMPRESSION_BACKEND = "zlib"
else:
    import zstandard as zstd
    _zstd_local = threading.local()

    def compress_func(data, level):
        cache = getattr(_zstd_local, "compressors", None)
        if cache is None:
            cache = {}
            _zstd_local.compressors = cache
        comp = cache.get(level)
        if comp is None:
            comp = zstd.ZstdCompressor(level=level)
            cache[level] = comp
        return comp.compress(data)

    def decompress_func(data):
        decomp = getattr(_zstd_local, "decompressor", None)
        if decomp is None:
            decomp = zstd.ZstdDecompressor()
            _zstd_local.decompressor = decomp
        return decomp.decompress(data)

    COMPRESSION_BACKEND = "zstd"


_registry_lock = threading.RLock()


def _can_lock(path: str, subdir: bool) -> bool:
    abspath = os.path.abspath(path)
    if subdir:
        lock_file = os.path.join(abspath, "lock.mdb")
        lock_dir = abspath
    else:
        lock_file = abspath + "-lock"
        lock_dir = os.path.dirname(abspath) or "."
    if os.path.exists(lock_file):
        return os.access(lock_file, os.R_OK | os.W_OK)
    return os.access(lock_dir, os.W_OK)


class LMDBDataset:
    """LMDB key/value store wrapper.

    Use the ``open()`` factory (not the constructor) when the same file may be
    opened more than once in a process (e.g. two containers linking the same
    dataset, or the host container and a linked view): compatible handles are
    shared through a reference-counted registry, and the environment is only
    really closed when the last holder calls close().
    """

    _registry: Dict[str, 'LMDBDataset'] = {}

    @classmethod
    def open(cls, path, readonly=True, lock=None, compressed=False, compression_level=0,
             map_size=MDAT_LMDB_DEFAULT_MAP_SIZE, batch_size=MDAT_LMDB_BATCH_SIZE):
        key = os.path.abspath(path)
        with _registry_lock:
            existing = cls._registry.get(key)
            if existing is not None and not existing._closed:
                if existing.compressed != compressed or existing.compression_level != compression_level:
                    raise RuntimeError(f"{path}: already opened in this process with different "
                                       "compression settings.")
                if existing.readonly and not readonly:
                    raise RuntimeError(f"{path}: already opened read-only in this process; "
                                       "cannot open it for writing. Close the reader first.")
                with existing._lock:
                    existing._refcount += 1
                    if not readonly and map_size > existing.map_size:
                        existing.env.set_mapsize(math.ceil(map_size))
                        existing.map_size = math.ceil(map_size)
                return existing
            return cls(path, readonly=readonly, lock=lock, compressed=compressed,
                       compression_level=compression_level, map_size=map_size, batch_size=batch_size)

    def __init__(self, path, readonly=True, lock=None, compressed=False, compression_level=0,
                 map_size=MDAT_LMDB_DEFAULT_MAP_SIZE, batch_size=MDAT_LMDB_BATCH_SIZE):
        subdir = os.path.isdir(path)
        if lock is None:
            effective_lock = True if not readonly else _can_lock(path, subdir)
        else:
            effective_lock = bool(lock)
        self._lock = threading.RLock()
        self.env = lmdb.open(
            path,
            subdir=subdir,
            readonly=readonly,
            lock=effective_lock,
            readahead=True,
            meminit=False,
            max_readers=LMDB_MAX_READERS,
            map_size=map_size
        )
        self.map_size = map_size
        self.path = path
        self.readonly = readonly
        self.compressed = compressed
        self.compression_level = compression_level
        self.batch_size = batch_size
        self.batch_buffer = []
        self.compression_attempts = MDAT_COMPRESSION_RETRIES
        self.compression_backend = COMPRESSION_BACKEND
        self._refcount = 1
        self._closed = False
        with _registry_lock:
            LMDBDataset._registry[os.path.abspath(path)] = self
        with self.env.begin(write=False) as txn:
            try:
                self.length = int(txn.get(b"__len__").decode())
            except Exception:
                self.length = 0

    def set_batch_size(self, batch_size):
        self.batch_size = batch_size

    def __len__(self):
        return self.length

    def _buffer_entry(self, key: int, data):
        if not isinstance(data, bytes):
            data = json_dumps_bytes(data)
        if self.compressed:
            data = compress_func(data, self.compression_level)
        self.batch_buffer.append((str(key).encode(), data))
        if key >= self.length:
            self.length = key + 1
        if len(self.batch_buffer) >= self.batch_size:
            self._flush_batch()

    def write(self, obj, key=None, batched=False):
        if batched and key is not None:
            raise ValueError("LMDBDataset.write: a key must not be provided when data is batched")

        batch = obj if isinstance(obj, list) else [obj]
        if len(batch) > self.batch_size:
            raise ValueError(f"Batch size {len(batch)} exceeds maximum {self.batch_size}")

        for offset, data in enumerate(batch):
            item_key = self.length + offset if key is None else int(key) + offset
            self._buffer_entry(item_key, data)

    def write_batch_with_keys(self, key_data_pairs):
        for key, data in key_data_pairs:
            self._buffer_entry(key, data)

    def _grow_map_size(self, min_needed: int = 0) -> None:
        new_size = max(self.map_size * 2, min_needed, 1 << 20)
        self.env.set_mapsize(math.ceil(new_size))
        self.map_size = math.ceil(new_size)

    def _flush_batch(self):
        with self._lock:
            if not self.batch_buffer:
                return
            while True:
                try:
                    with self.env.begin(write=True) as txn:
                        for key, data in self.batch_buffer:
                            txn.put(key, data)
                    break
                except lmdb.MapFullError:
                    payload_bytes = sum(len(k) + len(v) for k, v in self.batch_buffer)
                    self._grow_map_size(self.map_size + payload_bytes * 4)
            self.batch_buffer.clear()

    def delete_many(self, keys, compact=True):
        """Delete the given keys.

        With ``compact=True`` (the default) every surviving row is shifted down
        so that keys stay sequential and ``length`` shrinks accordingly. Stored
        bytes are copied verbatim inside the LMDB transaction, so compression is
        preserved and no decompression/recompression is needed. With
        ``compact=False`` the keys are simply removed and trailing missing rows
        are trimmed from ``length``; holes then break sequential iteration.
        """
        if self.readonly:
            raise RuntimeError(f"Cannot delete from a read-only LMDB dataset: {self.path}")
        selected = sorted({int(key) for key in keys})
        if not selected:
            return 0
        self._flush_batch()
        deleted = [key for key in selected if 0 <= key < self.length]
        if not deleted:
            return 0
        deleted_set = set(deleted)
        with self.env.begin(write=True) as txn:
            if compact:
                write_key = 0
                for read_key in range(self.length):
                    if read_key in deleted_set:
                        continue
                    data = txn.get(str(read_key).encode())
                    if data is not None:
                        txn.put(str(write_key).encode(), data)
                        write_key += 1
                for stale in range(write_key, self.length):
                    txn.delete(str(stale).encode())
                self.length = write_key
            else:
                for key in deleted:
                    txn.delete(str(key).encode())
                while self.length > 0 and txn.get(str(self.length - 1).encode()) is None:
                    self.length -= 1
        return len(deleted)

    def sync_length(self):
        """Flush buffered writes and persist the current length immediately."""
        with self._lock:
            self._flush_batch()
            if self.readonly:
                return
            while True:
                try:
                    with self.env.begin(write=True) as txn:
                        txn.put(b"__len__", str(self.length).encode())
                    break
                except lmdb.MapFullError:
                    self._grow_map_size()
            self.env.sync()

    def close(self):
        with _registry_lock:
            with self._lock:
                if getattr(self, '_closed', False):
                    return
                self._flush_batch()
                self._refcount -= 1
                if self._refcount > 0:
                    return
                self._closed = True
                key = os.path.abspath(self.path)
                if LMDBDataset._registry.get(key) is self:
                    del LMDBDataset._registry[key]
                if not self.readonly:
                    self.sync_length()
                self.env.close()

    def __getitem__(self, key):
        raw_key = str(key).encode()
        with self._lock:
            if self._closed:
                raise RuntimeError(f"LMDBDataset '{self.path}' is closed")
            with self.env.begin(write=False) as txn:
                data = txn.get(raw_key)
        if data is None:
            raise IndexError(f"Index {key} not found in LMDB dataset.")
        if not self.compressed:
            return data
        try:
            return decompress_func(data)
        except Exception:
            return self._decompress_with_retries(raw_key, data)

    def _decompress_with_retries(self, raw_key, data):
        """Guard against the known rare transient zstd/zlib decompression bug.

        Retries the decompression a fixed number of times; if it never
        succeeds, returns None so that training is not broken (the event is
        logged to a local file).
        """
        safe_path = sanify_name(self.path)
        log_file = f"compression_error_logs_{safe_path}.txt"
        print(f"LMDBDataset {self.path} WARNING: error loading data at index {raw_key}.")
        print(f"It seems there is a bug with {self.compression_backend}.")
        print(f"First, let's try to load the data again {self.compression_attempts} times.")
        for attempt in range(1, self.compression_attempts + 1):
            try:
                recovered = decompress_func(data)
                print(f"It worked at attempt: {attempt}")
                with open(log_file, "a") as l:
                    l.write(f"{self.compression_backend} error at {attempt}. Recovered after {attempt}/{self.compression_attempts} attempts.\n")
                return recovered
            except Exception:
                pass
        print(f"It didn't work after {self.compression_attempts} attempts. Returning None to avoid breaking training. Event logged in ./{log_file}")
        with open(log_file, "a") as l:
            l.write(f"{self.compression_backend} error at {raw_key}. Not recovered after {self.compression_attempts} attempts.\n")
        return None
