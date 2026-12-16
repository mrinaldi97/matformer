"""Shared utilities and exceptions for the mdat package.

Extracted from mdat.py. The exception classes used to be defined three
separate times inside mdat.py (with duplicates); they are consolidated here
so that every module of the package raises and catches the same class objects.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
import random
import struct
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np

try:
    import orjson
except ImportError:
    orjson = None

__all__ = [
    # Canonical exceptions
    'MDatNotFound', 'MDatAlreadyPresent', 'DatasetNotFound', 'DatasetMissesStrategy',
    'DatasetAlreadyExists', 'MDatIsReadOnly', 'MDatIsWriteOnly', 'TooManyDatasets',
    'MDatAlreadyShuffled', 'NameAlreadyUsed', 'StrategyNotRegistered', 'MDatNotShuffled',
    'MissingStrategyKey', 'StrategyNotFound', 'SplitterClassNotFound', 'MissingDataKey',
    'MissingSplitterOutput', 'InvalidChunksFormat',
    'MissingTransformFunction', 'TransformFunctionNotFound', 'TransformFunctionError',
    # Legacy exception aliases
    'SubmDatNotFound', 'SubMdatMissesStrategy', 'SubMdatAlreadyExists',
    'TooManySubmDats', 'MdatIsWriteOnly',
    # Column specification & multimodal serialization
    'ColumnSpec', 'encode_column_value', 'decode_column_value', 'pack_tensor_bytes', 'unpack_tensor_bytes',
    # Utilities
    'get_datatype_for_numpy', 'sanify_name', 'RandomPermutator',
    'is_mdat_catalog_folder', 'json_dumps_bytes', 'json_loads', 'utc_now_iso',
]

# Exceptions


class MDatNotFound(Exception):
    pass

class MDatAlreadyPresent(Exception):
    pass

class DatasetNotFound(Exception):
    pass

class DatasetMissesStrategy(Exception):
    pass

class DatasetAlreadyExists(Exception):
    pass

class MDatIsReadOnly(Exception):
    pass

class MDatIsWriteOnly(Exception):
    pass

class TooManyDatasets(Exception):
    pass

class MDatAlreadyShuffled(Exception):
    pass

class NameAlreadyUsed(Exception):
    pass

class StrategyNotRegistered(Exception):
    pass

class MDatNotShuffled(Exception):
    pass

class MissingStrategyKey(Exception):
    pass

class StrategyNotFound(Exception):
    pass

class SplitterClassNotFound(Exception):
    pass

class MissingDataKey(Exception):
    pass

class MissingSplitterOutput(Exception):
    pass

class InvalidChunksFormat(Exception):
    pass

class MissingTransformFunction(Exception):
    pass

class TransformFunctionNotFound(Exception):
    pass

class TransformFunctionError(Exception):
    pass

# Backward-compatible aliases (same class objects so except SubmDatNotFound catches DatasetNotFound)
SubmDatNotFound = DatasetNotFound
SubMdatMissesStrategy = DatasetMissesStrategy
SubMdatAlreadyExists = DatasetAlreadyExists
TooManySubmDats = TooManyDatasets
MdatIsWriteOnly = MDatIsWriteOnly


_NUMPY_DTYPES = {
    '8': np.uint8, 'uint8': np.uint8, 'int8': np.int8,
    '16': np.uint16, 'uint16': np.uint16, 'int16': np.int16,
    '32': np.uint32, 'uint32': np.uint32, 'int32': np.int32,
    '64': np.uint64, 'uint64': np.uint64, 'int64': np.int64,
    'float16': np.float16, 'float32': np.float32, 'float64': np.float64,
    'bool': np.bool_,
}


def get_datatype_for_numpy(datatype):
    if isinstance(datatype, int):
        datatype = str(datatype)
    if isinstance(datatype, np.dtype):
        return datatype
    if isinstance(datatype, type) and issubclass(datatype, np.generic):
        return datatype
    try:
        return _NUMPY_DTYPES[str(datatype)]
    except KeyError:
        raise ValueError(f"Unknown datatype descriptor: {datatype!r}")


_VALID_COLUMN_KINDS = ("text", "json", "bytes", "file", "tensor")
_VALID_FILE_MODES = ("blob", "path")


@dataclass
class ColumnSpec:
    name: str
    kind: str = "tensor"
    dtype: Optional[str] = None
    shape: Optional[List[int]] = None
    storage: Optional[str] = None
    source_key: Optional[str] = None
    file_mode: str = "blob"
    modality: Optional[str] = None
    modality_id: Optional[int] = None
    per_chunk: bool = False

    def __post_init__(self):
        if self.kind not in _VALID_COLUMN_KINDS:
            raise ValueError(f"Unsupported ColumnSpec kind {self.kind!r}; expected one of {_VALID_COLUMN_KINDS}")
        if self.file_mode not in _VALID_FILE_MODES:
            raise ValueError(f"Unsupported file_mode {self.file_mode!r}; expected one of {_VALID_FILE_MODES}")
        if self.kind == "tensor" and not self.dtype:
            self.dtype = "float32"
        if self.kind == "tensor":
            get_datatype_for_numpy(self.dtype)
        if self.storage is None:
            self.storage = self.name
        if self.source_key is None:
            self.source_key = self.name
        if self.shape is not None:
            self.shape = [int(d) for d in self.shape]

    @property
    def has_fixed_shape(self) -> bool:
        return self.shape is not None and all(d > 0 for d in self.shape)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Any) -> 'ColumnSpec':
        if isinstance(data, cls):
            return data
        return cls(**data)


def pack_tensor_bytes(value: Any, dtype: str = "float32", fixed_shape: Optional[List[int]] = None) -> bytes:
    """Serialize a numpy array / torch Tensor / sequence to raw bytes (headerless for fixed shapes,
    compact <B + ndim*Q shape header for variable shapes)."""
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu().numpy()
    arr = np.ascontiguousarray(np.asarray(value, dtype=get_datatype_for_numpy(dtype)))
    if fixed_shape is not None and all(d > 0 for d in fixed_shape):
        if list(arr.shape) != list(fixed_shape):
            raise ValueError(f"Expected tensor shape {list(fixed_shape)}, got {list(arr.shape)}")
        return arr.tobytes(order='C')
    header = struct.pack('<B' + 'Q' * arr.ndim, arr.ndim, *arr.shape)
    return header + arr.tobytes(order='C')


def unpack_tensor_bytes(raw: bytes, dtype: str = "float32", fixed_shape: Optional[List[int]] = None) -> np.ndarray:
    """Inverse of pack_tensor_bytes: returns a contiguous writable numpy ndarray."""
    np_dtype = get_datatype_for_numpy(dtype)
    if fixed_shape is not None and all(d > 0 for d in fixed_shape):
        return np.frombuffer(raw, dtype=np_dtype).reshape(tuple(fixed_shape)).copy()
    ndim = raw[0]
    header_size = 1 + 8 * ndim
    shape = struct.unpack('<' + 'Q' * ndim, raw[1:header_size]) if ndim > 0 else ()
    return np.frombuffer(raw, dtype=np_dtype, offset=header_size).reshape(shape).copy()


def encode_column_value(spec: ColumnSpec, value: Any, base_dir: Optional[str] = None) -> bytes:
    if spec.kind == "tensor":
        return pack_tensor_bytes(value, dtype=spec.dtype or "float32",
                                 fixed_shape=spec.shape if spec.has_fixed_shape else None)
    if spec.kind == "bytes":
        if isinstance(value, (bytearray, memoryview)):
            return bytes(value)
        if not isinstance(value, bytes):
            raise TypeError(f"Column '{spec.name}' (bytes) expects bytes, got {type(value)}")
        return value
    if spec.kind == "file":
        if spec.file_mode == "blob":
            if isinstance(value, (bytes, bytearray, memoryview)):
                return bytes(value)
            if isinstance(value, (str, os.PathLike)):
                with open(os.fspath(value), "rb") as f:
                    return f.read()
            raise TypeError(f"Column '{spec.name}' (file/blob) expects bytes or path, got {type(value)}")
        path_str = os.fspath(value)
        if base_dir and os.path.isabs(path_str):
            try:
                path_str = os.path.relpath(os.path.realpath(path_str), os.path.realpath(base_dir))
            except ValueError:
                pass
        return path_str.encode("utf-8")
    if spec.kind == "text":
        if isinstance(value, bytes):
            return value
        if not isinstance(value, str):
            raise TypeError(f"Column '{spec.name}' (text) expects str or bytes, got {type(value)}")
        return value.encode("utf-8")
    return json_dumps_bytes(value)


def decode_column_value(spec: ColumnSpec, raw: bytes, base_dir: Optional[str] = None) -> Any:
    if spec.kind == "tensor":
        return unpack_tensor_bytes(raw, dtype=spec.dtype or "float32",
                                   fixed_shape=spec.shape if spec.has_fixed_shape else None)
    if spec.kind == "bytes":
        return raw
    if spec.kind == "file":
        if spec.file_mode == "blob":
            return raw
        rel = raw.decode("utf-8")
        if os.path.isabs(rel) or not base_dir:
            return rel
        return os.path.normpath(os.path.join(base_dir, rel))
    if spec.kind == "text":
        return raw.decode("utf-8")
    return json_loads(raw)

def sanify_name(_input):
    return ''.join(c if c.isalnum() or c in '_-' else '_' for c in _input)


def is_mdat_catalog_folder(path: str) -> bool:
    return (
        os.path.isfile(os.path.join(path, 'mdat_container.db'))
        or os.path.isfile(os.path.join(path, 'mdat.db'))
    )


def json_dumps_bytes(obj) -> bytes:
    return orjson.dumps(obj) if orjson is not None else json.dumps(obj).encode('utf-8')


def json_loads(raw):
    if orjson is not None:
        return orjson.loads(raw)
    return json.loads(raw.decode('utf-8') if isinstance(raw, (bytes, bytearray)) else raw)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
    
class RandomPermutator:
    """Deterministic pseudo-random permutation of range(max_len) via an affine
    map (a*i + b mod max_len, with a coprime to max_len). Uses its own RNG so
    it never disturbs the global random state."""

    def __init__(self, max_len, seed=27):
        if max_len < 1:
            raise ValueError("RandomPermutator requires max_len >= 1")
        self.max_len = max_len
        self._rng = random.Random(seed)
        if max_len == 1:
            self.a = 1
            self.b = 0
        else:
            self.a = self._create_coprime()
            self.b = self._rng.randint(0, max_len - 1)

    def _create_coprime(self):
        while True:
            a = self._rng.randint(1, self.max_len - 1)
            if math.gcd(a, self.max_len) == 1:
                return a

    def __call__(self, i):
        if not 0 <= i < self.max_len:
            raise IndexError(f"Index {i} out of range for permutation of {self.max_len}")
        return (self.a * i + self.b) % self.max_len
