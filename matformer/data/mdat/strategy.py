"""PretokenizationStrategy: tokenizer + splitter configuration, storage
serialization helpers and the parallel pretokenization worker.

Extracted from mdat.py. Tokenizers and splitters are instantiated through the
registry, the same way as every other framework component.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
from typing import Any, Dict, List, Optional, TYPE_CHECKING

import numpy as np

from matformer.utils.env_variables import IGNORE_INDEX
from .mdat_common import (
    InvalidChunksFormat,
    MissingDataKey,
    MissingSplitterOutput,
    MissingStrategyKey,
    SplitterClassNotFound,
    StrategyNotFound,
    get_datatype_for_numpy,
    json_dumps_bytes,
    json_loads,
    pack_tensor_bytes,
    unpack_tensor_bytes,
)

if TYPE_CHECKING:
    from .sql_database import DatabaseManager

class PretokenizationStrategy:
    def __init__(self, db: 'DatabaseManager', pretok_path: str, functions_path: str,
                 strategy_name: str, strategy_dict: Optional[Dict[str, Any]] = None):
        """
        A strategy can be used:
            1) To pretokenize a dataset
            2) To retrieve the chunked/pretokenized data from the pretokenization databases
            3) To perform an on_the_fly tokenization/chunking
        """
        self.db = db
        self.strategy_name = strategy_name
        self.mdat_pretok_path = pretok_path
        self.functions_path = functions_path
        self.on_the_fly_warning = False
        self.on_the_fly_mode = True
        self.initialized = False

        if strategy_dict is not None:
            self._create_from_dict(strategy_dict)
        else:
            self._load_configuration()

    @classmethod
    def build_manifest(
        cls,
        name: str,
        tokenizer: str = "",
        chunk_size: int = 512,
        splitter: str = "split_and_tokenize_by_nltk_sentences",
        language: str = "english",
        modality: str = "text",
        transform_fn: Optional[str] = None,
        *,
        tokenizer_args: Optional[Dict[str, Any]] = None,
        splitter_init: Optional[Dict[str, Any]] = None,
        splitter_arguments: Optional[Dict[str, Any]] = None,
        vocab_size: Optional[int] = None,
        bos_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        mask_token_id: Optional[int] = None,
        supports_batch: Optional[bool] = None,
    ) -> Dict[str, Any]:
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("Strategy name is required.")
        chunk_size = int(chunk_size)
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        clean_tf = str(transform_fn).strip() if transform_fn is not None else ""
        manifest: Dict[str, Any] = {
            "strategy_name": clean_name,
            "splitter_class": splitter,
            "chunk_size": chunk_size,
            "wants_from_db": ["data"],
            "wants_raw": True,
            "returns": ["tokens", "chunks"],
            "required_databases": ["tokens", "chunks"],
            "transform_fn": clean_tf or None,
        }
        if splitter == "chunk_continuous_tensors":
            manifest.update(
                tokenizer_type="continuous",
                tokenizer_name="",
                splitter_init=dict(splitter_init) if splitter_init is not None else {},
                modality=modality or "tensor",
            )
        else:
            tok = str(tokenizer or "").strip()
            tok = tok[5:] if tok.startswith("hf://") else tok
            if not tok:
                raise ValueError("Tokenizer is required for text pretokenization strategies.")
            manifest.update(
                tokenizer_type="huggingface",
                tokenizer_name=tok,
                splitter_init=dict(splitter_init) if splitter_init is not None else {"language": language or "english"},
                modality=modality or "text",
            )
        if tokenizer_args is not None:
            manifest["tokenizer_args"] = dict(tokenizer_args)
        if splitter_arguments is not None:
            manifest["splitter_arguments"] = splitter_arguments
        if supports_batch is not None:
            manifest["supports_batch"] = bool(supports_batch)
        for key, val in (
            ("vocab_size", vocab_size),
            ("bos_token_id", bos_token_id),
            ("eos_token_id", eos_token_id),
            ("mask_token_id", mask_token_id),
        ):
            if val is not None:
                manifest[key] = val
        return manifest

    @classmethod
    def from_dict(cls, db: 'DatabaseManager', pretok_path: str, functions_path: str,
                  strategy_name: str, strategy_dict: Optional[Dict[str, Any]] = None) -> 'PretokenizationStrategy':
        return cls(db, pretok_path, functions_path, strategy_name, strategy_dict=strategy_dict)
    def _create_from_dict(self, strategy_dict: Dict[str, Any]):
        self.manifest = strategy_dict
        """Create configuration from dictionary."""
        required_keys = ['strategy_name', 'tokenizer_type', 'tokenizer_name',
                         'splitter_class', 'splitter_init', 'modality',
                         'chunk_size', 'wants_from_db', 'returns', 'required_databases']
        self.initialized=False
        for k in required_keys:
            if k not in strategy_dict.keys():
                raise MissingStrategyKey(f"Missing required key: {k}")

        self.strategy_name = strategy_dict['strategy_name']
        self.tokenizer_type = strategy_dict['tokenizer_type']
        self.tokenizer_name = strategy_dict['tokenizer_name']
        self.bos_token_id = strategy_dict.get('bos_token_id')
        self.eos_token_id = strategy_dict.get('eos_token_id')
        self.mask_token_id = strategy_dict.get('mask_token_id')
        self.tokenizer_args = strategy_dict.get('tokenizer_args', {})
        self.splitter_class = strategy_dict['splitter_class']
        self.splitter_init = strategy_dict['splitter_init']
        self.splitter_arguments = strategy_dict.get('splitter_arguments')
        self.chunk_size = strategy_dict['chunk_size']
        self.modality = strategy_dict['modality']
        self.wants_from_db = strategy_dict['wants_from_db']
        self.wants_raw = strategy_dict.get('wants_raw', False)
        self.returns = strategy_dict['returns']
        self.supports_batch = strategy_dict.get('supports_batch', False)
        self.required_databases = strategy_dict['required_databases']
        self.transform_fn = strategy_dict.get('transform_fn') or None
        strategy_dict['transform_fn'] = self.transform_fn
        self._no_tokenizer = self.tokenizer_type in (None, "", "none", "continuous")

        def dict_or_tokenizer(param):
            """Load parameter from dict if present, otherwise from tokenizer after initialization."""
            if param in strategy_dict:  # Respect explicit None in config
                if strategy_dict[param] is None and not self._no_tokenizer:
                    print(f"Parameter {param} is set as None in the config. Check if this is intended.")
                setattr(self, param, strategy_dict[param])
            elif self._no_tokenizer:
                setattr(self, param, None)
                strategy_dict[param] = None
            else:
                print(f"You haven't specified {param} in the config. Trying to load from tokenizer...")
                self._initialize_components()
                val = self._tokenizer_parameter(param)
                if val is None:
                    raise MissingStrategyKey(
                        f"Strategy '{self.strategy_name}' needs {param}: set it in the strategy "
                        f"or use a tokenizer that declares it.")
                setattr(self, param, val)
                strategy_dict[param] = val


        # Load special tokens IDs Special tokens are not saved into the chunks (to easily allow chunks merging, but added on the fly)
        dict_or_tokenizer('bos_token_id')
        dict_or_tokenizer('eos_token_id')
        dict_or_tokenizer('mask_token_id')

        # Determine tokens datatype based on vocabulary size (or float dtype for continuous strategies)
        dict_or_tokenizer('vocab_size')
        if self.vocab_size is None:
            default_dtype = (self.splitter_init or {}).get('dtype', 'float32')
            self.tokens_datatype = strategy_dict.get('tokens_datatype') or default_dtype
        elif self.vocab_size <= 255:
            self.tokens_datatype = 'uint8'
        elif self.vocab_size <= 65535:
            self.tokens_datatype = 'uint16'
        else:
            self.tokens_datatype = 'uint32'
        strategy_dict['tokens_datatype'] = self.tokens_datatype

        # Determine chunks datatype based on chunk size
        if self.chunk_size <= 255:
            self.chunks_datatype = 'uint8'
        elif self.chunk_size <= 65535:
            self.chunks_datatype = 'uint16'
        else:
            self.chunks_datatype = 'uint32'
        strategy_dict['chunks_datatype'] = self.chunks_datatype

        self.manifest = strategy_dict

    def _tokenizer_parameter(self, name):
        """Read a tokenizer fact from either the Matformer wrapper config or the backend."""
        tokenizer = self.tokenizer
        config = getattr(tokenizer, "config", None)
        value = getattr(config, name, None) if config is not None else None
        if value is not None:
            return value
        backend = getattr(tokenizer, "tokenizer", None)
        if name == "vocab_size" and backend is not None:
            try:
                return len(backend)
            except TypeError:
                return getattr(backend, "vocab_size", None)
        return getattr(backend, name, None) if backend is not None else None

    def _load_configuration(self):
        """Load strategy configuration from JSON fields in DB."""
        manifest = self.db.get_strategy_row(self.strategy_name)
        if not manifest:
            raise StrategyNotFound(f"Strategy configuration not found: {self.strategy_name}")

        json_defaults = {
            'tokenizer_args': {},
            'splitter_init': {},
            'splitter_arguments': None,
            'modality': "text",
            'wants_from_db': [],
            'returns': [],
            'required_databases': []
        }

        for field, default in json_defaults.items():
            value = manifest.get(field)
            if value is None or not isinstance(value, str):
                manifest[field] = default
            else:
                try:
                    manifest[field] = json.loads(value)
                except json.JSONDecodeError:
                    manifest[field] = default

        self._create_from_dict(manifest)


    def _initialize_components(self):
        """Initialize tokenizer (if needed) and splitter components."""
        if self.initialized == False:
            from matformer.dataclasses.model_dataclasses import TokenizerConfig
            from matformer.matformer_registry import registry
            init_args = self.splitter_init.copy() if self.splitter_init else {}
            if self._no_tokenizer:
                self.tokenizer = None
                init_args['chunk_size'] = self.chunk_size
                init_args['tokenizer'] = None
            else:
                config = TokenizerConfig(
                    pretrained_name=self.tokenizer_name,
                    bos_token_id=self.bos_token_id,
                    eos_token_id=self.eos_token_id,
                    mask_token_id=self.mask_token_id,
                )
                extra = dict(self.tokenizer_args or {})
                extra.pop("tokenizer_type", None)
                extra.pop("tokenizer_name", None)
                extra.pop("tokenizer_args", None)
                preferred = extra.pop("preferred", None)
                constraints = extra.pop("constraints", None)
                if isinstance(constraints, str):
                    constraints = {constraints: True}
                elif constraints is None:
                    constraints = {}
                elif isinstance(constraints, (list, tuple)):
                    constraints = {name: True for name in constraints}
                else:
                    constraints = dict(constraints)
                constraints.update(self._splitter_constraints())
                self.tokenizer = registry.create(
                    "tokenizer", "huggingface", preferred=preferred,
                    constraints=constraints, config=config, **extra)

                for p in ('bos_token_id', 'eos_token_id', 'mask_token_id', 'vocab_size'):
                    if getattr(self, p, None) == -1:
                        try:
                            setattr(self, p, self._tokenizer_parameter(p))
                        except Exception:
                            print(f"Cannot find parameter {p} in the tokenizer. It stays to None")

                init_args['chunk_size'] = self.chunk_size - 2  # Leave room for BOS/EOS special tokens
                init_args['tokenizer'] = self.tokenizer

            custom_cls = self._load_custom_splitter()
            if custom_cls is not None:
                self.splitter = custom_cls(**init_args)
            else:
                self.splitter = registry.create("mdat_splitter", self.splitter_class, **init_args)
            self.initialized = True
            self.save()  # Persist resolved token/chunk dtypes

    def _load_custom_splitter(self):
        """Load a user-defined splitter class from `<container>/functions/*.py` if not registered."""
        from matformer.matformer_registry import registry
        category = registry.registry.get("mdat_splitter")
        if category is not None and self.splitter_class in category.variants:
            return None
        if not self.functions_path or not os.path.isdir(self.functions_path):
            return None
        for filename in sorted(os.listdir(self.functions_path)):
            if not filename.endswith(".py") or filename.startswith("__"):
                continue
            file_path = os.path.join(self.functions_path, filename)
            spec = importlib.util.spec_from_file_location(f"mdat_fn_{filename[:-3]}", file_path)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if hasattr(module, self.splitter_class):
                cls = getattr(module, self.splitter_class)
                if cls is not None:
                    return cls
        return None

    def _splitter_variant(self):
        """The registered variant for this strategy's splitter class."""
        from matformer.matformer_registry import registry
        category = registry.registry.get("mdat_splitter")
        variant = category.variants.get(self.splitter_class) if category is not None else None
        if variant is None:
            if self._load_custom_splitter() is not None:
                return None
            available = sorted(category.variants) if category is not None else []
            raise SplitterClassNotFound(
                f"Splitter '{self.splitter_class}' is not registered in the 'mdat_splitter' "
                f"category (and not found in {self.functions_path}). Available splitters: {available}")
        return variant

    def _splitter_constraints(self):
        """Constraints the splitter needs from the tokenizer (ex. offset mappings)."""
        variant = self._splitter_variant()
        if variant is None:
            return {}
        required = {}
        for implementation in variant.implementations.values():
            for name in implementation.metadata.get("requires_constraints", ()):
                required[name] = True
        return required

    def save(self):
        """Insert or update strategy configuration in the database."""
        if self.db is not None:
            manifest = self.manifest.copy()
            manifest['strategy_name'] = self.strategy_name

            for k, v in manifest.items():
                # serialize dicts, lists, and tuples
                if isinstance(v, (dict, list, tuple)):
                    manifest[k] = json.dumps(v)
                # bool to int
                elif isinstance(v, bool):
                    manifest[k] = int(v)

            existing = self.db.get_strategy_row(self.strategy_name)
            if existing:
                self.db.update_strategy_row(self.strategy_name, manifest)
            else:
                self.db._insert("pretok_strategy", manifest)
        # self.db is None only in multiprocessing workers: nothing to save

    def pretokenize_batch(self, batch):
        if not self.initialized:
            self._initialize_components()

        if self.supports_batch:
            # Use the splitter's batched implementation
            return self.splitter.batched(batch)
        else:
            # single-document pretokenization
            results = []
            for document in batch:
                results.append(self.pretokenize_document(document))
            return results

    def validate_split(self, texts: List[str]) -> List[Dict[str, Any]]:
        results = self.pretokenize_batch(texts)
        full_ids = [list(self.tokenizer.encode_tokens(t)) for t in texts]
        max_chunk = self.chunk_size - 2
        tok_cls = type(self.tokenizer).__name__
        rows: List[Dict[str, Any]] = []
        for sample, result, whole in zip(texts, results, full_ids):
            tokens, chunks = result["tokens"], result["chunks"]
            cursor, problems = 0, []
            for start, end in chunks:
                if start != cursor:
                    problems.append(f"gap at {cursor}")
                if not 0 < end - start <= max_chunk:
                    problems.append(f"size {end - start} at {start}")
                cursor = end
            if cursor != len(tokens):
                problems.append(f"cover {cursor}/{len(tokens)}")
            rows.append({
                "text": sample[:60],
                "tokenizer": tok_cls,
                "same_as_whole": tokens == whole,
                "tokens": len(tokens),
                "chunks": len(chunks),
                "max_chunk": max((end - start for start, end in chunks), default=0),
                "problems": "; ".join(problems),
            })
        return rows

    def pretokenize_document(self, document):
        """
        Pretokenize a single document using the configured splitter.
        This function can be called either from the extern, in order to perform a pretokenization
        and cache the values, or from the intern, in order to perform an on-the-fly tokenization
        """
        if not self.initialized:
            self._initialize_components()
        # Check if the data dict is compatible with what the splitter wants
        if not self.wants_raw:      
            for required_key in self.wants_from_db:
                if required_key not in document:
                    raise MissingDataKey(f"Required key '{required_key}' not found")
        
        # Call the splitter and return the data to be inserted into the db
        #Is it batched?
        split_result = self.splitter(document)
        
        # Validate that splitter returned expected outputs
        for expected_output in self.returns:
            if expected_output not in split_result:
                raise MissingSplitterOutput(f"Splitter did not return expected output: {expected_output}")
        
        return split_result

    def prepare_chunks_for_storage(self, chunks_tuples: List[tuple], max_tokens_per_chunk: Optional[int] = None, 
                                 tokens_length: Optional[int] = None, strict_checks: bool = False) -> bytes:
        """
        Convert chunk tuples to numpy array for storage.
        It converts the token to a numpy ndarray with the correct datatype and return raw bytes
        """
        if isinstance(chunks_tuples, list):
            # Pointers is a list of tuples ex: [(0,15), (15,36), (36,92)]
            # Transformed to a size array, ready to be stored in the pointers db:
            
            starts = np.array([c[0] for c in chunks_tuples])
            ends = np.array([c[1] for c in chunks_tuples])
            sizes = (ends - starts)
            if strict_checks:
                assert sizes.sum() == (tokens_length if tokens_length is not None else sizes.sum())
                max_size = sizes.max() if sizes.size > 0 else 0
                if max_tokens_per_chunk is not None:
                    assert max_size <= max_tokens_per_chunk
            
            chunks_dtype = get_datatype_for_numpy(self.chunks_datatype)
            return sizes.astype(chunks_dtype).tobytes(order='C')
        else:
            raise InvalidChunksFormat(f"The Splitter returned {type(chunks_tuples)} as chunks instead of a list")

    def prepare_tokens_for_storage(self, tokens: List[int]) -> bytes:
        """Convert tokens list to numpy array bytes for storage."""
        tokens_dtype = get_datatype_for_numpy(self.tokens_datatype)
        token_array = np.array(tokens, dtype=tokens_dtype)
        return token_array.tobytes(order='C')

    def prepare_extra_data_for_storage(self, obj: Any, db_name: Optional[str] = None) -> bytes:
        if db_name == 'features':
            return pack_tensor_bytes(obj, dtype=self._features_dtype())
        if db_name == 'token_modality_ids':
            return np.asarray(obj, dtype=np.uint16).tobytes(order='C')
        if db_name == 'token_labels':
            return np.asarray(obj, dtype=np.int32).tobytes(order='C')
        if isinstance(obj, bytes):
            return obj
        if isinstance(obj, np.ndarray):
            return pack_tensor_bytes(obj, dtype=str(obj.dtype))
        if isinstance(obj, str):
            return obj.encode('utf-8')
        return json_dumps_bytes(obj)

    def _features_dtype(self) -> str:
        args = self.splitter_arguments or {}
        init = self.splitter_init or {}
        return args.get('dtype') or init.get('dtype') or self.tokens_datatype or 'float32'

    def __call__(self, key: int, data_dict: Optional[Dict] = None, cache_dict: Optional[Dict] = None,
                 max_seq_len: Optional[int] = None, wanted_from_strategy: Optional[List] = None,
                 add_special_tokens: bool = True) -> Dict[str, Any]:
        wanted_from_strategy = wanted_from_strategy or []

        # Should we perform the pretokenization or use the cached values?
        if cache_dict is not None:
            return_dict = {}
            for db_name in self.returns:
                if db_name in wanted_from_strategy and db_name in cache_dict:
                    return_dict[db_name] = self._retrieve_from_storage(cache_dict[db_name][key], db_name)

            chunks_data = None
            need_chunking = any(w in wanted_from_strategy for w in ('chunked_tokens', 'chunked_features'))
            if need_chunking and 'chunks' in cache_dict:
                chunks_data = self._retrieve_from_storage(cache_dict['chunks'][key], 'chunks')

            if 'chunked_tokens' in wanted_from_strategy and 'tokens' in cache_dict and chunks_data is not None:
                splitter_args = self.splitter_arguments or {}
                if splitter_args.get('splitter_decides_chunking', False):
                    self._initialize_components()
                    wanted_dbs_for_chunking = splitter_args.get('wanted_dbs_for_chunking', ['tokens', 'chunks'])
                    data_from_dbs = {db: self._retrieve_from_storage(cache_dict[db][key], db) for db in wanted_dbs_for_chunking}
                    return_dict['chunked_tokens'] = self.splitter.chunk_tokens(data_from_dbs)
                else:
                    tokens_data = self._retrieve_from_storage(cache_dict['tokens'][key], 'tokens')
                    return_dict['chunked_tokens'] = self._chunk_tokens(tokens_data, chunks_data, add_special_tokens)

            if ('chunked_features' in wanted_from_strategy or (
                'chunked_tokens' in wanted_from_strategy and 'tokens' not in cache_dict
            )) and 'features' in cache_dict and chunks_data is not None:
                features_data = self._retrieve_from_storage(cache_dict['features'][key], 'features')
                chunked = [features_data[start:end] for start, end in chunks_data]
                if 'chunked_features' in wanted_from_strategy:
                    return_dict['chunked_features'] = chunked
                if 'chunked_tokens' in wanted_from_strategy and 'tokens' not in cache_dict:
                    return_dict['chunked_tokens'] = chunked

            if chunks_data is not None:
                if 'token_modality_ids' in cache_dict and (
                    'chunked_modality_ids' in wanted_from_strategy or need_chunking
                ):
                    mod_ids = self._retrieve_from_storage(cache_dict['token_modality_ids'][key], 'token_modality_ids')
                    return_dict['chunked_modality_ids'] = self._chunk_aligned(
                        mod_ids, chunks_data, add_special_tokens=add_special_tokens and 'tokens' in cache_dict,
                        pad_bos_with='edge', pad_eos_with='edge',
                    )
                if 'token_labels' in cache_dict and (
                    'chunked_labels' in wanted_from_strategy or need_chunking
                ):
                    tok_labels = self._retrieve_from_storage(cache_dict['token_labels'][key], 'token_labels')
                    return_dict['chunked_labels'] = self._chunk_aligned(
                        tok_labels, chunks_data, add_special_tokens=add_special_tokens and 'tokens' in cache_dict,
                        pad_bos_with=IGNORE_INDEX, pad_eos_with=IGNORE_INDEX,
                    )
            return return_dict
        else:
            cached = self.pretokenize_document(data_dict)
            if wanted_from_strategy:
                return_dict = {}
                for db_name in wanted_from_strategy:
                    if db_name in cached:
                        return_dict[db_name] = cached[db_name]
                    elif db_name == 'chunked_tokens' and 'tokens' in cached and 'chunks' in cached:
                        return_dict['chunked_tokens'] = self._chunk_tokens(cached['tokens'], cached['chunks'], add_special_tokens)
                    elif db_name == 'chunked_features' and 'features' in cached and 'chunks' in cached:
                        return_dict['chunked_features'] = [cached['features'][s:e] for s, e in cached['chunks']]
                return return_dict
            return cached

    def _retrieve_from_storage(self, stored_bytes: bytes, db_name: str):
        """Retrieve and decode data from storage based on database type."""
        if db_name == 'tokens':
            tokens_dtype = get_datatype_for_numpy(self.tokens_datatype)
            return np.frombuffer(stored_bytes, dtype=tokens_dtype).tolist()
        if db_name == 'chunks':
            chunks_dtype = get_datatype_for_numpy(self.chunks_datatype)
            chunk_sizes = np.frombuffer(stored_bytes, dtype=chunks_dtype)
            chunks = []
            start = 0
            for size in chunk_sizes:
                size = int(size)
                chunks.append((start, start + size))
                start += size
            return chunks
        if db_name == 'features':
            return unpack_tensor_bytes(stored_bytes, dtype=self._features_dtype())
        if db_name == 'token_modality_ids':
            return np.frombuffer(stored_bytes, dtype=np.uint16).tolist()
        if db_name == 'token_labels':
            return np.frombuffer(stored_bytes, dtype=np.int32).tolist()
        try:
            return stored_bytes.decode('utf-8')
        except UnicodeDecodeError:
            return json_loads(stored_bytes)

    def _chunk_tokens(self, tokens: List[int], chunks: List[tuple], add_special_tokens: bool = True) -> List[List[int]]:
        bos = [self.bos_token_id] if add_special_tokens and self.bos_token_id is not None else []
        eos = [self.eos_token_id] if add_special_tokens and self.eos_token_id is not None else []
        return [bos + tokens[start:end] + eos for start, end in chunks]

    def _chunk_aligned(self, seq: List[int], chunks: List[tuple], add_special_tokens: bool = True,
                       pad_bos_with: Any = IGNORE_INDEX, pad_eos_with: Any = IGNORE_INDEX) -> List[List[int]]:
        has_bos = add_special_tokens and self.bos_token_id is not None
        has_eos = add_special_tokens and self.eos_token_id is not None
        out = []
        for start, end in chunks:
            seg = list(seq[start:end])
            if has_bos:
                bos_val = (seg[0] if seg else 0) if pad_bos_with == 'edge' else pad_bos_with
                seg = [bos_val] + seg
            if has_eos:
                eos_val = (seg[-1] if seg else 0) if pad_eos_with == 'edge' else pad_eos_with
                seg = seg + [eos_val]
            out.append(seg)
        return out

class PretokenizationWorker:
    """Turns a sub-batch of (key, document) pairs into storage-ready bytes and local stats.

    One instance per process: the tokenizer and splitter are built once at worker startup
    instead of once per sub-batch.
    """

    def __init__(self, strategy: PretokenizationStrategy, chunking_strict_checks: bool,
                 max_multiplier: int):
        self.strategy = strategy
        self.chunking_strict_checks = chunking_strict_checks
        self.max_multiplier = int(max_multiplier)
        self.returns = tuple(strategy.returns)
        self.chunk_size = strategy.chunk_size

    def process(self, sub_batch):
        strategy = self.strategy
        if not strategy.initialized:
            strategy._initialize_components()
        db_data = {db_name: [] for db_name in self.returns}
        stats = {
            'total_tokens': 0,
            'max_tokens_per_doc': 0,
            'total_chunks': 0,
            'max_chunks_per_doc': 0,
            'processed_docs': 0,
            'precomputed_lengths': [0] * (self.max_multiplier + 1),
        }
        keys = [key for key, _ in sub_batch]
        docs = [doc for _, doc in sub_batch]
        split_results = strategy.pretokenize_batch(docs)

        for key, split_result in zip(keys, split_results):
            stats['processed_docs'] += 1
            for db_name in self.returns:
                if db_name not in split_result:
                    continue
                if db_name == 'tokens':
                    token_bytes = strategy.prepare_tokens_for_storage(split_result['tokens'])
                    token_count = len(split_result['tokens'])
                    stats['total_tokens'] += token_count
                    stats['max_tokens_per_doc'] = max(stats['max_tokens_per_doc'], token_count)
                    db_data[db_name].append((key, token_bytes))
                elif db_name == 'chunks':
                    seq_len = None
                    if self.chunking_strict_checks:
                        seq_obj = split_result.get('tokens')
                        if seq_obj is None:
                            seq_obj = split_result.get('features', [])
                        seq_len = len(seq_obj)
                    chunk_bytes = strategy.prepare_chunks_for_storage(
                        split_result['chunks'],
                        max_tokens_per_chunk=self.chunk_size,
                        tokens_length=seq_len,
                        strict_checks=self.chunking_strict_checks,
                    )
                    chunk_count = len(split_result['chunks'])
                    stats['total_chunks'] += chunk_count
                    stats['max_chunks_per_doc'] = max(stats['max_chunks_per_doc'], chunk_count)
                    for multiplier in range(1, self.max_multiplier + 1):
                        stats['precomputed_lengths'][multiplier] += math.ceil(chunk_count / multiplier)
                    db_data[db_name].append((key, chunk_bytes))
                else:
                    if db_name == 'features' and 'tokens' not in split_result:
                        frame_count = len(split_result['features'])
                        stats['total_tokens'] += frame_count
                        stats['max_tokens_per_doc'] = max(stats['max_tokens_per_doc'], frame_count)
                    obj_bytes = strategy.prepare_extra_data_for_storage(split_result[db_name], db_name=db_name)
                    db_data[db_name].append((key, obj_bytes))
        return db_data, stats


WORKER = None


def init_pretokenization_worker(strategy_manifest, pretoken_path, functions_path, strategy_name,
                                chunking_strict_checks, max_multiplier):
    """Pool initializer: build the strategy once per worker process."""
    global WORKER
    os.environ["MATFORMER_SERVER"] = "0"
    strategy = PretokenizationStrategy.from_dict(
        db=None, strategy_name=strategy_name, pretok_path=pretoken_path,
        functions_path=functions_path, strategy_dict=strategy_manifest)
    strategy._initialize_components()
    WORKER = PretokenizationWorker(strategy, chunking_strict_checks, max_multiplier)


def process_documents_batch(sub_batch):
    """Pool task: process one sub-batch with the worker built by the initializer."""
    if WORKER is None:
        raise RuntimeError("pretokenization worker is not initialized")
    return WORKER.process(sub_batch)
