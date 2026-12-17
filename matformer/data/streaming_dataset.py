import math
from collections import Counter
from typing import Any, Dict, Iterator, List, Optional, Tuple
from warnings import warn
from torch.utils.data import IterableDataset
from matformer.matformer_tokenizers import MatformerTokenizer
from matformer.matformer_registry import registry
from matformer.dataclasses.data_dataclasses import DataConfig, IGNORE_INDEX
from matformer.utils import env_variables as env


DEFAULT_MISSING_LABEL_VALUES = frozenset({"", "null", "none", "nan", "n/a", "na", "nil"})


class LabelResolver:
    def __init__(self, config: DataConfig) -> None:
        self.config = config
        self.label2id: Optional[Dict[str, int]] = None
        self.id2label: Dict[int, str] = {}
        self.resolved: bool = False
        self.full_scan_done: bool = False
        self.scan_world_size: Optional[int] = None
        self.scan_valid_by_index: Optional[List[int]] = None
        self.scan_total_rows: int = 0
        self.scan_missing_rows: int = 0
        self.label_counts: Optional[Counter] = None
        self.skipped_missing: int = 0

    @property
    def classification_labels(self) -> bool:
        return bool(self.config.label_column) and self.config.task in (
            "sentence-level", "token-level", "regression"
        )

    def missing_values_set(self) -> frozenset:
        extra = getattr(self.config, "missing_label_values", None) or []
        return DEFAULT_MISSING_LABEL_VALUES.union(str(v).strip().lower() for v in extra)

    def is_missing(self, value: Any) -> bool:
        if value is None:
            return True
        if isinstance(value, float) and math.isnan(value):
            return True
        if isinstance(value, str):
            return value.strip().lower() in self.missing_values_set()
        if isinstance(value, (list, tuple)):
            return len(value) == 0
        return False

    @staticmethod
    def label_key(value: Any) -> str:
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, bool):
            return str(int(value))
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)

    def normalize_label2id(self, mapping: Dict[Any, int]) -> Dict[str, int]:
        normalized = {self.label_key(k): int(v) for k, v in mapping.items()}
        if len(normalized) != len(mapping):
            print(f"WARNING: 'label2id' for column '{self.config.label_column}' has keys that "
                  f"collapse onto each other once stringified: {mapping}. Using {normalized}.")
        return normalized

    def scan_requested(self) -> bool:
        scan = getattr(self.config, "scan_labels", None)
        if scan is True:
            return True
        if scan is False:
            return False
        return bool(getattr(self.config, "precompute_len", False))

    def row_labels(self, raw_label: Any) -> List[Any]:
        if self.config.task == "token-level":
            return [v for v in raw_label if not self.is_missing(v)] if isinstance(raw_label, (list, tuple)) else []
        return [] if self.is_missing(raw_label) else [raw_label]

    def resolve(self, row_iter_factory=None, world_size: int = 1) -> None:
        cfg = self.config
        if self.resolved or not cfg.label_column:
            return
        if not cfg.label2id:
            cfg.label2id = getattr(getattr(cfg, "model", None), "label2id", None) or cfg.label2id
        if cfg.task == "lm":
            if cfg.label2id:
                self.label2id = self.normalize_label2id(cfg.label2id)
                self.id2label = {v: k for k, v in self.label2id.items()}
            self.resolved = True
            return
        if cfg.label2id:
            self.label2id = self.normalize_label2id(cfg.label2id)
            self.id2label = {v: k for k, v in self.label2id.items()}
            self.resolved = True
            if self.scan_requested() and row_iter_factory is not None:
                self.full_scan(row_iter_factory, world_size=world_size)
            return
        if cfg.task == "regression":
            self.resolved = True
            if self.scan_requested() and row_iter_factory is not None:
                self.full_scan(row_iter_factory, world_size=world_size)
            return
        if row_iter_factory is None:
            raise ValueError(
                f"Cannot infer label2id for column '{cfg.label_column}' without a row scanner; "
                f"provide label2id in config or pass a row iterator."
            )
        self.full_scan(row_iter_factory, world_size=world_size)
        self.resolved = True

    def full_scan(self, row_iter_factory, world_size: int = 1) -> None:
        cfg = self.config
        if self.full_scan_done and self.scan_world_size == world_size:
            return
        forced = getattr(cfg, "scan_labels", None) is False or (
            getattr(cfg, "scan_labels", None) is None and not getattr(cfg, "precompute_len", False)
        )
        if forced:
            print("*" * 88)
            print(f"WARNING: a FULL SCAN of '{cfg.data_root}' is required to resolve the labels in "
                  f"column '{cfg.label_column}'. This can be slow on huge datasets.")
            if not cfg.label2id:
                print("         The label set was not provided: it is being inferred from the data. "
                      "Set 'label2id' in the data section to skip this pass.")
            elif not getattr(cfg, "precompute_len", False):
                print("         Set 'scan_labels: false' to keep the exact-length/label statistics off.")
            print("*" * 88)
        self.label2id = self.normalize_label2id(cfg.label2id) if cfg.label2id else None
        counts: Counter = Counter()
        unseen: set = set()
        missing = 0
        total = 0
        valid_by_index = [0] * max(int(world_size), 1)
        for global_idx, raw_label in row_iter_factory():
            total += 1
            values = self.row_labels(raw_label)
            if not values:
                missing += 1
                continue
            for value in values:
                key = self.label_key(value)
                counts[key] += 1
                if cfg.task != "regression" and self.label2id is not None and key not in self.label2id:
                    unseen.add(key)
            valid_by_index[global_idx % len(valid_by_index)] += 1

        if unseen:
            raise ValueError(
                f"Labels in column '{cfg.label_column}' of '{cfg.data_root}' are not defined in "
                f"label2id: {sorted(unseen)}.\nlabel2id keys: {sorted(self.label2id)}"
            )

        if cfg.task != "regression" and self.label2id is None:
            keys = sorted(counts)
            try:
                numeric = {k: int(k) for k in keys}
            except ValueError:
                self.label2id = {k: i for i, k in enumerate(keys)}
            else:
                self.label2id = numeric
            self.id2label = {v: k for k, v in self.label2id.items()}
            cfg.label2id = dict(self.label2id)
            cfg.id2label = dict(self.id2label)
            print(f"Inferred label mapping for column '{cfg.label_column}': {self.label2id}")
            if cfg.head_samples is not None or getattr(cfg, "partition_end", None) is not None:
                print(f"WARNING: '{cfg.label_column}' classes were inferred on a PARTIAL "
                      f"dataset (head_samples={cfg.head_samples}, partition_end={cfg.partition_end}): "
                      f"classes living outside this window are missing from label2id/num_labels.")

        self.label_counts = counts
        self.scan_total_rows = total
        self.scan_missing_rows = missing
        self.scan_valid_by_index = valid_by_index
        self.scan_world_size = world_size
        self.full_scan_done = True
        self.resolved = True
        if missing:
            print(f"Skipped {missing} labels for missing values in column '{cfg.label_column}' "
                  f"({total} rows scanned, {total - missing} usable).")

    def map_label(self, label: Any, row_iter_factory=None, world_size: int = 1) -> Optional[Any]:
        cfg = self.config
        if self.is_missing(label):
            if self.classification_labels:
                self.skipped_missing += 1
            return None
        self.resolve(row_iter_factory=row_iter_factory, world_size=world_size)
        if cfg.task == "regression":
            try:
                return float(label)
            except (TypeError, ValueError):
                self.skipped_missing += 1
                return None
        key = self.label_key(label)
        if self.label2id is None:
            try:
                return int(key)
            except ValueError:
                return label
        if key in self.label2id:
            return self.label2id[key]
        raise KeyError(
            f"Label '{key}' found in column '{cfg.label_column}' is not part of label2id "
            f"(known: {sorted(self.label2id)}). Fix 'label2id', or let the dataset infer it by "
            f"removing it / setting 'scan_labels: true'."
        )

    def map_token_labels(self, tags: List[Any], row_iter_factory=None, world_size: int = 1) -> List[int]:
        self.resolve(row_iter_factory=row_iter_factory, world_size=world_size)
        return [
            IGNORE_INDEX if self.is_missing(tag) else int(self.map_label(tag, row_iter_factory, world_size))
            for tag in tags
        ]

    def get_label_maps(self, row_iter_factory=None, world_size: int = 1) -> Tuple[Optional[Dict[str, int]], Optional[Dict[int, str]]]:
        self.resolve(row_iter_factory=row_iter_factory, world_size=world_size)
        if self.label2id is None:
            return None, None
        return dict(self.label2id), dict(self.id2label)

    def get_label_info(self, row_iter_factory=None, world_size: int = 1) -> Tuple[List[str], int]:
        self.resolve(row_iter_factory=row_iter_factory, world_size=world_size)
        if self.label2id is None:
            raise ValueError(f"No label mapping available for column '{self.config.label_column}'.")
        id2label = {v: k for k, v in self.label2id.items()}
        return [id2label[i] for i in range(len(id2label))], len(id2label)

    def get_num_labels(self, row_iter_factory=None, world_size: int = 1) -> int:
        if self.config.label2id is not None and self.label2id is None:
            return len(self.config.label2id)
        return self.get_label_info(row_iter_factory=row_iter_factory, world_size=world_size)[1]

    def get_label_distribution(self, row_iter_factory=None, world_size: int = 1) -> Dict[int, int]:
        if not self.full_scan_done:
            if row_iter_factory is None:
                raise ValueError("Cannot get label distribution without a row scanner.")
            self.full_scan(row_iter_factory, world_size=world_size)
        if self.label_counts is None or self.label2id is None:
            raise ValueError(
                "Cannot get label distribution: no label column configured, or labels not resolved."
            )
        distribution: Dict[int, int] = {i: 0 for i in self.label2id.values()}
        for key, count in self.label_counts.items():
            if key in self.label2id:
                distribution[self.label2id[key]] += count
        return distribution

    def get_class_weights(self, strategy: str = "inverse_frequency", normalize: bool = True,
                          row_iter_factory=None, world_size: int = 1) -> List[float]:
        distribution = self.get_label_distribution(row_iter_factory=row_iter_factory, world_size=world_size)
        if strategy == "inverse_frequency":
            weights = [1.0 / max(distribution[i], 1) for i in sorted(distribution)]
        elif strategy == "sqrt_inverse_frequency":
            weights = [1.0 / (max(distribution[i], 1) ** 0.5) for i in sorted(distribution)]
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        if normalize:
            total = sum(weights)
            weights = [w * len(weights) / total for w in weights]
        return weights


class StreamingIterableDataset(IterableDataset):
    def __init__(
        self,
        config: DataConfig,
        tokenizer: Optional[MatformerTokenizer] = None,
        rank: int = 0,
        world_size: int = 1,
        skip_global: int = 0,
    ) -> None:
        super().__init__()
        self.data_config = config
        if getattr(self.data_config, "metadata_columns", None):
            self.data_config.keep_metadata = True
        self.tokenizer = tokenizer
        self.rank = rank
        self.world_size = world_size
        self._skip_global = max(skip_global, self._partition_start())
        self._global_idx: int = self._skip_global
        self._pending_indices: List[int] = []
        self._resumed_watermark: Optional[int] = None
        self._total_end: Optional[int] = None
        if tokenizer is None and getattr(self.data_config, "tokenizer", None) is not None:
            if getattr(self.data_config, "task", None) == "token-level":
                with registry.scoped_constraints(["has_word_mapping"]):
                    self.tokenizer = self.data_config.tokenizer.instantiate()
            else:
                self.tokenizer = self.data_config.tokenizer.instantiate()
        elif self.tokenizer is not None and getattr(self.data_config, "task", None) == "token-level":
            from matformer.matformer_tokenizers import ensure_word_mapping_tokenizer
            self.tokenizer = ensure_word_mapping_tokenizer(self.tokenizer)

        self._length: Optional[int] = None
        self.label_resolver = LabelResolver(config)
        self._truncated_count: int = 0
        self._tokenizing_notice_printed: bool = False

    @property
    def _label2id(self):
        return self.label_resolver.label2id

    @property
    def _classification_labels(self) -> bool:
        return self.label_resolver.classification_labels

    def _partition_start(self) -> int:
        start = getattr(self.data_config, "partition_start", None)
        return 0 if start is None else start

    def _partition_end(self) -> Optional[int]:
        end = getattr(self.data_config, "partition_end", None)
        head = self.data_config.head_samples
        if head is not None:
            head_end = self._partition_start() + head
            end = head_end if end is None else min(end, head_end)
        return end

    def _count_below(self, x: int) -> int:
        return max(0, (x - self.rank + self.world_size - 1) // self.world_size)

    def _raw_iterator(self, start: int = 0) -> Iterator[Dict[str, Any]]:
        raise NotImplementedError

    def _label_scan_iter(self):
        cfg = self.data_config
        start_idx = self._partition_start()
        end_idx = self._partition_end()
        for global_idx, raw_item in enumerate(self._raw_iterator(start=start_idx), start=start_idx):
            if end_idx is not None and global_idx >= end_idx:
                break
            yield global_idx, (raw_item.get(cfg.label_column) if isinstance(raw_item, dict) else None)

    def _is_missing_label(self, value: Any) -> bool:
        return self.label_resolver.is_missing(value)

    def _resolve_labels(self) -> None:
        self.label_resolver.resolve(self._label_scan_iter, world_size=self.world_size)

    def _full_label_scan(self) -> None:
        self.label_resolver.full_scan(self._label_scan_iter, world_size=self.world_size)

    def _resolved_label_length(self) -> Optional[int]:
        if not self._classification_labels:
            return None
        self._resolve_labels()
        if self.label_resolver.full_scan_done:
            if self.label_resolver.scan_world_size != self.world_size:
                self._full_label_scan()
            return self.label_resolver.scan_valid_by_index[self.rank]
        return None

    def _map_label(self, label: Any) -> Optional[Any]:
        return self.label_resolver.map_label(label, self._label_scan_iter, world_size=self.world_size)

    def _map_token_labels(self, tags: List[Any]) -> List[int]:
        return self.label_resolver.map_token_labels(tags, self._label_scan_iter, world_size=self.world_size)

    def get_label_maps(self) -> Tuple[Optional[Dict[str, int]], Optional[Dict[int, str]]]:
        return self.label_resolver.get_label_maps(self._label_scan_iter, world_size=self.world_size)

    def get_label_info(self) -> Tuple[List[str], int]:
        return self.label_resolver.get_label_info(self._label_scan_iter, world_size=self.world_size)

    def get_num_labels(self) -> int:
        return self.label_resolver.get_num_labels(self._label_scan_iter, world_size=self.world_size)

    def get_label_distribution(self) -> Dict[int, int]:
        return self.label_resolver.get_label_distribution(self._label_scan_iter, world_size=self.world_size)

    def get_class_weights(self, strategy: str = "inverse_frequency", normalize: bool = True) -> List[float]:
        return self.label_resolver.get_class_weights(
            strategy=strategy, normalize=normalize,
            row_iter_factory=self._label_scan_iter, world_size=self.world_size,
        )

    def sample(self, n: int = 5, start: int = 0) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        if n <= 0:
            return out
        end_idx = self._partition_end()
        for global_idx, row in enumerate(self._raw_iterator(start=start), start=start):
            if end_idx is not None and global_idx >= end_idx:
                break
            out.append(row)
            if len(out) >= n:
                break
        return out

    def preview(self, n: int = 5, start: int = 0, printer=print) -> List[Dict[str, Any]]:
        rows = self.sample(n=n, start=start)
        for i, row in enumerate(rows, start=start):
            printer(f"[{i}] {row}")
        return rows

    def inspect_schema(self, max_scan: int = env.DATA_SCHEMA_SCAN_LIMIT) -> Dict[str, Any]:
        cap = max(int(max_scan or env.DATA_SCHEMA_SCAN_LIMIT), 1)
        cfg = self.data_config
        text_column = cfg.text_column or "text"
        detected_label = cfg.label_column or ""
        col_types: Dict[str, str] = {}
        scanned, capped, text_lens = 0, False, []
        label_counts: Counter = Counter()

        for rec in self._raw_iterator(start=0):
            if scanned >= cap:
                capped = True
                break
            scanned += 1
            if not isinstance(rec, dict):
                continue
            for k, v in rec.items():
                if k not in col_types and v is not None:
                    col_types[k] = type(v).__name__
            if text_column and rec.get(text_column) is not None:
                val = rec[text_column]
                text_lens.append(len(val) if isinstance(val, (str, list)) else len(str(val)))
            if not detected_label:
                detected_label = next((c for c in ("label", "labels", "tags", "ner_tags") if c in rec), "")
            if detected_label and detected_label in rec:
                lv = rec[detected_label]
                for item in (lv if isinstance(lv, list) else [lv]):
                    if item not in (None, ""):
                        label_counts[str(item)] += 1

        text_stats = (
            {"min": min(text_lens), "mean": sum(text_lens) / len(text_lens), "max": max(text_lens)}
            if text_lens else None
        )
        return {
            "source": getattr(cfg, "data_root", ""),
            "format": getattr(cfg, "file_format", None),
            "split": getattr(cfg, "split", None),
            "rows": scanned,
            "capped": capped,
            "max_scan": cap,
            "columns": col_types,
            "text_column": text_column,
            "text_lengths": text_stats,
            "label_column": detected_label or None,
            "label_counts": dict(label_counts.most_common()),
        }

    def compute_length(self) -> Optional[int]:
        end = self._partition_end()
        if end is None:
            return None
        self._total_end = end
        label_len = self._resolved_label_length()
        if label_len is not None:
            return label_len
        start = min(self._partition_start(), end)
        return self._count_below(end) - self._count_below(start)

    def remaining_length(self) -> Optional[int]:
        end = self._total_end if self._total_end is not None else self._partition_end()
        if end is None:
            return None
        watermark = self._resumed_watermark if self._resumed_watermark is not None else self._skip_global
        watermark = min(max(watermark, self._partition_start()), end)
        return len(self._pending_indices) + max(0, self._count_below(end) - self._count_below(watermark))

    def __len__(self) -> int:
        if self._length is None:
            self._length = self.compute_length()
        if self._length is None:
            raise TypeError(f"{type(self).__name__} has no known length (unbounded stream).")
        return self._length

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        self._resolve_labels()
        watermark = self._resumed_watermark if self._resumed_watermark is not None else self._skip_global
        pending_set = set(self._pending_indices)
        start_idx = min(self._pending_indices[0], watermark) if self._pending_indices else watermark
        global_idx: int = start_idx
        raw_iter = self._raw_iterator(start=start_idx)

        end_idx = self._partition_end()
        if getattr(self.data_config, "tokenize", False) and self.rank == 0 and not self._tokenizing_notice_printed:
            print(f"{type(self).__name__} is tokenizing the data...", flush=True)
            self._tokenizing_notice_printed = True

        for raw_item in raw_iter:
            if end_idx is not None and global_idx >= end_idx:
                break

            mine = (global_idx in pending_set) if global_idx < watermark else (global_idx % self.world_size == self.rank)
            if mine:
                item = self._process_item(raw_item)
                if global_idx < watermark:
                    pending_set.discard(global_idx)
                    self._pending_indices = sorted(pending_set)
                else:
                    self._global_idx = global_idx + 1
                if item is not None:
                    yield item

            global_idx += 1

        self._skip_global = self._partition_start()
        self._global_idx = self._skip_global
        self._pending_indices = []
        self._resumed_watermark = None

        if self.label_resolver.skipped_missing and not self.label_resolver.full_scan_done:
            print(f"Skipped {self.label_resolver.skipped_missing} labels for missing values in column "
                  f"'{self.data_config.label_column}' while iterating.")
        if self._truncated_count:
            src = self.data_config.data_root or type(self).__name__
            print(f"WARNING: truncated {self._truncated_count} sequence(s) exceeding "
                  f"max_seq_len={self.data_config.max_seq_len} in '{src}'.")

    def get_state_dict(self) -> Dict[str, Any]:
        return {
            "global_idx": self._global_idx,
            "saved_world_size": self.world_size,
            "saved_rank": self.rank,
            "pending_indices": list(self._pending_indices),
            "watermark": self._resumed_watermark,
        }

    def restore_state_dict(self, state_dict: Dict[str, Any]) -> None:
        if not state_dict:
            return
        if "per_rank" in state_dict:
            self.restore_distributed_state_dict(state_dict["per_rank"])
            return
        saved_world = int(state_dict.get("saved_world_size") or 1)
        if saved_world != self.world_size:
            self.restore_distributed_state_dict([state_dict])
            return
        p_start = self._partition_start()
        self._skip_global = max(int(state_dict.get("global_idx", p_start)), p_start)
        self._global_idx = self._skip_global
        self._pending_indices = sorted(int(i) for i in (state_dict.get("pending_indices") or []) if int(i) >= p_start)
        wm = state_dict.get("watermark")
        self._resumed_watermark = None if wm is None else max(int(wm), p_start)

    def restore_distributed_state_dict(self, per_rank: List[Dict[str, Any]]) -> None:
        if not per_rank:
            return
        saved_world = int(per_rank[0].get("saved_world_size") or len(per_rank))
        if saved_world == self.world_size and len(per_rank) == self.world_size:
            self.restore_state_dict(per_rank[self.rank])
            return
        p_start = self._partition_start()
        rank_idx: Dict[int, int] = {}
        unseen_set = set()
        for i, st in enumerate(per_rank):
            r = int(st.get("saved_rank", i))
            rank_idx[r] = max(int(st.get("global_idx", p_start)), p_start)
            for idx in (st.get("pending_indices") or []):
                if int(idx) >= p_start:
                    unseen_set.add(int(idx))
        for r in range(saved_world):
            rank_idx.setdefault(r, p_start)
        watermark = max(rank_idx.values(), default=p_start)
        for d in range(p_start, watermark):
            if d >= rank_idx[d % saved_world]:
                unseen_set.add(d)
        all_unseen = sorted(unseen_set)
        self._pending_indices = [d for i, d in enumerate(all_unseen) if i % self.world_size == self.rank]
        self._resumed_watermark = watermark
        self._skip_global = watermark
        self._global_idx = watermark

    def _tokenize_and_align(self, words: List[str], labels: Optional[List[int]]) -> Tuple[List[int], List[int]]:
        encoding = self.tokenizer.encode(
            words,
            add_bos=self.data_config.add_bos,
            add_eos=self.data_config.add_eos,
            is_split_into_words=True,
            return_word_ids=True,
        )
        input_ids = encoding["input_ids"][0]
        word_ids = encoding["word_ids"][0]
        if labels is not None and len(labels) != len(words):
            raise ValueError(
                f"Row of '{self.data_config.data_root}': {len(labels)} values in "
                f"'{self.data_config.label_column}' for {len(words)} words in "
                f"'{self.data_config.text_column}' ({words})."
            )

        aligned: List[int] = []
        previous_word: Optional[int] = None
        for word_idx in word_ids:
            if word_idx is None or word_idx == previous_word or labels is None:
                aligned.append(IGNORE_INDEX)
            else:
                aligned.append(labels[word_idx])
            previous_word = word_idx
        return input_ids, aligned

    def _chat_template(self):
        if not getattr(self.data_config, "use_chat_template", False):
            return None
        template = getattr(self.tokenizer, "chat_template", None)
        if template is None:
            raise ValueError(
                f"use_chat_template is on, but the model of '{self.data_config.data_root}' has no "
                f"chat template: load a chat checkpoint, or point tokenizer.chat_template at one."
            )
        return template

    def _row_role(self, raw_role: Any) -> str:
        if raw_role is None or (isinstance(raw_role, str) and not raw_role.strip()):
            if env.template_role_warning:
                print(f"WARNING: missing role in '{self.data_config.data_root}', defaulting to 'user'.")
            return "user"
        return str(raw_role)

    def _row_messages(self, item: Dict[str, Any]) -> List[dict]:
        cfg = self.data_config
        messages: List[dict] = []
        if cfg.chat_column:
            turns = item.get(cfg.chat_column)
            if not isinstance(turns, (list, tuple)):
                raise ValueError(
                    f"'{cfg.chat_column}' must hold a list of {{role, content}} dicts, got "
                    f"{type(turns).__name__} in '{cfg.data_root}'."
                )
            for turn in turns:
                messages.append({"role": self._row_role(turn.get("role")),
                                 "content": turn.get("content", "")})
        else:
            text = item.get(cfg.text_column, "")
            if cfg.prompt_prefix:
                text = f"{cfg.prompt_prefix}{text}"
            role = self._row_role(item.get(cfg.role_column)) if cfg.role_column else "user"
            messages.append({"role": role, "content": text})
        if cfg.system_prompt:
            messages.insert(0, {"role": "system", "content": cfg.system_prompt})
        return messages

    def _encode_chat(self, item: Dict[str, Any], template) -> List[int]:
        cfg = self.data_config
        messages = self._row_messages(item)
        tokenize = self.tokenizer.encode_tokens
        kwargs = dict(add_generation_prompt=cfg.add_generation_prompt,
                      continue_final_message=cfg.continue_final_message,
                      options=cfg.chat_options or None)
        render = template.encode_whole if cfg.store_template_in_input_ids else template.encode
        return list(render(messages, tokenize, **kwargs))

    def _process_item(self, raw_item: Dict[str, Any], truncate: bool = True) -> Optional[Dict[str, Any]]:
        item: Dict[str, Any] = dict(raw_item)
        cfg = self.data_config
        label = item.get(cfg.label_column) if cfg.label_column else None

        if cfg.task == "token-level":
            if self._is_missing_label(label):
                if self._classification_labels:
                    self.label_resolver.skipped_missing += 1
                    return None
                label = None
            else:
                label = self._map_token_labels(label)
            if cfg.tokenize:
                assert self.tokenizer is not None, "A tokenizer must be provided when tokenize=True."
                input_ids, label = self._tokenize_and_align(item[cfg.text_column], label)
            else:
                input_ids = item.get(cfg.input_ids_column)
        else:
            if cfg.label_column:
                label = self._map_label(label)
                if label is None and self._classification_labels:
                    return None
            if cfg.tokenize:
                assert self.tokenizer is not None, "A tokenizer must be provided when tokenize=True."
                template = self._chat_template()
                if template is not None:
                    item[cfg.input_ids_column] = self._encode_chat(item, template)
                else:
                    text = item[cfg.text_column]
                    if cfg.prompt_prefix:
                        text = f"{cfg.prompt_prefix}{text}"
                    tok_out = self.tokenizer.encode(text, add_eos=cfg.add_eos, add_bos=cfg.add_bos)
                    item[cfg.input_ids_column] = tok_out["input_ids"][0]
            input_ids = item.get(cfg.input_ids_column)

        if input_ids is None:
            return None

        max_len = getattr(cfg, "max_seq_len", None) if truncate else None
        if max_len is not None and len(input_ids) > max_len:
            self._truncated_count += 1
            if self._truncated_count == 1:
                src = cfg.data_root or type(self).__name__
                warn(
                    f"{type(self).__name__} ('{src}'): sequence of {len(input_ids)} tokens "
                    f"exceeds max_seq_len={max_len} and is being truncated.",
                    UserWarning,
                    stacklevel=2,
                )
            input_ids = input_ids[:max_len]
            if cfg.task == "token-level" and label is not None:
                label = label[:max_len]

        result: Dict[str, Any] = {"object": input_ids, "worker_has_finished": False}
        if label is not None:
            result["labels"] = label

        if cfg.keep_metadata or getattr(cfg, "metadata_columns", None):
            if getattr(cfg, "metadata_columns", None):
                metadata = cfg.filter_metadata(item)
            else:
                metadata = {k: v for k, v in item.items() if k != cfg.input_ids_column}
            if cfg.keep_original_text and cfg.text_column:
                metadata["text"] = item.get(cfg.text_column, "")
            result["metadata"] = metadata
        else:
            result["metadata"] = None

        return result

    def pretokenize(
        self,
        output_path: str,
        *,
        output_format: str = "jsonl",
        limit: Optional[int] = None,
        head_samples: Optional[int] = None,
        partition_start: Optional[int] = None,
        partition_end: Optional[int] = None,
        pack_seq_len: Optional[int] = None,
        pack_separator_id: Optional[int] = None,
        drop_last: bool = True,
        keep_text: bool = False,
        input_ids_column: Optional[str] = None,
        mdat_dataset: Optional[str] = None,
        progress_every: Optional[int] = None,
    ) -> Dict[str, Any]:
        if output_format not in ("jsonl", "mdat"):
            raise ValueError(f"Unsupported output_format {output_format!r}; choose 'jsonl' or 'mdat'.")
        if pack_seq_len is not None and pack_seq_len <= 0:
            raise ValueError(f"pack_seq_len must be positive, got {pack_seq_len}")
        self._resolve_labels()
        cfg = self.data_config
        ids_col = input_ids_column or cfg.input_ids_column
        start = self._partition_start() if partition_start is None else max(int(partition_start), 0)
        end = self._partition_end() if partition_end is None else int(partition_end)
        cap = limit if limit is not None else head_samples
        if cap is not None:
            cap_end = start + int(cap)
            end = cap_end if end is None else min(end, cap_end)

        written = 0
        total_tokens = 0
        min_len: Optional[int] = None
        max_len: int = 0
        pack_buf: List[int] = []
        write_buf: List[Dict[str, Any]] = []

        if output_format == "jsonl":
            from matformer.logging import JsonlLogger
            sink = JsonlLogger(path=output_path, mode="wb")

            def _emit(rec: Dict[str, Any]) -> None:
                write_buf.append(rec)
                if len(write_buf) >= 256:
                    sink.log_records("pretokenize", write_buf)
                    write_buf.clear()

            def _close() -> None:
                if write_buf:
                    sink.log_records("pretokenize", write_buf)
                    write_buf.clear()
                sink.close()
        else:
            from matformer.data.mdat.mdat import mdat_writer
            store_text = bool(keep_text and pack_seq_len is None and cfg.text_column)
            writer = mdat_writer(
                output_path,
                data_column=cfg.text_column if store_text else None,
                dataset=mdat_dataset,
                keys_only=not store_text,
            )

            def _emit(rec: Dict[str, Any]) -> None:
                writer.write(rec)

            def _close() -> None:
                writer.close()

        def _record_stats(ids: List[int]) -> None:
            nonlocal written, total_tokens, min_len, max_len
            n = len(ids)
            written += 1
            total_tokens += n
            min_len = n if min_len is None else min(min_len, n)
            max_len = max(max_len, n)
            if progress_every and written % progress_every == 0:
                print(f"pretokenize: {written} records ({total_tokens / 1e6:.2f}M tokens)", flush=True)

        try:
            for global_idx, raw_item in enumerate(self._raw_iterator(start=start), start=start):
                if end is not None and global_idx >= end:
                    break
                processed = self._process_item(raw_item, truncate=pack_seq_len is None)
                if processed is None:
                    continue
                ids = list(processed["object"])
                if pack_seq_len is not None:
                    if ids:
                        pack_buf.extend(ids)
                        if pack_separator_id is not None:
                            pack_buf.append(int(pack_separator_id))
                    while len(pack_buf) >= pack_seq_len:
                        chunk = pack_buf[:pack_seq_len]
                        del pack_buf[:pack_seq_len]
                        _emit({ids_col: chunk})
                        _record_stats(chunk)
                else:
                    rec = (cfg.filter_metadata(raw_item)
                           if getattr(cfg, "metadata_columns", None) else dict(raw_item))
                    rec[ids_col] = ids
                    if not keep_text and cfg.text_column:
                        rec.pop(cfg.text_column, None)
                    elif keep_text and cfg.text_column and cfg.text_column in raw_item:
                        rec[cfg.text_column] = raw_item[cfg.text_column]
                    if "labels" in processed and cfg.label_column:
                        rec[cfg.label_column] = processed["labels"]
                    _emit(rec)
                    _record_stats(ids)

            if pack_seq_len is not None and not drop_last and pack_buf:
                chunk = list(pack_buf)
                pack_buf.clear()
                _emit({ids_col: chunk})
                _record_stats(chunk)
        finally:
            _close()

        return {
            "output_path": output_path,
            "output_format": output_format,
            "records": written,
            "total_tokens": total_tokens,
            "min_tokens": min_len or 0,
            "mean_tokens": (total_tokens / written) if written else 0.0,
            "max_tokens": max_len,
        }

    def to_mdat(
        self,
        output_path: str,
        *,
        dataset: Optional[str] = None,
        data_column: Optional[str] = None,
        limit: Optional[int] = None,
        partition_start: Optional[int] = None,
        partition_end: Optional[int] = None,
        shuffle: bool = True,
        compression: int = 0,
        columns: Optional[List[Any]] = None,
        map_labels: bool = False,
        drop_missing_labels: bool = True,
        strategy_name: Optional[str] = None,
        strategy_dict: Optional[Dict[str, Any]] = None,
        pretokenize: bool = False,
        parallel: bool = False,
        progress_bar: bool = False,
        raw: bool = False,
    ) -> Dict[str, Any]:
        from matformer.data.mdat.mdat import mdat_writer

        cfg = self.data_config
        text_col = None if raw else (data_column if data_column is not None else (cfg.text_column or "text"))
        if map_labels and cfg.label_column:
            self._resolve_labels()
        start = self._partition_start() if partition_start is None else max(int(partition_start), 0)
        end = self._partition_end() if partition_end is None else int(partition_end)
        if limit is not None:
            cap_end = start + int(limit)
            end = cap_end if end is None else min(end, cap_end)

        comp = {"data": compression, "meta": compression} if compression else {}
        written = 0
        skipped = 0
        with mdat_writer(
            output_path,
            data_column=text_col,
            dataset=dataset,
            compression_levels=comp,
            columns=columns,
            keys_only=raw,
            raw=raw,
        ) as writer:
            for global_idx, raw_item in enumerate(self._raw_iterator(start=start), start=start):
                if end is not None and global_idx >= end:
                    break
                rec = dict(raw_item)
                if cfg.label_column:
                    raw_label = rec.get(cfg.label_column)
                    if drop_missing_labels and self._classification_labels and self._is_missing_label(raw_label):
                        skipped += 1
                        continue
                    if map_labels and not self._is_missing_label(raw_label):
                        rec[cfg.label_column] = (
                            self._map_token_labels(raw_label)
                            if cfg.task == "token-level"
                            else self._map_label(raw_label)
                        )
                if not raw:
                    if text_col not in rec and cfg.text_column and cfg.text_column in rec:
                        rec[text_col] = rec.pop(cfg.text_column)
                    if isinstance(rec.get(text_col), list):
                        rec[text_col] = " ".join(str(tok) for tok in rec[text_col])
                writer.write(rec)
                written += 1

            ds = writer.mdat
            cont = writer.container
            writer.flush()
            if strategy_name is not None:
                if strategy_dict is not None and strategy_name not in cont.list_strategies():
                    cont.register_strategy(strategy_name, strategy_dict)
                if pretokenize:
                    ds.pretokenize(strategy_name, parallel=parallel, progress_bar=progress_bar)
            if shuffle and written > 0:
                cont.shuffle("default")

        return {
            "output_path": output_path,
            "records": written,
            "skipped": skipped,
            "shuffled": bool(shuffle and written > 0),
            "strategy": strategy_name if pretokenize else None,
            "label2id": dict(self.label_resolver.label2id) if self.label_resolver.label2id else None,
        }
