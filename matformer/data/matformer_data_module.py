# matformer/data/matformer_data_module.py
#import pytorch_lightning as pl
from torch.utils.data import DataLoader
from matformer.dataclasses.model_dataclasses import ModelConfig
from matformer.dataclasses.data_dataclasses import DataConfig, IGNORE_INDEX
import os
import numpy as np
from matformer.data.mdat.container import MDatContainer
from matformer.data.mdat.mdat_common import MDatIsReadOnly, MDatNotFound, MDatNotShuffled
from matformer.data.streaming_dataset import LabelResolver, StreamingIterableDataset
from matformer.data.lazy_dataset import LazyIterableDataset
from matformer.data.generative_dataset import GenerativeDataset
import torch
import torch.distributed as dist
from matformer.dataclasses.tensors_dataclasses import TensorDC, NormalTensor, PaddedTensor, UnpaddedTensor,UnpaddedTensor,PaddedTensor
import torch.nn.functional as F
from matformer.matformer_tokenizers import MatformerTokenizer
from typing import Optional, List, Dict, Any
from matformer.matformer_registry import registry

class MatformerDataModule:
    def __init__(self, config: DataConfig, num_devices: None = None, runtime: Any = None, *args, **kwargs) -> None:
        super().__init__()
        self.config:             DataConfig = config
        if getattr(self.config, "metadata_columns", None):
            self.config.keep_metadata = True
        self.runtime = runtime
        self.num_devices = (
            runtime.dp_world_size if (runtime is not None and runtime.is_distributed) else num_devices
        )
        if getattr(config, "max_seq_len", None) is None \
                and getattr(config,"model",None) is not None \
                and getattr(config.model,"max_position_embeddings",None):
            self.config.max_seq_len = config.model.max_position_embeddings
            print(f"Datamodule: Inheriting {self.config.max_seq_len} from the loaded model as maximum sequence length")
        if getattr(config,"training",None) is not None:
            if not (runtime is not None and runtime.is_distributed):
                dev_count = int(config.training.device_count or 1)
                n_nodes = int(getattr(config.training, "num_nodes", 1) or 1)
                self.num_devices = dev_count * n_nodes
            self.config.varlen_strategy=config.training.varlen_strategy
            if config.training.batch_size is not None: 
                self.config.batch_size=config.training.batch_size
            print(f"Datamodule initialized in training mode. Inheriting {self.num_devices} as device count and {self.config.varlen_strategy} as varlen strategy and {self.config.batch_size} as batch size.")

        self.distributed_initialized: bool       = False

    def _assertions(self, module_name: str, required_keys: list) -> None:
        missing = [key for key in required_keys if getattr(self.config, key, None) is None]
        if missing:
            raise ValueError(
                f"Data module '{module_name}' needs the field(s) {', '.join(missing)} in its data section"
            )

    def _dp_rank_world(self) -> tuple[int, int]:
        if self.runtime is not None:
            return self.runtime.dp_rank, self.runtime.dp_world_size
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
        return 0, 1

    def setup(self) -> None:
        _, world = self._dp_rank_world()
        if world > 1 or (dist.is_available() and dist.is_initialized()):
            self.distributed_initialized = True

    def _gather_state(self, this_rank_state: Dict[str, Any]) -> Dict[str, Any]:
        if not dist.is_initialized():
            return {"per_rank": [this_rank_state]}
        if dist.get_rank() == 0:
            states = [None] * dist.get_world_size()
            dist.gather_object(this_rank_state, object_gather_list=states, dst=0)
            return {"per_rank": states}
        dist.gather_object(this_rank_state, dst=0)
        return {}

    def _restore_state(self, state_dict: Dict[str, Any], restore_fn) -> None:
        if not state_dict:
            return
        per_rank = state_dict.get("per_rank")
        if per_rank is not None:
            if not per_rank:
                return
            is_dist = dist.is_initialized()
            _, world_size = self._dp_rank_world()
            saved_world_size = per_rank[0].get("saved_world_size")
            if saved_world_size is not None and saved_world_size != world_size:
                print(f"WARNING: dataset state restored with a changed world size "
                      f"(saved={saved_world_size}, current={world_size})")
            restore_fn(state_dict)
            if is_dist:
                dist.barrier()
            return
        restore_fn(state_dict)
        if dist.is_initialized():
            dist.barrier()

    def remaining_length(self) -> Optional[int]:
        return len(self) if hasattr(self, "__len__") else None


    def _token_labels(self, label_values: List[Any], token_sequences: List[List[int]],
                      pad_to: Optional[int] = None) -> torch.Tensor:
        for sequence, labels in zip(token_sequences, label_values):
            if labels is None or len(sequence) != len(labels):
                raise ValueError(
                    f"Token/label misalignment in a token-level batch: {len(sequence)} tokens for "
                    f"{0 if labels is None else len(labels)} labels. Every sample needs one label "
                    f"(or {IGNORE_INDEX}) per token."
                )
        if pad_to is None:
            return torch.tensor([label for labels in label_values for label in labels], dtype=torch.long)
        padded = [list(labels) + [IGNORE_INDEX] * (pad_to - len(labels)) for labels in label_values]
        return torch.tensor(padded, dtype=torch.long)

    def collate_fn(self, batch: List[Any]) -> Dict[str, Any]:
        if batch is None:
            print("Warning: Got a None sequence from the dataloader.")
            batch = []

        token_sequences: List[Any] = []
        label_values: List[Any] = []
        modality_id_sequences: List[Optional[List[int]]] = []
        modality_masks: List[Optional[List[bool]]] = []
        extra_col_values: Dict[str, List[Any]] = {}
        keep_meta = bool(self.config.keep_metadata or getattr(self.config, "metadata_columns", None))
        metadata_sequences: Optional[List[Any]] = [] if keep_meta else None
        stacked_recurrence_masks: List[Optional[bool]] = []
        any_worker_finished: bool = False

        for item in batch:
            recurrent_same: Optional[bool] = None
            worker_finished: bool          = False
            if isinstance(item, dict):
                worker_finished = bool(item.get("worker_has_finished", False))
                if worker_finished:
                    any_worker_finished = True
                    continue
                _object = item["object"]
                if _object is None:
                    print("WARNING: Get a None from the Mdat")
                    print(item)
                    continue
                recurrent_same  = item.get("is_same_document", None)
            else:
                _object = item

            if recurrent_same is True:
                stacked_recurrence_masks.append(True)
            elif recurrent_same is False:
                stacked_recurrence_masks.append(False)
            else:
                stacked_recurrence_masks.append(None)

            assert self.config.max_seq_len is not None
            token_sequences.append(_object)
            label_values.append(item.get('labels') if isinstance(item, dict) else None)
            modality_id_sequences.append(item.get('token_modality_ids') if isinstance(item, dict) else None)
            modality_masks.append(item.get('modality_mask') if isinstance(item, dict) else None)
            if isinstance(item, dict) and 'extra_columns' in item:
                for col_name, col_val in item['extra_columns'].items():
                    extra_col_values.setdefault(col_name, []).append(col_val)
            if keep_meta:
                if isinstance(item, dict) and 'metadata' in item:
                    metadata_sequences.append(self.config.filter_metadata(item['metadata']))
                else:
                    metadata_sequences.append(None)
        if not token_sequences and any_worker_finished:
            if self.config.varlen_strategy == "unpadding":
                return UnpaddedTensor(
                    tensor=torch.zeros(1, dtype=torch.long),
                    indices=torch.zeros(1, dtype=torch.long),
                    cu_seqlens=torch.tensor([0, 1], dtype=torch.int32),
                    max_seq_len=1,
                    original_seq_len=int(self.config.max_seq_len or 1),
                    batch_size=1,
                    following_attributes={},
                    attributes={"worker_has_finished": True},
                )
            return PaddedTensor(
                tensor=torch.zeros((1, 1), dtype=torch.long),
                padding_mask=torch.ones((1, 1), dtype=torch.bool),
                following_attributes={},
                attributes={"worker_has_finished": True},
            )
        # For recurrence
        if any(mask is not None for mask in stacked_recurrence_masks):
            stacked = [
                m if m is not None else False
                for m in stacked_recurrence_masks
            ]
            recurrence_batch_mask: Optional[torch.Tensor] = torch.tensor(stacked, dtype=torch.bool)  # shape [B]
        else:
            recurrence_batch_mask = None
        attributes = {}
        following_attributes = {}
        token_level = getattr(self.config, 'task', None) == 'token-level'
        any_labels = any(l is not None for l in label_values)
        if any_labels:
            if token_level:
                if len(label_values) != len(token_sequences) or not all(l is not None for l in label_values):
                    raise ValueError("A token-level batch mixes labelled and unlabelled samples: "
                                     "either every sample or no sample must carry its tags.")
            else:
                label_dtype = torch.float32 if getattr(self.config, 'task', None) == 'regression' else torch.long
                attributes['labels'] = torch.tensor(label_values, dtype=label_dtype)
        if keep_meta:
            attributes['metadata'] = metadata_sequences
        if recurrence_batch_mask is not None:
            attributes['same_document_mask'] = recurrence_batch_mask
        if any(m is not None for m in modality_masks):
            first_mask = next(m for m in modality_masks if m is not None)
            default_mask = [False] * len(first_mask)
            attributes['modality_mask'] = torch.tensor(
                [m if m is not None else default_mask for m in modality_masks], dtype=torch.bool
            )
        for col_name, col_vals in extra_col_values.items():
            if len(col_vals) == len(token_sequences) and all(isinstance(v, (np.ndarray, torch.Tensor)) for v in col_vals):
                tensors = [v if isinstance(v, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(v)) for v in col_vals]
                if len({t.shape for t in tensors}) == 1:
                    attributes[col_name] = torch.stack(tensors, dim=0)
                    continue
            attributes[col_name] = col_vals

        any_mod_ids = any(m is not None for m in modality_id_sequences)
        if any_mod_ids and not all(m is not None for m in modality_id_sequences):
            modality_id_sequences = [
                m if m is not None else [0] * (seq.shape[0] if isinstance(seq, (np.ndarray, torch.Tensor)) else len(seq))
                for m, seq in zip(modality_id_sequences, token_sequences)
            ]

        is_continuous = bool(token_sequences) and isinstance(token_sequences[0], (np.ndarray, torch.Tensor)) and token_sequences[0].ndim >= 2

        if self.config.varlen_strategy == "unpadding":
            seq_lengths = [
                int(seq.shape[0]) if isinstance(seq, (np.ndarray, torch.Tensor)) else len(seq)
                for seq in token_sequences
            ]
            seqlens = torch.tensor(seq_lengths, dtype=torch.int32)
            cu_seqlens = F.pad(torch.cumsum(seqlens, dim=0, dtype=torch.int32), (1, 0))

            if is_continuous:
                parts = [seq if isinstance(seq, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(seq))
                         for seq in token_sequences]
                unpadded_tensor = torch.cat(parts, dim=0)
            else:
                unpadded_tensor = torch.tensor(
                    [token for seq in token_sequences for token in seq],
                    dtype=torch.long
                )

            indices: List[int] = []
            for batch_idx, seq_len in enumerate(seq_lengths):
                base_offset = batch_idx * self.config.max_seq_len
                indices.extend(range(base_offset, base_offset + seq_len))
            indices_tensor = torch.tensor(indices, dtype=torch.long)

            max_seq_len_value = seqlens.max().item() if len(seqlens) > 0 else 0
            if token_level and any_labels:
                following_attributes['labels'] = self._token_labels(label_values, token_sequences)
            if any_mod_ids:
                following_attributes['token_modality_ids'] = torch.tensor(
                    [m for seq in modality_id_sequences for m in seq], dtype=torch.long
                )

            sequence: TensorDC = UnpaddedTensor(
                tensor=unpadded_tensor,
                indices=indices_tensor,
                cu_seqlens=cu_seqlens,
                max_seq_len=max_seq_len_value,
                original_seq_len=self.config.max_seq_len,
                batch_size=len(token_sequences),
                following_attributes=following_attributes,
                attributes=attributes,
            )
        else:
            if is_continuous:
                parts = [seq if isinstance(seq, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(seq))
                         for seq in token_sequences]
                feat_shape = parts[0].shape[1:]
                tensors = torch.zeros((len(parts), self.config.max_seq_len, *feat_shape), dtype=parts[0].dtype)
                padding_masks = torch.ones((len(parts), self.config.max_seq_len), dtype=torch.bool)
                for i, part in enumerate(parts):
                    L = min(int(part.shape[0]), self.config.max_seq_len)
                    tensors[i, :L] = part[:L]
                    padding_masks[i, :L] = False
            else:
                pad_id = self.config.tokenizer.pad_token_id if getattr(self.config, 'tokenizer', None) is not None else 0
                padded_ids: List[List[int]] = []
                for seq in token_sequences:
                    padded = list(seq) + [pad_id] * (self.config.max_seq_len - len(seq))
                    padded_ids.append(padded)
                tensors = torch.tensor(padded_ids, dtype=torch.long)
                padding_masks = (tensors == pad_id)
            if token_level and any_labels:
                following_attributes['labels'] = self._token_labels(
                    label_values, token_sequences, pad_to=self.config.max_seq_len
                )
            if any_mod_ids:
                padded_mods = [
                    list(m) + [0] * (self.config.max_seq_len - len(m))
                    for m in modality_id_sequences
                ]
                following_attributes['token_modality_ids'] = torch.tensor(padded_mods, dtype=torch.long)
            sequence = PaddedTensor(
                tensor=tensors,
                padding_mask=padding_masks,
                following_attributes=following_attributes,
                attributes=attributes,
            )
        return sequence
        """
        return {
            "sequence":            sequence,
            "worker_has_finished": any_worker_finished
        }"""


class StreamingDataModule(MatformerDataModule):
    _dataset_cls = StreamingIterableDataset

    def __init__(
        self,
        config: DataConfig,
        num_devices: int = 1,
        tokenizer: Optional[MatformerTokenizer] = None,
        runtime: Any = None, *args, **kwargs
    ) -> None:
        super().__init__(config, num_devices, runtime=runtime)
        self.tokenizer: Optional[MatformerTokenizer] = tokenizer
        self.dataset: Optional[StreamingIterableDataset] = None
        self._detached_dataset: Optional[StreamingIterableDataset] = None
        self._length: Optional[int] = None

    def setup(self) -> None:
        super().setup()
        rank, world_size = self._dp_rank_world()

        self.dataset = self._dataset_cls(
            config=self.config,
            tokenizer=self.tokenizer,
            rank=rank,
            world_size=world_size,
        )

        if self.config.precompute_len or getattr(self.config, "num_samples", None) is not None:
            self._length = self.dataset.compute_length()
            self.dataset._length = self._length

    def _label_source(self) -> StreamingIterableDataset:
        if self.dataset is not None:
            return self.dataset
        if getattr(self, "_detached_dataset", None) is None:
            self._detached_dataset = self._dataset_cls(config=self.config, tokenizer=self.tokenizer)
        return self._detached_dataset

    def get_label_maps(self):
        return self._label_source().get_label_maps()

    def get_label_info(self):
        return self._label_source().get_label_info()

    def get_num_labels(self) -> int:
        dataset = self._label_source()
        if self.config.label2id is not None and dataset._label2id is None:
            return len(self.config.label2id)
        return dataset.get_num_labels()

    def get_label_distribution(self):
        return self._label_source().get_label_distribution()

    def get_class_weights(self, strategy: str = "inverse_frequency", normalize: bool = True) -> torch.Tensor:
        weights = self._label_source().get_class_weights(strategy, normalize)
        return torch.tensor(weights, dtype=torch.float32)

    def pretokenize(self, output_path: str, **kwargs) -> Dict[str, Any]:
        return self._label_source().pretokenize(output_path, **kwargs)

    def to_mdat(self, output_path: str, **kwargs) -> Dict[str, Any]:
        return self._label_source().to_mdat(output_path, **kwargs)

    def sample(self, n: int = 5, **kwargs) -> List[Dict[str, Any]]:
        return self._label_source().sample(n=n, **kwargs)

    def preview(self, n: int = 5, **kwargs) -> List[Dict[str, Any]]:
        return self._label_source().preview(n=n, **kwargs)

    def __len__(self) -> int:
        return self._length if self._length is not None else 0

    def remaining_length(self) -> Optional[int]:
        if self.dataset is None:
            return self._length
        rem = self.dataset.remaining_length()
        return rem if rem is not None else self._length

    def train_dataloader(self) -> DataLoader:
        dataloader = DataLoader(
            self.dataset,
            batch_size=self.config.batch_size,
            num_workers=0,
            collate_fn=self.collate_fn,
            shuffle=False,
        )
        dataloader._is_resumable = True
        if self._length is not None:
            dataloader.length = (self._length + self.config.batch_size - 1) // self.config.batch_size
        else:
            dataloader.length = None
        return dataloader

    def state_dict(self) -> Dict[str, Any]:
        return self._gather_state(self.dataset.get_state_dict())

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self._restore_state(state_dict, self.dataset.restore_state_dict)


@registry.register("data", "lazy", "default")
class LazyDataModule(StreamingDataModule):
    _dataset_cls = LazyIterableDataset

    @property
    def lazy_dataset(self) -> Optional[LazyIterableDataset]:
        return self.dataset

    @lazy_dataset.setter
    def lazy_dataset(self, value: Optional[LazyIterableDataset]) -> None:
        self.dataset = value


@registry.register("data", "generative", "default")
class GenerativeDataModule(StreamingDataModule):
    _dataset_cls = GenerativeDataset

    def setup(self) -> None:
        _, world_size = self._dp_rank_world()
        if world_size > 1:
            raise ValueError(
                "Multi-GPU execution is not supported for GenerativeDataModule because distinct per-rank "
                "data cannot be guaranteed across arbitrary generators. Convert the dataset to MDAT first "
                "(e.g. datamodule.to_mdat(output_path) or data.to_mdat)."
            )
        super().setup()

    @property
    def generative_dataset(self) -> Optional[GenerativeDataset]:
        return self.dataset

    @generative_dataset.setter
    def generative_dataset(self, value: Optional[GenerativeDataset]) -> None:
        self.dataset = value

    def set_seed(self, seed: Optional[int]) -> "GenerativeDataModule":
        self.config.seed = None if seed is None else int(seed)
        if self.dataset is not None:
            self.dataset.set_seed(seed)
        if self._detached_dataset is not None:
            self._detached_dataset.set_seed(seed)
        return self

    def set_variables(self, **kwargs: Any) -> "GenerativeDataModule":
        self.config.variables = {**(self.config.variables or {}), **kwargs}
        if self.dataset is not None:
            self.dataset.set_variables(**kwargs)
        if self._detached_dataset is not None:
            self._detached_dataset.set_variables(**kwargs)
        return self

    def set_external_data(self, **kwargs: Any) -> "GenerativeDataModule":
        self.config.external_data = {**(self.config.external_data or {}), **kwargs}
        if self.dataset is not None:
            self.dataset.set_external_data(**kwargs)
        if self._detached_dataset is not None:
            self._detached_dataset.set_external_data(**kwargs)
        return self


@registry.register("data", "mdat", "default")
class MDATDataModule(MatformerDataModule):
    """Data module serving a whole MDat container (or a standalone MDat
    folder, which transparently uses its own mini-container).

    Configuration knobs (MDATDataModuleConfig):
        data_root         path of the container / standalone dataset folder
        mdat_view         view to train on (default: 'default', must be shuffled)
        mdat_strategy     pretokenization strategy (required for chunked modalities)
        iteration_modality 'chunked_tokens' (default), 'document', 'tokens', ...
        partition_start / partition_end
                          train on a [start, end) window of the shuffled view:
                          a deterministic "range view" is derived on first use
                          (created with a one-shot writable open, then reused)
    """

    def __init__(self, config, num_devices=1, runtime=None, *args, **kwargs):
        super().__init__(config, num_devices, runtime=runtime)
        self.mdat = None
        self.label_resolver = LabelResolver(config)

    def _label_scan_iter(self):
        if self.mdat is None:
            raise RuntimeError("Call setup() before scanning MDAT labels.")
        label_col = self.config.label_column
        ds_map = self.mdat.db.get_dsmap(key='id')
        total = int(self.mdat.total_documents or 0)
        shuffled = bool(self.mdat._active_view_shuffled)
        for global_idx in range(total):
            if shuffled:
                pair = self.mdat._get_shuffle_reader().read_pair_at(global_idx)
                if pair is None:
                    break
                ds_id, local_key = pair
                ds = self.mdat.loaded_datasets[ds_map[ds_id]]
            else:
                ds, local_key = None, 0
                pos = 0
                for ds_id in sorted(ds_map.keys()):
                    name = ds_map[ds_id]
                    if name in self.mdat.loaded_datasets:
                        L = len(self.mdat.loaded_datasets[name])
                        if global_idx < pos + L:
                            ds, local_key = self.mdat.loaded_datasets[name], global_idx - pos
                            break
                        pos += L
                if ds is None:
                    break
            raw_val = None
            if 'meta' in ds.storage_db:
                from matformer.data.mdat.mdat_common import json_loads
                meta = json_loads(ds.storage_db['meta'][local_key])
                if isinstance(meta, dict):
                    raw_val = meta.get(label_col)
            yield global_idx, raw_val

    def get_label_maps(self):
        return self.label_resolver.get_label_maps(self._label_scan_iter, world_size=self.num_devices or 1)

    def get_label_info(self):
        return self.label_resolver.get_label_info(self._label_scan_iter, world_size=self.num_devices or 1)

    def get_num_labels(self) -> int:
        return self.label_resolver.get_num_labels(self._label_scan_iter, world_size=self.num_devices or 1)

    def get_label_distribution(self):
        return self.label_resolver.get_label_distribution(self._label_scan_iter, world_size=self.num_devices or 1)

    def get_class_weights(self, strategy: str = "inverse_frequency", normalize: bool = True) -> torch.Tensor:
        weights = self.label_resolver.get_class_weights(
            strategy=strategy, normalize=normalize,
            row_iter_factory=self._label_scan_iter, world_size=self.num_devices or 1,
        )
        return torch.tensor(weights, dtype=torch.float32)

    def __len__(self):
        if self.mdat is None:
            return 0
        if self.num_devices == 1 or self.distributed_initialized:
            return len(self.mdat)
        return self.mdat.get_distributed_length_before_training(num_devices=self.num_devices)

    def remaining_length(self) -> Optional[int]:
        if self.mdat is None:
            return 0
        if self.num_devices == 1 or self.distributed_initialized:
            return self.mdat.remaining_length()
        return len(self)

    def train_dataloader(self):
        dataloader = DataLoader(
            self.mdat,
            batch_size=self.config.batch_size,
            num_workers=0,
            collate_fn=self.collate_fn,
            shuffle=False
        )
        dataloader._is_resumable = True
        return dataloader

    def setup(self):
        super().setup()
        path = os.path.abspath(self.config.data_root)
        if not os.path.isdir(path):
            raise MDatNotFound(f"data_root '{path}' does not exist. Point it to a container folder "
                               "(MDatContainer.create_new) or a standalone dataset folder "
                               "(MDat.create_standalone), or migrate an old mdat with: "
                               "python -m matformer.data.mdat.migrate OLD --inplace")
        base_view = self.config.mdat_view or 'default'
        probe = MDatContainer.load_catalog(path)
        if base_view not in probe.list_views():
            raise ValueError(f"View '{base_view}' not found in {path}. "
                             f"Available views: {probe.list_views()}. "
                             "Create one with the mdat shell (`view-add ...`) or register_new_view().")
        view = self._ensure_partition_view(path, probe, base_view)
        rank, world = self._dp_rank_world()
        self.mdat = MDatContainer.load_dataset(
            path=path,
            readonly=True,
            distributed=self.distributed_initialized,
            shuffle=False,
            ds_view=None,
            batch_size=self.config.batch_size,
        )
        if self.distributed_initialized and world > 1:
            self.mdat.world_size = world
            self.mdat.rank_size = rank
        self.mdat.set_view(view)
        if not getattr(self.mdat, '_active_view_shuffled', False):
            self.mdat.close()
            self.mdat = None
            raise MDatNotShuffled(
                f"View '{view}' is not shuffled: training requires a shuffled view. Fix (writable):\n"
                f"  python -m matformer.data.mdat.tui {path} -c 'shuffle {view}'\n"
                "  or: MDatContainer.load_dataset(path).shuffle(view)")
        if self.config.mdat_strategy:
            self.mdat.set_strategy(self.config.mdat_strategy,
                                   max_seq_len=getattr(self.config, 'max_seq_len', None))
            if self.mdat.current_strategy is None:
                self.mdat.close()
                self.mdat = None
                raise ValueError(
                    f"No dataset of view '{view}' is pretokenized with strategy "
                    f"'{self.config.mdat_strategy}'. Pretokenize first (mdat shell: `pretok-all --strategy "
                    f"{self.config.mdat_strategy}`) or pick another strategy/view.")
            gaps = self.mdat.desynced_strategies()
            if gaps:
                self.mdat.close()
                self.mdat = None
                detail = ", ".join(f"{name}[{start}:{end}]" for name, _, start, end in gaps)
                raise ValueError(
                    f"Strategy '{self.config.mdat_strategy}' is DESYNCED with the appended documents "
                    f"({detail}). Repair it first (mdat shell: `sync --strategy "
                    f"{self.config.mdat_strategy}`), then reshuffle the view.")
        modality = self.config.iteration_modality or 'document'
        if modality in ('chunked_tokens', 'chunked_features', 'chunked_for_recurrence') and self.mdat.current_strategy is None:
            self.mdat.close()
            self.mdat = None
            raise ValueError(
                f"iteration_modality='{modality}' requires mdat_strategy to be set and the datasets "
                "pretokenized with it (or choose iteration_modality='document'/'tokens').")
        tf_name = getattr(self.config, 'transform_fn', None)
        if tf_name:
            for ds_name in self.mdat.loaded_datasets:
                self.mdat.set_transform_fn(ds_name, tf_name)
        label_col = getattr(self.config, 'label_column', None)
        if label_col:
            world = dist.get_world_size() if dist.is_initialized() else max(int(self.num_devices or 1), 1)
            self.label_resolver.resolve(self._label_scan_iter, world_size=world)
        self.mdat.set_iteration_modality(
            modality,
            with_meta=bool(self.config.keep_metadata or getattr(self.config, "metadata_columns", None)),
            extra_columns=getattr(self.config, 'extra_columns', None),
            label_column=label_col,
            label_resolver=self.label_resolver if label_col else None,
            token_label_column=getattr(self.config, 'token_label_column', None),
            emit_modality_mask=bool(getattr(self.config, 'modality_mask', False)),
        )
        print(f"MDAT data module: path={path} view={view} strategy="
              f"{self.mdat.current_strategy.strategy_name if self.mdat.current_strategy else None} "
              f"modality={modality} len={len(self)}")

    def _ensure_partition_view(self, path: str, probe: MDatContainer, base_view: str) -> str:
        start = getattr(self.config, 'partition_start', None)
        end = getattr(self.config, 'partition_end', None)
        if start is None and end is None:
            return base_view
        view = f"{base_view}_p{start if start is not None else 0}_{end if end is not None else 'end'}"
        rank, world = self._dp_rank_world()
        if world <= 1 or rank == 0:
            if view not in probe.list_views():
                if not probe.db.get_view_row(base_view).get('shuffle_struct_format'):
                    raise MDatNotShuffled(
                        f"partition_start/partition_end slice the shuffled '{base_view}' view, but it is not "
                        f"shuffled yet. Fix: python -m matformer.data.mdat.tui {path} -c 'shuffle {base_view}'")
                probe.ensure_range_view(base_view, start=start, end=end)
        if world > 1 and dist.is_initialized():
            dist.barrier()
        return view

    def state_dict(self):
        return self._gather_state(self.mdat.get_state_dict())

    def load_state_dict(self, state_dict):
        if not state_dict:
            return
        print("Restoring mdat state dict")
        self.mdat.restore_state_dict(state_dict)
        if dist.is_initialized():
            dist.barrier()
