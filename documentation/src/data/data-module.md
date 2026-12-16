---
title: Data modules
short_description: How Matformer turns datasets into TensorDC batches, resolves labels, and checkpoints distributed iteration state.
sources:
  - matformer/data/matformer_data_module.py
  - matformer/data/streaming_dataset.py
  - matformer/dataclasses/data_dataclasses.py
category_docs: [data]
---
# Data modules

Everything that feeds batches into [[training/trainer | MatformerTrainer]] or [[tasks/index | MatformerTask]] goes through a subclass of [[file:matformer/data/matformer_data_module.py:MatformerDataModule | MatformerDataModule]], registered in the [[registry_category:data | `data`]] category of the registry. Because `data` is a `MatformerMultiConfig` section, a single YAML file can declare as many named datasets as you need (`train`, `val`, `test`, extra benchmark splits) and wire them by name via `ref_data`.

Rather than forcing every data source into one rigid storage format, Matformer factors the common mechanics, configuration inheritance, batch collation into [[components/tensors | TensorDC]], label resolution, and distributed checkpointing, into two abstract base layers (`MatformerDataModule` and `StreamingDataModule`) that any built-in or user-written data module builds on.

## MatformerDataModule

[[file:matformer/data/matformer_data_module.py:MatformerDataModule | MatformerDataModule]] defines the contract shared by every data module:

* **Configuration inheritance**: its `DataConfig` links to the `model`, `tokenizer`, and `training` sections. If `max_seq_len` is omitted in the data section, the data module automatically inherits `model.max_position_embeddings`; when initialized in training mode, it inherits `device_count`, `varlen_strategy`, and `batch_size` from `training` so you do not have to repeat them across sections.
* **Per-rank length (`__len__`)**: returns the number of examples belonging to the current rank (already divided by world size). The trainer uses this to compute total training steps; returning `0` means the length is unknown and automatically disables LR scheduling.
* **Distributed state checkpointing**: `state_dict()` and `load_state_dict()` delegate to `_gather_state` and `_restore_state`, which collect every rank's iteration cursor onto rank 0 when saving a checkpoint and hand each rank its cursor back on resume (warning gracefully if the world size changed between runs).
* **Shared `collate_fn`**: turns a list of raw items into a ready-to-use [[components/tensors | TensorDC]] batch.

### What `collate_fn` builds

Each dataset item is either a raw sequence or a dictionary whose main payload lives under `"object"` (discrete token IDs, or multi-dimensional continuous feature arrays). `MatformerDataModule.collate_fn` handles the rest uniformly:

* **Packed vs. padded layout**: when `varlen_strategy == "unpadding"` (the default for training), it concatenates all real tokens into a flat [[components/tensors#classes | UnpaddedTensor]] with `cu_seqlens` and `indices`; otherwise it produces a [[components/tensors#classes | PaddedTensor]] padded to `max_seq_len` with a boolean `padding_mask` (`True` = padding).
* **Labels**: for sequence-level tasks (`sentence-level`, `regression`), labels are stacked into `attributes["labels"]` (`long` or `float32`). For `token-level` tasks, per-token labels are verified for exact token alignment and placed in `following_attributes["labels"]` (padded with `IGNORE_INDEX` in padded mode) so they automatically follow every pad, unpad, or reverse operation.
* **Document boundaries and metadata**: an item's `is_same_document` flag becomes `attributes["same_document_mask"]` (for recurrent sequence mixers that carry state across chunks), `keep_metadata: true` (or `metadata_columns`) preserves per-item dicts in `attributes["metadata"]` (used by [[components/stores | ActivationStore]] and annotation tasks), `extra_columns` are stacked when uniformly shaped or kept as lists, and `token_modality_ids` / `modality_mask` are routed into `following_attributes` and `attributes` respectively.
* **Distributed rank termination**: if a rank exhausts its stream early while other ranks are still running, setting `worker_has_finished: True` on the item tags `attributes["worker_has_finished"] = True` so the wrapper produces a zero-loss no-op step instead of deadlocking DDP.

### Writing a custom data module

To plug your own data pipeline into Matformer, subclass `MatformerDataModule` (or `StreamingDataModule` if your source is an iterable stream), pair it with a `DataConfig` subclass via `@registry.register_dataclass("data", "<name>")`, and register it with `@registry.register("data", "<name>", "default")`:

1. Call `super().__init__(config, num_devices)` and validate any mandatory config fields with `self._assertions(name, required_keys)`.
2. Implement `setup()` (calling `super().setup()` first so `distributed_initialized` is set).
3. Implement `train_dataloader()` returning a PyTorch `DataLoader` with `batch_size=self.config.batch_size` and `collate_fn=self.collate_fn`.
4. Implement `__len__`, `state_dict()`, and `load_state_dict()` (using `_gather_state` / `_restore_state`).

## StreamingDataModule and LabelResolver

For stream-oriented sources, local files, HuggingFace Hub datasets, or synthetic generators, [[file:matformer/data/matformer_data_module.py:StreamingDataModule | StreamingDataModule]] wraps a [[file:matformer/data/streaming_dataset.py:StreamingIterableDataset | StreamingIterableDataset]] and adds shared tokenization, partitioning (`partition_start`, `partition_end`, `head_samples`), live inspection (`sample`, `preview`), offline export (`pretokenize`, `to_mdat`), and automatic label management.

Label management is factored into [[file:matformer/data/streaming_dataset.py:LabelResolver | LabelResolver]] (shared with `MDATDataModule` too). Given a `label_column`, it normalizes missing-value tokens (`missing_label_values`), builds or validates `label2id` / `id2label` (either from config, inherited from the model, or inferred via a scan), computes class distributions (`get_label_distribution`) and class-imbalance weights (`get_class_weights`), and lets the trainer verify that `model.num_classes` matches the dataset before training starts.

## Built-in data modules

Three data modules ship out of the box under [[registry_category:data | `data`]]:

* **[[data/lazy-dataset | `lazy`]]**: streams local files (`jsonl`, `csv`, `conll`, `conllu`, `mdat`) or HuggingFace datasets and tokenizes on the fly, ideal for quick experiments, fine-tuning, and benchmarks.
* **[[data/mdat | `mdat`]]**: Matformer's high-throughput container format with shuffled views, pretokenized chunked streams, range partitions, and resumable multi-GPU iteration for serious pretraining.
* **[[data/generative-dataset | `generative`]]**: synthesizes samples on the fly from declarative SWI-Prolog or Python generators, with live variable overrides and direct `to_mdat()` materialization.
