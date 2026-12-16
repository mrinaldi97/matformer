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

The [[file:matformer/data/matformer_data_module.py:MatformerDataModule | MatformerDataModule]] is the base module that produces batches for both the [[training/trainer | trainer]] and [[tasks/index | task]] systems. 
This module is inherited by modules designed to deal with specific datasets types, and it is easy to add a new one to support different data types. Each datamodule is registered in the [[registry_category:data | `data`]] category of the registry. Because `data` is a `MatformerMultiConfig` section, a single YAML file can declare as many named datasets as needed (`train`, `val`, `test`, extra benchmark splits) and link them by name to their corresponding training/task (`ref_data`).

Rather than forcing every data source into one rigid storage format, Matformer factors the common mechanics, configuration inheritance, batch collation into [[components/tensors | TensorDC]], label resolution, and distributed checkpointing, into two abstract base layers (`MatformerDataModule` and `StreamingDataModule`).

## MatformerDataModule

To understand how to work with [[file:matformer/data/matformer_data_module.py:MatformerDataModule | MatformerDataModule]], it is important to keep note that its  `DataConfig` links to the `model`, `tokenizer`, and `training` sections, so that they are accessible from inside the datamodule to gather information: if `max_seq_len` is omitted in the data section, the data module automatically inherits `model.max_position_embeddings`; when initialized in training mode, it inherits `device_count`, `varlen_strategy`, and `batch_size` from `training`.
The **(`__len__`)** method must return the number of examples belonging to the current rank (already divided by world size). The trainer uses this to compute total training steps; returning `0` means the length is unknown and automatically disables LR scheduling.
`state_dict()` and `load_state_dict()` are used to save and restore the position of the DataLoader on rank 0 when saving a checkpoint, to allow restarting from an interrupted training/task..


### Understanding the `collate_fn`
The `MatformerDataModule.collate_fn` handles the preparation of the inputs for the downstream jobs, by handling:

* **Unpadding / Padding**: when `varlen_strategy == "unpadding"` (the default for training), it concatenates all real tokens into a flat [[components/tensors#classes | UnpaddedTensor]] with `cu_seqlens` and `indices`; otherwise it produces a [[components/tensors#classes | PaddedTensor]] padded to `max_seq_len` with a boolean `padding_mask` (`True` = padding).
* **Labels**: for sequence-level tasks (`sentence-level`, `regression`), labels are stacked into `attributes["labels"]` (`long` or `float32`). For `token-level` tasks, per-token labels are verified for exact token alignment and placed in `following_attributes["labels"]` (padded with `IGNORE_INDEX` in padded mode) so they automatically follow every pad, unpad, or reverse operation.
* **Document boundaries and metadata**: an item's `is_same_document` flag becomes `attributes["same_document_mask"]`, `keep_metadata: true` (or `metadata_columns`) preserves per-item dicts in `attributes["metadata"]` (used by [[components/stores | ActivationStore]] and annotation tasks), `extra_columns` are stacked when uniformly shaped or kept as lists, and `token_modality_ids` / `modality_mask` are routed into `following_attributes` and `attributes` respectively.
* **Distributed rank termination**: if a rank exhausts its stream early while other ranks are still running, setting `worker_has_finished: True` on the item tags `attributes["worker_has_finished"] = True` so the wrapper produces a zero-loss no-op step instead of deadlocking DDP.

### Writing a custom data module

To add a new data pipeline into Matformer, subclass `MatformerDataModule` (or `StreamingDataModule` if your source is an iterable stream), pair it with a `DataConfig` subclass via `@registry.register_dataclass("data", "<name>")`, and register it with `@registry.register("data", "<name>", "default")`:

1. Call `super().__init__(config, num_devices)` and validate any mandatory config fields with `self._assertions(name, required_keys)`.
2. Implement `setup()` (calling `super().setup()` first so `distributed_initialized` is set).
3. Implement `train_dataloader()` returning a PyTorch `DataLoader` with `batch_size=self.config.batch_size` and `collate_fn=self.collate_fn`.
4. Implement `__len__`, `state_dict()`, and `load_state_dict()` (using `_gather_state` / `_restore_state`).

## StreamingDataModule and LabelResolver

For stream-oriented sources, local files, HuggingFace Hub datasets, or synthetic generators, [[file:matformer/data/matformer_data_module.py:StreamingDataModule | StreamingDataModule]] wraps a [[file:matformer/data/streaming_dataset.py:StreamingIterableDataset | StreamingIterableDataset]] and adds shared tokenization, partitioning (`partition_start`, `partition_end`, `head_samples`), live inspection (`sample`, `preview`), offline export (`pretokenize`, `to_mdat`), and automatic label management.

Label management is factored into [[file:matformer/data/streaming_dataset.py:LabelResolver | LabelResolver]] (shared with `MDATDataModule` too). Given a `label_column`, it normalizes missing-value tokens (`missing_label_values`), builds or validates `label2id` / `id2label` (either from config, inherited from the model, or inferred via a scan), computes class distributions (`get_label_distribution`) and class-imbalance weights (`get_class_weights`), and lets the trainer verify that `model.num_classes` matches the dataset before training starts.
