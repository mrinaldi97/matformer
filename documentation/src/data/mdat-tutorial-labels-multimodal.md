---
title: "MDAT Tutorial: Labels, Contrastive Metadata & Multimodal Tensors"
short_description: train on labelled or contrastive datasets, convert LazyDataset to MDAT, and chunk continuous multimodal tensors.
sources:
  - matformer/data/mdat/mdat_common.py
  - matformer/data/mdat/splitters/continuous_tensor.py
  - matformer/data/matformer_data_module.py
  - matformer/data/lazy_dataset.py
---
# MDAT Tutorial: Labels, Contrastive Metadata & Multimodal Tensors

This tutorial shows how to use MDAT for supervised classification/regression, contrastive interpretability with `metadata_columns`, converting a `LazyDataset` to `MDat`, and storing/chunking continuous multimodal tensors (such as audio or vision autoencoder latents).

## 1. Convert a labelled `LazyDataset` into an `MDat`

Any JSONL, CSV, HuggingFace, or CoNLL dataset configured with `LazyDataModuleConfig` can be materialized into a standalone `MDat` with `to_mdat()`, preserving text, labels, and metadata:

```python
from matformer.data.matformer_data_module import LazyDataModule
from matformer.dataclasses.data_dataclasses import LazyDataModuleConfig

lazy_cfg = LazyDataModuleConfig(
    data_root="data/contrastive_pairs.jsonl",
    file_format="jsonl",
    text_column="text",
    task="sentence-level",
    label_column="harmful",
)
lazy_dm = LazyDataModule(lazy_cfg)
summary = lazy_dm.to_mdat(
    "mdats/contrastive",
    shuffle=True,
    strategy_name="minerva512",
    strategy_dict=strategy,
    pretokenize=True,
)
print(summary)
```

## 2. Stream labels and contrastive metadata through `MDATDataModule`

`MDATDataModuleConfig` inherits all label fields (`task`, `label_column`, `label2id`, `id2label`, `scan_labels`, `missing_label_values`) and metadata filters (`keep_metadata`, `metadata_columns`) from `DataConfig`:

```python
from matformer.data.matformer_data_module import MDATDataModule
from matformer.dataclasses.data_dataclasses import MDATDataModuleConfig

cfg = MDATDataModuleConfig(
    data_root="mdats/contrastive",
    mdat_strategy="minerva512",
    iteration_modality="chunked_tokens",
    max_seq_len=512,
    batch_size=16,
    task="sentence-level",
    label_column="harmful",
    metadata_columns=["harmful", "positive", "topic"],
)
dm = MDATDataModule(cfg, num_devices=1)
dm.setup()

print("Label maps:", dm.get_label_maps())
print("Class weights:", dm.get_class_weights())

batch = next(iter(dm.train_dataloader()))
labels = batch.attributes["labels"]         # [B] torch.long (repeated on each chunk)
harmful = batch.meta_tensor("harmful")      # [B] torch.Tensor for contrastive directions
topics = batch.meta("topic")                # list[str]
```

Only the columns listed in `metadata_columns` are carried in `TensorDC.attributes["metadata"]`, keeping batches lean while enabling `ActivationStore`, plugins, and contrastive direction extraction identically across `LazyDataModule` and `MDATDataModule`.

## 3. Store tensors and binary files with `ColumnSpec`

Define extra LMDB columns via `ColumnSpec` when creating a dataset or opening `mdat_writer`. Fixed shapes store headerless C-contiguous bytes; variable shapes (such as `[-1, D]` frame sequences) automatically store a compact shape header:

```python
import numpy as np
from matformer.data.mdat import ColumnSpec, mdat_writer, mdat_reader

specs = [
    ColumnSpec(name="audio_latents", kind="tensor", dtype="float32", shape=[-1, 64], modality="audio", modality_id=1),
    ColumnSpec(name="clip_emb", kind="tensor", dtype="float16", shape=[768], modality="image", modality_id=2),
    ColumnSpec(name="thumbnail", kind="bytes"),
]

with mdat_writer("mdats/multimodal", data_column="text", modality="text", columns=specs) as w:
    for i in range(100):
        w.write({
            "text": f"Clip {i} transcript with metadata.",
            "label": i % 2,
            "audio_latents": np.random.randn(40 + i, 64).astype(np.float32),
            "clip_emb": np.random.randn(768).astype(np.float16),
            "thumbnail": b"\x89PNG...",
        })

with mdat_reader("mdats/multimodal") as r:
    row = next(iter(r))
    print(row["audio_latents"].shape, row["clip_emb"].shape, len(row["thumbnail"]))
```

For non-text-only datasets (such as audio-only or vision-only feature corpora), pass `data_column=None` (or omit `'data'` from `db_types`): ingestion relaxes text-only length filters automatically.

## 4. Chunk continuous autoencoder sequences & emit modality masks

Long continuous sequences (`[T, D]`) use the built-in `chunk_continuous_tensors` splitter with `tokenizer_type: "none"`:

```python
from matformer.data.mdat import MDat

ds = MDat.open_standalone("mdats/multimodal", readonly=False)
audio_strategy = {
    "strategy_name": "audio_ae_16",
    "tokenizer_type": "none",
    "tokenizer_name": "",
    "splitter_class": "chunk_continuous_tensors",
    "splitter_init": {"dtype": "float32", "modality_id": 1},
    "modality": "audio",
    "chunk_size": 16,
    "wants_from_db": ["audio_latents"],
    "wants_raw": True,
    "returns": ["features", "chunks", "token_modality_ids"],
    "supports_batch": True,
    "required_databases": ["features", "chunks", "token_modality_ids"],
}
ds.container.register_strategy("audio_ae_16", audio_strategy)
ds.pretokenize("audio_ae_16", parallel=False)
ds.shuffle("default")
ds.container.close()
```

Load it with `MDATDataModule` at any multiple of `chunk_size` (e.g. `max_seq_len=32` joins two 16-frame chunks):

```python
cfg = MDATDataModuleConfig(
    data_root="mdats/multimodal",
    mdat_strategy="audio_ae_16",
    iteration_modality="chunked_features",
    max_seq_len=32,
    batch_size=8,
    extra_columns=["clip_emb"],
    modality_mask=True,
    varlen_strategy="unpadding",
)
dm = MDATDataModule(cfg, num_devices=1)
dm.setup()

batch = next(iter(dm.train_dataloader()))
print(batch.tensor.shape)                              # [total_frames, 64] float32
print(batch.following_attributes["token_modality_ids"])  # [total_frames] int64
print(batch.attributes["modality_mask"])               # [B, M] bool
print(batch.attributes["clip_emb"].shape)              # [B, 768] float16

# Padding and unpadding keep token_modality_ids aligned automatically:
padded = batch.pad()
assert padded.tensor.shape[:2] == padded.following_attributes["token_modality_ids"].shape
```
