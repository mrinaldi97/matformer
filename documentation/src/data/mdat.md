---
title: MDAT
sources:
  - matformer/data/mdat/container.py
  - matformer/data/mdat/mdat.py
  - matformer/data/mdat/transforms.py
  - matformer/data/mdat/strategy.py
  - matformer/data/mdat/preprocessing.py
  - matformer/data/mdat/mdat_common.py
  - matformer/data/mdat/splitters/continuous_tensor.py
  - matformer/interface/commands/data.py
  - matformer/interface/commands/mdat.py
  - matformer/data/mdat/tui.py
category_docs: [data]
tutorial:
  - data/mdat-tutorial-text-corpus
  - data/mdat-tutorial-labels-multimodal
---
# MDAT

Matformer comes together with its own dataset format, designed by keeping in mind the need for easily getting a big dataset formed of many independent sub-dataset, as well as the importance in experimental settings to test different tokenization strategies and having different views of the dataset, such as a smaller dataset derived from the main one for ablation studies.

MDAT is a complex and extensible dataset manager that handles all of this for you. To understand how it works, it is important to familiarize with its components.

## Container and datasets

MDAT is the name of the main container. It presents itself as a folder with a specific structure:

```
mdat_container.db
datasets/
views/
shuffling/
pretok/
functions/
```


Each mdat is composed of one to many submdats that live in the `datasets` folder. It is possible to add up to 255 submdats to an mdat or 65535 with the extended mode. The `dsmap_bits` field of the catalog sets the limit: `8` bits for 255 datasets and `16` bits for 65535.

A submdat can be created from many dataset formats such as JSON or [[loading/huggingface | HuggingFace]]. The dataset is automatically split into two files: `data.db`, containing the actual raw data, and `meta.db`, containing the optional metadata for each dataset row. A dataset with heavy metadata does not slow down data loading. Compression is optional.

A submdat can also be a standalone dataset. A standalone dataset is a directory created with [[file:matformer/data/mdat/mdat.py:MDat | MDat.create_standalone(path)]] or with the shell command `new PATH`; it is its own minimal container with one dataset. Any container can link it with `link_dataset(path, alias=...)` or with `link PATH --alias NAME`. The data and the dataset catalog stay in the standalone folder; the host container stores the alias and the view bookkeeping.

## Pretokenization

Once all your submdats are in the mdat, it's time to define a **pretokenization strategy**. You can look at the default pretokenization strategy in the `config/sample_strategy.json` file. If you don't like it, you can write your own custom pretokenization function and store it in the `functions` folder.

Pretokenization strategies are extremely flexible; let's have a look to the default one:

```json
{
  "strategy_name": "Minerva1024",
  "tokenizer_type": "huggingface",
  "tokenizer_name": "sapienzanlp/Minerva-350M-base-v1.0",
  "vocab_size": 32768,
  "bos_token_id": 1,
  "eos_token_id": 2,
  "mask_token_id": null,
  "splitter_class": "split_and_tokenize_by_nltk_sentences_aligned",
  "splitter_init": {"language": "italian"},
  "splitter_arguments": null,
  "modality": "text",
  "chunk_size": 1024,
  "wants_from_db": ["data"],
  "wants_raw": true,
  "returns": ["tokens", "chunks"],
  "required_databases": ["tokens", "chunks"]
}
```

As you can see, the core function called by any pretokenization strategy is the **splitter**, that can be easily customized. The splitter will receive data from the submdat (ex `"data"`, `"meta"` but this can be extended for more complex cases), declare which databases it needs and what it will return to the caller.

The splitter is called with the `document` dictionary as argument, containing the `wants_from_db` data. MDAT expects the keys listed in `returns` to be present in the dictionary returned by the splitter.

If the strategy returns chunks (the most common scenario for transformer training), MDAT takes care of re-joining these chunks according to the model's sequence length. The model's sequence length must be a multiple of `chunk_size`. A change of context length does not require retokenizing the dataset.

The built-in splitters are in [[dir:matformer/data/mdat/splitters | matformer/data/mdat/splitters]]. A custom splitter is a class in the `functions/` folder of the container; `splitter_class` names it.

Soon, MDAT will be expanded to handle multimodal data, such as audio, image or other kind of data.

After you've set a strategy, it's time to pretokenize the dataset. This calls the splitter for each dataset element and caches its result in the `pretok` folder. The `pretok` folder has one subfolder per strategy and dataset. `sync_strategy` pretokenizes only the rows appended after the first pretokenization; `desync` lists the missing ranges.

The shell and the TUI in [[file:matformer/data/mdat/tui.py | matformer/data/mdat/tui.py]] expose the same commands; the [[tools/commands | command reference]] lists them. The shell registers and activates strategies:

```bash
strat-add minerva512 /configs/minerva_512.json
pretok oscar_it --strategy minerva512
set-strategy minerva512 --seq-len 4096
```

`pretok-all` runs a strategy over every dataset. `--procs` sets the worker count and `--resume` continues an interrupted run.

## Views and shuffling

The final steps are to **shuffle** the view and prepare for multi-gpu training (if necessary).

The shuffling doesn't shuffle the actual file. It just creates a very compact file with the permuted indexes of the datasets. This means that it is possible to shuffle the dataset very fastly, without moving any actual data.

This makes possible to create many coexisting **views** of the dataset that can be shuffled and, eventually, pretokenized independently from each other.

A view is a dictionary:

```json
{
  "view_name": "small",
  "selection": {
    "wikipedia": "2G",
    "finepdf": "1G",
    "laws": "500M"
  },
  "shuffle": true
}
```

The `selection` field must include every dataset of the container. Each value can be:

* an integer: the number of documents;
* a float between 0 and 1: a proportion of the documents;
* a string ending in `K`, `M`, `G` or `T`: a size in bytes of the raw `data` field;
* `preserved`: every document;
* `skipped`: no document.

A partial selection forces shuffling. The pointer file is written under `shuffling/<view>.mdat`; its width follows the catalog's `dsmap_bits` and the largest dataset. `use VIEW` activates a view, `shuffle [VIEW]` creates or recreates its pointer file, and `view-add`, `view-del`, `head` and `range` create and remove views.

You can for example create a tiny view:

```json
{
  "wikipedia": "2G",
  "finepdf": "1G",
  "laws": "500M"
}
```

for a fast ablation study; or you can decide to shuffle and pretokenize the complete `default` view (containing all the samples).

For distributed training, `precompute-dist NUM_WORKERS` writes the per-worker lengths once, and `dist-len NUM_DEVICES` returns the length for a given device count. `precompute-dist` uses a highly composite worker count to keep the partitions balanced.

## Iteration

The container can yield documents, tokens, chunks, chunked tokens or recurrent batches:

| Modality | Output |
|----------|--------|
| `document` | raw document, optionally with metadata |
| `raw` | untouched original dictionary (as archived) |
| `text` | string payload, lazily applying the active or default transform function when set |
| `tokens` | pretokenized token stream |
| `chunks` | chunk list |
| `chunked_tokens` | chunks joined to the model sequence length |
| `chunked_for_recurrence` | chunked tokens split into recurrent batches |
| `strategy_default` | the strategy's default output |

`MDATDataModule` uses `chunked_tokens` by default. Its [[dataclass:data.mdat | data section]] contains `mdat_strategy`, `mdat_view`, `iteration_modality`, the batch size and the partition fields.

`export VIEW OUTFILE --limit N` writes a view to JSONL, one document per line. `state-save` and `state-load` store and restore the iteration position.

## Raw structured datasets and transform functions

MDAT supports ingesting a structured dataset by keeping its original, entire dictionary unchanged and archived (`raw=True` in `create_standalone`, `ingest`, `from_file`, or `mdat_writer`), for example:

```json
{"title": "Hello", "messages": [{"user": "foo", "text": "bar"}, {"user": "foo", "text": "bar"}], "id": 1234}
```

This dictionary is always retrievable unchanged with `iteration_modality="raw"`.

You can then register named transformation functions inside the MDAT itself that take this dictionary and return a string (or, in general, data). Because these functions are usually small, they are stored directly in the MDAT catalog and can be sent over RPC and managed from the GUI without changing code.

Pure Python callables or source strings are supported:

```python
def to_text(data):
    output = [f"[T]{data['title']}[/T]"]
    for msg in data["messages"]:
        output.append(f"[P]{msg['user']}: {msg['text']}[/P]")
    return " ".join(output)

container.register_transform_fn("stringify_posts", to_text)
```

For small transformations, supplying a Jinja2 template string (or a `.jinja` file path) is recommended instead:

```jinja2
[T]{{ title }}[/T]
{% for msg in messages %}
[P]{{ msg.user }}: {{ msg.text }}[/P]
{% endfor %}
```

```python
container.register_transform_fn("stringify_posts", template_str, kind="jinja")
```

Once a dataset is ingested as raw, iterating it in `"text"` modality fails (`MissingTransformFunction`) and pretokenization is rejected until a transformation function is registered and active. Once created, a function can be assigned as the dataset's persistent default:

```python
container.set_default_transform_fn("forums", "stringify_posts")
```

This preference persists after the dataset is closed. Iterating the dataset in `"text"` modality then lazily evaluates the transformation function:

```python
container.set_iteration_modality("text")
next(iter(container))["object"]
# "[T]Hello[/T] [P]foo:bar[/P] [P]foo:bar[/P]"
```

Iterating with metadata (`with_meta=True`) also reports `transform_fn` in the returned metadata so you can always see which transformation function was applied.

To switch functions temporarily for the current session without persisting the change into the MDAT catalog:

```python
container.set_transform_fn("forums", "stringify_alternative")
```

When pretokenizing, the strategy uses its own optional `transform_fn`, an explicit `transform_fn=...` override, or the dataset's active/default transformation function. The name of the transformation function that generated the tokenization is recorded in the pretokenization's catalog entry (`pretok_strategy_submdat.transform_fn`), so it is always retrievable (via `stats` / `info_dataset`) and automatically reused by `sync_strategy`.

This saves substantial disk space when starting from a structured data source to produce strings for training or evaluation, and makes datasets recyclable across different formatting templates without expensive full rewrites.

### Portable partial pruning (removed pretokenization DBs)

If you physically remove a `pretok/<strategy>/` folder (or `.dat` file) from an MDAT directory, for example when copying a dataset across machines without unused pretokenizations, opening the container does not fail. At initialization MDAT logs a warning listing any missing pretokenization files on disk; raw data, views, and all remaining strategies stay usable, while attempting to activate or access a pruned strategy raises `FileNotFoundError` loudly (and `check` / `stats` report `MISSING_FILES` / `MISSING`).

## Reading and writing rows from Python

An mdat can be treated like a JSONL file when only the `data` and `meta` databases matter. The two helpers are exported by [[file:matformer/data/mdat/__init__.py | matformer.data.mdat]]:

```python
from matformer.data.mdat import mdat_writer, mdat_reader

with mdat_writer("corpus.mdat", data_column="text") as md:
    for document in documents:
        md.write(document)
```

The writer creates a standalone dataset when the path does not exist. The data column (default `text`) goes into the raw `data` database; every other field is serialized into `meta`. Appending to an existing dataset is the default. If the path is a container with more than one dataset, pass `dataset="NAME"`; a missing dataset is created.

Reading streams in order without loading the dataset into memory:

```python
with mdat_reader("corpus.mdat") as md:
    for document in md:
        print(document)
```

`keys_only=True` reads only the metadata, `include_key=True` adds the sequential row key, and `data_column=...` renames the raw column in the yielded dictionaries. `mdat_writer(..., keys_only=True)` (or `data_column=None`) creates a metadata-only dataset with no `data` database.

### Editing and deleting rows

Keys are sequential integers, so the writer exposes two operations that deliberately break pretokenization:

```python
with mdat_writer("corpus.mdat") as md:
    md.write({"text": "new version", "label": 1}, key=4)   # overwrite row 4
    md.update(7, {"label": 2})                             # partial metadata edit
    md.edit({8: {"label": 3}, 9: {"label": 4}})            # several rows at once
    md.delete([3, 5])                                      # delete and compact keys
```

`delete` physically removes the rows and shifts every following row down, so keys remain `0..len-1`: iteration, views and shuffle files stay consistent. Because the bytes of every key can change, deletion and edit reset the coverage and statistics of every pretokenization strategy; run `sync_strategy` (or `pretok`) again afterwards. Appending new rows does not invalidate existing pretokenization and can be repaired with `sync_strategy`.

## Annotating an mdat

[[tools/commands | annotate]] accepts an mdat folder in addition to JSONL, CSV and CoNLL files. The input can be a standalone dataset or a container plus `--dataset NAME` (or `PATH::NAME`). The output format is chosen automatically: JSONL for file inputs, mdat for mdat inputs; override it with `--format jsonl|mdat`.

```bash
annotate corpus.mdat                       # -> corpus.mdat.annotated.mdat
annotate corpus.mdat -o labels.mdat --keys-only
annotate big_container --dataset train -f jsonl -o predictions.jsonl
```

With `--keys-only` the output is a metadata-only mdat with one record per source row: the original `key` plus the fields returned by the task, without copying the raw documents:

```
key  label
0    A
1    A
2    B
```

The full (non keys-only) output preserves the source metadata and text and adds the predictions to it. In both cases the source key is stored in the `key` field.

## MDAT-saetta

However, this comes with a drawback: even though the fast LMDB is used as datasets' backend, random access is usually much slower than sequential access. Mdat is great for experimentations, but it could become a bottleneck on some systems. In this case, the solution is **"Mdat-saetta"**!

A pretokenized, sharded and shuffled view can indeed be exported to a compact "saetta" file, ready to be read sequentially. *(Feature easy to implement but still WIP)*

## Commands

The MDAT shell is started with `python -m matformer.data.mdat.tui PATH`. The generated command list is in [[tools/commands | Commands]].

---

## Canonical Terminology & Architecture

MDAT separates **raw storage** from **training composition** using two first-class folder types:

| Term | Class | Role |
|------|-------|------|
| **Standalone dataset** | [[file:matformer/data/mdat/mdat.py:MDat \| MDat]] | Self-contained dataset folder holding raw LMDB stores (`data.dat`, `meta.dat`, plus optional multimodal column DBs), its pretokenization strategies under `pretok/`, and its own minimal container catalog so it can be shuffled, viewed, and trained directly. |
| **Container** | [[file:matformer/data/mdat/container.py:MDatContainer \| MDatContainer]] | Composition folder that **links** one or more standalone `MDat` folders via relative paths and owns views, shuffle pointer files (`shuffling/<view>.mdat`), and distributed precomputes. |
| **Link** | `link_dataset` / `relink_dataset` / `unlink_dataset` | Relative reference from an `MDatContainer` to an external standalone `MDat` folder under a local alias. Nothing is duplicated on disk; multiple containers can share the same standalone `MDat` folders. |
| **View** | `register_new_view` / `create_head_view` / `create_range_view` | Named subset and mixing recipe over the container's datasets (`preserved`, `skipped`, document count, proportion, or raw byte target), backed by a compact pointer file. |
| **Strategy** | [[file:matformer/data/mdat/strategy.py:PretokenizationStrategy \| PretokenizationStrategy]] | Tokenizer (or continuous tensor splitter) + chunking rule whose outputs are cached once per dataset under `pretok/<strategy>/<dataset>/`. |

Legacy code and SQLite tables retain `submdat` identifiers internally for on-disk backward compatibility with older catalogs; all Python APIs, commands, and docs standardize on `MDat` (dataset) and `MDatContainer` (container). Legacy internal datasets stored directly inside a shared container remain supported and are tagged `# LEGACY_INTERNAL_COMPAT`.

### Portable Relative Paths & Relocation

When `container.link_dataset(path, alias=...)` registers a standalone `MDat`, the stored path is relative:

1. Relative to `MATFORMER_MDAT_ROOT` when the dataset lives under it.
2. Otherwise relative to the container folder itself.

At load time, `_resolve_linked_path` checks `MATFORMER_MDAT_ROOT`, the container folder, `MATFORMER_ASSETS`, and `$MATFORMER_ASSETS/mdat`. Moving an entire dataset tree between machines only requires updating `MATFORMER_MDAT_ROOT`. If a single dataset folder moves independently, update its link in place with `container.relink_dataset(alias, new_path)` (or shell command `relink ALIAS NEW_PATH`).

### Usability Shortcuts

- `MDat.from_file(path, source, ...)` creates a standalone `MDat`, ingests a file, optionally registers/runs a strategy, and shuffles `default` in one call.
- `container.summary()` (shell: `summary`) returns a structured health report covering datasets, views, strategies, link sync status, and pretokenization gaps.
- `container.remove_dataset(name, auto_repair=True)` or `container.unlink_dataset(alias, auto_repair=True)` removes a dataset and immediately rebuilds affected shuffle files.
- `container.register_new_view(view_dict, default_action="skipped")` lets you specify only the datasets you want to include without enumerating every skipped dataset.
- Shell command `prepare SOURCE --strategy NAME ...` ingests, pretokenizes, and shuffles in one step, and `check` returns a structured table of link issues, stale shuffles, and desynced strategies.

## Checkpointing & Distributed Resume (`state_dict` / `load_state_dict`)

`MDatContainer.get_state_dict()` and `restore_state_dict()` (wired through `MDATDataModule.state_dict()` / `load_state_dict()`) provide exact, JSON-serializable mid-epoch resume:

- **Single-chunk granularity**: both `chunked_tokens` / `chunked_features` (at any `chunk_multiplier`) and `chunked_for_recurrence` record the exact active document index (`current_doc_index` / `_recurrent_doc_indices`) and chunk cursor (`current_chunk_step` / `_recurrent_steps`). Resuming mid-document reloads that exact document and continues from the very next chunk with zero skipped or repeated chunks.
- **Lossless world-size changes**: when a checkpoint saved with `W_old` ranks is restored on `W_new` ranks (e.g. `1 -> 2`, `2 -> 4`, `4 -> 2`, `4 -> 1`), `restore_distributed_state_dict()` computes the global document watermark across all saved ranks, collects every unfinished mid-document `(doc_index, chunk_step)` and every unseen document below the watermark, distributes them deterministically round-robin across the `W_new` new ranks, and resumes normal `doc_index % W_new == rank` partitioning from the watermark onward. Every remaining chunk in the epoch is yielded **exactly once** with zero data loss and zero duplication.
- **Clean epoch boundaries**: `_skip_reinit` is consumed once on the resumed epoch so subsequent epochs automatically restart from index 0.

## Labels, Metadata Flow & LazyDataset Conversion

Label fields (`task`, `label_column`, `label2id`, `id2label`, `scan_labels`, `missing_label_values`) and `varlen_strategy` live on the base [[dataclass:data.mdat | DataConfig]], shared identically by `LazyDataModule` and `MDATDataModule` via `LabelResolver`:

- **Document-level classification & regression**: set `task: sentence-level` (or `regression`) and `label_column: ...` in `MDATDataModuleConfig`. Labels are read from each document's `meta` DB, validated or inferred into `label2id`/`id2label`, repeated on every chunk of that document, and emitted in `TensorDC.attributes["labels"]`. Rows with missing label values are skipped automatically. `MDATDataModule` exposes `get_label_maps()`, `get_label_info()`, `get_num_labels()`, `get_label_distribution()`, and `get_class_weights()`.
- **Token-level labels**: strategies that emit a `token_labels` DB slice those labels with the exact same chunk ranges as `tokens` (padding special tokens with `IGNORE_INDEX`) and place them in `TensorDC.following_attributes["labels"]`.
- **Contrastive & interpretability metadata flow**: set `keep_metadata: true` or `metadata_columns: [harmful, category, ...]` to pass selected metadata fields into `TensorDC.attributes["metadata"]`. Because MDAT flattens `meta` keys at collation time just like `LazyDataset`, `batch.meta("category")` and `batch.meta_tensor("harmful")` work identically across both data modules (for `ActivationStore`, contrastive probes, and plugins).
- **Converting a `LazyDataset` to `MDat`**: call `lazy_dm.to_mdat(output_path, shuffle=True, ...)` to materialize any JSONL/CSV/HF/CoNLL lazy dataset (preserving raw text, labels, and metadata) directly into a standalone `MDat` folder, optionally pretokenizing and shuffling it in the same step.

## Multimodal Columns & Continuous Tensor Chunking

MDAT supports storing non-text modalities alongside text and metadata through [[file:matformer/data/mdat/mdat_common.py:ColumnSpec | ColumnSpec]], stored in each extra LMDB database's `database_ref.extra_data` JSON slot with zero overhead for text-only datasets:

```python
from matformer.data.mdat import ColumnSpec, mdat_writer, mdat_reader

specs = [
    ColumnSpec(name="audio_latents", kind="tensor", dtype="float32", shape=[-1, 128], modality="audio", modality_id=1),
    ColumnSpec(name="clip_emb", kind="tensor", dtype="float16", shape=[768], modality="image", modality_id=2),
    ColumnSpec(name="raw_clip", kind="file", file_mode="blob"),
]
```

Supported `ColumnSpec.kind` values:

| Kind | Storage | Notes |
|------|---------|-------|
| `tensor` | Extra LMDB DB | Fixed shapes (`[768]`) store headerless C-contiguous bytes; variable shapes (`None` or `[-1, D]`) prepend a compact shape header. Accepts NumPy arrays or PyTorch tensors. |
| `bytes` | Extra LMDB DB | Raw binary payload stored verbatim. |
| `file` | Extra LMDB DB | `file_mode="blob"` reads and stores file bytes inside LMDB; `file_mode="path"` stores a portable relative path. |
| `text` / `json` | Extra LMDB DB | Additional UTF-8 text or JSON columns outside `data`/`meta`. |

### Continuous Autoencoder Tensor Chunking & Modality Masks

Long continuous sequences (e.g. `[T, D]` frames from an audio or vision autoencoder) can be pretokenized and chunked with the built-in `chunk_continuous_tensors` (`ContinuousTensorSplitter`) splitter using `tokenizer_type: "none"`:

- Stores `features` + `chunks` (+ optional `token_modality_ids`) in the standard `pretok/` cache.
- Iterates with `iteration_modality: "chunked_features"` (or `"chunked_tokens"`), supporting `chunk_multiplier`, `max_seq_len` truncation, and both `UnpaddedTensor` (`[total_T, D]`) and `PaddedTensor` (`[B, max_seq_len, D]`) collation.
- `token_modality_ids` rides in `TensorDC.following_attributes["token_modality_ids"]` so `.pad()` and `.unpad()` keep per-element modality IDs aligned with tokens or feature frames.
- `modality_mask: true` in `MDATDataModuleConfig` emits a per-sample boolean presence mask over the container's `modalities` vocabulary in `TensorDC.attributes["modality_mask"]` (`[B, M]`).

## Environment Variables

All MDAT tuning defaults live in [[file:matformer/utils/env_variables.py | matformer/utils/env_variables.py]] and can be overridden via environment variables:

- Paths & compression: `MATFORMER_MDAT_ROOT`, `MATFORMER_ASSETS`, `USE_ZLIB`, `MATFORMER_MDAT_COMPRESSION_RETRIES`.
- LMDB sizing & growth: `MATFORMER_MDAT_LMDB_MAP_SIZE`, `MATFORMER_MDAT_STORAGE_MAP_SIZE`, `MATFORMER_MDAT_PRETOK_MAP_SIZE`, `MATFORMER_MDAT_MIN_MAP_SIZE`, `MATFORMER_MDAT_LMDB_BATCH_SIZE`, `MATFORMER_MDAT_MAP_SIZE_HEADROOM`, `MATFORMER_MDAT_PRETOK_DISK_MULTIPLIER`, `MATFORMER_MDAT_INGEST_MAP_MULTIPLIER`. (LMDB also auto-grows `map_size` on `MapFullError`.)
- Ingestion, pretokenization & iteration: `MATFORMER_MDAT_MIN_DOC_BYTES`, `MATFORMER_MDAT_CHECKPOINT_EVERY`, `MATFORMER_MDAT_PRETOK_BATCH_SIZE`, `MATFORMER_MDAT_MAX_PRECOMPUTED_MULTIPLIER`, `MATFORMER_MDAT_PREFETCH_BUFFER`, `MATFORMER_MDAT_PREFETCH_TIMEOUT`, `MATFORMER_MDAT_DSMAP_BITS`, `MATFORMER_MDAT_DIST_WORKERS`, `MATFORMER_MDAT_EXACT_RESUME_SCAN_LIMIT`, `MATFORMER_MDAT_PREVIEW_MAX_BYTES`, `MATFORMER_MDAT_PEEK_CHARS`.

## Tutorials

- [[data/mdat-tutorial-text-corpus | Tutorial 1: Text Corpus Ingestion, Pretokenization, Views & Distributed Resume]]
- [[data/mdat-tutorial-labels-multimodal | Tutorial 2: Labelled, Contrastive & Multimodal Tensor Datasets with MDAT]]
