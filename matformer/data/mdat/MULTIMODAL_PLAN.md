# MDAT Multimodal Plan

## Verdict

The good news: MDAT already has most of the primitives you need. The missing part is not a new storage engine, it is a **thin column and stream routing layer**. Today three places hard-code `data` + `meta`:

- `_encode_record` / `_write_one` / `_write_documents`
- `_compose_return` / `set_default_wanted`
- `set_iteration_modality` / `__next__`

Everything else already generalizes:

- `db_types` in `create_submdat` / `add_submdat` already creates arbitrary LMDB databases.
- `submdat_database.is_extra` already names extra storage roles.
- `database_ref.extra_data` is already a free-form JSON slot.
- Strategies already declare arbitrary `required_databases` and `returns`.
- `prepare_extra_data_for_storage` already handles `bytes`, `str`, `np.ndarray`, and JSON.
- The pretokenization worker already writes arbitrary extra output DBs.

So the fastest path is to **stop treating "data" and "meta" as special cases** and expose a small `ColumnSpec` abstraction on top of what exists. The same abstraction then extends naturally to true multimodal streams.

## 1. Labels: nearly free

Key insight: labels are already ingested. `_write_documents` pops only `data_key` and serializes every other field into `meta`. So a `label` field is already stored, with no ingestion or schema change.

Fastest path:

1. Move the label fields from `LazyDataModuleConfig` to the base `DataConfig`:
   - `task`
   - `label_column`
   - `label2id`
   - `id2label`
   - `scan_labels`
   - `missing_label_values`
2. Extract the label resolver from `LazyIterableDataset` into a small shared helper (`LabelResolver`), or reuse its methods directly.
3. In `MDATDataModule.collate_fn`, labels are already consumed via `item.get('labels')`; the only missing piece is producing that key.
4. In `MDatContainer.__next__`, attach labels to the returned dict:
   - document-level label: repeat it on every chunk of that document;
   - token-level label: later, slice it with the same chunk ranges.

Bootstrap option, zero MDAT changes:

- set `keep_metadata: true`;
- in `MDATDataModule.collate_fn`, read `item['metadata'][label_column]`;
- map it with the shared resolver.

That works immediately for sentence-level/regression labels, but ships the whole metadata dict with every chunk. The cleaner version is a dedicated top-level `labels` key emitted by the container.

Important: `MDATDataModuleConfig` currently does not inherit label fields, so step 1 is required either way.

## 2. Files and float tensors: use extra LMDB columns

Do **not** put tensors in `meta`: `orjson` cannot serialize `bytes`/`ndarray`, and large float lists in JSON are slow.

Fastest integration path:

### 2.1 Add a `ColumnSpec`

Something like:

```python
ColumnSpec(
    name="vision_features",
    kind="tensor",        # text | json | bytes | file | tensor
    dtype="float16",
    shape=[768],
    storage="vision_features",   # LMDB role name
    source_key="clip_features",
    per_chunk=False,
)
```

Store the spec JSON in `database_ref.extra_data` for raw and pretokenized databases. This reuses an existing field, needs no new table, and is backward compatible because it is normally `NULL`.

### 2.2 Generalize ingestion

Replace the hard-coded data/meta write with a column loop:

- `data` -> text/blob as today;
- `meta` -> scalar labels and JSON metadata as today;
- `vision_features` -> `np.asarray(...).tobytes(order="C")`;
- `image_bytes` / `file` -> raw bytes;
- `image_path` -> string in meta, optional file DB.

Touch points:

- `_encode_record`
- `_write_one`
- `_write_documents`
- `MDatWriter.write`

### 2.3 Generalize reading

Extend `_compose_return` and `set_iteration_modality` so requested extra columns are decoded from their `ColumnSpec`:

- tensor: `np.frombuffer(value, dtype=spec.dtype).reshape(spec.shape)`;
- file/bytes: raw bytes;
- text: decode UTF-8;
- json: `orjson.loads`.

Then `__next__` can return:

```python
{
    "object": tokens,
    "modality": "text",
    "labels": ...,
    "vision_features": ...,
    "image_bytes": ...,
    "metadata": ...,
}
```

No new storage concept: the extra DBs already exist in `create_submdat(db_types=...)`.

### 2.4 Pretokenization

No engine change is needed:

- a splitter can return `"vision_features": np.ndarray(...)`;
- `prepare_extra_data_for_storage` already serializes ndarrays;
- the worker already writes arbitrary extra return DBs;
- the strategy already supports `required_databases=["tokens", "chunks", "vision_features"]`.

You only need to record dtype/shape in the column spec and expose the extra column during iteration.

### 2.5 Files

Two modes, choose per column:

- `file` with storage `blob`: MDAT owns the bytes in an extra LMDB DB. Good for small media, self-contained datasets.
- `file` with storage `path`: MDAT stores only a path/URI in meta. Better for very large media and 1 TB corpora; the loader opens the file on demand.

For true portability, path mode needs the same relative-root treatment you already use for linked datasets / assets.

## 3. True multimodal datasets

This is the supplemental case. It does not require a different storage engine; it requires one more generalization: **a document is a collection of named streams, not one text blob plus metadata**.

### 3.1 Dataset shapes to support

1. **Monomodal**: one stream only (`text` or `audio` or `image`).
2. **Multi-monomodal**: a view or batch contains documents from different single-modality datasets, for example a text submdat and an image submdat. Each sample still has one stream, but the batch can mix modalities.
3. **True multimodal**: one document has several streams, for example `text + audio`, `text + image`, `text + audio + image`, or video with frames and audio.

The same manifest and iteration path should serve all three, with the simple cases being degenerate cases of the general one.

### 3.2 Core abstraction: `StreamSpec`

`ColumnSpec` from section 2 becomes the degenerate case of `StreamSpec`.

```python
StreamSpec(
    name="audio",              # stream name inside the document
    modality="audio",          # canonical modality name
    modality_id=1,             # compact integer used in masks
    kind="discrete",           # text | discrete | continuous | file | raw_bytes
    source="audio_path",       # source field in the input record
    storage="audio_bytes",     # raw storage DB, if any
    encoder="encodec",         # pretokenizer / autoencoder name
    dtype="float32",           # for continuous streams
    shape=[80],                # per-element shape, for continuous streams
    vocab_offset=None,         # optional, for a shared token id space
    per_chunk=False,           # document-level or chunk-aligned output
)
```

A dataset manifest declares:

- the stream list;
- the canonical modality vocabulary (`text=0, audio=1, image=2, ...`);
- the mixing mode (`single`, `concat`, `parallel`, later `interleave`);
- optional per-stream chunking and alignment rules.

Example:

```yaml
modalities:
  text: 0
  audio: 1
  image: 2

streams:
  text:
    kind: text
    source: text
    encoder: gettone
    modality_id: 0
  audio:
    kind: file
    source: audio_path
    storage: audio_bytes
    encoder: encodec
    modality_id: 1

mix:
  mode: concat          # single | concat | parallel | interleave
  order: [text, audio]
```

### 3.3 Storage model

Raw storage:

- primary text remains `data`;
- `meta` keeps labels, stream descriptions, lengths, file names, mime types, and other JSON-safe fields;
- extra raw roles hold bytes or tensors:
  - `audio_bytes`, `image_bytes`, `video_frames`;
  - `audio_features`, `vision_features`, etc.;
  - or path strings in `meta` when `file` mode is `path`.

Pretokenized storage:

- unified discrete mode: `tokens`, `chunks`, `token_modality_ids`;
- parallel stream mode: per-stream roles such as `text_tokens`, `text_chunks`, `audio_tokens`, `audio_chunks`;
- optional document-level roles: `modality_mask`, `stream_lengths`;
- optional continuous roles: `audio_features`, `vision_features`.

The existing `submdat_database.is_extra` and `database_ref.extra_data` mechanisms are sufficient for all of these.

### 3.4 Suitable input formats

Support three input shapes without changing the storage engine:

1. **Manifest JSONL** (recommended for large corpora):

```json
{"id":"1","text":"...","audio_path":"/data/a/1.wav","label":"news"}
{"id":"2","text":"...","image_path":"/data/i/2.png","label":"sport"}
```

The dataset manifest maps `text`, `audio_path`, `image_path` to streams and says which fields are files, which are text, and which encoders to use.

2. **Document bundle directories**:

```text
doc_0001/
  text.txt
  audio.wav
  image.png
  meta.json
```

A bundle iterator can discover files by name convention and feed the same stream manifest.

3. **Already encoded inputs**:

```json
{"text_tokens":[...],"text_chunks":[[0,12]],"audio_tokens":[...],"audio_chunks":[[0,50]]}
```

This is important for autoencoders: if features or audio tokens were computed offline, ingestion should be able to write them directly into the pretokenized-side roles, without re-running the encoder.

For HuggingFace datasets, a small converter maps HF columns (including `PIL.Image`, `Audio`, arrays) onto the same stream manifest.

### 3.5 Pretokenization for multimodal

Fastest path: **one multi-stream strategy per dataset**, not one strategy per stream.

The strategy receives the document with all requested raw streams (`wants_from_db = ["data", "audio_bytes", ...]`) and returns all encoded streams in one pass:

```python
{
    "tokens": [...],                    # unified discrete sequence, concat mode
    "chunks": [(0, n), ...],
    "token_modality_ids": [...],        # aligned with tokens
    "stream_lengths": {"text": 120, "audio": 300},
    "modality_mask": [True, True, False],
}
```

Or, in parallel mode:

```python
{
    "text_tokens": [...], "text_chunks": [...],
    "audio_tokens": [...], "audio_chunks": [...],
    "modality_mask": [True, True, False],
}
```

This reuses the existing strategy manifest, `required_databases`, `returns`, splitter registry, and worker. The splitter is simply multimodal-aware: it can hold several encoders and emit several named outputs.

Per-stream strategies are more flexible but require coordinating several pretokenization databases and several chunk streams. That is a larger change and is not needed for the first multimodal implementation.

### 3.6 Modality masks and ids

Use two compact representations, both requested only when needed:

1. **Per-sequence mask**:

```python
"modality_mask": [True, True, False]   # over the dataset's modality registry
# or, more compact:
"present_modalities": [0, 1]
```

2. **Per-element ids** for a unified discrete sequence:

```python
"token_modality_ids": [0, 0, 0, 1, 1, 1, 1]
```

Rules:

- `token_modality_ids` has exactly the same length as `tokens`;
- it is chunked and sliced exactly like `tokens`;
- it travels as a following attribute in `UnpaddedTensor`/`PaddedTensor`, so padding and unpadding stay aligned;
- `modality_mask` is a sample-level property and is repeated on every chunk of that document;
- `stream_lengths` and `stream_offsets` let the model split a concatenated sequence if it needs to;
- for continuous streams, use `feature_modality_ids` per frame/vector or a per-stream presence mask.

Do not store a dense one-hot `[seq_len, num_modalities]` mask by default. Store compact ids, and derive one-hot tensors in `collate_fn` if a model wants them.

### 3.7 Chunking and alignment

The key reuse: **unified discrete sequences keep the existing `tokens` / `chunks` machinery**.

- `token_modality_ids` is stored once per document and sliced with the same chunk ranges as `tokens`.
- token-level labels get the same treatment.
- document-level labels and `modality_mask` are repeated on every chunk.

For parallel streams:

- each stream has its own `tokens` / `chunks`;
- the container yields a dict of chunked streams plus `modality_mask`;
- the data module pads and collates each stream independently.

The current chunked iterator already knows how to slice one token sequence by chunk ranges. The multimodal work is to apply the same slicing to aligned columns (`token_modality_ids`, token labels) and to add a parallel-stream modality for independent streams.

### 3.8 Token vocabularies

When concatenating discrete streams, token ids from different tokenizers can collide.

Two valid designs:

1. **Local ids plus modality ids** (recommended): each stream keeps its own local token ids; `token_modality_ids` tells the model which embedding table to use. No vocabulary rewriting is needed.
2. **Global ids with offsets**: assign disjoint ranges with `vocab_offset` per stream and add the offset at ingestion or in the model. This requires the model to know the global vocabulary layout.

The data layer should support both, but store local ids plus modality ids by default. This keeps tokenizers independent and avoids silent collisions.

### 3.9 Labels in multimodal datasets

- Document-level labels live in `meta` and are repeated on every chunk.
- Token-level labels live in an aligned column and are sliced with `tokens` and `token_modality_ids`.
- Per-stream labels are just another stream or metadata field; for example, a transcript is a text stream, not a special case.
- Missing labels continue to use the existing `missing_label_values` and `IGNORE_INDEX` behaviour.

### 3.10 Reporting and validation

The dataset must be able to report, on request:

- per-stream token counts, chunk counts, and feature shapes;
- the modality vocabulary and the mix mode;
- how many documents contain each modality;
- missing or malformed streams;
- whether `token_modality_ids` length matches `tokens` length;
- whether chunk ranges cover the sequence exactly;
- whether `stream_lengths` sums to the unified length;
- whether `modality_mask` agrees with `present_modalities`.

Add these to `stats`, `info_dataset`, `peek`, and `check`. The existing `check` and `stats` commands are the natural homes.

## 4. Recommended order

1. **Labels bootstrap**: move label fields to `DataConfig`, reuse the label resolver, emit `labels` from `__next__`. No storage change.
2. **ColumnSpec and ingestion/reading routing**: tensors and files as extra columns. No strategy engine change.
3. **Iteration exposure**: document-level extra columns and labels attached to chunks.
4. **Unified multimodal**: stream manifest, `concat` mode, `token_modality_ids`, `modality_mask`, per-stream stats.
5. **Parallel and continuous streams**: per-stream token/chunk columns, feature streams, independent collation.
6. **File path mode / external media store** when corpus size demands it.

## 5. Main files and touchpoints

- `matformer/dataclasses/data_dataclasses.py`
  - move label fields to `DataConfig`;
  - add stream manifest fields to `MDATDataModuleConfig`.
- `matformer/data/lazy_dataset.py`
  - extract reusable label resolution.
- `matformer/data/matformer_data_module.py`
  - extend `MDATDataModule.collate_fn` for labels, `token_modality_ids`, and parallel streams.
- `matformer/data/mdat/mdat.py`
  - `_encode_record`, `_write_one`, `_write_documents`;
  - `_compose_return`, `set_default_wanted`;
  - `MDatWriter`, `MDatReader`;
  - validation helpers.
- `matformer/data/mdat/container.py`
  - `set_iteration_modality`, `__next__`, `load_next_document`;
  - parallel-stream chunking.
- `matformer/data/mdat/sql_database.py`
  - optionally a `columns` or `streams` JSON field, or use `database_ref.extra_data` only.
- `matformer/data/mdat/strategy.py`
  - already supports arbitrary `returns`; add stream and dtype validation.
- `matformer/data/mdat/splitters/*`
  - add a multi-stream splitter and a passthrough/autoencoder-feature splitter.

## 6. Main gotchas

- `_write_documents` currently requires a text field and skips records shorter than 10 bytes. Image-only and audio-only datasets need this relaxed.
- `persist_progress` hard-codes `data.dat` and `meta.dat` and raises on extra DBs. Generalize disk-size accounting per role.
- `_load_next_document_inner` delegates to `MDat.__getitem__`; that is the single best integration point for extra columns, labels, and modality ids.
- The prefetch thread uses `__getitem__`; extra columns must be cheap and thread-safe.
- `orjson` cannot serialize bytes or ndarrays; keep them out of `meta`.
- Extra DBs need their own map sizes. `map_sizes` already exists; the automatic input-size inference only knows about data/meta today.
- Fixed-shape tensors should store shape/dtype once per column; variable shapes need a per-row header or shape in `meta`.
- For concat mode, `token_modality_ids` must be sliced with the same chunk ranges as `tokens`.
- For parallel streams, the current single `chunked_tokens` iterator is not enough; a multistream chunked modality is required.
- For continuous features, decide whether they are document-level (repeat per chunk) or frame-level (slice with time chunks).
- File path mode must resolve relative paths against the dataset root or assets root, like linked datasets already do.

## 7. Open decisions

- One multimodal submdat with several streams, or several linked submdats composed by a view? Recommended: one submdat with streams, because it keeps a single document key space and a single chunk space.
- Mask representation: compact per-element ids plus a per-sample presence mask; one-hot is derived in collate.
- Token vocabulary strategy: local ids plus modality ids, or global ids with offsets. Recommended: local ids plus modality ids first.
- Where the canonical modality vocabulary lives: dataset manifest or strategy manifest. Recommended: dataset manifest, exposed by `info`.
- File bytes versus file paths: bytes for small portable datasets, paths for large media.
- Whether continuous features are pretokenized or read raw during iteration.
- Whether the first multimodal version supports only `concat` mode, with `parallel` as a second phase. Recommended: yes.
