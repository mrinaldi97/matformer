# Skill: VirtualModels, ActivationStores & VectorStores (SCOP2)

Pointer guide for capturing activations, training/evaluating on `VirtualModel`, working with `VectorStore`/`VectorRecord`, pooling, clustering, and reference bases.

## Docs to Read First
- `docs(action="read", path="components/virtual-models")`
- `docs(action="read", path="components/stores")`
- `docs(action="read", path="interpretability/probing")`
- `docs(action="read", path="interpretability/sae")`

## Critical Technical Caveats
- **Plugin order when capturing activations (`save_activations.py`):**
  - `ActivationCache` (`plugin/activation_cache`) writes into `cache.storage['activation_cache'][address]`.
  - `ActivationStore` (`plugin/activation_store_lmdb` or `activation_store_duckdb`) reads from `cache.storage['activation_cache']`.
  - **Therefore, mount the store plugin on a socket that runs AFTER every cached socket** (e.g., `*before_unembed`). Mounting it earlier silently misses downstream sockets.
  - `ActivationStore.forward` skips 1-D tensors without a batch dimension.
- **LMDB single-env & handle caching:**
  - LMDB forbids opening the same file twice in one process — always open shared stores via `matformer.vectors.store(spec)` (caches handles, auto-upgrades readonly → writable, and `close()` evicts from cache).
  - Always `flush()` or `close()` writable stores before external readers access them (default buffer is `flush_every=8` batches).
  - LMDB `available_addresses()` inspects **only the first sequence ID's keys** (assumes uniform socket addresses across rows).
  - `readonly=True` raises `ValueError` if the databank does not exist and `PermissionError` on any mutation.
- **VirtualModel & databanks:**
  - `training.virtual_only: true` instantiates `activation_store` first, reads `model_config` from the store, and never loads backbone weights.
  - Keep `encoder.model_input` cached if using `virtual_model.check_input: true`.
  - `MatformerTrainer` automatically calls `activation_store.switch_databank(training.data.name, rewind=...)` after validation (`rewind=False` for step-based, `rewind=True` for epoch-based).
  - `wrapper.set_runtime_mode("live"|"virtual")` moves existing plugin instances across models preserving weights/state (drops plugins whose address is absent in the target model with a warning).
  - `VirtualModel.replay_generation(...)` replays stored activations step-by-step while firing `on_generation_start`/`step`/`end` plugin hooks.
- **VectorStore & `VectorRecord` caveats (`matformer/vectors/`):**
  - Stored inside `ActivationStore` (default databank `"vectors"`, physical socket address `"vector"`, semantic socket in `record.address`).
  - `V.save()` is **append-only** (latest entry per `(kind, name)` wins); `V.delete()` writes a tombstone row.
  - **Auto-normalization:** `V.save()` L2-normalizes automatically when `record.normalize=True` OR `(record.metric == "cosine" and record.kind in ("embedding", "prototype"))` (original norm saved in metadata).
  - `BatchVectorCollector` clears `cache.storage['activation_cache']` after every batch — do not chain another consumer after it.
  - `pool_tensor` defaults `in_context_fallback="mean"` (silent fallback if span misses); `extract_word_embeddings` forces `"error"`.
  - `fit_reference_basis` supports `n_components` in `{2, 3}` only.
  - `fit_linear_probe_on_store` defaults `limit=256`; pass `limit=0` (or explicit count) to probe all rows.
- **Sweep isolation:** `ActivationStoreBaseConfig._sweep_scoped = ["filename"]` auto-tags writable store filenames per sweep point; `readonly: true` stores are left untouched.
