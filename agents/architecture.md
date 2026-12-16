# Matformer Architecture Map (for Agents)

Compact reference to Matformer's non-standard subsystems and core module layout. Always interrogate `MatformerRegistry` and dataclasses before reading source files or emitting YAML.

---

## Core Matformer-Specific Subsystems

### 1. Registry (`matformer/utils/matformer_registry_implementation.py`, singleton `matformer.matformer_registry.registry`)
- **Pure AST discovery** over `matformer/` and `$MATFORMER_ASSETS/extra_plugins/` — no heavy imports at startup. Decorators MUST use literal constants (no `**kwargs` unpacking or runtime expressions), and class names (`pkgname`) are **globally unique** across the registry.
- **Hierarchy:** `category -> variant -> implementation` (`priority`, `requires`, `constraints`, `metadata`, `params_names`).
- **Selection order:** explicit `preferred=` → env var `MATFORMER_<CATEGORY>_<VARIANT>` → `registry.ini` → descending `priority`.
- **Availability tests:** `_test()` runs once per process (globally cached); `_test_config(**kwargs)` runs per call (uncached).
- **Constraints vs Metadata:** `constraints` filter selection (`is_training`, `is_inference`, `is_interpretable`, `has_word_mapping`; use `registry.scoped_constraints([...])` to scope temporarily). `metadata` is descriptive only (`instance._matformer_metadata`).
- **Interface & doc decorators:** `@registry.register_dataclass(cat, var, default=...)`, `@registry.register_commands(namespace, ...)`, `@registry.register_gui_panel(panel_id, ...)`, `@registry.register_documentation(cat, var)`.
- **Fast introspection (no torch needed):** `registry.list_categories(defined_only=False)`, `registry.get_registry_info(category=...)`, `registry.ast_dataclass_fields(pkgname)`, `registry.list_commands()`, `registry.list_gui_panels()`.

### 2. Configuration & Sweeps (`matformer/matformer_configs.py`, `matformer/dataclasses/matformer_config.py`)
- **Single vs Multi:** `MatformerConfig` sections (`model`, `tokenizer`, `training`, `virtual_model`, `activation_store`) merge left-to-right; `MatformerMultiConfig` sections (`data`, `task`, `validation`, `plugin`, `checkpoint`, `weights`) are lists of named entries (`GroupConfig`).
- **Merge order:** `includes:` (lowest) → YAML files left-to-right → `overrides` (`path=value`, highest). `_merge_fields` and nested `MatformerConfig` fields deep-merge (`None` deletes inherited keys); lists replace wholesale.
- **References & linking:** `_ref_fields = {"ref_data": "data"}` resolves named entries in multi-sections (validated against `_mandatory_references`); `_linked_fields = ["tokenizer"]` links single-sections. Never declare a dataclass field with the same name as a `_ref_fields` target section.
- **`instantiate()`:** caches instances by default (`use_cache=True`; pass `use_cache=False` or `refresh=True` for fresh instances).
- **Sweeps:** unescaped `|` in scalar values (and multi-file `checkpoint` entries via `model_axes()`) form a Cartesian product of `SweepPoint`s (`type`/`name` cannot be swept). `_sweep_scoped` fields (`run_name`, `checkpoint_name`, writable store `filename`) auto-tag per point. Non-model sweeps (`crosses_model() == False`) reuse the loaded model across points.
- **Asset tokens (`matformer/utils/matformer_assets.py`):** `$ASSETS`, `$CONFIG_ASSETS`, `$CHECKPOINT_ASSETS`, `$LOG_ASSETS`, `$DATA_ASSETS` (`dataset/`), `$PLUGIN_ASSETS` (`extra_plugins/`), `$STORE_ASSETS`, `$PREFERENCES_ASSETS`, `$EXPERIMENT_ASSETS`, `$VENV_ASSETS` are expanded automatically in `import_config` and `set_override`.

### 3. `MatformerModule`, Stable Names & `ParameterEditor` (`matformer/matformer_module.py`)
- Inheritance: `MatformerModule(nn.Module, StableWeightsMixin, SocketMixin, ParameterEditor)`.
- **`ParametersRenamer`:** builds lazy `_mappings` (`stable_name -> actual_path`) using `_params_names`, class/instance annotations (`"param_name:<stable>"`, `"transparent"`), and attribute fallback. **Footgun:** `_scan_tree` checks `if "transparent" in ann:` — NEVER put non-string type hints (e.g. `proj: nn.Linear`) on child module attributes of a `MatformerModule`! Always call `invalidate_mappings()` after mutating submodules/sockets. Reuse `matformer/utils/key_templates.py` (`expand_template`, `collapse_template`, `collapse_metrics`) for all `N` / `layers.even` / layer-rule pattern expansion and collapsing.
- **`ParameterEditor`:** reversible in-place weight surgery by stable or actual name via `_p(name)` (`snapshot`, `edit`, `freeze`, `zero`, `scale`, `set_channels`, `project_out`, `directions`, `leak`, `delta`, `l1`, `stats`, `restore`). **Mask polarity:** `True` = keep untouched / stay trainable; `False` = overwrite / zero grad. `restore()` reverts to the *first* snapshot backup taken.

### 4. Sockets, Stream & Plugins (`plugins/socket_mixin.py`, `modules/stream.py`, `plugins/plugin_classes.py`, `plugins/plugin_manager.py`)
- **Sockets** replace PyTorch hooks: ordered chain of callables; returning `None` leaves `x` unchanged (passive), returning a `TensorDC` replaces `x` (active). Empty sockets are identity. `Socket.visits` tracks repeated passes in looped models (`layer_schedule`).
- **`Stream`:** `init(x)`, `apply(name, **kw)`, `with stream.branch() as s:` → `merge(branch)`, `exit()`. Registered under `"stream"` (default `ResidualStream`).
- **`Plugin(AttachmentModule)` & `PluginConfig(AttachmentConfig)`:** constructed with `(config, model_config, cache)`. Mounted by `PluginManager` (mixed into `MatformerModelWrapper`) from `plugin:` YAML, `model.default_plugins()`, `PluginConfig.path` (`sae://`, `.pt`, `*_plugins/`), or live (`attach`, `add_first`, `add_end`, `replace`, `detach`, `disable_plugin`, `enable_plugin`). Plugins are registered via `add_module` + `__instance_annotations__` so they enter `stable_state_dict()` and `freeze`/`unfreeze` automatically.
- **`Parametrization(AttachmentModule)` & `ParametrizationConfig(AttachmentConfig)` (`plugins/parametrization_*.py`, `plugins/parametrization_modules/lora.py`):** weight-space counterpart to plugins built on `nn.utils.parametrize` and shared `attachment_base.py`. Configured via `parametrization:` YAML (`type: lora`, `name`, `targets`, `path`) and managed by `ParametrizationManager` (`parametrize`, `enable/disable/remove/merge_parametrization`, `save/load_parametrization`, `without_parametrizations`, `weight_hook`, `parametrization_report`, `compare_parametrizations`; RPC namespace `parametrization.*`). `ParametersRenamer` maps base weights to `<mod>.<param>` and adapter weights to `<mod>.<param>.<name>.<inner>`; `ParameterEditor` adds `effective_weight`, `weight_delta`, and `effective=True` on `stats`/`directions`/`leak`. `params_for_target` supports `"parametrizations"`, `"parametrization:<glob>"`, bare group names, and excludes them from `"backbone"`.
- **Self-contained extensions:** a plugin under `$PLUGIN_ASSETS/` can co-locate `@registry.register_commands(...)` and `@registry.register_gui_panel(...)` (pure declarative TOML served over RPC).

### 5. `TensorDC` (`matformer/dataclasses/tensors_dataclasses.py`)
- Every neural module behind `MatformerModelWrapper` receives a `TensorDC`: `NormalTensor`, `PaddedTensor` (`padding_mask`: **`True` = padding, `False` = real token**), or `UnpaddedTensor` (packed flat `(total_tokens, ...)` with `cu_seqlens`, `indices`, `max_seq_len`, `batch_size`).
- **Caveats:** `PaddedTensor`/`UnpaddedTensor` inherit `isNormal = True` — check `isinstance(..., NormalTensor)` or `isPadded`/`isUnpadded`. `following_attributes` follow `pad()`/`unpad()`/`reverse()` (e.g. `cloze_mask`, token-level `labels`); `attributes` carry batch-level data (`labels`, `same_document_mask`, `metadata`, `worker_has_finished`). Use `apply_kernel(mod, x, ...)` inside kernels and `x.cu_seqlens_device(device, dtype)` on `UnpaddedTensor`.

### 6. `CachedStuff` (`matformer/utils/matformer_cache.py`)
- Shared across model and plugins (`ensure_cache(cache)`): holds RoPE/ALiBi/`cu_seqlens` caches, paged `kv_layers`/`kv_cache`, `layer_states`, free dict `storage`, `additional_losses` (`list[AdditionalLoss]`, summed into loss + logged as `train/<name>` and `train/aux_loss` then cleared by wrapper), and `additional_logs` (`dict`, logged as `train/<name>` then cleared). Note: `clear_cache()` does NOT clear `storage`/`additional_losses`/`additional_logs`.

### 7. Wrapper, VirtualModel & Stores (`matformer_wrapper.py`, `virtual_model.py`, `plugins/plugin_modules/save_activations.py`, `vectors/`)
- **`MatformerModelWrapper(MatformerModule, PluginManager)`:** owns `self.model` (`live` and/or `virtual` in `self._models`), `load_model(...)`, `training_step`, `apply_freeze_config`, `load_additional_weights`, live kernel surgery (`set_interpretable_layers`, `replace_component`, `replace_layer`), context managers (`capture`, `diagnostics`, `hook`, `component_profiler`), and MultiProbe promotion (`activate_classifier`, `pack_classification_model`).
- **`VirtualModel`:** synthesizes sockets matching `store.available_addresses()` and replays cached activations from an `ActivationStore` (LMDB or DuckDB, partitioned into databanks). `training.virtual_only: true` never loads backbone weights.
- **Capture ordering:** `ActivationCache` writes to `cache.storage["activation_cache"]` and `ActivationStore` reads it — mount `ActivationStore` *downstream* (e.g. `*before_unembed`). Open shared LMDB stores through `matformer.vectors.store(spec)`.
- **`VectorStore` (`matformer/vectors/`):** stores 1-D `VectorRecord`s inside `ActivationStore` (default databank `"vectors"`), plus pooling (`pooling.py`), clustering (`ClusterCatalog`, `"clusterer"` registry), frozen 2D/3D `ReferenceBasis`, dimensionality reduction (PCA/t-SNE/UMAP), geometry, and high-D Ridge probing (`analysis.py`).

### 8. Training, Control, Checkpoints, Learning Signals, Data, Tasks & Loading
- **`MatformerTrainer` (`training/matformer_trainer.py`):** Lightning Fabric DDP loop, `CheckpointDirectoryManager` (non-destructive `v1`/`v2` versioning, `latest://project/run`), `memory_probe` (`batch_size: auto`), `MatformerLogger` (`logging/`: `LoggerBackend` fan-out → `sqlite`/`RunDB` + `Catalog`, `tqdm`, `wandb`, `jsonl`, `mdat`, `memory`, plus `scoped(prefix)`), `ComponentProfiler` (`training/profiling.py`, optional `logger=` auto-logging), and `Control` (`control.json`/`status.json` atomic mailbox, `read_json`/`write_atomic_json`/`datetime_now`/`arm_pdeathsig`, DDP-broadcast, signal trap → `save_and_stop`, live `set`/`pause`/`resume`/`save`/`task`).
- **`LearningSignal` & `LearningSignalSelector`:** 4-stage pipeline (`prepare_inputs`, `model_kwargs`, `select_targets`, `loss_function` + `post_loss`) selected per step (`single`, `multitask`, `stochastic`).
- **`MatformerDataModule` (`data/matformer_data_module.py`):** shared `collate_fn` producing `UnpaddedTensor`/`PaddedTensor`, `StreamingDataModule`/`LabelResolver`, built-ins `lazy`, `mdat`, `generative`.
- **`MatformerTask` (`tasks/task.py`):** unified execution unit (`begin_task` → `process_batch -> (batch, result)` → `compute()` → `end_task`), supports `requires_data = False`, `BatchProcessor`s, interactive mode, `save_batch` record splitting, and `validation:` scheduling (including `sandbox_train`).
- **`CheckpointHolder` (`loading/`):** URI schemes (`matformer`, `latest://`, `hf://`, `modelscope://`, `gguf://`, `sae://`), lazy `StableWeights` + `_ShardedWeights`, `wanted`/`discard` filtering, YAML adapters (`weight_mapping`, `einx` `weight_transforms`, `alias:`), and `transformers` interop (`huggingface_integration.py`, `huggingface_publish.py`).

### 9. Presentations, Schema, Generation & Flat Server (`utils/presentations/`, `utils/schema.yaml`, `generation/`, `interface/server/`)
- **Presentations (`utils/presentations/`):** `PresentationObject` (`base.py`) provides MRO `_payload_marker` auto-registration, generic dataclass `asdict()`/`from_dict()`, `from_payload()`, and automatic server wire serialization in `server/core.py` (`_encode`). Subclasses: `Table`, `Plot`, `Plot3D`, `Graph`; plus `MatformerProgress`/`progress`/`natural_sort_key` and `metrics` (`ema`, `clean_series`, `downsampling_needed`, `series_summary`).
- **Schema & Preferences:** `utils/schema.py` reads UI metadata (`basic_fields`, `registry_fields`, `allow_nope`, `path_hints`, `radio_options`, `scientific_fields`) declaratively from `utils/schema.yaml` and reuses `logging.run_db.jsonable`. `utils/preferences.py` encapsulates `.ini`/TOML preference files in `PreferenceFile`.
- **Generation (`generation/`):** `PagedKVCache` / `KVBatchState` (`kv_cache.py`) and `ChatTemplate` (`chat_template.py`).
- **Flat Server & Fleet (`interface/server/`):** `core.py` (asyncio NDJSON-RPC server), `client.py` (single sync `request`/`probe_rpc` primitive, auto-reconnecting `Server`, in-process `LocalServer`), `ssh.py` (`Tunnel`, `wait_until`, remote launch), `fleet.py` (server CRUD, `pyproject.toml` extras, remote rsync/git auto-install, unified status/spawn/kill/connect), `jobs.py` (`Resources`, `Grant`, `Slots`, `Job`, queue facade), `machine.py` (`Machine`, `StandaloneMachine`, `SlurmCluster`, `RunWatch`, `slurm.fields`/`slurm.watch`).

---

## Compact Module & Class Map (AST Index)

*(Excludes `gui/`, `wizards/`, `mcp/`, `*commands*.py`, and non-core `utils/`.)*

- **Top-level core**
  - `matformer_wrapper.py`: `MatformerModelWrapper`, `model_variant`, `load_model`
  - `matformer_configs.py`: `MatformerConfigs`, `GroupConfig`, `SweepPoint`, `iter_sweep_variants`, `iter_sweep_models`, `summarize_sweep`
  - `matformer_module.py`: `MatformerModule`, `ParametersRenamer`, `StableWeightsMixin`, `ParameterEditor`
  - `virtual_model.py`: `VirtualModel`, `VirtualModelConfig`
  - `matformer_tokenizers.py`: `MatformerTokenizer`, `GigatokenTokenizer`, `ensure_word_mapping_tokenizer`
- **Dataclasses (`dataclasses/`)**
  - `matformer_config.py`: `MatformerConfig`, `MatformerMultiConfig`, `deep_merge`
  - `model_dataclasses.py`: `ModelConfig`, `LayerConfig`, `TokenizerConfig`, `MaskingConfig`, `parse_layer_spec`
  - `tensors_dataclasses.py`: `TensorDC`, `NormalTensor`, `PaddedTensor`, `UnpaddedTensor`, `apply_kernel`
  - `training_dataclasses.py`: `TrainingConfig`, `FreezeConfig`
  - `data_dataclasses.py`: `DataConfig`, `StreamingDataConfig`, `LazyDataModuleConfig`, `GenerativeDataModuleConfig`, `MDATDataModuleConfig`
  - `validation_dataclasses.py`: `ValidationConfig`
  - `weights_dataclasses.py`: `WeightConfig`, `TorchWeightConfig`, `SafetensorWeightConfig`, `HFWeightConfig`, `CheckpointConfig`
- **Core utilities (`utils/`)**
  - `matformer_registry_implementation.py`: `MatformerRegistry`, `RegisteredCategory`, `RegisteredVariant`, `RegisteredImplementation`, `RegisteredCommands`, `RegisteredGuiPanel`, `RegistryError`
  - `matformer_assets.py`: `assets_root`, `area`, `expand`, `shrink`, `expand_tree`, `ensure_layout`, `relocate`
  - `matformer_cache.py`: `CachedStuff`, `AdditionalLoss`, `LayerStateCache`, `AlibiCacheMixin`, `RopeCacheMixin`, `KVCacheMixin`, `ensure_cache`
  - `key_templates.py`: `expand_template`, `collapse_template`, `collapse_metrics`, `match_key_patterns`, `parse_layer_spec`, `classify_component`, `parameter_metadata`
  - `schema.py` + `schema.yaml`: `fields_schema`, `field_docs`, `field_sections`, `is_path_name`, `registry_options_for`
  - `preferences.py`: `PreferenceFile`, `layered`, `get`, `set`, `unset`
  - `presentations/`: `PresentationObject`, `Table`, `Plot`, `Plot3D`, `PlotSeries`, `Graph`, `MatformerProgress`, `progress`, `natural_sort_key`, `metrics`
  - `masked_models.py`: `Maskerator`
  - `tensor_stats.py`: `compute_tensor_stats`, `RunningStats`, `safe_quantile`
  - `initialization.py`: `init_transformer_weights_`
  - `env_variables.py`: env-var accessors & framework constants
- **Logging (`logging/`) & Generation (`generation/`)**
  - `logging/base.py`, `sqlite.py`, `writers.py`: `MatformerLogger`, `LoggerBackend`, `SQLiteLogger`, `JsonlLogger`, `MdatLogger`, `MemoryLogger`, `WandbAdapter`, `TQDMBar`, `run_meta`
  - `logging/run_db.py`: `RunDB`, `Catalog`, `database_path`, `run_label`, `jsonable`, `to_json`, `as_number`
  - `generation/kv_cache.py`, `chat_template.py`: `PagedKVCache`, `KVBatchState`, `ChatTemplate`
- **Transformer blocks & modules (`transformer_blocks/`, `modules/`)**
  - `transformer_blocks/transformer.py`: `TransformerBlock`, `NakedTransformer`, `repeat`, `cut`
  - `transformer_blocks/heads.py`: `TransformerWithEmbeddingHead`, `TransformerWithLMHead`, `MultiModalModel`
  - `transformer_blocks/head_helpers.py`: `AddPositions`, `AddTokenType`, `ScaleEmbeddings`, `LMHeadTransform`
  - `transformer_blocks/models/language_models.py`: `LanguageModel`, `Autoregressive_Model`, `BERTModel`, `TextDiffusionModel`
  - `transformer_blocks/models/classification_models.py`: `ClassificationPlugin`, `ClassificationPluginConfig`, `ClassificationConfig`, `TransformerWithClassificationHead`, `MultiProbeConfig`, `MultiProbeClassifier`, `pool_sequence`
  - `transformer_blocks/sequence_mixer/attention.py`: `AttentionConfig`, `MultiHeadAttention`
  - `transformer_blocks/sequence_mixer/interpretable_attention.py`: `InterpretableMultiHeadAttention`
  - `transformer_blocks/sequence_mixer/fla_layers.py`: `FLAConfig`, `FLASequenceMixer`, `GatedDeltaNetMixer`, `KDAMixer`, `Mamba3Mixer`, ...
  - `transformer_blocks/sequence_mixer/gated_short_conv.py`: `GatedShortConvConfig`, `GatedShortConv`
  - `transformer_blocks/mixin/text_generation.py`: `GenerationMixin`, `GenerationState`, `notify_generation_plugins`
  - `modules/stream.py`: `Stream`, `ResidualStream`
  - `modules/norm_positions.py`: `NormStyle`, `Pre`, `Post`, `Inner`, `PreNoAttn`, `Sandwich`
  - `modules/attention_implementations/`: `FlashAttentionKernel`, `FlashAttentionKVCacheKernel`, `FlashInferAttentionKernel`, `SDPAKernel`, `PagedSDPAKernel`
  - `modules/kernels/`: `pytorch_modules.py`, `liger_kernels.py`, `transformer_engine.py`; `modules/implementations/`: `losses.py`, `rope.py`
- **Plugins & Parametrizations (`plugins/`)**
  - `attachment_base.py`: `AttachmentModule`, `AttachmentConfig`, `align_module_to_owner`, `match_key_patterns`, `resolve_unique_name`
  - `socket_mixin.py`: `Socket`, `SocketMixin`, `SocketNode`, `transfer_module_weights`
  - `plugin_classes.py`: `Plugin`, `PluginConfig`; `plugin_manager.py`: `PluginManager`
  - `parametrization_classes.py`: `Parametrization`, `ParametrizationConfig`, `FunctionParametrization`; `parametrization_manager.py`: `ParametrizationManager`; `parametrization_modules/`: `lora.py` (`LoRAConfig`, `LoRAParametrization`), `dora.py` (`DoRAConfig`, `DoRAParametrization`)
  - `plugin_modules/save_activations.py`: `ActivationCache`, `ActivationStore`, `ActivationLMDBStore`, `ActivationDuckDBStore`, `convert`
  - `plugin_modules/steering.py`: `Steering`, `SteeringConfig`
  - `plugin_modules/dla_stats.py`, `functional_localizer.py`, `recurrence_hooks.py`
- **Training (`training/`)**
  - `matformer_trainer.py`: `MatformerTrainer`
  - `control.py`: `Control`, `send_command`, `read_json`, `write_atomic_json`, `datetime_now`, `arm_pdeathsig`
  - `ckpt_manager.py`: `CheckpointDirectoryManager`
  - `memory_probe.py`: `probe_memory`, `write_memory_report`
  - `profiling.py`: `ComponentProfiler`
  - `lr_scheduler.py`: `configure_lr_schedulers`
  - `learning_signals/`: `LearningSignal`, `AutoregressiveLearningSignal`, `MaskedLearningSignal`, `ClassificationLearningSignal`, `TokenClassificationLearningSignal`, `MultiProbeLearningSignal`
  - `learning_signals_selectors/`: `LearningSignalSelector`, `SingleSelector`, `MultitaskSelector`, `StochasticSelector`
  - `optimizer_backends/`: `MatformerMuon`, `MatformerAdamW`, `MatformerAdam`, `MatformerSGD`, `MatformerRMSprop`
- **Data (`data/`)**
  - `matformer_data_module.py`: `MatformerDataModule`, `StreamingDataModule`, `LazyDataModule`, `GenerativeDataModule`, `MDATDataModule`
  - `streaming_dataset.py`: `StreamingIterableDataset`, `LabelResolver`
  - `lazy_dataset.py`: `LazyIterableDataset`
  - `generative_dataset.py`: `GenerativeDataset`, `register_generative_engine`, `parse_generative_schema`
  - `mdat/`: `MDat`, `MDatContainer`, `MDatWriter`, `MDatReader`, `PretokenizationStrategy`, `TransformFunction`
- **Tasks (`tasks/`)**
  - `task.py`: `MatformerTask`, `TaskConfig`, `BatchProcessor`
  - `forward.py`, `evaluation.py`, `generation.py`, `masking.py`, `sandbox_train.py`, `analysis.py` (`StaticModelAnalysis`, `ActivationAnalysis`), `session.py`, `console.py`
- **Loading (`loading/`)**
  - `checkpoint_holder.py`: `CheckpointHolder`
  - `matformer_holder.py`: `MatformerCheckpointHolder`
  - `huggingface_holder.py`: `HuggingFaceCheckpointHolder`, `ModelScopeCheckpointHolder`, `GGUFFCheckpointHolder`
  - `huggingface_integration.py`: `MatformerPreTrainedModel`, `MatformerModel`, `MatformerForCausalLM`, `MatformerForMaskedLM`, `MatformerForSequenceClassification`, `MatformerForTokenClassification`
  - `huggingface_publish.py`: `build_hub_payload`, `push_to_hub`, `create_modeling_file`
  - `utils.py`: `make_holder`, `StableWeights`, `_ShardedWeights`, `StateHolder`
- **Interpretability & Vectors (`interpretability/`, `vectors/`)**
  - `interpretability/sae/`: `SparseAutoEncoder`, `StandardAutoEncoder`, `TopKAutoEncoder`, `BatchTopKAutoEncoder`, `JumpReLUAutoEncoder`, `SAETrainingLearningSignal`, `SAECheckpointHolder`
  - `interpretability/interactive.py`: `FunctionHook`, `hook`, `hooks`, `substitute`, `run_with_cache`, `logit_lens`, `attention_patterns`
  - `interpretability/top_activating.py`: `top_activating_from_store`, `top_activating_from_texts`
  - `vectors/__init__.py`: `VectorRecord`, `store`, `save`, `find`, `nearest`, `classify`, `contrastive_direction`
  - `vectors/pooling.py`: `BatchVectorCollector`, `GenerationTrajectoryRecorder`, `pool_activation_store`, `extract_word_embeddings`
  - `vectors/clustering.py`: `ClusterCatalog`, `ClusterEntry`, `BaseClusterer`, `KMeansClusterer`
  - `vectors/reference_basis.py`: `ReferenceBasis`, `fit_reference_basis`, `basis_to_reduction_state`
  - `vectors/batch_project.py`: `run_batch_projections`; `vectors/analysis.py`: `ReductionState`, `reduce_vectors`, `compute_geometry_stats`, `fit_linear_probe_on_store`
