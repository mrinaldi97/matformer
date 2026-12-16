# Scope II: Experimenting on Neural Networks (SCOP2)

Guide for implementing custom plugins, tasks, learning signals, architectures, and mechanistic interpretability experiments on top of Matformer cleanly and with minimal LOC.

First read `agents/architecture.md` to know where each primitive lives. For core library modifications, escalate to `agents/develop/agents.md` and `agents/code_style.md`.

## Essential Non-Obvious Caveats
- **Put user extensions in `$MATFORMER_ASSETS/extra_plugins/`** (never pollute core files unless developing the library), then run `registry(action="rescan")` and `server(action="restart")`. Explain to the user where files were placed and the exact YAML snippet to use them.
- **No PyTorch hooks, no monkeypatching:** Use `Socket` + `Plugin` (`forward` returning `None` = passive, `TensorDC` = active) or wrapper context managers (`wrapper.capture(...)`, `wrapper.hook(...)`, `wrapper.diagnostics()`, `wrapper.component_profiler()`).
- **Interpretable kernels vs fast kernels:** Fused kernels (`flash_attn`, `liger`) do NOT expose internal sockets (`attn_pattern`, `q`/`k`/`v`, `hidden_act`). Switch selected layers live with `wrapper.set_interpretable_layers("all", True)` or `model.interpretable_layers` in YAML. Note: `InterpretableMultiHeadAttention` has **no KV cache** (no paged generation).
- **Registry AST constraints:** Registry decorators are parsed by AST without importing — pass literal constants only (no `**kwargs` or variables), and pick globally unique class names.
- **`MatformerModule` annotation footgun:** `ParametersRenamer._scan_tree` checks `if "transparent" in ann:` — NEVER put non-string Python type hints (e.g. `proj: nn.Linear`) on child modules of a `MatformerModule`/`Plugin` subclass! Use string annotations (`"param_name:foo"`, `"transparent"`) or omit type hints on child modules. Call `invalidate_mappings()` after mutating submodules/sockets manually.
- **`TensorDC` conventions:**
  - `PaddedTensor.padding_mask` uses **`True` = padding, `False` = real token** (opposite of HuggingFace `attention_mask`).
  - Do NOT test `x.isNormal` (subclasses inherit `True`); check `isinstance(x, NormalTensor)` / `x.isPadded` / `x.isUnpadded`.
  - Always return `replace(x, tensor=...)` from active plugins so `padding_mask`/`cu_seqlens`/`following_attributes`/`attributes` stay intact.
  - Wrap kernel ops with `apply_kernel(mod, x)` and access packed boundaries with `x.cu_seqlens_device(device, dtype)`.
- **`CachedStuff` lifecycle:** `cache.additional_losses` (`list[AdditionalLoss]`) and `cache.additional_logs` (`dict`) are consumed, logged, and cleared by `MatformerModelWrapper.training_step`. `cache.clear_cache()` does NOT clear `storage`, `additional_losses`, or `additional_logs`.
- **Activation capture order:** `ActivationStore` reads `cache.storage["activation_cache"]` written by `ActivationCache` — always mount `ActivationStore` on a downstream socket (e.g. `*before_unembed`). Always open shared LMDB stores via `matformer.vectors.store(spec)`.
- **Looped & partial forward:** `NakedTransformer.forward` uses `start=` and `stop=` (inclusive: first occurrence of `start` to last occurrence of `stop`) plus `skip_final_norm=True` (skips both `final_norm` and `before_unembed`). `TransformerWithLMHead.forward(..., return_type="hidden")` still runs `lm_head_transform`.
- **`ParameterEditor` mask polarity:** `edit(name, value, mask=keep)` overwrites where `keep` is `False`; `freeze(name, train=mask)` zeroes gradients where `train` is `False`. `restore()` reverts to the *first* backup taken.

## Skills Index (`agents/experiment/skills/`)
- [write_plugin.md](skills/write_plugin.md) — passive & active trainable plugins, `CachedStuff`, saving, and optional GUI panels
- [write_task.md](skills/write_task.md) — custom `MatformerTask`, `BatchProcessor`, `requires_data = False`, and `save_batch` caveats
- [learning_signals.md](skills/learning_signals.md) — custom `LearningSignal`, `LearningSignalSelector`, packed `UnpaddedTensor` shifts, and auxiliary losses
- [virtual_models_and_stores.md](skills/virtual_models_and_stores.md) — `ActivationStore`, `VirtualModel`, databanks, `VectorStore`/`VectorRecord`, pooling, clustering, reference bases
- [custom_architecture.md](skills/custom_architecture.md) — custom kernels, streams, norm styles, `custom_layers`, `layer_schedule`, live surgery, and `ParameterEditor`
