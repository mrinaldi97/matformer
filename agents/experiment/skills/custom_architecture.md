# Skill: Custom Architecture, Kernels & Weight Interventions (SCOP2)

Pointer guide for extending Matformer's model components (kernels, sequence mixers, streams, norm styles, custom layers, looped schedules) and performing weight-space interventions via `ParameterEditor`.

## Docs to Read First
- `docs(action="read", path="components/transformer")`
- `docs(action="read", path="components/matformer-module")`
- `docs(action="read", path="components/sockets-and-stream")`
- `docs(action="read", path="components/registry")`
- `docs(action="read", path="components/tensors")`

## Critical Technical Caveats
- **Always subclass `MatformerModule`** (not bare `nn.Module`): gives `ParametersRenamer` (`stable_state_dict`), `ParameterEditor`, and `SocketMixin`.
- **Annotation footgun in `ParametersRenamer`:** `_scan_tree` checks `if "transparent" in ann:` and `"param_name:"` on class annotations — **never** put non-string type hints (like `proj: nn.Linear`) on child module attributes of a `MatformerModule` subclass, or `_scan_tree` raises `TypeError`. Use string annotations (`"param_name:stable"` or `"transparent"`) or omit type hints on submodules.
- **Registry AST rules:**
  - Decorators (`@registry.register`, `@registry.register_dataclass`, `@registry.register_commands`, `@registry.register_gui_panel`) are parsed by AST without importing — pass literal constants only (no `**kwargs` unpacking or variables).
  - Class names (`pkgname`) are **globally unique** across the entire registry (not per category).
  - Use `_test()` for one-time per-process hardware checks (cached globally) and `_test_config(**kwargs)` for per-config checks (uncached).
  - Keep `requires` (importable packages), `constraints` (selection filters like `is_training`, `is_interpretable`, `has_word_mapping`), and `metadata` (descriptive facts attached as `_matformer_metadata`) strictly separate.
  - Provide `params_names={...}` so checkpoints remain loadable across kernel implementations.
- **`TensorDC` conventions:**
  - Registered kernels must accept both `TensorDC` and plain `torch.Tensor` — wrap linear/op calls with `apply_kernel(mod, x, ...)`.
  - `PaddedTensor.padding_mask` uses **`True` = padding, `False` = real token** (opposite of HuggingFace `attention_mask`).
  - Do **not** check `x.isNormal` (subclasses inherit `True` from `TensorDC`); check `isinstance(x, NormalTensor)` / `x.isPadded` / `x.isUnpadded`.
  - Put token-aligned extra tensors in `following_attributes` (auto-padded/unpadded/reversed); put batch-level or free metadata in `attributes`.
  - On `UnpaddedTensor`, never move `cu_seqlens` manually in hot paths — call `x.cu_seqlens_device(device, dtype)` (cached).
- **Transformer customization without forking core:**
  - Per-layer overrides go in `model.custom_layers` (supports `"every_N"`, `"every_N_offset_K"`, `"odd"`, `"even"`, `"odd_start_S_end_E"`, `"S_E"`, or exact layer index; dict fields deep-merge, lists replace).
  - Looped models use `model.layer_schedule` (e.g. `[0, 1, 2, 1, 2, 3]`). Partial forward uses `start=` and `stop=` (inclusive: first occurrence of `start` to last occurrence of `stop`), plus `skip_final_norm=True` (skips both `final_norm` and `before_unembed`).
  - Note: `TransformerWithLMHead.forward(..., return_type="hidden")` still executes `lm_head_transform`, skipping only `lm_head` and `final_logit_softcap`.
  - Custom residual topologies subclass `Stream` (`@registry.register("stream", "<name>", "default")`) implementing `merge(branch)`.
  - Custom normalization positions subclass `NormStyle` (`@registry.register("norm_style", "<name>", "default")`; built-ins: `pre`, `post`, `inner`, `pre_no_attn`, `sandwich`).
- **Live structural surgery & interpretable kernels:**
  - `wrapper.set_interpretable_layers(layers="all", enabled=True)` or `wrapper.replace_component(target, ..., weights="transfer")` swaps kernels live while transferring stable weights and keeping runtime plugins attached.
  - `InterpretableMultiHeadAttention` exposes sockets `q`, `k`, `v` (pre-RoPE, pre-GQA), `attn_scores`, `attn_pattern`, `z`, `gate`, `attn_out`, and MI views `W_Q_MI`/`W_K_MI`/`W_V_MI`/`W_O_MI`, but has **no KV cache** (no paged generation).
  - Always call `invalidate_mappings()` (or `wrapper._after_structure_change()`) after mutating submodules/sockets manually.
- **`ParameterEditor` caveats:**
  - Accepts stable OR actual parameter names via `_p(name)`.
  - **Mask polarity:** `edit(name, value=0, mask=keep)` overwrites where `keep` is **`False`**; `freeze(name, train=mask)` zeroes gradients where `train` is **`False`**.
  - `freeze()` registers tensor grad hooks (silent no-op if `not p.requires_grad`); `restore()` reverts to the *first* snapshot backup taken.
