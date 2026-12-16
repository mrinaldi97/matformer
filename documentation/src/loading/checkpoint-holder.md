---
title: CheckpointHolder and adapters
short_description: How CheckpointHolder streams lazy stable weights, applies einx transforms, and maps foreign architectures via YAML adapters.
sources:
  - matformer/loading/checkpoint_holder.py
  - matformer/loading/matformer_holder.py
  - matformer/loading/huggingface_holder.py
  - matformer/loading/utils.py
category_docs: [checkpoint_holder]
---
# CheckpointHolder and adapters

> [!NOTE]
> If you just want to load a local checkpoint, HuggingFace model, or saved plugin into Matformer, start with [[loading/pretrained-models | Loading pre-trained models]]. This page explains the underlying `CheckpointHolder` abstraction and how YAML adapters translate external architectures.

Instead of scattering format-specific `if hf:` or `if gguf:` branches across the wrapper and trainer, Matformer isolates every external checkpoint format behind one interface: [[file:matformer/loading/checkpoint_holder.py:CheckpointHolder | CheckpointHolder]]. The base class owns everything that is format-independent, `N`-templated layer expansion, source-key prefix aliasing, `einx` weight transformations, lazy tensor streaming, `wanted`/`discard` filtering, and unresolved-key reporting, while subclasses only know *where* a format stores its config, raw tensors, chat template, and optional training states or plugins.

## Lazy streaming and key selection

Loading a large model by materializing two full copies of its weights in RAM or VRAM is an easy way to OOM before training even begins. Calling `holder.get_weights(definition=None, wanted=None, discard=None)` therefore does not return a giant in-memory dictionary: it returns a lazy [[file:matformer/loading/utils.py:StableWeights | StableWeights]] stream backed by memory-mapped `.ckpt`/`.pt` files or on-demand shard readers (`_ShardedWeights`). Tensors are fetched, transformed, and copied into the model one at a time, and `holder.release()` drops all references as soon as loading completes.

`wanted` and `discard` (mutually exclusive) accept a stable key, an `fnmatch` glob, or a list of patterns. The filter is pushed right into the stream: plain renames whose target key is filtered out are never read from disk, and any `weight_transforms` rule whose outputs are all discarded is skipped before its operation ever runs. Any real source tensor that was neither consumed by a rename nor used by a transform is recorded in `holder.unresolved` and surfaced in `load_model`'s `unexpected` report rather than silently dropped.

## Adapter definitions

Foreign formats map onto Matformer's [[components/matformer-module#parameterrenamer | stable parameter names]] and `MatformerConfigs` via declarative YAML adapters living in a holder's `_DEFS` directory (for HuggingFace, `matformer/loading/adapters/huggingface/<model_type>.yaml`):

```yaml
defaults:
  model:
    tie_word_embeddings: false
    lm_head_bias: false

model_mapping:
  hidden_size: hidden_size
  num_hidden_layers: num_hidden_layers
  default_layer.sequence_mixer_config.num_attention_heads: num_attention_heads

derived:
  model.ffn_factor: "intermediate_size / hidden_size"

source_key_aliases: ["model.", "transformer."]

weight_mapping:
  - "encoder.blocks.layers.N.attn.q_proj.weight": "model.layers.N.self_attn.q_proj.weight"

weight_transforms:
  - sources: ["model.layers.N.self_attn.q_proj.weight",
              "model.layers.N.self_attn.k_proj.weight",
              "model.layers.N.self_attn.v_proj.weight"]
    outputs: ["encoder.blocks.layers.N.attn.qkv_proj.weight"]
    stack: true
    op: rearrange
    pattern: "s h c -> (s h) c"
```

A few details make adapters concise even for tricky architectures:

* **Config conversion (`convert_and_import`)**: `defaults` seeds baseline values, every `<section>_mapping` copies fields (with dotted paths into nested configs like `text_config.hidden_size`), and `derived` evaluates simple expressions over `source_config` for values that need arithmetic.
* **`N` templates**: the token `N` is expanded across `0 .. num_layers - 1` only when it appears as a whole dot-separated segment, so names like `LayerNorm` are never touched.
* **Weight transforms**: `op` can be any public `einx` operation (default `rearrange`) with `axes` resolved from literals, dotted paths into `source_config`, or products of them, or, when `pattern` is omitted, any plain `torch` function (such as `exp` or `sqrt`). Setting `stack: true` stacks multiple source tensors along a leading axis before applying the pattern; an operation returning one tensor for multiple `outputs` is automatically unbound along axis 0.
* **Source key aliases**: `source_key_aliases` tries stripping or prepending common prefixes (e.g. `model.` vs bare keys in encoder-only checkpoints) without duplicating mappings.
* **One-line aliases**: if a new architecture uses the exact same config and weight layout as an existing family, its YAML only needs `alias: mistral` (with built-in cycle detection).

## Built-in holders and adding new ones

Holders are registered under [[registry_category:checkpoint_holder | `checkpoint_holder`]] and instantiated by [[file:matformer/loading/utils.py:make_holder | make_holder(path, **kwargs)]], which splits `scheme://path` and defaults to `matformer` when no scheme is present:

* **[[registry:checkpoint_holder.matformer | `matformer`]]** (`MatformerCheckpointHolder`): handles native `.ckpt` files (memory-mapped on CPU, carrying weights, `configs`, optional `chat_template`, and training states filtered by `what_to_reset`), managed checkpoint directories (with `list_checkpoints` / `switch_checkpoint`), folders of YAMLs + weights, raw `.pt`/`.safetensors`, and saved `Plugin.save` files or `*_plugins/` folders.
* **[[registry:checkpoint_holder.hf | `hf`]]** (`HuggingFaceCheckpointHolder`): resolves local folders or downloads Hub repos, transparently redirects `model_type: "matformer"` repos back to `MatformerCheckpointHolder`, reads `config.json` and `tokenizer_config.json`'s `chat_template`, and lazily streams sharded (`*.index.json`) or single-file weights.
* **[[registry:checkpoint_holder.modelscope | `modelscope`]]** (`ModelScopeCheckpointHolder`): subclasses the HF holder, overriding only `_resolve_source` to download from ModelScope.
* **[[registry:checkpoint_holder.sae | `sae`]]** (`SAECheckpointHolder`): handles component-only `sae://` artifacts (`has_model_weights() == False`, exposing `list_plugins()` and `get_plugins()`).

To support a new checkpoint format, subclass `CheckpointHolder`, register it under `"checkpoint_holder"`, set `_DEFS` if it uses YAML adapters, and implement `__init__`, `_raw_weights`, and `get_configs` (plus optionally `get_states`, `get_chat_template`, and `get_plugins`).
