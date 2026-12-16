---
title: Loading pre-trained models
short_description: Load checkpoints from Matformer, HuggingFace, ModelScope, GGUF, or saved plugins, override configs, and stitch weights.
sources:
  - matformer/matformer_wrapper.py
  - matformer/loading/utils.py
  - matformer/loading/matformer_holder.py
  - matformer/loading/huggingface_holder.py
---
# Loading pre-trained models

One of Matformer's practical goals is that switching between a model you trained yourself and a published open-weights model should feel identical. Whether a checkpoint lives in a local `.ckpt`, a HuggingFace repository, a ModelScope repo, a GGUF file, or a companion folder of trained plugins, everything passes through the same entry point: [[file:matformer/matformer_wrapper.py:load_model | load_model]] and [[loading/checkpoint-holder | CheckpointHolder]].

## URI schemes

When you pass a path to `load_model`, to `run_task.py --model`, to `model.base_model`, or to a `weights:` entry, the URI scheme tells Matformer which [[registry_category:checkpoint_holder | checkpoint holder]] to use:

* **Local Matformer path (no scheme)**: accepts a `.ckpt` training checkpoint, a checkpoint directory managed by [[training/checkpointing | CheckpointDirectoryManager]] (resolving to the latest checkpoint automatically), a folder containing YAML config(s) plus a single `.pt`/`.safetensors` weight file, a raw weights file, or a saved plugin file/folder.
* **`latest://project/run`** (with optional `/sweep` or `/v2`): resolves straight to the most recent checkpoint of that run inside `$CHECKPOINT_ASSETS`.
* **`hf://org/model`** (or a local HF folder): loads a HuggingFace model through its [[loading/checkpoint-holder#adapter-definitions | YAML adapter]], converting `config.json` into a native `MatformerConfigs` tree and attaching the repository's tokenizer and chat template. If the Hub repo was itself published from Matformer (`model_type: "matformer"`), the holder detects that automatically and loads it natively via `MatformerCheckpointHolder`.
* **`modelscope://org/model`**: same adapter pipeline, downloading from ModelScope instead of HuggingFace Hub.
* **`gguf://path/to/model.gguf`**: loads weights through the GGUF adapter path.
* **`sae://org/repo/path/to/file`**: loads released Sparse Autoencoder artifacts (QwenScope, Gemma Scope, SAELens) as mount-ready [[interpretability/sae | SAE plugins]].

```python
import torch
from matformer.matformer_wrapper import load_model

result = load_model(
    path="hf://Qwen/Qwen3-0.6B",
    map_location="cuda",
    dtype=torch.bfloat16,
    inference=True,
)
model, configs = result["model"], result["configs"]
missing, unexpected = result["missing"], result["unexpected"]
```

You can also ask `load_model` to build specific layers with interpretable kernels right from the start by passing `interpretable_layers="all"` (or a layer slice/pattern such as `"10-15"`).

## Inheriting and overriding configurations

Passing both a `path` (or `checkpoint_holder`) and a `configs` object to `load_model` merges the two: Matformer first extracts the sections listed in `inherit_sections` (defaulting to `("model", "tokenizer")`) from the checkpoint, and then patches your `configs` on top.

This is the exact mechanism behind fine-tuning in YAML:

```yaml
model:
  type: classification
  base_model: "hf://sapienzanlp/Minerva-350M-base-v1.0"
  num_classes: 3
  pooling_type: mean

training:
  data: train
  learning_signals: [sequence_classification]
  optimizer: adamw
  lr: 2e-5
  max_epochs: 3
  freeze: ["backbone"]
  unfreeze: ["plugin:classification"]
```

Notice that you never have to repeat `hidden_size`, `num_hidden_layers`, `vocab_size`, or the tokenizer path: the trainer resolves `base_model`, inherits the model architecture and tokenizer from the checkpoint, switches the model variant to `classification`, mounts the classification head, and freezes the backbone according to `freeze`/`unfreeze`.

## Additional weights and model stitching

Sometimes one checkpoint is not enough: you may want to combine a pretrained backbone with an LM head from a donor checkpoint, graft layers from another run, or mount pre-trained [[components/plugins | plugins]] (such as saved probes or released SAEs) alongside the base model.

The multi-entry `weights:` section lets you layer arbitrary extra sources on top of the primary model, filtering by [[components/matformer-module#parameterrenamer | stable key]] globs with `wanted` or `discard` (mutually exclusive):

```yaml
weights:
  - name: donor_head
    type: safetensors
    path: donors/head.safetensors
    wanted: ["lm_head.*"]
  - name: saved_probes
    path: checkpoints/my_run_plugins
  - name: external_sae
    path: sae://Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_100/layer20.sae.pt
```

Filtering happens lazily at the holder before weights are read or transformed, so pulling just `lm_head.*` from a multi-gigabyte donor checkpoint never materializes the rest of its backbone. Sources that carry standalone plugins (a `Plugin.save` file, a `*_plugins` directory, or an `sae://` artifact) are mounted automatically through `PluginManager.mount_plugins` before parameter copying runs. If you want to mount a plugin at initialization time with YAML field overrides (for example, so another probe can target the plugin's own internal sockets), declare it in the `plugin:` section with `path:` instead.

## What if a HuggingFace architecture is not supported yet?

If `config.json` names a `model_type` that has no matching YAML in `matformer/loading/adapters/huggingface/`, the holder raises `NotImplementedError` listing every currently supported family. Adding a new architecture rarely requires touching Python code: for families that share an existing transformer layout, a one-line `alias:` YAML file is enough; for new weight layouts or fused projections, a short adapter YAML describing config mappings and `einx` weight transforms does the job. See [[loading/checkpoint-holder | CheckpointHolder & adapters]] for how adapters work, or [[loading/huggingface | HuggingFace integration]] if you want to wrap or publish a Matformer model for the `transformers` ecosystem.
