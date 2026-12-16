---
title: VirtualModel training, live switching, and weight-space editing
short_description: Train plugins on cached activations, move them seamlessly onto the live backbone, and perform reversible ParameterEditor surgery.
sources:
  - matformer/virtual_model.py
  - matformer/matformer_wrapper.py
  - matformer/matformer_module.py
---
# VirtualModel training, live switching, and weight-space editing

Interpretability experiments often oscillate between two very different regimes: cheap offline sweeps over cached activations (where running a 7B transformer a hundred times is pointless) and causal interventions on the live model (where you want to see how editing a hidden state or projecting a direction out of a weight matrix actually changes next-token probabilities).

This tutorial walks through that full loop: training a probe on a [[components/virtual-models | VirtualModel]], transferring it to the live backbone with `set_runtime_mode("live")`, and using [[components/matformer-module#parametereditor | ParameterEditor]] to perform reversible weight-space surgery on the model's parameters.

## 1. Collect activations once (or reuse an existing store)

Use the `collect` wizard, or a tiny `forward` task YAML with `activation_cache` + `activation_store_lmdb` (see [[components/stores | Activation and vector stores]]), to record `*model_input`, `*layers.*.post_add_mlp`, and `*final_norm` into `$STORE_ASSETS/concept.lmdb` under databanks `train` and `val`.

Remember the ordering rule: mount `activation_store_lmdb` at a downstream socket like `*before_unembed` so it sees every socket written by `activation_cache` earlier in the forward pass.

## 2. Train on a `VirtualModel` without loading the backbone

With `training.virtual_only: true`, the wrapper builds a `VirtualModel` straight from the store's embedded `model_config` and never touches the backbone weights:

```yaml
model:
  type: multiprobe
  num_classes: 2
  pooling_type: mean
  l1_penalty: 1e-4
  probe_targets:
    - "*.layers.*.post_add_mlp"

activation_store:
  type: lmdb
  filename: "$STORE_ASSETS/concept.lmdb"
  databank: train
  readonly: true

virtual_model:
  check_input: true
  input_address: encoder.model_input
  return_multiprobe: true

data:
  - name: train
    type: lazy
    data_root: data/concept_train.jsonl
    file_format: jsonl
    text_column: text
    label_column: label
    task: sentence-level
    precompute_len: true

training:
  ref_data: train
  project_name: concept_study
  run_name: virtual_probes
  learning_signals: [multiprobe_ls]
  virtual_only: true
  save_what: plugins
  optimizer: adamw
  lr: 2e-3
  max_epochs: 5
```

Because no transformer layers execute, 5 epochs across every layer finish in seconds, writing lightweight `.pt` probe files into the run's `*_plugins/` folder.

## 3. Switch live (or mount onto the live backbone)

In a notebook or script, you can either mount the saved probes onto a freshly loaded live model or, if you trained inside a wrapper holding both modes, switch directly in memory with `wrapper.set_runtime_mode("live")`, which unmounts every plugin from the virtual model and remounts the exact same instances onto the live sockets with their trained weights intact:

```python
import torch
from matformer.matformer_wrapper import load_model
from matformer.loading.utils import make_holder

loaded = load_model("hf://Qwen/Qwen3-0.6B", map_location="cuda", dtype=torch.bfloat16, inference=True)
model = loaded["model"]

# Mount the probes trained on the VirtualModel onto the live backbone
holder = make_holder("$CHECKPOINT_ASSETS/concept_study/virtual_probes/v1/checkpoint_v_1_s_100_plugins")
mounted = model.mount_plugins(holder.get_plugins())

# Inspect the best layer's linear probe direction (class 1 minus class 0)
probe_l14 = model.find_plugin("*layers.14.post_add_mlp*")
W = probe_l14._p("classifier.weight").detach().float()   # shape (2, hidden_size)
concept_dir = W[1] - W[0]
```

## 4. Reversible weight-space surgery with `ParameterEditor`

Every `MatformerModule`, including the wrapper itself, inherits [[components/matformer-module#parametereditor | ParameterEditor]], so you can inspect singular directions, measure how much a weight matrix aligns with `concept_dir`, project that direction cleanly out of a matrix's input or output space, and restore the untouched weights afterwards.

All `ParameterEditor` methods address weights by their **stable name** (the same names shown by `model._mappings`):

```python
target_weight = "encoder.blocks.layers.14.mlp.down_proj.weight"

# 1. Measure baseline stats and how much of the matrix's output space lies along concept_dir
print("Before stats:", model.stats(target_weight)["effective_rank"])
print("Before leak (out):", model.leak(target_weight, concept_dir, side="out"))

# 2. Inspect the top-3 output singular vectors
top_dirs = model.directions(target_weight, k=3, side="out")

# 3. Project concept_dir out of the output space of layer 14's MLP down-projection
#    (also attaches a gradient hook so fine-tuning cannot re-learn along that direction!)
model.project_out(target_weight, concept_dir, side="out", freeze_grad=True)
print("After leak (out):", model.leak(target_weight, concept_dir, side="out"))
print("Relative weight delta:", model.delta(target_weight))

# 4. Run a live prompt or evaluation to measure the causal effect on logits / probe scores
tokens = torch.tensor(model.tokenizer.encode("The witness lied about the event")["input_ids"]).to(torch.int32)
with model.capture("*.layers.15.post_add_mlp") as acts:
    edited_logits = model(tokens)

# 5. Undo the edit and remove all gradient hooks cleanly
model.restore(target_weight)   # or model.restore() to revert every edited parameter
```

Two practical `ParameterEditor` caveats are worth keeping in mind if you combine weight surgery with further fine-tuning:

* **Mask polarity**: in `model.edit(name, value=0, mask=keep)` and `model.freeze(name, train=mask)`, `True` marks entries that stay **untouched / trainable**, while `False` marks entries that get overwritten or have their gradients zeroed.
* **First-touch snapshot**: `ParameterEditor` saves its backup the *first* time a parameter is touched; repeated edits do not overwrite that backup, so `model.restore()` always returns to the original pristine weights.
