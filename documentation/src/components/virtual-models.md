---
title: Virtual models
short_description: Replay stored activations through sockets and plugins without executing the transformer backbone.
sources:
  - matformer/virtual_model.py
  - matformer/matformer_wrapper.py
---
# Virtual models

In many interpretability and adaptation workflows, the transformer backbone is completely frozen and only a lightweight component reading its hidden states is changing, for example, when sweeping hyperparameters for a [[interpretability/probing | MultiProbe]] or training several widths of a [[interpretability/sae | Sparse Autoencoder]]. 

A **[[file:matformer/virtual_model.py:VirtualModel | VirtualModel]]** avoids expensive recomputations by replacing the transformer backbone with a lookup into an [[components/stores | ActivationStore]]. To the rest of Matformer, however, almost nothing changes: the virtual model recreates the exact same nested [[components/sockets-and-stream | socket]] tree as the real model (one socket per stored address), mounts the same model default plugins and user [[components/plugins | plugins]], and runs inside [[components/wrapper | MatformerModelWrapper]] through the exact same forward, training, and evaluation paths.

## How it works

When you instantiate a `VirtualModel` on top of an activation store, it asks the store which socket addresses were recorded (`available_addresses()`) and builds matching sockets automatically. On each forward pass, it only fetches the addresses that actually have plugins mounted on them, feeds those cached tensors through each socket's plugin chain, and advances the store's position (resetting automatically at the start of every epoch).

If you also recorded the input token IDs (at `input_address`, defaulting to `encoder.model_input`) and leave `check_input: true`, the virtual model checks on every batch that the sequence entering the forward pass matches the sequence stored at that position, warning immediately if your dataset and activation store ever drift out of sync. For generation-oriented studies, a virtual model can also replay a stored sequence step by step (`replay_generation`).

## Switching between live and virtual modes

Because [[components/wrapper | MatformerModelWrapper]] can hold both a `"live"` model and a `"virtual"` model, it is possible to move between them.

* **Virtual-only training (`training.virtual_only: true`)**: the most common setup for training probes or SAEs. `load_model` opens the [[components/stores | activation store]], reads the stored model configuration directly from it, and builds the wrapper in virtual mode from the start, the backbone weights are never even loaded into memory.
* **Live switching (`wrapper.set_runtime_mode("virtual")` / `"live"`)**: if you started with a live model, switching modes unmounts every mounted plugin from the current model, re-indexes sockets on the target model, and remounts the exact same plugin instances (with their learned weights and state intact) onto the matching socket addresses. Any plugin whose address does not exist in the target model is dropped with a warning.

That symmetry makes the typical workflow seamless: capture activations once into an [[components/stores | ActivationStore]], iterate on [[interpretability/probing | probes]] or [[interpretability/sae | SAEs]] in virtual mode, and then either switch the wrapper back to `"live"` or load the saved plugin `.pt` files onto the live model for interactive evaluation, steering, or early-exit classification.

## Minimal configuration

```yaml
model:
  type: multiprobe
  num_classes: 2
  pooling_type: mean
  probe_targets:
    - "*.layers.*.layer_output"

activation_store:
  type: lmdb              # or duckdb
  filename: "$STORE_ASSETS/activations.lmdb"
  databank: train
  readonly: true

virtual_model:
  check_input: true
  input_address: encoder.model_input
  return_multiprobe: true

training:
  data: train
  learning_signals: [multiprobe_ls]
  virtual_only: true      # backbone weights are never loaded
  save_what: plugins
  optimizer: adamw
  lr: 1e-3
```

When a validation task runs during virtual training, [[training/trainer | MatformerTrainer]] switches the store to the validation databank and then restores the training databank afterwards (resuming where it left off after a step-based validation, or rewinding to the start after an epoch-based validation). To see how activations are captured, organized into databanks, and turned into reusable vector collections, read [[components/stores | Activation and vector stores]].
