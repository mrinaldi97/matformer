---
title: Probing
short_description: Train linear, MLP, or multi-layer probes across sockets on live or virtual models.
sources:
  - matformer/transformer_blocks/models/classification_models.py
  - matformer/training/learning_signals/multiprobe.py
---
# Probing
In Matformer, probes recycle the same mechanism used for classification: the [[components/plugins | ClassificationPlugin]], indeed, can be mounted on any [[components/sockets-and-stream | socket]] in passive mode (`as_probe: true`).
[[file:matformer/transformer_blocks/models/classification_models.py:ClassificationPlugin | ClassificationPlugin]] is the same module Matformer uses for standard classification fine-tuning (`model: classification`). When `as_probe: true`, instead of replacing the tensor flowing through the socket, it computes logits from the activation and writes them into `cache.storage["probe_outputs"][address]`, then returns `None` so the backbone's computation continues untouched. In a looped model where the same layer runs more than once, subsequent passes are stored under `address@visit`.

A probe can operate at either sequence level (`scope: sequence`, pooling tokens with `cls`, `mean`, `last`, `max`, or learned multi-head `attention` pooling) or token level (`scope: token`). By default it uses a linear head, but it is also possible to attach an MLP head, fresh transformer layers, an optional RMSNorm (`do_rms_norm: true`), an `l1_penalty` (via [[components/matformer-module#parametereditor | ParameterEditor]]), or a fixed random orthogonal projection (`random_proj_dim`).

## MultiProbe: probing the whole model in one pass

Rather than training one probe per layer in separate runs, the [[registry:model.multiprobe | multiprobe]] model (`MultiProbeClassifier`) mounts a `ClassificationPlugin` on every socket matching `probe_targets` and returns the full `{address: logits}` dictionary in a single forward pass. Paired with the [[registry:learning_signal.multiprobe_ls | multiprobe_ls]] learning signal, every probe trains simultaneously while logging its own per-socket `train/<address>_loss` and `train/<address>_accuracy` (and during evaluation, [[registry:task.evaluation | evaluation]] automatically groups metrics by socket address):

```yaml
model:
  type: multiprobe
  base_model: "hf://Qwen/Qwen3-0.6B"
  num_classes: 2
  pooling_type: mean
  probe_targets:
    - "*.layers.*.layer_output"
    - "*final_norm"

training:
  data: train
  learning_signals: [multiprobe_ls]
  freeze: ["backbone"]
  unfreeze: ["plugins"]
  save_what: plugins
  optimizer: adamw
  lr: 1e-3
```

An entry in `probe_targets` can also be a dictionary `{"target": pattern, ...}` overriding fields for that specific probe. That is handy when you mount a probe on a socket whose width differs from the backbone's `hidden_size`.

For standard multi-layer probing setups, the `train_multiprobe` [[tools/wizards | wizard]] builds the complete YAML and launch command interactively.


## Probing on VirtualModels and ActivationStores

It is possible to collect specific sockets' activations into the [[components/stores | ActivationStore]]. Then, by setting `training.virtual_only: true` it is possible to train the exact same `multiprobe` configuration on a [[components/virtual-models | VirtualModel]], without the need to re-execute the main model live, but directly from the cached activations. The saved probe (plugins) can then seamlessy be read from the standard model.
For quick exploratory checks without setting up a PyTorch training loop at all, an existing `ActivationStore` also supports direct offline linear probing (cross-validated Ridge probes over single sockets or across a whole layer wildcard). The learned probe direction can be saved into a [[components/stores#vector-stores | VectorStore]], for example to be used for [[interpretability/steering | steering]].

## Convert a multiprobe to an early-exit classifier

Considered that for many classification tasks it is not necessary to execute all the transformer's layer, it is possible to "cut" it to produce a lighter classifier.

* `wrapper.activate_classifier(plugin_id, early_exit=True)` promotes that probe to the model's active head and tells the backbone to stop right after that layer (`stop=layer_idx`, skipping the remaining layers and `lm_head`).
* `wrapper.pack_classification_model(plugin_id, "my_classifier.ckpt", truncate_layers=True)` exports the truncated backbone together with the chosen probe into a standalone [[registry:model.classification | ClassificationModel]] checkpoint ready for inference or publishing.
