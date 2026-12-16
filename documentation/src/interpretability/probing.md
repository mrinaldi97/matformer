---
title: Probing
short_description: Train linear, MLP, or multi-layer probes across sockets on live or virtual models.
sources:
  - matformer/transformer_blocks/models/classification_models.py
  - matformer/training/learning_signals/multiprobe.py
---
# Probing

Probing is one of the simplest ways to ask what information a model represents, and *where* in the network that information becomes linearly (or non-linearly) accessible. In Matformer, probing is not a separate bolt-on script: a probe is just a [[components/plugins | ClassificationPlugin]] mounted on a [[components/sockets-and-stream | socket]] in passive mode (`as_probe: true`).

## How a probe works

[[file:matformer/transformer_blocks/models/classification_models.py:ClassificationPlugin | ClassificationPlugin]] is the same module Matformer uses for standard classification fine-tuning (`model: classification`). When `as_probe: true`, instead of replacing the tensor flowing through the socket, it computes logits from the activation and writes them into `cache.storage["probe_outputs"][address]`, then returns `None` so the backbone's computation continues untouched. In a looped model where the same layer runs more than once, subsequent passes are stored under `address@visit`, letting you inspect how representations evolve across iterations.

A probe can operate at either sequence level (`scope: sequence`, pooling tokens with `cls`, `mean`, `last`, `max`, or learned multi-head `attention` pooling) or token level (`scope: token`). By default it uses a linear head, which is what you usually want for linear probing, though you can also attach an MLP head, an optional RMSNorm (`do_rms_norm: true`), an `l1_penalty` (via [[components/matformer-module#parametereditor | ParameterEditor]]), or a fixed random orthogonal projection (`random_proj_dim`) when you want a capacity-controlled baseline.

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

An entry in `probe_targets` does not have to be a bare pattern string: it can also be a dictionary `{"target": pattern, ...}` overriding fields for that specific probe. That is handy when you mount a probe on a socket whose width differs from the backbone's `hidden_size`, for instance, probing the latent space of a mounted [[interpretability/sae | Sparse Autoencoder]] (`in_features: 16384`) in the exact same run as residual-stream probes.

Because `save_what: plugins` writes only the lightweight probe `.pt` files into the companion `*_plugins/` folder, you never duplicate the backbone weights.

## Probing on VirtualModels and ActivationStores

If you plan to sweep probe hyperparameters, pooling types, or regularization strengths over a frozen backbone, recomputing the transformer on every epoch is wasted compute. Collect the sockets you care about once into an [[components/stores | ActivationStore]], set `training.virtual_only: true`, and train the exact same `multiprobe` configuration on a [[components/virtual-models | VirtualModel]]. Every probe trains on the cached activations at a fraction of the cost, and once you are happy with the result you can mount the saved probe files straight onto the live model.

For quick exploratory checks without setting up a PyTorch training loop at all, an existing `ActivationStore` also supports direct offline linear probing (cross-validated Ridge probes over single sockets or across a whole layer wildcard, optionally saving the learned probe direction straight into a [[components/stores#vector-stores | VectorStore]] to use for [[interpretability/steering | steering]]).

## From a probe to an early-exit classifier

A MultiProbe experiment often reveals that the signal you care about peaks well before the final layer. Instead of leaving that finding in a plot, [[components/wrapper | MatformerModelWrapper]] lets you turn any trained probe directly into a working classifier:

* `wrapper.activate_classifier(plugin_id, early_exit=True)` promotes that probe to the model's active head and tells the backbone to stop right after that layer (`stop=layer_idx`, skipping the remaining layers and `lm_head`).
* `wrapper.pack_classification_model(plugin_id, "my_classifier.ckpt", truncate_layers=True)` exports the truncated backbone together with the chosen probe into a standalone [[registry:model.classification | ClassificationModel]] checkpoint ready for inference or publishing.

For standard multi-layer probing setups, the `train_multiprobe` [[tools/wizards | wizard]] builds the complete YAML and launch command interactively.
