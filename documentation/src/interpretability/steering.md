---
title: Activation Steering
short_description: Steer or ablate representations along saved or inline directions at any socket.
sources:
  - matformer/plugins/plugin_modules/steering.py
---
# Activation Steering

Activation steering tests, or exploits, the linear representation hypothesis directly during inference: if a concept corresponds to a direction $v$ in a layer's representation space, adding $\alpha \cdot v$ to the stream at that socket nudges the model toward the concept when $\alpha > 0$, and suppresses or ablates it when $\alpha < 0$.

In Matformer, steering is implemented as a lightweight active [[components/plugins | plugin]], [[registry:plugin.steering | `steering`]] (`Steering`), which you can mount on any residual-stream or component socket (`*post_add_mlp`, `*layer_output`, `*post_attn`, ...), combine across multiple layers simultaneously, and toggle or rescale on the fly.

## Sourcing a steering direction

A `Steering` plugin needs a 1-D vector matching the model's `hidden_size` (dimension mismatches raise immediately at construction time). You can supply that vector in three ways:

1. **From a [[components/stores#vector-stores | VectorStore]]** (`vector_store`, `vector_name`, plus optional `vector_backend` and `vector_databank`): the cleanest workflow for experiments, since directions produced by contrastive pairs, linear probes, class prototypes, or SAE decoder columns all live in the same store with their provenance metadata.
2. **From a file** (`direction_file`): a `.json` list (or dict with a `"direction"` / `"vector"` key) or a `.pt` tensor.
3. **Inline** (`direction`): a plain list of floats directly in the YAML or RPC payload.

```yaml
plugin:
  - name: honesty_steer
    type: steering
    targets: "encoder.blocks.layers.14.post_add_mlp"
    vector_store: "$STORE_ASSETS/directions.lmdb"
    vector_name: "contrastive_honesty_l14"
    alpha: 1.5
    positions: all    # all | last | first
```

The `positions` field decides which tokens receive the perturbation: `"all"` adds $\alpha \cdot v$ to every position, `"last"` steers only the last token (useful during autoregressive generation so earlier context stays untouched), and `"first"` steers only position 0. When `enabled` is `False` or `alpha == 0`, the plugin returns `None` and becomes a zero-overhead no-op.

## Building steering vectors and running live interventions

Because Matformer treats vectors as first-class objects across its stores and plugins, directions can come from several places:

* **Contrastive activation addition**: collect activations on positive vs. negative prompt pairs and take the difference of means, the `steering_contrastive` [[tools/wizards | wizard]] walks through this end-to-end.
* **Linear probes**: a binary linear probe trained on an [[components/stores | ActivationStore]] (or via [[interpretability/probing | MultiProbe]]) yields a separating normal vector that can be saved straight to a `VectorStore`.
* **SAE features**: any decoder row `sae.direction(feature_idx)` from a trained or loaded [[interpretability/sae | Sparse Autoencoder]] is already a residual-stream direction ready to steer with.

At runtime, you can adjust strength (`plugin.set_alpha(val)`), swap the direction (`plugin.set_direction(vec, alpha=...)`), or disable/re-enable the plugin without reloading the model. Like SAEs, `Steering` ships with its own `steer.*` commands and a declarative [[components/plugins#commands-and-gui-panels | GUI panel]] that appears automatically in the Task inspector whenever a steering plugin is mounted, giving you live sliders and toggles right next to the generation console.
