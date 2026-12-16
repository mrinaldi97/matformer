---
title: Sparse Autoencoders (SAE)
short_description: Train, load, inspect, and intervene on Sparse Autoencoders mounted as plugins.
sources:
  - matformer/interpretability/sae/sparse_autoencoders.py
  - matformer/interpretability/sae/learning_signal.py
  - matformer/interpretability/sae/load_pretrained.py
---
# Sparse Autoencoders (SAE)

Sparse Autoencoders decompose dense, polysemantic hidden states into a higher-dimensional dictionary of sparsely active latent features. In Matformer, SAEs are first-class [[components/plugins | plugins]]: you can mount one (or several, across different layers) on any [[components/sockets-and-stream | socket]], train them on a live model or a [[components/virtual-models | VirtualModel]], load released community SAEs with a single `sae://` URI, and inspect or clamp individual latents live during generation.

## Built-in architectures

All four SAE variants share the base [[file:matformer/interpretability/sae/sparse_autoencoders.py:SparseAutoEncoder | SparseAutoEncoder]] plugin class and are registered under the [[registry_category:plugin | plugin]] category:

* **[[registry:plugin.standard_sae | `standard_sae`]]**: classic ReLU autoencoder with an $L_p$ sparsity penalty (`l1_coefficient`, `lp_norm`) scaled by decoder column norms and an optional coefficient warmup.
* **[[registry:plugin.topk_sae | `topk_sae`]]**: enforces exact $L_0 = k$ sparsity per token via `TopK` activation, supports sparse COO latent tensors (`sparse_activations: true`), and adds an AuxK auxiliary loss to revive dead latents (`dead_feature_window`, `aux_loss_coefficient`).
* **[[registry:plugin.batchtopk_sae | `batchtopk_sae`]]**: selects the top $k \cdot N$ activations across the whole batch during training while maintaining an exponential moving average threshold used at inference time, so easy tokens can use fewer latents and harder tokens more.
* **[[registry:plugin.jumprelu_sae | `jumprelu_sae`]]**: learns per-feature thresholds via straight-through estimators (`JumpReLUFunction` and `StepFunction`) paired with a differentiable $L_0$ penalty (`l0_coefficient`, `jumprelu_bandwidth`).

Two design choices are worth knowing up front. First, an SAE always keeps its parameters and runs its forward math in its configured `dtype` (default `float32`, outside mixed-precision autocast), even when the host model runs in `bfloat16`, preventing numerical drift in sparsity thresholds and decoder norms. Second, every SAE exposes its *own* internal sockets (`sae_input`, `hidden_pre`, `activation`, `feature_acts`, `recons`, `output`), which means you can attach an `ActivationCache`, a [[interpretability/probing | probe]], or another plugin directly onto the SAE's sparse feature activations.

## Training an SAE

During training, an SAE plugin behaves passively with respect to the host model: it encodes and decodes the activation passing through its socket, records its reconstruction error in `cache.storage["sae_losses"]`, pushes any sparsity or AuxK terms to `cache.additional_losses`, logs diagnostics (`explained_variance` with quantiles, `l0`, `dead_latents`, and latent firing-frequency quantiles) to `cache.additional_logs` every `log_every_n_steps`, and returns `None`.

The [[registry:learning_signal.sae_training | `sae_training`]] learning signal collects those reconstruction losses from the cache and sums them, so you can train one SAE or ten SAEs at different sockets in a single run:

```yaml
plugin:
  - name: sae_l12
    type: topk_sae
    targets: "*.layers.12.post_add_mlp"
    expansion_factor: 16
    k: 64

training:
  data: train
  learning_signals: [sae_training]
  freeze: ["backbone"]
  unfreeze: ["plugin:*sae*"]
  save_what: plugins
  optimizer: adamw
  lr: 3e-4
```

Just like probing, SAE training pairs naturally with an [[components/stores | ActivationStore]] and a [[components/virtual-models | VirtualModel]] (`training.virtual_only: true`), letting you train multiple SAE widths or sparsity levels without re-running the transformer. The `train_sae` [[tools/wizards | wizard]] can generate the full config for either live or virtual training.

## Loading released SAEs (`sae://`)

You do not have to train an SAE from scratch to use Matformer's tooling. The [[registry:checkpoint_holder.sae | `sae://`]] checkpoint holder reads released SAE formats, including QwenScope (`.pt`), Gemma Scope (`.safetensors`), and SAELens / Neuronpedia folders (`cfg.json` + `sae_weights.safetensors`), either from the HuggingFace Hub or from a local folder, and converts them on the fly into mount-ready Matformer plugins.

```yaml
plugin:
  - name: sae20
    type: topk_sae
    path: sae://Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_100/layer20.sae.pt
    targets: ["encoder.blocks.layers.20.post_add_mlp"]
```

It fetches only the requested file (never downloading an entire repository), infers the architecture, width, `k`, and target socket from `cfg.json` and the path (`resid_post` → `post_add_mlp`, `resid_mid` → `post_add_attn`, `mlp_out` → `post_mlp`, `attn_out` → `post_attn`), and handles transposed weights or `log_threshold` conversions automatically. Passing a bare repository path never mounts every SAE wholesale; instead, `list_plugins()` (or the `plugin.available` command) lists what the repository contains without downloading any weights.

## Live feature inspection and clamping

At inference time, a mounted SAE records the top activating features of the last forward pass (`last_top_features`: feature index, max/mean activation, and active token count). By default (`ignore_sae_output: true`), it remains passive so you can observe which features fire without introducing reconstruction error into the model.

Whenever you want to intervene causally, you can clamp (`feature_clamps[idx] = value`) or scale (`feature_scales[idx] = factor`) specific features, or set `intervene = True` to pass the SAE's reconstruction back into the residual stream. The moment any clamp, scale, or `intervene` flag is active, the plugin automatically switches to returning its reconstructed tensor (preserving `TensorDC` padding/unpadding layout). Furthermore, any decoder row `sae.direction(feature_idx)` can be extracted as a direction vector for [[interpretability/steering | activation steering]].

Because `SparseAutoEncoder` registers a built-in [[components/plugins#commands-and-gui-panels | GUI panel]] and `sae.*` commands, mounting an SAE in an interactive session immediately opens an **SAE** tab in the GUI where you can watch top firing features after every prompt and clamp or scale channels live. To find the texts in a corpus that most strongly activate a given latent, see the `top_activating` wizard.
