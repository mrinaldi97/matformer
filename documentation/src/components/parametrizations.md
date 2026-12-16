---
title: Parametrizations (LoRA)
short_description: Weight-space parametrizations such as LoRA, symmetrical to plugins, with stable keys, saving, merging, and weight-space interpretability tools.
sources:
  - matformer/plugins/attachment_base.py
  - matformer/plugins/parametrization_classes.py
  - matformer/plugins/parametrization_manager.py
  - matformer/plugins/parametrization_modules/lora.py
  - matformer/interface/commands/parametrizations.py
category_docs: [parametrization]
---
# Parametrizations

Parametrizations are the weight-space counterpart to [[components/plugins | plugins]]. While plugins intercept activations at [[components/sockets-and-stream | sockets]], parametrizations wrap PyTorch `nn.utils.parametrize` directly on leaf parameters (`W -> g(W)`) without touching fused attention or MLP kernels. Examples of this are `lora` and `dora`.

Base weights keep the standard stable keys (e.g. `layers.0.attn.q_proj.weight`), while adapter weights are children of the "weight" key (`layers.0.attn.q_proj.weight.lora_math.A/B`). Registered parametrizations inherit from [[file:matformer/plugins/parametrization_classes.py:Parametrization | Parametrization]] and declare `target_types` using registry `(category, variant)` pairs (for example `(("linear", "linear"), ("embedding", "*"))`), so they automatically support every registered backend (PyTorch, TransformerEngine, etc.).

## LoRA from YAML

Configure parametrizations under the `parametrization:` multi-config section (same syntax as `plugin:`):

```yaml
model:
  base_model: "hf://Qwen/Qwen3-0.6B"

parametrization:
  - type: lora
    name: lora_math
    targets: ["*.q_proj", "*.v_proj"]
    rank: 8
    lora_alpha: 16.0

training:
  freeze: ["backbone"]            # omit to fine-tune base model + LoRA jointly
  save_what: parametrizations     # saves only the small .pt bundle (or "model" / "both")
```

To reload a saved bundle from YAML, set `path:` instead of `targets:`:

```yaml
parametrization:
  - path: "$CHECKPOINT_ASSETS/.../lora_math_e1_s500.pt"
```

## Runtime, Merging, and Interpretability

`MatformerModelWrapper` inherits [[file:matformer/plugins/parametrization_manager.py:ParametrizationManager | ParametrizationManager]] and exposes both Python methods and the `parametrization.*` RPC commands:

```python
model.parametrize("*.q_proj", "lora", config=LoRAConfig(rank=8), name="lora_math")
model.save_parametrization("lora_math", "lora_math.pt")
model.load_parametrization("lora_math.pt")

# Toggle or compare against base weights
with model.without_parametrizations():
    base_out = model(x)

# Weight-space inspection (ParameterEditor + fast low-rank SVD report)
delta = model.weight_delta("encoder.blocks.layers.0.attn.q_proj.weight")
model.stats("encoder.blocks.layers.0.attn.q_proj.weight", effective=True)
print(model.parametrization_report("lora_math"))

# Reversible weight-space hook (non-destructive)
with model.weight_hook("*.q_proj", lambda W: W * 0.5):
    scaled_out = model(x)

# Bake adapter permanently into base weights and save a plain checkpoint
model.merge_parametrization("lora_math")
model.save_checkpoint("merged_model.ckpt")
```
