---
title: Write a plugin
short_description: Build passive and active trainable plugins, emit auxiliary losses, save/restore weights, and optionally expose a live GUI tab.
sources:
  - matformer/plugins/plugin_classes.py
  - matformer/plugins/plugin_manager.py
  - matformer/utils/matformer_cache.py
---
# Write a plugin

In Matformer, [[components/plugins | plugins]] are how you observe, modify, or extend a neural network without touching a single line of the model's code. If you find yourself reaching for PyTorch's `register_forward_hook` or monkey-patching a transformer block, a plugin is almost always the cleaner answer.

Below we build two plugins, a **passive** probe that records residual norms and an **active, trainable** bottleneck adapter that modifies the residual stream and contributes an auxiliary regularization loss, and then show how to mount, save, and even attach a live GUI tab to them.

Put your code anywhere under `$PLUGIN_ASSETS` (`$MATFORMER_ASSETS/extra_plugins/`), for example `$PLUGIN_ASSETS/my_plugins.py`. The [[components/registry | registry]] scans that directory automatically at startup.

## 1. A passive diagnostic plugin

A plugin has two pieces: a [[file:matformer/plugins/plugin_classes.py:PluginConfig | PluginConfig]] subclass (which inherits `targets`, `only_first`, `name`, and `path`) and a [[file:matformer/plugins/plugin_classes.py:Plugin | Plugin]] subclass (which inherits from [[components/matformer-module | MatformerModule]]).

```python
from dataclasses import dataclass
import torch
from matformer.matformer_registry import registry
from matformer.plugins.plugin_classes import Plugin, PluginConfig


@registry.register_dataclass("plugin", "norm_probe")
@dataclass
class NormProbeConfig(PluginConfig):
    key: str = "residual_norms"


@registry.register("plugin", "norm_probe", "default")
class NormProbe(Plugin):
    name = "norm_probe"

    def forward(self, x, **kwargs):
        # x is a TensorDC (NormalTensor, PaddedTensor, or UnpaddedTensor)
        value = x.tensor.detach().float().norm(dim=-1).mean()
        bucket = self.cache.storage.setdefault(self.config.key, {})
        # self.address and self.visit tell you exactly which socket and loop pass fired
        tag = f"{self.address}@{self.visit}" if self.visit else self.address
        bucket[tag] = float(value)
        return None   # returning None keeps the plugin passive
```

Returning `None` tells the [[components/sockets-and-stream | Socket]] to pass `x` on untouched. Because `NormProbe` writes into `self.cache.storage`, any downstream plugin or [[tasks/index | task]] can read `model.cache.storage["residual_norms"]` after the forward pass.

## 2. An active, trainable plugin with auxiliary losses

Active plugins are where Matformer's socket architecture really pays off. Suppose we want to insert a trainable low-rank bottleneck adapter on selected layers, penalize its activation magnitude with an auxiliary loss during training, and log its gate norm on every step:

```python
from dataclasses import dataclass, replace
import torch
import torch.nn as nn
from matformer.matformer_registry import registry
from matformer.plugins.plugin_classes import Plugin, PluginConfig
from matformer.utils.matformer_cache import AdditionalLoss


@registry.register_dataclass("plugin", "resid_adapter")
@dataclass
class ResidAdapterConfig(PluginConfig):
    bottleneck_dim: int = 64
    scale_init: float = 0.01
    reg_weight: float = 1e-4


@registry.register("plugin", "resid_adapter", "default")
class ResidAdapter(Plugin):
    name = "resid_adapter"
    down: "param_name:down"
    up: "param_name:up"

    def __init__(self, config, model_config, cache):
        super().__init__(config, model_config, cache)
        d = model_config.hidden_size
        self.down = registry.create("linear", "linear", in_features=d, out_features=config.bottleneck_dim, bias=False)
        self.up = registry.create("linear", "linear", in_features=config.bottleneck_dim, out_features=d, bias=False)
        self.scale = nn.Parameter(torch.tensor(float(config.scale_init)))
        self.enabled = True

    def forward(self, x, **kwargs):
        if not self.enabled:
            return None
        # Keep the math TensorDC-safe: works on NormalTensor, PaddedTensor, and UnpaddedTensor
        h = torch.nn.functional.gelu(self.down(x).tensor)
        delta = self.up(replace(x, tensor=h)).tensor * self.scale

        if self.training and self.config.reg_weight > 0:
            reg = self.config.reg_weight * h.pow(2).mean()
            self.cache.additional_losses.append(AdditionalLoss(f"adapter/{self.id}/reg", reg))
            self.cache.additional_logs[f"adapter/{self.id}/scale"] = self.scale.detach().abs()

        # Returning a new TensorDC replaces the tensor flowing through the socket
        return replace(x, tensor=x.tensor + delta)
```

Notice a few Matformer idioms working together here:

* **No raw `nn.Linear`**: linear layers go through `registry.create("linear", "linear", ...)` and accept `TensorDC` directly.
* **Preserve `TensorDC`**: returning `replace(x, tensor=...)` keeps `padding_mask`, `cu_seqlens`, `following_attributes`, and `attributes` intact so the rest of the transformer never sees a bare tensor.
* **String annotations only**: `down: "param_name:down"` gives the module a clean stable key inside `stable_state_dict()`. Avoid putting non-string Python type annotations (like `down: nn.Linear`) on child module attributes of a `MatformerModule`, because `ParametersRenamer` inspects string annotations when scanning the tree.
* **Automatic training integration**: any `AdditionalLoss` appended to `self.cache.additional_losses` is summed into the training loss and logged as `train/adapter/<id>/reg` and `train/aux_loss` automatically by [[components/wrapper | MatformerModelWrapper]], and `self.cache.additional_logs` is logged without affecting gradients.

## 3. Mounting from YAML or at runtime

From YAML, mount the adapter on every layer's post-MLP residual stream and freeze the backbone so only the adapter trains:

```yaml
plugin:
  - name: adapter
    type: resid_adapter
    targets: "*.layers.*.post_add_mlp"
    bottleneck_dim: 64
    reg_weight: 1e-4

training:
  freeze: ["backbone"]
  unfreeze: ["plugin:resid_adapter"]
  save_what: plugins
```

At runtime (for example in a notebook or interactive script), you can inspect sockets, attach, temporarily disable without losing weights, or detach:

```python
print(wrapper.inspect("*.layers.0.*"))

mounted = wrapper.add_end("*.layers.*.post_add_mlp", ResidAdapterConfig(bottleneck_dim=64), name="adapter")
pid = mounted[0].id

wrapper.disable_plugin(pid)   # detaches from the graph, keeps weights & original socket position
wrapper.enable_plugin(pid)    # mounts right back at the same socket and index
wrapper.detach("*.layers.*.post_add_mlp", "adapter")
```

If a target glob matches no sockets, `attach` raises loudly, usually a sign that the pattern has a typo or that you targeted an internal socket (like `attn_pattern`) on a fused kernel instead of an interpretable one (`wrapper.set_interpretable_layers(...)`).

## 4. Saving and restoring plugin weights

To save a trained plugin independently of the backbone:

```python
mounted[0].save("my_adapter_l0.pt")
```

The saved `.pt` file is self-describing (kind, alias, socket address, chain index, config, and `stable_state_dict()`). Anyone can later mount it onto the base model in YAML with zero boilerplate:

```yaml
weights:
  - path: my_adapter_l0.pt    # or a whole *_plugins/ directory
```

## 5. Optional: shipping commands and a live GUI tab

If you want to toggle or inspect your plugin interactively from the CLI, RPC server, MCP, or GUI, without touching any frontend file, place a small `MatformerCommands` class and a declarative TOML file right beside `my_plugins.py` inside `$PLUGIN_ASSETS/my_study/` and add `@registry.register_gui_panel(...)` onto `ResidAdapter`:

```python
@registry.register("plugin", "resid_adapter", "default")
@registry.register_gui_panel(
    "resid_adapter",
    title="Residual Adapter",
    slot="task_inspector",
    toml="gui_panels/resid_adapter.toml",
    plugin_kind="resid_adapter",
    when="mounted",
)
class ResidAdapter(Plugin):
    ...
```

Whenever `ResidAdapter` is mounted on the active model, the server automatically sends the TOML spec over RPC and the GUI opens a **Residual Adapter** tab in the Task inspector, even across an SSH connection to a remote GPU host. Check the built-in [[interpretability/steering | steering]] and [[interpretability/sae | SAE]] plugins as compact working references.
