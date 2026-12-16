---
title: Plugins
short_description: How to expand models with new experimental features integrating them in the computational graph or diagnostic/intepretability blocks.
sources:
  - matformer/plugins/plugin_manager.py
  - matformer/plugins/plugin_classes.py
  - matformer/plugins/socket_mixin.py
  - matformer/transformer_blocks/models/classification_models.py
registry_docs: plugin.classification
category_docs: [plugin]
tutorial: write-a-plugin
---
# Plugins

Plugins are the easiest way to insert additional components in Matformer models. Plugins are very flexible objects which can take part of the model's computational graph either to modify its behaviour or to record its activity.
Plugins are defined as "active" when they modify the input by returning a different value (for example, a plugin to do [[registry:plugin.steering | steering]]) or they can be "passive", where they just do something on the input value without changing it (for example, storing it in a database or analyzing it). Active plugins can be trained together with the model, or trained alone by [[training/wrapper#freezing | freezing]] the main backbone. This is useful either for stuff to do with the pre-trained model (probing, training [[registry:plugin.topk_sae | sparse autoencoders]]...) or even to add custom components to models.

In short, a plugin is a module mounted in a [[components/sockets-and-stream#the-socket-object | socket]]. It is part of the module tree and the state dict, and it can have trainable parameters. Structural components (the [[registry_category:mlp | MLP]], the [[registry:sequence_mixer.attention | attention]], a [[registry_category:norm | norm]]) are also mounted in sockets; plugins can be inserted before them, after them, or in place of them.

## The Plugin base class

Every plugin inherits from [[file:matformer/plugins/plugin_classes.py:Plugin | Plugin]], which itself inherits from [[components/matformer-module | MatformerModule]]. A plugin is treated as a standard component of the model: it has stable parameter names, supports [[components/matformer-module#parametereditor | ParameterEditor]], and can even expose its own sockets to mount a second plugin inside the first one (for instance, attaching an activation recorder or a probe onto the latent features of a mounted [[interpretability/sae | Sparse Autoencoder]]!).

Its constructor receives three objects: its typed `config` (a [[file:matformer/plugins/plugin_classes.py:PluginConfig | PluginConfig]] subclass, which is a `MatformerMultiConfig`), the `model_config` of the host architecture (to get attributes such as hidden_size), and the shared [[components/cache | CachedStuff]] object. Through `self.cache`, a plugin can read or write shared state in `cache.storage`, inject auxiliary loss terms into `cache.additional_losses` during training, or report custom numbers in `cache.additional_logs`, without changing the code of the wrapper or the trainer.

Once mounted, the manager attaches the plugin to its socket and exposes four properties: `address` (the full dotted address such as `encoder.blocks.layers.3.post_add_mlp`), `layer_idx` (the enclosing layer index, or `None` outside a layer), `index` (its position inside the socket's chain), and `visit` (how many times that socket has run in the current forward pass, useful for looped models). Its `forward(self, x, **kwargs)` receives a [[components/tensors | TensorDC]]: returning `None` keeps the plugin passive, while returning a `TensorDC` replaces the value flowing through the socket.

`PluginConfig` provides four base fields shared by every plugin: `targets` (one pattern or a list of patterns selecting where to mount), `only_first` (mount on the first matching socket only), `name` (an optional instance alias), and `path`, to load pre-trained plugins (either via Matformer or through loaders such as sae://)

## How PluginManager works

[[file:matformer/plugins/plugin_manager.py:PluginManager | PluginManager]] is mixed into [[components/wrapper | MatformerModelWrapper]] and controls the entire lifecycle of sockets and plugins. At startup, `init_plugins()` builds a sorted address index of every socket, mounts whatever is declared in the `plugin:` section of the configuration, and then mounts any model-intrinsic plugins returned by `model.default_plugins()` (for example, `TransformerWithClassificationHead` mounts its `ClassificationPlugin` on `*.final_norm`).

Everything mounted during `init_plugins()` is tagged as belonging to the `"model"` origin, whereas anything attached later in an interactive session or script has `"runtime"` origin (`plugin_origin` / `temporary_plugins`). That distinction is useful to avoid confounding temporary diagnostic plugins from architectural parts of the model.

Target resolution uses `fnmatch` globs (where `*` crosses dots) or substring matching over socket addresses; `wrapper.inspect("*")` shows every socket address and what is currently present in each one.

A YAML example is the following:

```yaml
plugin:
  - name: my_probe
    type: classification
    targets: "*.layers.*.post_add_mlp"
    scope: sequence
    pooling_type: mean
    num_classes: 2
    as_probe: true
```

If `targets` is omitted, the plugin stays unmounted until being attached explicitly. When `path` is set on a plugin entry, `mount_configured()` loads the saved artifact through [[loading/checkpoint-holder | CheckpointHolder]] and mounts it at its saved socket address, while any explicit fields you wrote in YAML override the saved config.

At runtime, the manager lets you manipulate the graph live:

```python
wrapper.add_end("*.layers.*.post_add_mlp", cfg)          # append at the end of matching sockets
wrapper.add_first("*.layers.3.self_attn", plugin_obj)    # insert before the structural block
wrapper.attach("*.layers.3.pre_attn", cfg, at=1, name="x")
wrapper.replace("*.layers.0.pre_attn", new_component)
wrapper.swap("*.layers.3.pre_attn", 0, 1)
wrapper.reorder("*.layers.3.pre_attn", [1, 0])
wrapper.detach("*.layers.*.post_add_mlp", "my_probe")
wrapper.inspect("*.layers.3.*")
```

Freshly mounted plugins are automatically initialized, moved to the model's device and dtype (unless the plugin explicitly declares its own `compute_dtype` or `config.dtype`), and put in the model's current train/eval mode. If a newly mounted plugin defines sockets of its own, the manager re-indexes sockets right away so downstream plugins can target them.

Beyond `attach` and `detach`, the manager tracks three live states: **active** (`wrapper.plugins`), **disabled** (`wrapper.disabled_plugins`, via `disable_plugin` / `enable_plugin`, which detaches a plugin from the graph without discarding its weights or remembering where it sat), and **available** (`wrapper.available_plugins`, via `register_available_plugins`, which lists external saved plugins discovered in a folder or Hub repository and loads them lazily only when enabled).

## Names and state dict

When a plugin is mounted on a socket, the manager gives it a unique instance name within that socket (appending `_1`, `_2`, ... if the name is already taken) and a global identifier `plugin.id = f"{socket.address}_{plugin.name}"`.

Because the plugin is registered as a child module of `socket.owner` (`add_module`) and annotated in `socket.owner.__instance_annotations__` with `param_name:{socket.name}.{plugin.name}`, its weights become part of the model's PyTorch module tree and its [[components/matformer-module#parameterrenamer | stable state dict]] seamlessly. That single mechanism means plugin parameters are automatically picked up by the optimizer, saved inside training checkpoints, and addressable by [[components/wrapper#freezing | freeze/unfreeze rules]] (`plugins`, `plugin:<kind>`, `socket:<glob>`, or stable parameter globs).

## Save and restore

Calling `plugin.save(path)` writes a single self-describing `.pt` file containing the plugin's registered kind, instance alias, socket address, position `index` inside the socket, config dictionary, and `stable_state_dict()`. During training, [[training/trainer | MatformerTrainer]] can also save plugins alongside checkpoints into a companion `*_plugins/` directory (controlled by `training.save_what`: `'model'`, `'plugins'`, or `'both'`).

To load pre-trained plugins, `plugin.load(path=...)` reloads weights into an existing instance, while `wrapper.mount_plugins(holder.get_plugins())`, or simply pointing a `weights:` or `plugin:` YAML entry at the saved file or `*_plugins/` directory, rebuilds the plugin from its saved config, remounts it at the original socket address and chain position, and loads its weights.

## Commands and GUI panels

One of the nicest consequences of Matformer's modularity is that a plugin does not have to stop at a PyTorch `nn.Module`. Right next to your plugin class, even inside a standalone folder under `MATFORMER_ASSETS/extra_plugins/`, you can register:

1. An RPC command namespace via `@registry.register_commands(...)` exposing live inspection or intervention methods (available simultaneously in Python, CLI, RPC server, and [[intro/agents_mcp | MCP]]).
2. A lightweight declarative TOML panel via `@registry.register_gui_panel(panel_id, title=..., slot="task_inspector", toml=..., plugin_kind=..., when="mounted")`.

Because panels are pure declarative TOML with zero GUI toolkit imports, the server serves them as plain JSON whenever a matching plugin is mounted on the active model. Both the built-in [[interpretability/steering | Steering]] and [[interpretability/sae | SAE]] plugins use this mechanism to create interactive tabs in the Task inspector automatically. In practice, this means an interpretability method or architectural experiment can be packaged as a single self-contained folder (model plugin, commands, and live interface) ready to share alongside a paper without modifying Matformer itself.

