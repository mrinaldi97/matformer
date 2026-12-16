---
title: The Matformer Registry
short_description: Where each component is registered and linked with its dataclass, documentation and GUI panel.
sources:
  - matformer/utils/matformer_registry_implementation.py
  - matformer/matformer_registry.py
tutorial: registry
---
# The Matformer Registry

The Matformer architecture tries to avoid every direct instantiation of hard-coded classes of neural network components. Instead, every implementation of the core components is managed by the MatformerRegistry. This means that it is possible to define modules for every component of the model, such as [[registry:mlp | MLP]], [[registry:sequence_mixer | mixer/attention implementations]], [[registry:norm | layer normalizations]]... In this way the model is not bound to specific implementation (such as vanilla pyTorch) but it is immediately possible to adopt different kernels without touching a single line of the [[components/transformer | core transformer implementation]]
This gives an extreme flexibility to the developer: just by putting python files in the repo's folders (or in the [[MatformerAssets]] folder) and decorating the class with a decorator it is possible to substitute every module of the network, as well as add new components to the framework, such as new [[MatformerTask | tasks]]. 
By using the registry it is also possible to import customized experimental modules that can be mounted on many different entry points of the model, and, if necessary, they can be trained together with the rest of the network! Adding custom components to a transformer model has never been so easy. (see [[components/plugins | Plugins]])

The registry data also feeds the documentation. Every category, every variant and every implementation has a page. Start from the [[registry | registry reference]]; each variant page links to its configuration dataclass and then directly to the Python class.

The registry has the following hierarchy:

```
_registry (dict)
└── category (dict)        example: "attention", "norm", "linear", "embedding", "mlp", "loss"
    └── variant (dict)     example: "geglu", "swiglu", "rmsnorm", "flash", "gated_deltanet", "mamba"
        └── name (dict)    example: "torch", "liger", "nvidia-transformer-engine"
            ├── requires      list of required libraries, used for fallback
            ├── priority      order of the variant, e.g. torch 0, liger 1, nvidia 2
            ├── constraints   contexts in which the implementation can be used, e.g. ["is_training"]
            ├── metadata      free dictionary
            └── params_names  stable parameter names, used to load checkpoints across implementations
```

## How to explore the registry

From the console:

```python
from matformer.matformer_registry import registry

registry.list_categories()                 # everything that can appear in a YAML file
registry.print_registry()                  # the whole tree, with files and priorities
registry.print_registry(category="attention")
registry.get_registry_info(category="model", as_json=True)
```

To browse all registered categories, variants, implementations, and configuration dataclasses in one table, open the dedicated [[registry | Registry index]] (or jump straight to the [[configuration/index | Configuration dataclasses]]).

## Add a custom implementation

Put your script in repo's folders, or, to keep it out of the repo, in `[[MatformerAssets | MATFORMER_ASSETS/extra_plugins]]`, as both locations are lazily scanned by the registry.

Then, you don't have to do anything by hand, as the registration is handled by an easy to use [[file:matformer/utils/matformer_registry_implementation.py:register | decorator]], example:

```python
from matformer.matformer_registry import registry

@registry.register("mlp", "swiglu", "a_name_for_your_swiglu_kernel",
       params_names={'w13.weight': 'gate_proj.weight',
                     'w2.weight': 'down_proj.weight'},
       priority=100, requires=["torch", "my_custom_library"])
class MySwigluImplementation(nn.Module):
    # (your code here)

    @staticmethod
    def _test():
        # Return True (or simply don't raise) if this component works on this machine
        ...
```

It's very simple to define a module and let Matformer handle the picking of correct implementation for you:

```python
registry.create("mlp", "swiglu", hidden_size=768, ffn_factor=4)
```

These are the only requirements to seamless integrate different custom implementation of basic modules into a Matformer model! Just be careful to match conventions for `param_names` if you want that your model correctly loads also with other implementation, and be sure to accept [[components/tensors | TensorDC]] tensors as input instead of plain `torch.tensor`.

## Preferences, availability tests and constraints

Implementation choice can be modified without touching code: the [[env_vars | environment variable]] `MATFORMER_<CATEGORY>_<VARIANT>` (ex. `MATFORMER_ATTENTION_NORMAL=sdpa`) forces a specific implementation. Another way is to call `create()` with a "preferred" argument (`create(..., preferred='liger')`).

If nothing is specifically declared, the implementation is decided by a priority queue. Once an implementation is chosen it is instantiated; if it cannot be built, the registry tries the next one. The file registry.ini, that can also be compiled using the tool available in the repo's root or via the GUI, can be used to set persisting [[intro/preferences | preferences]].

### Availability tests

An implementation may define a class-level `_test()` method that it is run by the registry at instantiation time. 

Constraints describe what an implementation can be used for. For example, a [[file:matformer/modules/attention_implementations/flashinfer.py | FlashInfer kernel]] usable for inference but not for training is declared as:

```python
@registry.register("attention", "normal", "flashinfer", priority=20, constraints=["is_inference"])
```

`registry.create("attention", "normal", constraints=["is_training"], ...)` automatically skips it even if it has the highest priority. `registry.set_default_constraints(["is_training"])` applies the constraint to every subsequent `create()` call.

To sum up,

* `requires`: external libraries the implementation needs to exist at all (e.g. `["flash_attn"]`). 
* `constraints`: whether the implementation can be selected in the current context (e.g. `is_training`, `softcap`). If a constraint is not satisfied, the implementation is skipped and the next candidate is tried.
* `metadata`: how to call an implementation that has already been selected (tensor order, packed-qkv support, and so on). It is attached to the instance as `_matformer_metadata` and does not affect the choice.

## Linking config dataclasses

A dataclass can be bound to a registered implementation with [[file:matformer/utils/matformer_registry_implementation.py:register_dataclass | register_dataclass]]:

```python
@registry.register("logger", "sqlite", "default")
class SQLiteLogger:
    ...

@registry.register_dataclass("logger", "sqlite", default=True)
@dataclass
class SQLiteLoggerConfig(LoggerConfig):
    log_db: str = "matformer.db"
```

Every [[components/configuration | YAML section]] is keyed by category and picks its variant with a `type` field (`logger: {type: sqlite, ...}`).  `load_config.instantiate()` directly instantiate the object with the configuration set.

## Documentation helpers

* `get_registry_info()` returns a nested dictionary with the default variant of every category and, for every variant, its dataclass and implementations. Each entry contains the file path and the line range of the class.

* `_get_filepath(pkgname)` resolves a package name to its file. `test_status(impl)` reports the result of an availability test. `list_categories(defined_only=False)` includes categories that have implementations but no dataclass.
* `get_definition(category, variant=None)` returns the configuration dataclass bound to a variant (or to the category's default when `variant` is omitted); `ast_dataclass_fields(pkgname)` reads a dataclass's fields directly from source without importing heavy dependencies.
* `list_commands()` and `get_commands(namespace)` inspect the registered command namespaces.

## Commands and GUI panel registries

Besides neural modules and configuration dataclasses, the same AST-scanned registry also indexes two interface-level extension points so that user plugins and external packages can expose their own controls without touching the core codebase.

With `@registry.register_commands(namespace, description=...)`, a class inheriting from `MatformerCommands` publishes a dotted RPC namespace (such as `plugin`, `steer`, `sae`, or `data`). Because discovery happens through the registry, any command set placed in the repository or under `MATFORMER_ASSETS/extra_plugins` is automatically picked up by the [[tools/server | server]], the CLI, the GUI, and the [[intro/agents_mcp | MCP server]].

In the same spirit, `@registry.register_gui_panel(panel_id, title=..., slot=..., toml=..., plugin_kind=..., when="mounted")` binds a small declarative TOML layout to a plugin or command set. A research module can therefore ship its neural component, its commands, and its live GUI tab in one self-contained folder (see [[components/plugins#commands-and-gui-panels | Plugins]]).



