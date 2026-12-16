---
title: Register a custom kernel or component
short_description: Inspect the registry, override implementations via env vars or registry.ini, and add a drop-in kernel without modifying core code.
sources:
  - matformer/matformer_registry.py
  - matformer/utils/matformer_registry_implementation.py
---
# Register a custom kernel or component

Nothing inside Matformer's core transformer instantiates `nn.Linear`, `RMSNorm`, `SwiGLU`, or FlashAttention directly: every building block is requested from [[components/registry | MatformerRegistry]] by `(category, variant)`. That means you can drop in your own CUDA/Triton kernel, normalization, optimizer, or loss function without modifying a single file inside the repository.

## 1. Inspect what is already registered

Before writing anything, ask the registry what exists and which implementations win on your machine:

```python
from matformer.matformer_registry import registry

registry.list_categories()                     # config-bearing categories
registry.list_categories(defined_only=False)   # all categories, including low-level kernels
registry.print_registry(category="mlp")
registry.get_registry_info(category="attention", as_json=True)
```

Every registered entry carries its file path, line range, priority, `requires`, `constraints`, `metadata`, and current availability test status (`not tested`, `passed`, or `failed: ...`). Because discovery uses a pure AST scan, inspecting the registry never imports PyTorch or optional CUDA extensions.

## 2. Overriding which implementation gets picked

When Matformer calls `registry.create(category, variant, preferred=..., constraints=..., **kwargs)`, it tries candidates in a strict four-step order:

1. An explicit `preferred="<name>"` passed by the caller.
2. The environment variable `MATFORMER_<CATEGORY>_<VARIANT>` (e.g. `MATFORMER_ATTENTION_NORMAL=sdpa` or `MATFORMER_MLP_SWIGLU=torch`).
3. A machine-local override in `$PREFERENCES_ASSETS/registry.ini` (editable with `./configure` or via the GUI).
4. The priority queue, from highest `priority` down.

If a candidate's `requires` package is missing, its `_test()` fails, its constraints do not match, or its constructor raises, the registry records the exact reason and moves on to the next candidate. Only when every candidate fails does it raise `NoImplementationAvailable` with a full report of what was tried.

## 3. Adding a drop-in implementation

Suppose you have a custom SwiGLU kernel (say from a Triton library) that you want Matformer models to pick up automatically. Create `$PLUGIN_ASSETS/my_swiglu.py` (under `$MATFORMER_ASSETS/extra_plugins/`):

```python
import torch
import torch.nn as nn
from matformer.dataclasses.tensors_dataclasses import apply_kernel
from matformer.matformer_registry import registry


@registry.register(
    "mlp", "swiglu", "my_triton_swiglu",
    priority=100,
    requires=["torch", "my_triton_lib"],
    constraints={"is_training": True, "is_inference": True},
    params_names={
        "w_gate.weight": "gate_proj.weight",
        "w_up.weight": "up_proj.weight",
        "w_down.weight": "down_proj.weight",
    },
)
class MyTritonSwiGLU(nn.Module):
    def __init__(self, hidden_size, ffn_factor, bias=False, **kwargs):
        super().__init__()
        inter = int(hidden_size * ffn_factor)
        self.w_gate = nn.Linear(hidden_size, inter, bias=bias)
        self.w_up = nn.Linear(hidden_size, inter, bias=bias)
        self.w_down = nn.Linear(inter, hidden_size, bias=bias)

    @staticmethod
    def _test():
        # Cheap hardware/runtime smoke test; runs once per process on first instantiation
        if not torch.cuda.is_available():
            return False
        return True

    def forward(self, x):
        return apply_kernel(self._forward_tensor, x)

    def _forward_tensor(self, t):
        return self.w_down(torch.nn.functional.silu(self.w_gate(t)) * self.w_up(t))
```

Four subtle rules make custom implementations play cleanly with the entire framework:

* **Literal decorator arguments**: because the registry reads decorators by AST without importing your file, pass literal strings, numbers, lists, and dicts (no variables or `**kwargs` unpacking). Also pick a class name that is unique across the registry.
* **Accept `TensorDC` and plain tensors**: wrapping your inner tensor op in `apply_kernel(fn, x)` guarantees the kernel works whether called inside a `TransformerBlock` (which passes a `TensorDC`) or directly on a plain `torch.Tensor`.
* **Declare `params_names`**: mapping your internal parameter names to the variant's stable names lets checkpoints trained with vanilla PyTorch or Liger load straight into your kernel (and vice versa).
* **Separate `requires`, `constraints`, `metadata`, and `_test` / `_test_config`**:
  * `requires`: external packages that must be importable.
  * `constraints`: selection filters (`is_training`, `is_inference`, `is_interpretable`, `has_word_mapping`, etc.). If an implementation declares positive capabilities, any active constraint not listed excludes it; declaring `{"is_training": False}` explicitly blocks training.
  * `metadata`: descriptive facts attached as `instance._matformer_metadata` after selection (never filters candidates).
  * `_test()`: runs once per process and caches the pass/fail result globally. If compatibility depends on specific constructor arguments (rather than the machine itself), implement `_test_config(**kwargs)` instead, its outcome is checked per call and never cached globally.

## 4. Binding a configuration dataclass

If you are registering a brand-new variant that needs its own YAML section (such as a new sequence mixer, logger, or plugin), pair it with a `MatformerConfig` dataclass:

```python
from dataclasses import dataclass
from matformer.dataclasses.matformer_config import MatformerConfig

@registry.register_dataclass("logger", "my_logger")
@dataclass
class MyLoggerConfig(MatformerConfig):
    endpoint: str = "http://localhost:8080"
```

Once registered, `type: my_logger` becomes valid in YAML, `configs.logger.instantiate()` invokes `registry.create("logger", "my_logger", config=...)`, and the documentation build automatically generates a configuration reference page from the dataclass's AST fields and `#` comments.
