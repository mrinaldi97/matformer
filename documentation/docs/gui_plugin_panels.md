# Extensible Plugin GUI Panels

Matformer lets any built-in or user-shipped plugin contribute a live interactive tab to the GUI without editing any core frontend file. A research paper or interpretability study can ship as a single self-contained folder under `MATFORMER_ASSETS/extra_plugins/` containing:

1. A `Plugin` (and its `PluginConfig` dataclass).
2. A `MatformerCommands` RPC namespace exposing live inspection or intervention methods.
3. A small declarative `.toml` panel registered via `@registry.register_gui_panel(...)`.

Because panels are pure declarative TOML (no toolkit imports or widget code), the server parses and ships them as plain JSON over `plugin.gui_panels`. A local GUI connected to a remote GPU server over SSH or TCP renders tabs for plugins installed only on the remote server.

## Package layout

Place your paper or study module anywhere inside `MATFORMER_ASSETS/extra_plugins/`:

```text
$MATFORMER_ASSETS/extra_plugins/my_probe/
  my_probe.py
  gui_panels/
    my_probe.toml
```

The registry AST-scans `matformer/` and `MATFORMER_ASSETS/extra_plugins/` automatically on startup without importing heavy dependencies until a plugin or command is actually used.

## 1. Plugin + Panel Registration

Decorate your `Plugin` class (or command class) with `@registry.register_gui_panel(...)`:

```python
from dataclasses import dataclass
import torch
from matformer.matformer_registry import registry
from matformer.plugins.plugin_classes import Plugin, PluginConfig


@registry.register_dataclass("plugin", "linear_probe")
@dataclass
class LinearProbeConfig(PluginConfig):
    threshold: float = 0.5


@registry.register("plugin", "linear_probe", "default", requires=["torch"])
@registry.register_gui_panel(
    "linear_probe",
    title="Linear Probe",
    slot="task_inspector",
    toml="gui_panels/my_probe.toml",
    plugin_kind="linear_probe",
    when="mounted",
    order=30,
    description="Live probe scores and threshold control",
)
class LinearProbe(Plugin):
    name = "linear_probe"

    def __init__(self, config, model_config, cache):
        super().__init__(config, model_config, cache)
        self.threshold = float(config.threshold)
        self.last_scores: list[dict] = []

    def forward(self, x, *args, **kwargs):
        if self.training:
            return None
        tensor = x if isinstance(x, torch.Tensor) else x.tensor
        with torch.no_grad():
            norms = tensor.detach().float().norm(dim=-1).reshape(-1)
            self.last_scores = [
                {"token": i, "score": round(float(v), 4), "alert": float(v) > self.threshold}
                for i, v in enumerate(norms.tolist())
            ]
        return None
```

Key `@registry.register_gui_panel` options:

| Argument | Default | Meaning |
| --- | --- | --- |
| `panel_id` | required | Unique panel identifier (positional). |
| `title` | derived from `panel_id` | Tab label in the GUI. |
| `slot` | `"task_inspector"` | Target UI slot (currently `"task_inspector"` on the Task page). |
| `toml` | `None` | Path to the `.toml` file, resolved relative to the Python source file. |
| `toml_str` | `None` | Inline TOML string (alternative to `toml`, useful in single-file prototypes or tests). |
| `plugin_kind` | `None` | Exact plugin kind, glob pattern (for example `"*sae*"`), or list of patterns. |
| `when` | `"mounted"` | `"mounted"` shows the tab automatically when a matching plugin is mounted; `"always"` shows it unconditionally. |
| `order` | `50` | Tab sort order (lower appears first; built-in Steering is `10`, SAE is `20`). |
| `description` | `""` | Short human-readable summary. |

## 2. Backend RPC Namespace

Expose live read and write methods with `@registry.register_commands(...)`. Read-only methods should return empty lists cleanly when no model is loaded so the panel never errors on open.

```python
from matformer.matformer_registry import registry
from matformer.interface.commands.base import MatformerCommands


def _probes(required: bool = False):
    from matformer.interface.commands.tasks import active_session
    try:
        model = active_session().model
    except RuntimeError:
        if required:
            raise
        return []
    return [p for p in model.plugins.values() if getattr(p, "kind", "") == "linear_probe"]


@registry.register_commands("probe", description="Live linear probe inspection")
class LinearProbeCommands(MatformerCommands):
    namespace = "probe"

    def scores(self) -> dict:
        probes = _probes(required=False)
        if not probes:
            return {"scores": []}
        return {"scores": list(probes[0].last_scores)}

    def set_threshold(self, threshold: float) -> dict:
        probes = _probes(required=True)
        if not probes:
            raise RuntimeError("no linear_probe mounted")
        probes[0].threshold = float(threshold)
        return {"threshold": probes[0].threshold, "msg": f"threshold = {probes[0].threshold:g}"}
```

The same commands are automatically available over RPC, in the CLI, and in scripts.

## 3. Declarative Panel TOML

Write a concise `.toml` file using the same declarative DSL as built-in pages, with `[panel]` as the header section. Set `refresh_on_feed = true` if the panel should refresh after every prompt run.

```toml
[panel]
id = "linear_probe"
title = "Linear Probe"
refresh_on_feed = true
on_open = ["scores"]

[source.scores]
rpc = "probe.scores"
at = "scores"

[[view]]
type = "row"
layout = { stretch = "x", pad = [0, [0, 4]] }
children = [
  { type = "button", text = "Threshold…", variant = "primary", do = [{ dialog = "set_threshold" }] },
  { type = "button", text = "⟳", variant = "ghost", right = true, do = [{ refresh = ["scores"] }] },
]

[[view]]
type = "table"
id = "scores_table"
source = "scores"
columns = ["token", "score", "alert"]
height = 10
empty = "Run a prompt to see probe scores."
layout = { stretch = "both", grow = true }

[dialog.set_threshold]
title = "Probe threshold"
accept = "Update"
explicit = true
fields = [
  { name = "threshold", label = "Threshold", kind = "float", default = 0.5 },
]
do = [{ rpc = "probe.set_threshold", params = { threshold = "{answers.threshold}" }, toast = true, refresh = ["scores"] }]
```

## 4. How Discovery and Remote Rendering Work

1. When a Task page opens or switches server, the client calls `plugin.gui_panels(slot="task_inspector")`.
2. The server inspects `model.plugins` to collect `mounted_kinds` (returning `[]` safely when no model is loaded), loads each registered panel's TOML via `collect_slot_panels()`, and sends back plain JSON specs.
3. `visible_slot_panels()` decides which panels appear right now based on `when`, `mounted`, and optional user `pinned` / `hidden` overrides.
4. Built-in reference implementations:
   - Steering: `matformer/plugins/plugin_modules/steering.py`, `matformer/interface/commands/plugins.py`, `matformer/plugins/gui_panels/steering.toml`.
   - SAE: `matformer/interpretability/sae/sparse_autoencoders.py`, `matformer/interface/commands/sae.py`, `matformer/interpretability/sae/gui_panels/sae.toml`.

## 5. Static Validation

Validate every built-in page and every `matformer/**/gui_panels/*.toml` panel spec before opening the GUI:

```bash
.venv/bin/python tools/speccheck.py
```

`speccheck.py` checks TOML syntax, component types, action verbs, dialog references, source bindings, and table pointers without launching a window or loading a model.
