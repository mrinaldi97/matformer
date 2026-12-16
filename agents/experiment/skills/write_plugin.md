# Skill: Write & Mount a Plugin (SCOP2)

Pointer guide for extending or probing Matformer models cleanly through the Socket/Plugin system instead of PyTorch hooks or monkeypatching.

## Docs to Read First
- `docs(action="read", path="tutorials/write-a-plugin")`
- `docs(action="read", path="components/plugins")`
- `docs(action="read", path="components/sockets-and-stream")`
- `docs(action="read", path="components/cache")` (`CachedStuff`: `storage`, `additional_losses`, `additional_logs`)

## Implementation Checklist & Caveats
1. **Check existing plugins first:** `registry(action="inspect", category="plugin")` — don't reinvent `steering`, `activation_cache`, `activation_store_*`, `classification`, `dla_stats`, `residual_ablator`, `generation_trajectory`, or `*_sae`.
2. **Where to place custom code:** Save in `$MATFORMER_ASSETS/extra_plugins/<my_plugin>.py` (automatically AST-scanned by `MatformerRegistry`).
3. **Minimal pattern:**
   - Subclass `PluginConfig` (`targets`, `only_first`, `name`, `path`) + `@registry.register_dataclass("plugin", "<variant>")`.
   - Subclass `Plugin` (inherits `MatformerModule`) + `@registry.register("plugin", "<variant>", "default")`.
   - Implement `forward(self, x: TensorDC, **kwargs)`: return `None` for passive probes, or `replace(x, tensor=new_t)` for active interventions (never return a bare tensor when `x` is a `TensorDC`!).
   - Use `registry.create("linear", "linear", ...)` instead of raw `nn.Linear`.
   - **Annotation footgun:** NEVER put non-string Python type hints (e.g. `proj: nn.Linear`) on child modules of a `Plugin` subclass — `ParametersRenamer._scan_tree` expects string annotations (`"param_name:foo"` / `"transparent"`) or none.
   - **Auxiliary losses/logs:** append `AdditionalLoss(name, loss)` to `self.cache.additional_losses` and numbers to `self.cache.additional_logs` (auto-logged & cleared per step by wrapper).
   - **Optional GUI tab & commands:** decorate with `@registry.register_gui_panel(...)` (pure declarative TOML) and `@registry.register_commands(...)` in the same folder (`documentation/docs/gui_plugin_panels.md`).
4. **Mount, save & verify:**
   - Run `registry(action="rescan")` and `server(action="restart")` after adding classes.
   - Inspect available sockets via `commands(action="call", method="plugin.sockets", params={"collapse": true})`.
   - For frozen-backbone training, set `training.freeze: ["backbone"]`, `training.unfreeze: ["plugin:<variant>"]`, and `training.save_what: plugins`.
   - Live toggle without losing weights: `wrapper.disable_plugin(pid)` / `wrapper.enable_plugin(pid)`.
   - Explain to the user where the file was saved under `$MATFORMER_ASSETS/extra_plugins/` and show the minimal YAML snippet.
