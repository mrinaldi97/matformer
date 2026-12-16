# Skill: Config Composition, Overrides & Sweeps (SCOP1)

Pointer guide for composing YAML configs, applying overrides, expanding `$*_ASSETS` paths, and previewing/running sweeps safely.

## Docs to Read First
- `docs(action="read", path="components/configuration")`
- `docs(action="read", path="intro/preferences")` (`$MATFORMER_ASSETS`, `$DATA_ASSETS`, `$LOG_ASSETS`, `$CONFIG_ASSETS`)

## Key Rules & Caveats
- **Always check schemas before writing YAML:** call `definition(category="<cat>", variant="<var>", yaml_skeleton=True)` (or `registry.ast_dataclass_fields(...)`) — unknown top-level sections raise immediately; unknown fields in `from_dict(strict=False)` are silently ignored unless validated.
- **Single vs Multi sections:** `MatformerConfig` sections (`model`, `tokenizer`, `training`, `virtual_model`, `activation_store`) are dicts and merge left-to-right across files; `MatformerMultiConfig` sections (`data`, `task`, `validation`, `plugin`, `checkpoint`, `weights`) are lists of named entries (`name:`).
- **Priority order (lowest → highest):** `includes:` → left-to-right YAML files → `overrides` (`path=value`). In `_merge_fields` (and nested `MatformerConfig` fields like `default_layer`), dicts deep-merge and setting a key to `null` deletes an inherited key.
- **Scientific notation:** `MatformerConfig._coerce_dict` automatically coerces YAML strings like `'5e-4'` to `float`, and preserves string keywords like `"auto"` on `Union[int, str]` fields (e.g. `training.batch_size: auto`).
- **Sweeps (`|` syntax):**
  - Any scalar string with unescaped `|` defines a sweep axis (Cartesian product). Escape literal pipes as `\|`.
  - `type` and `name` **cannot** be swept.
  - A `checkpoint` entry expanding to multiple checkpoints automatically creates a model sweep axis.
  - **Always preview first:** `config(action="sweep_preview", path=...)` (MCP) or `--sweeps` (CLI).
  - **Run a subset:** `--sweep 2`, `--sweep "1,3"`, or `--sweep "*lr-1e-4*"` (1-based index or name glob).
  - **Artifact isolation:** `_sweep_scoped` fields (`training.run_name`, `training.checkpoint_name`) are automatically suffixed with `point.name` so runs do not clobber checkpoints or RunDB rows.
  - **Model reuse:** Task sweeps that do not cross `model`/`tokenizer`/`checkpoint`/`weights`/`plugin`/`activation_store`/`virtual_model` keep the model loaded in GPU memory across points.
- **Editing configs via MCP:** Prefer `config(action="write"|"save"|"derive")` so `includes` are preserved cleanly.
