# Skill: Create or Extend a Wizard (SCOP3)

Wizards are 100% declarative TOML under `matformer/wizards/definitions/` driven by the generic engine (`matformer/wizards/engine.py`) and pure expression/filter evaluator (`matformer/wizards/expr.py`). Never hardcode wizard logic in GUI/Tk.

## File Layout
- `matformer/wizards/definitions/<id>.toml` — one wizard (`id`, `title`, `description`, `category`, `order`, optional `includes`, `[[steps]]`, `[[config_rules]]`, `[action]`, `[presets.*]`).
- `matformer/wizards/definitions/_fragments/*.toml` — reusable steps, field blocks, presets, and rules (`include` for a whole step; `include_fields` for field subsets with optional `when`, `prefix`, `rename`, `exclude`, `defaults`, `labels`). Nested `include_fields` inside an `include`d step fragment are expanded automatically with combined `when` scopes.
- `matformer/wizards/definitions/_catalog.toml` — central `categories`, valid YAML `sections` (add new `MatformerConfig` sections here), `default_names`, and `file_extension_variants`.

## Field Kinds & Dynamic Sources
- Supported `kind`: `text`, `textarea`, `int`, `float`, `sci`, `bool`, `choice`, `radio`, `multi`, `slider`, `json`, `path`, `paths`, `mapping`, `dual_list`.
- Live options/fields come from `source = "..."` or `dynamic_fields = [{ provider = "...", when = ... }]` wired in `matformer/interface/commands/wizard.py` (`_provider`: `registry.<category>`, `model.sockets`, `generative.examples`, `generative.vars`, MDAT queries).
- Visibility & validation: `when` / `required_when` trees (`field`, `is`, `in`, `truthy`, `exists`, `startswith`, `endswith`, `contains`, `not_contains`, `all`, `any`, `not`).

## Config Assembly (`[[config_rules]]`)
- Rules are sorted stably by `priority` (default `0`). Put base entry creation before enrichment rules (e.g. `20` create -> `21` merge JSON -> `25` populate targets).
- Supported operations: `set`, `merge` (dict merge, e.g. `${json_field | json}`), `append` (`unique_name`, `prune_section`), `clone`, `ensure_ref`, `set_var`, `unset`, `unset_if_empty`, `for_each`.
- **Caveat:** `for_each` iterates and returns before `set_var` — put `set_var` in its own rule immediately preceding the `for_each` rule.
- Expression filters (`matformer/wizards/expr.py`): `default`, `nonempty`, `list`, `int`, `float`, `bool`, `flag`, `positive`, `json`, `int_list`, `len`, `join`, `trim`, `lower`, `ext`, `add`, `min`, `map(k=v,...)`, and fallback `a ?? b`.

## Verification
- Always run `.venv/bin/python tools/speccheck.py` and `.venv/bin/pytest tests/unit/test_wizards.py`.
- Verify `wizards.config_document(wizards.load("<id>"), answers)` parses cleanly via `MatformerConfigs.create_configs(stdin=doc)`.
