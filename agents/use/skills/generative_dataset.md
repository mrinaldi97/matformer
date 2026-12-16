# Skill: Generative Datasets (Prolog & Python) (SCOP1)

Pointer guide for inspecting, previewing, exporting, and training on rule-based streaming datasets (`type: generative`).

## Docs to Read First
- `docs(action="read", path="data/generative-dataset")`
- `definition(category="data", variant="generative", yaml_skeleton=True)`

## Engines & Built-in Examples
- **`prolog`** (default, SWI-Prolog via `janus_swi`): consults inline `program` or `.pl` file at `data_root`. Config `variables` and `external_data` become `mf_var(Key, Value)` facts.
  - `examples/math_generator.pl` — arithmetic (`N`/`Z`/`Q`/`R`/`C`), `modular_addition`, multi-language templates (`as_pretrain` / `as_benchmark`).
  - `examples/wordnet.pl` — WordNet lexical relations (`as_pretrain`, `as_benchmark`, `as_probing` binary/multiclass probes).
- **`python`**: runs inline Python source or `.py` file (`yield` generator or per-sample `return`).

## Live Inspection & Materialization (`data.*` RPCs)
1. List built-in examples: `commands(action="call", method="data.gen_examples")`
2. Parse `@var` / `@pack` / `@env` schema: `commands(action="call", method="data.gen_inspect", params={"data_root": "examples/math_generator.pl"})`
3. Sample with custom variables: `commands(action="call", method="data.gen_sample", params={"data_root": "examples/math_generator.pl", "n": 5, "variables": {"field": "Z", "digits": 2}})`
4. Materialize to MDAT or JSONL: `data.gen_to_mdat` / `data.gen_export`.
5. Manage SWI-Prolog packs & `@env` paths (e.g. `WNDB` under `$MATFORMER_ASSETS/wordnet` without root): `data.prolog_packs` and `data.prolog_pack_install`.
