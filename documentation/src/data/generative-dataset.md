---
title: Generative dataset
sources:
  - matformer/data/generative_dataset.py
  - matformer/data/streaming_dataset.py
  - matformer/data/matformer_data_module.py
  - matformer/interface/commands/data.py
---
# Generative dataset

[[file:matformer/data/generative_dataset.py:GenerativeDataset | GenerativeDataset]] is a rule-based streaming dataset used by the [[registry:data.generative | generative]] data module (`type: generative`). Instead of reading static files, it synthesizes samples on the fly from declarative rules or generator functions, sharing all tokenization, label resolution, batch collation, `pretokenize()`, and `to_mdat()` pipelines with [[data/lazy-dataset | LazyIterableDataset]] via [[file:matformer/data/streaming_dataset.py:StreamingIterableDataset | StreamingIterableDataset]].

## Built-in engines

Two engines are built in, and new engines can be registered with `@register_generative_engine(name)`:

- **`prolog`** (default, via `janus_swi`): consults an inline SWI-Prolog `program` string or a `.pl` file at `data_root` into an isolated module. Config `variables` and `external_data` are asserted as `mf_var(Key, Value)` facts, and `seed` seeds SWI-Prolog's RNG (`set_random(seed(Seed + Rank))`).
- **`python`**: runs a live Python callable, inline Python source string, or `.py` file at `data_root`. Function signatures are inspected automatically to inject requested arguments (`rng`, `variables`/`vars`, `data`/`external_data`, `index`/`i`, `n`/`num_samples`, or individual variable names). Both generator functions (`yield`) and per-sample functions (`return`) are supported.

Outputs can be plain strings (auto-wrapped under `text_column`) or structured dicts (supporting labels, metadata, and raw MDAT materialization).

## Configuration

```yaml
data:
  - name: train
    type: generative
    engine: prolog
    data_root: examples/math_generator.pl
    entry: generate
    num_samples: 10000
    seed: 42
    variables:
      field: Z
      digits: 3
      option: as_pretrain
    batch_size: 16
    max_seq_len: 128
```

| Field | Meaning |
|-------|---------|
| `engine` | `"prolog"` or `"python"` (extensible via `register_generative_engine`) |
| `program` | Inline Prolog or Python source string (RPC-friendly); overrides `data_root` |
| `data_root` | Optional path to a `.pl` or `.py` file when `program` is not set |
| `entry` | Prolog predicate/query (e.g. `generate` or `generate_math(X)`) or Python function name |
| `num_samples` | Epoch length (`None` produces an unbounded stream) |
| `seed` | Optional RNG seed (offset per distributed rank) |
| `variables` | Dict of live parameters injected into the generator |
| `external_data` | Dict mapping names to literal lists/dicts or `.json`/`.jsonl`/`.txt`/`.csv` file paths |
| `engine_args` | Optional engine-specific arguments (e.g. `{"backtrack": true}` for Prolog) |

## Live inspection, variables & MDAT materialization

```python
from matformer.dataclasses.data_dataclasses import GenerativeDataModuleConfig
from matformer.data.generative_dataset import GenerativeDataset

cfg = GenerativeDataModuleConfig(
    data_root="examples/math_generator.pl",
    engine="prolog",
    seed=7,
    variables={"field": "Q", "digits": 2, "option": "as_pretrain"},
)
ds = GenerativeDataset(cfg)
ds.preview(5)
ds.preview(3, variables={"field": "C", "option": "as_benchmark", "eval_task": "yes_no"})
ds.set_seed(123)
ds.set_variables(digits=4)
ds.to_mdat("math_corpus.mdat", limit=5000, shuffle=True)
```

Commands `data.gen_examples`, `data.gen_inspect`, `data.gen_sample`, `data.gen_export`, `data.gen_to_mdat`, `data.gen_save_program`, `data.prolog_packs`, and `data.prolog_pack_install` expose live inspection, sampling (with `start` pagination), JSONL/TXT export (local or remote), MDAT materialization, and SWI-Prolog pack / resource directory management over CLI, RPC, and the GUI **Data & MDAT → Generative Dataset** studio.

## Auto-parsed `@var`, `@pack`, and `@env` annotations

Adding `% @var` (Prolog) or `# @var` (Python) header comments lets `parse_generative_schema()` and the GUI Generative Dataset studio automatically build interactive controls (dropdowns, radio buttons, sliders, multiselect checkboxes, numeric/text inputs) with live auto-sampling and Prev/Next sample history navigation. Prolog scripts can also declare external packs and resource environment variables:

```prolog
% @title WordNet Lexical Generator
% @description WordNet lexical relation generator.
% @entry generate
% @pack wordnet  source=wordnet  library=wn  doc="SWI-Prolog WordNet pack (pack_install(wordnet))"
% @env  WNDB     default=/usr/local/WordNet-3.0  asset_subdir=wordnet  file=wn_s.pl  doc="WordNet 3.0 Prolog DB folder (WNprolog-3.0); works in $MATFORMER_ASSETS/wordnet without root"
% @var  lang     kind=choice default=en options=en,it,fr,es,de label="Language"
```

- `@pack`: checked by `data.prolog_packs` and installable via `data.prolog_pack_install(source=...)` (pack name, URL, `.zip`/`.tgz`, or local `.pl` file) or the GUI **Packs / Env…** dialog. Optional `library=<mod>` lets a pack declare a library module name different from the pack name (e.g. pack `wordnet` provides `library(wn)`).
- `@env`: resolved automatically from `os.environ`, persisted overrides in `$MATFORMER_ASSETS/prolog_env.json` (set via `prolog_pack_install(env_var=..., env_path=...)` without root), `$MATFORMER_ASSETS/<asset_subdir>`, or `default`; optional `file=<name>` verifies that the required file exists inside the directory (warning clearly if missing or incomplete).
- Supported `@var` `kind` values: `text`, `int`, `float`, `bool`, `choice`, `radio`, `slider`, `multi`, `dual_list`, `json`.

## Included Prolog examples

- [[file:examples/math_generator.pl | examples/math_generator.pl]]: arithmetic across `N`/`Z`/`Q`/`R`/`C` plus `modular_addition` (`modulus`, e.g. 97 or 113 for grokking/interpretability studies), multi-language templates (`en`, `it`, `fr`, `es`, `de`), configurable `tasks`, `digits`, `option` (`as_pretrain` / `as_benchmark`), and `eval_task` (`regression` / `yes_no` / `qa`).
- [[file:examples/wordnet.pl | examples/wordnet.pl]]: WordNet lexical tasks (`gloss`, `hypernym`, `synonym`, `antonym`, `part`) with multi-language templates (`en`, `it`, `fr`, `es`, `de`) across `as_pretrain`, `as_benchmark` (`qa`, `cloze`, `yes_no`), and `as_probing` (`binary_probe` -> `0`/`1` two-word pairs with configurable `pair_sep`; `multiclass_probe` -> `0..5` relation class + `label_name`), using SWI-Prolog's `wordnet` pack (`library(wn)`) + WordNet 3.0 Prolog DB (`wn_s.pl` in `WNDB`) when available and warning clearly when falling back to the compact English mini-lexicon.
