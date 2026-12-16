# Skill: Datasets & Data Modules (`lazy` vs `mdat` vs `generative`) (SCOP1)

Pointer guide for choosing and configuring Matformer data modules.

## Docs to Read First
- `docs(action="read", path="data/data-module")`
- `docs(action="read", path="data/lazy-dataset")`
- `docs(action="read", path="data/mdat")` (for pretraining / multi-GB corpora)
- `docs(action="read", path="data/generative-dataset")` (for synthetic Prolog/Python streams)

## Choosing the Right Data Module
| Variant | Use Case | Chunking / Packing | Schema Lookup |
|---|---|---|---|
| `lazy` | Quick experiments, benchmarks, instruction tuning, HF Hub datasets, `.jsonl`/`.csv`/`.conll`/`.conllu`/`.mdat` | Truncates at `max_seq_len` (no document splitting) | `definition(category="data", variant="lazy", yaml_skeleton=True)` |
| `mdat` | Pretraining, multi-GB corpora, multi-view / pretokenized token streams | Full document chunking + pretokenized views | `definition(category="data", variant="mdat", yaml_skeleton=True)` |
| `generative` | Rule-based synthetic tasks (Prolog / Python) with live variable sweeps | On-the-fly generation + optional `to_mdat()` | `definition(category="data", variant="generative", yaml_skeleton=True)` |

## Practical Caveats & RPC Commands
- Discover RPCs: `commands(action="list", namespace="data")`.
- Always set `head_samples` on huge HF streaming datasets during smoke tests (e.g. `data_root: roneneldan/TinyStories`, `file_format: hf`, `head_samples: 32000`).
- Set `precompute_len: true` on `lazy` training datasets if you want LR scheduling enabled (`__len__ == 0` disables LR scheduling automatically).
- `MatformerDataModule` auto-inherits `max_seq_len` from `model.max_position_embeddings` and `batch_size`/`varlen_strategy`/`device_count` from `training`.
- **Labels:** `LabelResolver` auto-infers or validates `label2id`; `MatformerTrainer` checks `model.num_classes` against dataset labels and raises on mismatch (set `data.label2id` or `model.num_classes`).
- Use `$DATA_ASSETS/...` tokens so configs remain portable across machines (`docs(action="read", path="intro/preferences")`).
