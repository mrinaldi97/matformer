---
title: "MDAT Tutorial: Text Corpus, Views & Distributed Resume"
short_description: ingest text corpora, link containers, pretokenize, build views, and resume mid-epoch across world sizes.
sources:
  - matformer/data/mdat/mdat.py
  - matformer/data/mdat/container.py
  - matformer/interface/commands/mdat.py
  - matformer/data/matformer_data_module.py
---
# MDAT Tutorial: Text Corpus, Views & Distributed Resume

This tutorial walks through the standard MDAT workflow for pretraining and ablation runs: building standalone `MDat` datasets, linking them into an `MDatContainer`, pretokenizing in parallel, creating ablation views, updating with appends, and resuming mid-epoch even when GPU counts change.

## 1. Create standalone `MDat` datasets

Store each raw corpus in its own standalone `MDat` folder under a shared root (`MATFORMER_MDAT_ROOT`). Multiple training containers can link the same standalone folders without copying data.

```bash
export MATFORMER_MDAT_ROOT=/data/mdats
```

```python
from matformer.data.mdat import MDat

strategy = {
    "strategy_name": "minerva512",
    "tokenizer_type": "huggingface",
    "tokenizer_name": "sapienzanlp/Minerva-350M-base-v1.0",
    "splitter_class": "split_and_tokenize_by_nltk_sentences",
    "splitter_init": {"language": "english"},
    "modality": "text",
    "chunk_size": 512,
    "wants_from_db": ["data"],
    "wants_raw": True,
    "returns": ["tokens", "chunks"],
    "supports_batch": True,
    "required_databases": ["tokens", "chunks"],
}

# One-step creation, ingestion, parallel pretokenization, and shuffling
wiki = MDat.from_file(
    "/data/mdats/wiki_en",
    source="/raw/wiki_en.jsonl",
    dataset_type="jsonl",
    data_key="text",
    compression=3,
    strategy_name="minerva512",
    strategy_dict=strategy,
    parallel=True,
    shuffle=True,
)
wiki.container.close()

books = MDat.from_file(
    "/data/mdats/books_en",
    source="/raw/books_en.jsonl",
    dataset_type="jsonl",
    data_key="text",
    compression=3,
    strategy_name="minerva512",
    strategy_dict=strategy,
    parallel=True,
    shuffle=True,
)
books.container.close()
```

A standalone `MDat` is already trainable on its own through its built-in mini-container. To combine corpora, create an `MDatContainer` and link them.

## 2. Link datasets into an `MDatContainer`

```python
from matformer.data.mdat import MDatContainer

cont = MDatContainer.create_new("/data/containers/pretrain_v1")
cont.link_dataset("/data/mdats/wiki_en", alias="wiki")
cont.link_dataset("/data/mdats/books_en", alias="books")
cont.shuffle("default")
```

Only relative paths (`wiki_en`, `books_en` relative to `MATFORMER_MDAT_ROOT`) are written to `mdat_container.db`. If you copy `/data/mdats` to another cluster, just point `MATFORMER_MDAT_ROOT` at the new directory. If a single dataset moves elsewhere, call:

```python
cont.relink_dataset("books", "/mnt/fast_nvme/books_en")
```

## 3. Create ablation views and precompute distributed lengths

Views build compact pointer files under `shuffling/<view>.mdat` without copying any tokens or text.

```python
# Mix 2 GB of wiki and 5000 documents of books
cont.register_new_view({
    "view_name": "ablation_small",
    "selection": {"wiki": "2G", "books": 5000},
    "shuffle": True,
})

# Or pick a subset while skipping every other dataset automatically
cont.register_new_view(
    {"view_name": "wiki_only", "selection": {"wiki": "preserved"}, "shuffle": True},
    default_action="skipped",
)

# Slice the first 10_000 shuffled documents without reshuffling
cont.create_head_view(10_000, "dev_10k", source_view="default")

# Activate strategy at 4x context length (2048 tokens) without re-tokenizing
cont.set_view("default")
cont.set_strategy("minerva512", max_seq_len=2048)
cont.precompute_chunks_distributed(num_workers=840)  # divisible by 1, 2, 3, 4, 5, 6, 7, 8, ...
cont.close()
```

## 4. Appending new data, syncing, and repairing

Appending documents to a standalone `MDat` does not discard existing pretokenization:

```python
wiki = MDat.open_standalone("/data/mdats/wiki_en", readonly=False)
wiki.append("jsonl", "/raw/wiki_en_part2.jsonl", data_key="text")
print(wiki.desynced_strategies())  # [("minerva512", old_len, new_len)]
wiki.sync_strategy("minerva512", parallel=True)
wiki.container.close()

# Update container mirrors and rebuild stale shuffle files
cont = MDatContainer.load_dataset("/data/containers/pretrain_v1", readonly=False)
print(cont.summary())
cont.repair()
cont.close()
```

The same operations are available interactively or via scripts in the MDAT shell:

```bash
python -m matformer.data.mdat.tui /data/containers/pretrain_v1 -c "summary"
python -m matformer.data.mdat.tui /data/containers/pretrain_v1 -c "check"
python -m matformer.data.mdat.tui /data/containers/pretrain_v1 -c "peek wiki --meta"
```

## 5. Train with `MDATDataModule` and resume mid-epoch

Configure `MDATDataModule` in YAML:

```yaml
data:
  - name: train
    type: mdat
    data_root: /data/containers/pretrain_v1
    mdat_view: default
    mdat_strategy: minerva512
    iteration_modality: chunked_tokens
    max_seq_len: 2048
    batch_size: 16
```

Saving and restoring `state_dict()` works at **single-chunk granularity** (even mid-document) and across **world-size changes** (e.g. saving on 2 GPUs and resuming on 4 GPUs):

```python
from matformer.data.matformer_data_module import MDATDataModule
from matformer.dataclasses.data_dataclasses import MDATDataModuleConfig

cfg = MDATDataModuleConfig(
    data_root="/data/containers/pretrain_v1",
    mdat_view="default",
    mdat_strategy="minerva512",
    iteration_modality="chunked_tokens",
    max_seq_len=2048,
    batch_size=8,
)
dm = MDATDataModule(cfg, num_devices=1)
dm.setup()

it = iter(dm.train_dataloader())
batch_0 = next(it)
ckpt_data_state = dm.state_dict()   # JSON-serializable, exact down to chunk_step

# Later (same world_size OR different world_size):
dm_resumed = MDATDataModule(cfg, num_devices=1)
dm_resumed.setup()
dm_resumed.load_state_dict(ckpt_data_state)
batch_1 = next(iter(dm_resumed.train_dataloader()))  # continues at exact next chunk
```
