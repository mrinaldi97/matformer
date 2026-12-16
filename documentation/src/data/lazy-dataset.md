---
title: Lazy dataset
sources:
  - matformer/data/lazy_dataset.py
  - matformer/data/matformer_data_module.py
---
# Lazy dataset

[[file:matformer/data/lazy_dataset.py:LazyIterableDataset | LazyIterableDataset]] is the dataset used by the [[registry:data.lazy | lazy]] data module. It reads a file or a HuggingFace dataset as a stream, tokenizes each item and yields the dictionary described in [[data/data-module | Data]]. It is intended for quick experiments, benchmarks and instruction tuning. For long pretraining runs, [[data/mdat | MDAT]] is better. The lazy dataset truncates at `max_seq_len` and does not split documents into chunks. If every token of a long document is needed, use MDAT.

## Configuration

```yaml
data:
  - name: train
    type: lazy
    data_root: data/train.jsonl
    file_format: jsonl
    text_column: text
    batch_size: 8
    max_seq_len: 512
    task: lm
```

The main fields are:

| Field | Meaning |
|-------|---------|
| `data_root` | a file, a folder or a HuggingFace dataset name |
| `file_format` | `jsonl`, `csv`, `conll`, `conllu`, `hf`; `None` infers it |
| `text_column` | the column to tokenize |
| `input_ids_column` | the column to use when the data is already tokenized |
| `tokenize` | `False` when the file contains ids |
| `add_bos`, `add_eos` | add the special tokens |
| `max_seq_len` | truncation length; the data module can inherit it from the model |
| `split` | the HuggingFace split |
| `precompute_len` | read the file once to compute the length |

