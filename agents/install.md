# Installing Matformer — agent instructions

Repo root: https://github.com/mrinaldi97/matformer (Python package `matformer`, requires Python >= 3.11, Linux x86_64 assumed; primary platform is CUDA GPUs).

Default target: **full** install, unless the user explicitly asks for something lighter (e.g. a GUI-only box that drives a remote server).

## One-shot install

```bash
uv venv && source .venv/bin/activate
uv pip install "matformer[full] @ git+https://github.com/mrinaldi97/matformer"
```

pip equivalent: `pip install "matformer[full] @ git+https://github.com/mrinaldi97/matformer"`.
Groups stack: `matformer[core,interpretability]`. A plain `matformer` install is a torch-free GUI/CLI **client** (PyYAML, cmd2, rich).

## Extras map

| extra | key distributions (import name) | what fails without it |
|---|---|---|
| `client` | paramiko | in-process SSH tunnels (auto-fallback to OpenSSH binary) |
| `core` | torch, numpy<2.4.0, einops, einx, safetensors, lmdb, zstandard, orjson, jinja2, nltk, tqdm, tokenizers, lightning, gigatoken (pinned wheel) | training, model loading, tokenizers, MDAT. **Never skip or trim core** (see gigatoken exception below) |
| `kernels` | flash-attn (flash_attn), liger-kernel (liger_kernel), transformer-engine (transformer_engine) | fused attention/kernels; registry falls back to torch SDPA/norms |
| `extra-kernels` | flash-linear-attention (fla), xlstm, flashinfer-python (flashinfer) | FLA mixers (GatedDeltaNet, RWKV7, mamba3…), xLSTM, paged-KV inference |
| `interpretability` | matplotlib, scikit-learn (sklearn), umap-learn (umap), pillow (PIL), pyarrow, duckdb | plots/export, UMAP/t-SNE, duckdb activation store, parquet input; lmdb stores and torch PCA keep working |
| `huggingface` | transformers, huggingface_hub, datasets, sentencepiece, modelscope | HF/ModelScope download/convert/publish, HF tokenizers/datasets ingest |
| `prolog` | janus-swi (+ native SWI-Prolog on the system) | prolog generative datasets only |
| `tracking` | wandb | W&B logging (default loggers are sqlite+tqdm) |

The framework degrades gracefully for anything outside `core`: missing packages disable single implementations in the registry (`requires=[...]` gates), they never crash Matformer.

## Failure policy (be lazy with non-core, pedantic with core)

- **flash-attn**: no universal wheels; if no build matches torch/CUDA/python it compiles from source (hours) or fails on missing nvcc. Try a prebuilt wheel from https://github.com/Dao-AILab/flash-attention/releases (pick the tag matching `torch`, `cu`, `cp`). If it still fails, install `full` without `kernels` and move on. Same lenient policy for transformer-engine, flashinfer-python, xlstm, janus-swi, modelscope.
- **gigatoken** is pinned to a manylinux x86_64 abi3 wheel: on other platforms install core's list without it (tokenizer backend falls back to HuggingFace).
- **disk space**: full needs ~10 GB (torch + nvidia wheels). If `df -h` shows less free on the venv target, skip `kernels`, `extra-kernels`, `huggingface`, then `interpretability`, in that order; keep core (or only `client` if the user has a GPU server elsewhere).
- **system tools** (swipl, ghostscript, nvcc, rsync, git): report as missing, do not install OS packages unless asked.
- On resolution failure, retry group by group to isolate the culprit, then continue without it.

## Verify

```bash
python -c "import torch, lmdb, einx, safetensors, gigatoken; from matformer.matformer_registry import registry; print('matformer ok')"
```

Client-only boxes: `python -c "import matformer.interface.gui"` instead (no torch).

## Final report to the user (short)

1. What was installed (groups, versions of torch/flash-attn) and what was skipped, with the one-line reason and the exact command to add it later.
2. Next choices: start `matformer-gui`; launch `matformer-server` for long sessions; run `python cli.py` from a clone; lighter/heavier extra sets.
3. Next steps: set the `matformer_assets` folder in `configuration.yaml`; if kernels were skipped on a GPU box, suggest the prebuilt flash-attn wheel again as the top performance win.
