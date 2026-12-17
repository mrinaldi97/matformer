# Matformer Test Suite

Tests are organized into tiers with automatic pytest markers assigned in [conftest.py](conftest.py).

## Tiers

| Tier | Folder / File | Marker | Hardware | Budget | When to run |
|---|---|---|---|---|---|
| 1. Unit | `tests/unit/` | `fast` | CPU only | `< 30s` | Every edit, on laptops and CI |
| 2. Integration (Single GPU) | `tests/integration/` (excluding `gpu_multi`) | `gpu_medium` | Single GPU (e.g. 3090 / A40) | `1-5 min` | Kernel, attention, SAE, model, or single-GPU training changes |
| 2B. Multi-GPU DDP | `tests/integration/test_multigpu_ddp.py` | `gpu_multi` | **Multi-GPU machine (`>= 2` CUDA GPUs; 4 GPUs exercises `2->4->2` scaling & 4-GPU tasks)** | `3-6 min` | Changes to `MatformerTrainer`, `Control`, DDP/Fabric/Runtime, dataloaders/MDAT sharding, dynamic accumulation/`batch_size: auto`, checkpointing/RunDB resume, or distributed tasks |
| 3. External models | `tests/external_model_loading/` | `gpu_huge` | GPU + HF cache / network | Hours (full batch) | Targeted per-adapter (`-k <model>`) only |

## When Single-GPU Tests Are Enough vs. When Multi-GPU Tests Are Required

**Single-GPU (`-m "gpu_medium and not gpu_multi"`) and CPU (`tests/unit/`) tests are enough when changing:**
- Model architectures, kernels (FlashAttention, SDPA, Liger, FLA, RoPE/ALiBi), losses, or normalizations.
- Plugins, parametrizations (LoRA/DoRA), SAEs, vector/activation stores (single-process logic), or interpretability tools.
- HuggingFace adapters, tokenizers, configs/sweeps, GUI TOML/renderer, wizards, CLI, or MCP commands.

**Multi-GPU DDP tests (`tests/integration/test_multigpu_ddp.py`) require a multi-GPU host (skipped automatically on single-GPU or CPU machines) and MUST be run when changing:**
- `matformer/training/matformer_trainer.py`, `matformer/training/control.py`, `matformer/training/memory_probe.py`, or `matformer/utils/distributed.py` (DDP loop, collectives, pause/stop/set/save/task control sync, non-finite/OOM guarding).
- `matformer/data/` (`MatformerDataModule`, `StreamingIterableDataset`, `LazyDataModule`, `GenerativeDataModule`, `MDatContainer` rank sharding, checkpoint state dicts, or world-size-change resume).
- Checkpoint format/restoration (`ckpt_manager.py`, `matformer_holder.py`, `lr_scheduler.py`, `optimizer_backends/`) or distributed `MatformerTask` / `StochasticSelector` synchronization.

## Commands

### Tier 1: CPU Unit Tests (default)
```bash
CUDA_VISIBLE_DEVICES="" MATFORMER_SERVER=0 .venv/bin/pytest tests/unit/ -q
```

### Tier 2: Single-GPU Integration Tests
```bash
MATFORMER_SERVER=0 .venv/bin/pytest tests/integration/ -m "not gpu_multi" -q
```

### Tier 2B: Multi-GPU DDP Tests (multi-GPU host only)
```bash
MATFORMER_SERVER=0 .venv/bin/pytest tests/integration/test_multigpu_ddp.py -q
```
Or run all GPU integration tests (single-GPU + multi-GPU) together on a multi-GPU host:
```bash
MATFORMER_SERVER=0 .venv/bin/pytest tests/integration/ -q
```

### Tier 3: External HuggingFace Adapter Checks
**WARNING: Do NOT run `tests/external_model_loading/` in full routinely.** It downloads and loads full multi-GB HuggingFace checkpoints across 20+ architectures.

Run a single model or adapter instead:
```bash
MATFORMER_SERVER=0 .venv/bin/pytest tests/external_model_loading/test_hf_adapters.py -k qwen3 --dtype bfloat16
```

Or run the standalone validator directly (supports `--mode dry` on CPU with zero weight downloads, `--mode gpu`, `--components`, and multiple models):
```bash
.venv/bin/python tests/external_model_loading/check_adapter.py Qwen/Qwen3-0.6B --mode dry
.venv/bin/python tests/external_model_loading/check_adapter.py Qwen/Qwen3-0.6B --mode gpu --dtype bfloat16 --components
```

## Notes
- Always set `MATFORMER_SERVER=0` during pytest runs so importing the framework does not bind the background server port.
- Use `.venv/bin/pytest` locally (or the `torch29` venv on remote clusters).
- On shared multi-GPU machines, check connected users (`w`) and GPU usage (`nvidia-smi`) before launching `gpu_multi` tests.
