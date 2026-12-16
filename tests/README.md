# Matformer Test Suite

Tests are organized into three tiers with automatic pytest markers assigned by folder in [conftest.py](conftest.py).

## Tiers

| Tier | Folder | Marker | Hardware | Budget | When to run |
|---|---|---|---|---|---|
| 1. Unit | `tests/unit/` | `fast` | CPU only | `< 30s` | Every edit, on laptops and CI |
| 2. Integration | `tests/integration/` | `gpu_medium` | Single GPU (e.g. 3090 / A40) | `1-5 min` | Kernel, attention, SAE, or training changes |
| 3. External models | `tests/external_model_loading/` | `gpu_huge` | GPU + HF cache / network | Hours (full batch) | Targeted per-adapter (`-k <model>`) only |

## Commands

### Tier 1: CPU Unit Tests (default)
```bash
CUDA_VISIBLE_DEVICES="" MATFORMER_SERVER=0 .venv/bin/pytest tests/unit/ -q
```

### Tier 2: GPU Integration Tests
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
