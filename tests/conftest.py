"""Shared pytest configuration: tier markers, HF adapter CLI overrides, and retired stub ignores."""
import sys
from pathlib import Path
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

OVERRIDABLE = [
    ("dtype", "--dtype", dict(choices=["float32", "bfloat16", "float16"],
                              help="dtype of the forward-pass parity check")),
    ("atol", "--atol", dict(type=float, help="max-abs-diff tolerance of the parity check")),
    ("seq_len", "--seq-len", dict(type=int, help="sequence length of the parity check")),
    ("prompt", "--prompt", dict(help="prompt for the parity check instead of seeded random ids")),
    ("device", "--device", dict(help="device of the parity check (cpu, cuda, cuda:1, ...)")),
]

collect_ignore = [
    "check_bidirectional_gpu.py",
    "test_analysis.py",
    "test_analysis_tasks.py",
    "test_chat_template.py",
    "test_control.py",
    "test_exports.py",
    "test_get_weights_filtering.py",
    "test_hf_adapters.py",
    "test_jobs.py",
    "test_kv_cache.py",
    "test_lazy_classification_data.py",
    "test_loading_plugins.py",
    "test_maskerator.py",
    "test_maskerator_2.py",
    "test_matformer_assets.py",
    "test_mdat_writer_reader.py",
    "test_run_db.py",
    "test_sae.py",
    "test_sae_parity.py",
    "test_sae_parity_qwen.py",
    "test_sdpa_parity.py",
    "test_server_remote_cpu.py",
    "test_sweeps.py",
    "test_tensor_stats.py",
    "test_tensordc.py",
    "test_vectors.py",
    "test_w1_core_cpu.py",
    "test_w2_modules_cpu.py",
    "test_w3_training_cpu.py",
    "test_w4_w6_w7_cpu.py",
    "test_w5_mdat_cpu.py",
    "test_wizards.py",
]


def pytest_configure(config):
    config.addinivalue_line("markers", "fast: Tier 1 CPU-only unit tests (<30s total)")
    config.addinivalue_line("markers", "gpu_medium: Tier 2 GPU integration & kernel parity tests")
    config.addinivalue_line("markers", "gpu_multi: Tier 2B Multi-GPU DDP (NCCL) integration tests (requires >= 2 CUDA GPUs)")
    config.addinivalue_line("markers", "gpu_huge: Tier 3 external HuggingFace model loading & parity tests")


def pytest_collection_modifyitems(items):
    for item in items:
        parts = Path(str(item.fspath)).parts
        if "unit" in parts:
            item.add_marker(pytest.mark.fast)
        elif "integration" in parts:
            item.add_marker(pytest.mark.gpu_medium)
        elif "external_model_loading" in parts:
            item.add_marker(pytest.mark.gpu_huge)


def pytest_addoption(parser):
    group = parser.getgroup("hf_adapters", "HuggingFace adapter checks")
    for _dest, flag, kwargs in OVERRIDABLE:
        group.addoption(flag, default=None, **kwargs)


@pytest.fixture
def check_overrides(request):
    """{entry_key: value} for the flags actually passed on the command line (empty otherwise)."""
    return {dest: getattr(request.config.option, dest) for dest, _flag, _kw in OVERRIDABLE
            if getattr(request.config.option, dest, None) is not None}
