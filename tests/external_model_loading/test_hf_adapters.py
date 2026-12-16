"""HuggingFace adapter parity validation (Tier 3: HUGE GPU suite).

WARNING FOR AGENTS AND AUTOMATED RUNNERS:
DO NOT run the full adapter batch (`MATFORMER_HF_ALL=1`) routinely! Running every adapter
downloads tens of gigabytes of HuggingFace checkpoints and can take hours.

Default behavior (`pytest tests/external_model_loading/test_hf_adapters.py`):
  Runs ONLY the single pinned reference adapter: `qwen3` (`Qwen/Qwen3-0.6B`, dry + gpu).

Opt-in full batch or specific family:
  MATFORMER_HF_ALL=1 pytest tests/external_model_loading/test_hf_adapters.py -k modernbert
  MATFORMER_HF_ALL=1 pytest tests/external_model_loading/test_hf_adapters.py -k "not gpu"
  MATFORMER_HF_ALL=1 pytest tests/external_model_loading/test_hf_adapters.py   # FULL BATCH (slow!)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
ADAPTERS_DIR = REPO_ROOT / "matformer" / "loading" / "adapters" / "huggingface"
CHECK_ADAPTER = Path(__file__).resolve().parent / "check_adapter.py"
PINNED_MODEL = "Qwen/Qwen3-0.6B"
TIMEOUT = 3600

_CLI_FLAGS = {
    "seq_len": "--seq-len",
    "prompt": "--prompt",
    "atol": "--atol",
    "dtype": "--dtype",
    "device": "--device",
}

pytestmark = pytest.mark.gpu_huge


def _adapter_tests(run_all: bool):
    out = []
    for path in sorted(ADAPTERS_DIR.glob("*.yaml")):
        definition = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for entry in definition.get("tests") or []:
            if not run_all and entry.get("model") != PINNED_MODEL:
                continue
            for mode in entry.get("modes", ["dry", "gpu"]):
                out.append((path.stem, entry["model"], entry, mode))
    return out


RUN_ALL = os.environ.get("MATFORMER_HF_ALL", "").strip().lower() in ("1", "true", "yes")
CASES = _adapter_tests(run_all=RUN_ALL)
ADAPTER_IDS = [f"{name}-{model.replace('/', '_')}-{mode}" for name, model, _entry, mode in CASES]
if not CASES:
    pytest.skip("no matching adapter `tests:` entries found", allow_module_level=True)


def _parse_reports(stdout: str):
    lines = stdout.splitlines()
    for i, line in enumerate(lines):
        if i and line[:1] not in "{[":
            continue
        try:
            payload = json.loads("\n".join(lines[i:]).strip())
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(payload, dict):
            return payload["reports"] if "reports" in payload else [payload]
        if isinstance(payload, list) and payload and all(isinstance(r, dict) for r in payload):
            return payload
    return []


def _check(adapter_name, model, entry, mode, overrides=None, live=False):
    settings = {key: value for key, value in entry.items() if key in _CLI_FLAGS}
    settings.update(overrides or {})
    cmd = [sys.executable, str(CHECK_ADAPTER), model, "--mode", mode]
    cmd += [tok for key in _CLI_FLAGS for tok in ([_CLI_FLAGS[key], str(settings[key])] if key in settings else [])]
    env = {**os.environ, "MATFORMER_SERVER": "0"}
    if live:
        if subprocess.run(cmd, text=True, timeout=TIMEOUT, env=env).returncode != 0:
            pytest.fail(f"{adapter_name}: {mode} check of {model} failed.\n  cmd: {' '.join(cmd)}", pytrace=False)
        return
    cmd.append("--json")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT, env=env)
    reports = _parse_reports(result.stdout)
    failures = [rep for rep in reports if not rep.get("ok", True)]
    if result.returncode == 0 and not failures:
        return
    reason = (
        "\n".join(json.dumps(rep, indent=2) for rep in failures)
        if failures
        else "check_adapter produced no report: it raised before finishing"
        if result.returncode != 0
        else "reported failure without a failing entry"
    )
    pytest.fail(
        f"{adapter_name}: {mode} check of {model} failed (exit {result.returncode})\n"
        f"  cmd: {' '.join(cmd)}\n{reason}\n"
        f"--- stdout (tail) ---\n{result.stdout[-4000:]}\n"
        f"--- stderr (tail) ---\n{result.stderr[-4000:]}",
        pytrace=False,
    )


@pytest.mark.parametrize("adapter_name,model,entry,mode", CASES, ids=ADAPTER_IDS)
def test_adapter(adapter_name, model, entry, mode, check_overrides, request):
    if mode == "gpu" and not torch.cuda.is_available():
        pytest.skip("GPU parity mode requires CUDA")
    _check(adapter_name, model, entry, mode, check_overrides, request.config.getoption("capture") == "no")
