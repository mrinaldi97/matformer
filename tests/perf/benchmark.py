#!/usr/bin/env python3
"""
Modular LLM Benchmarking Suite (tests/perf/benchmark.py)
========================================================
DRY, OOP benchmark harness comparing Matformer against reference transformer
implementations (HuggingFace included; extensible to vLLM, Nemotron, etc.).

Design highlights
-----------------
1. Stdlib-only coordinator: lazy-imports torch/framework libraries inside worker
   methods so each framework can run in its own virtualenv via `--venv`.
2. Clean OOP hierarchy: subclass `Framework` and decorate with
   `@register_framework("name")`. `MatformerFramework` overrides
   `probe_max_batch_size()` to use Matformer's native memory probe.
3. Supports single-GPU and multi-GPU DDP (`--nproc N`) for both training and
   batched generation (single-sequence generation is skipped when `nproc > 1`).
4. Shared primitives (`Framework`, `FRAMEWORK_REGISTRY`, `MockBatchGenerator`,
   `BenchmarkConfig`, `FrameworkExecutor`) are reused directly by sibling
   `tests/perf/profiling.py` with zero workload duplication.
5. Machine-parseable JSONL output + built-in Markdown comparison tables.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime
import gc
import importlib.util
import json
import os
import platform
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

_RESULT_SENTINEL = "__BENCH_RESULT__:"
SCHEMA_VERSION = "1.1"
_REPO_ROOT = str(Path(__file__).resolve().parents[2])


# =============================================================================
# Configuration & Data Models
# =============================================================================


@dataclass
class BenchmarkConfig:
    """Full configuration recorded verbatim into every JSONL benchmark entry."""

    model_id: str
    task: str  # "generation" | "training"
    dtype: str = "bfloat16"
    device: str = "cuda"
    seed: int = 42
    world_size: int = 1

    # Attention & layout
    attention_requested: str = "flash"  # "flash" | "sdpa"
    allow_attn_fallback: bool = True
    packing_requested: bool = True  # Prefer packed ("unpadded") layout
    kernel_backend: str = "auto"  # "auto" (Liger/Flash defaults) | "torch" (pure PyTorch non-attn kernels)

    # Mock data
    varlen_mock: bool = False  # False = uniform max-length; True = realistic varlen
    varlen_min_ratio: float = 0.25
    random_init: bool = False  # True = instantiate from config only (fast CI/debug)

    # Batch size search
    batch_size_override: Optional[int] = None
    max_batch_size: int = 256
    probe_fill: float = 0.85
    gen_probe_fill: float = 0.50

    # Generation settings
    use_cache: bool = False
    prompt_len: int = 128
    oom_mode: str = "continuous"  # "continuous" (default) | "stepped"
    max_tokens: int = 32768  # Safety ceiling for OOM probing
    log_every: int = 128  # Continuous mode telemetry stride
    stepped_burst_tokens: int = 16  # Stepped mode decode burst per context length

    # Training settings
    seq_lens: list[int] = field(default_factory=lambda: [256, 512, 1024])
    grad_accum_steps: int = 1
    warmup_steps: int = 2
    measure_steps: int = 5
    learning_rate: float = 1e-4


@dataclass
class MockBatch:
    """Container supporting both standard padded (B, L) and packed (1, sum(L)) layouts."""

    input_ids: Any  # torch.Tensor
    labels: Optional[Any] = None  # torch.Tensor
    attention_mask: Optional[Any] = None  # torch.Tensor (unpacked only)
    position_ids: Optional[Any] = None  # torch.Tensor (packed only)
    cu_seqlens: Optional[Any] = None  # torch.Tensor int32 (packed only)
    lengths: list[int] = field(default_factory=list)
    max_seqlen: int = 0
    batch_size: int = 1
    seq_len: int = 0
    total_tokens: int = 0
    packed: bool = False


@dataclass
class TrajectoryPoint:
    """Single point on a memory/throughput vs. sequence length curve."""

    seq_len: int
    tps: float
    mem_alloc_mb: float
    mem_reserved_mb: float
    mem_peak_mb: float
    elapsed_s: float


@dataclass
class BenchmarkRecord:
    """Machine-parseable JSONL record emitted for every benchmark run."""

    schema_version: str
    run_id: str
    timestamp_utc: str
    task: str  # "generation" | "training"
    variant: str  # "single_seq" | "batched" | "seq_<L>"
    framework: str
    status: str  # "ok" | "oom" | "skipped" | "error"
    hardware: dict[str, Any]
    framework_metadata: dict[str, Any]
    config: dict[str, Any]  # Full config + resolved runtime flags
    metrics: dict[str, Any]
    trajectory: list[dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None


# =============================================================================
# System, Git, CUDA & Distributed Utilities (Lazy torch imports)
# =============================================================================


def get_git_commit(cwd: Optional[str] = None) -> Optional[str]:
    try:
        target = cwd or _REPO_ROOT
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=target,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = subprocess.call(
            ["git", "diff", "--quiet"],
            cwd=target,
            stderr=subprocess.DEVNULL,
        )
        return f"{out}-dirty" if dirty != 0 else out
    except Exception:
        return None


def get_dist_info() -> tuple[bool, int, int, int]:
    """Returns (is_distributed, rank, local_rank, world_size)."""
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            rank = dist.get_rank()
            world = dist.get_world_size()
            local_rank = int(os.environ.get("LOCAL_RANK", rank))
            return (world > 1, rank, local_rank, world)
    except Exception:
        pass
    return (False, 0, 0, 1)


def dist_barrier() -> None:
    is_dist, _, _, _ = get_dist_info()
    if is_dist:
        import torch.distributed as dist

        dist.barrier()


def dist_reduce_scalar(value: float, op: str = "sum", device: str = "cuda") -> float:
    is_dist, _, _, _ = get_dist_info()
    if not is_dist:
        return float(value)
    import torch
    import torch.distributed as dist

    ops = {"sum": dist.ReduceOp.SUM, "max": dist.ReduceOp.MAX, "min": dist.ReduceOp.MIN}
    t = torch.tensor([float(value)], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=ops[op])
    return float(t.item())


def get_hardware_info() -> dict[str, Any]:
    _, rank, _, world = get_dist_info()
    info: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "gpu_name": "cpu",
        "gpu_count": 0,
        "world_size": world,
        "rank": rank,
        "vram_total_mb": 0.0,
        "cuda_version": None,
        "torch_version": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            dev_idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(dev_idx)
            info["gpu_name"] = props.name
            info["gpu_count"] = torch.cuda.device_count()
            info["vram_total_mb"] = round(props.total_memory / (1024**2), 1)
    except Exception:
        pass
    return info


def cuda_mem_stats_mb(device: Optional[str] = None) -> tuple[float, float, float]:
    """Returns (allocated_mb, reserved_mb, peak_allocated_mb)."""
    import torch

    if not torch.cuda.is_available():
        return (0.0, 0.0, 0.0)
    mb = 1024**2
    dev = device if (device and str(device).startswith("cuda")) else None
    return (
        round(torch.cuda.memory_allocated(dev) / mb, 2),
        round(torch.cuda.memory_reserved(dev) / mb, 2),
        round(torch.cuda.max_memory_allocated(dev) / mb, 2),
    )


def cuda_sync(device: Optional[str] = None) -> None:
    import torch

    if torch.cuda.is_available():
        dev = device if (device and str(device).startswith("cuda")) else None
        torch.cuda.synchronize(dev)


def cuda_cleanup() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def resolve_torch_dtype(name: str) -> Any:
    import torch

    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype '{name}'. Choose from {list(mapping)}.")
    return mapping[name]


def is_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    if any(
        tok in msg
        for tok in (
            "out of memory",
            "cuda error: out of memory",
            "out of pages",
            "cublas_status_alloc_failed",
        )
    ):
        return True
    try:
        import torch

        return isinstance(exc, torch.cuda.OutOfMemoryError)
    except Exception:
        return False


def _pkg_version(name: str) -> Optional[str]:
    if importlib.util.find_spec(name) is None:
        return None
    try:
        mod = __import__(name)
        return getattr(mod, "__version__", "installed")
    except Exception:
        return "import_error"


def _phase_ctx(profiler: Any, name: str):
    if profiler is not None and hasattr(profiler, "phase"):
        return profiler.phase(name)
    return contextlib.nullcontext()


def default_perf_output(filename: str) -> str:
    """Resolve default report path inside MATFORMER_ASSETS/perf/ (stdlib-only)."""
    root = os.environ.get("MATFORMER_ASSETS", "").strip()
    if not root:
        cfg_file = Path(_REPO_ROOT) / "configuration.yaml"
        if cfg_file.is_file():
            for line in cfg_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                stripped = line.strip()
                if stripped.startswith(("assets:", "matformer_assets:", "MATFORMER_ASSETS:")):
                    val = stripped.split(":", 1)[1].strip().strip("'\"")
                    if val:
                        root = os.path.expandvars(val)
                        break
    if root:
        return str(Path(root).expanduser() / "perf" / filename)
    return str(Path("perf_reports") / filename)


# =============================================================================
# Mock Data Generation (Uniform + Packed + Optional Varlen)
# =============================================================================


class MockBatchGenerator:
    """Fast, zero-I/O synthetic batch generator supporting packed & unpacked layouts."""

    @staticmethod
    def make_batch(
        batch_size: int,
        seq_len: int,
        vocab_size: int,
        device: str,
        *,
        packing: bool = False,
        varlen: bool = False,
        min_len_ratio: float = 0.25,
        pad_token_id: int = 0,
        include_labels: bool = False,
        seed: int = 42,
    ) -> MockBatch:
        import torch

        gen = torch.Generator(device="cpu").manual_seed(seed + seq_len)

        if varlen and batch_size > 1:
            min_len = max(1, int(seq_len * min_len_ratio))
            lengths = torch.randint(min_len, seq_len + 1, (batch_size,), generator=gen).tolist()
            lengths[0] = seq_len
        else:
            lengths = [seq_len] * batch_size

        total_tokens = sum(lengths)
        low_tok = 1 if pad_token_id == 0 else 0

        if packing:
            input_ids = torch.randint(low_tok, vocab_size, (1, total_tokens), generator=gen)
            pos_chunks = [torch.arange(l, dtype=torch.long) for l in lengths]
            position_ids = torch.cat(pos_chunks, dim=0).unsqueeze(0)

            cu = [0]
            for l in lengths:
                cu.append(cu[-1] + l)
            cu_seqlens = torch.tensor(cu, dtype=torch.int32)

            labels = None
            if include_labels:
                labels = input_ids.clone()
                for start in cu[1:-1]:
                    labels[0, start] = -100

            return MockBatch(
                input_ids=input_ids.to(device, non_blocking=True),
                labels=labels.to(device, non_blocking=True) if labels is not None else None,
                attention_mask=None,
                position_ids=position_ids.to(device, non_blocking=True),
                cu_seqlens=cu_seqlens.to(device, non_blocking=True),
                lengths=lengths,
                max_seqlen=max(lengths),
                batch_size=batch_size,
                seq_len=seq_len,
                total_tokens=total_tokens,
                packed=True,
            )

        input_ids = torch.full((batch_size, seq_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, seq_len), dtype=torch.long)
        for i, l in enumerate(lengths):
            input_ids[i, :l] = torch.randint(low_tok, vocab_size, (l,), generator=gen)
            attention_mask[i, :l] = 1

        labels = None
        if include_labels:
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100

        return MockBatch(
            input_ids=input_ids.to(device, non_blocking=True),
            labels=labels.to(device, non_blocking=True) if labels is not None else None,
            attention_mask=attention_mask.to(device, non_blocking=True) if varlen else None,
            position_ids=None,
            cu_seqlens=None,
            lengths=lengths,
            max_seqlen=max(lengths),
            batch_size=batch_size,
            seq_len=seq_len,
            total_tokens=total_tokens,
            packed=False,
        )


# =============================================================================
# Framework Base Class & Registry
# =============================================================================

FRAMEWORK_REGISTRY: dict[str, type[Framework]] = {}


def register_framework(name: str) -> Callable[[type[Framework]], type[Framework]]:
    """Register a Framework subclass under a CLI-addressable name."""

    def _decorator(cls: type[Framework]) -> type[Framework]:
        cls.name = name
        FRAMEWORK_REGISTRY[name] = cls
        return cls

    return _decorator


class Framework(ABC):
    """
    Abstract base class for every tested framework (Matformer, HuggingFace, vLLM, Nemotron, ...).

    Minimal subclass requires:
      - `metadata()`
      - `resolve_attention()` / `resolve_packing()`
      - `load_model()` / `unload()`
      - `vocab_size` property
      - `prefill()` & `decode_step()` (for generation)
      - `train_step()` (for training)

    Optional overrides:
      - `probe_max_batch_size()`: native memory probe (e.g., Matformer).
      - `profile_model` / `profile_optimizer` / `profile_cache`: hooks for `profiling.py`.
    """

    name: str = "base"

    def __init__(self) -> None:
        self.resolved_attention: str = "unknown"
        self.resolved_packing: bool = False
        self._loaded_task: Optional[str] = None
        self._device: str = "cuda"

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        ...

    @property
    def profile_model(self) -> Any:
        return getattr(self, "model", None)

    @property
    def profile_optimizer(self) -> Any:
        return getattr(self, "optimizer", None)

    @property
    def profile_cache(self) -> Any:
        return None

    @abstractmethod
    def metadata(self) -> dict[str, Any]:
        ...

    @abstractmethod
    def resolve_attention(self, requested: str, allow_fallback: bool, *, use_cache: bool = False, task: str = "training") -> str:
        ...

    def resolve_packing(self, requested: bool, attn_impl: str, task: str, *, use_cache: bool = False) -> bool:
        return bool(requested and task == "training")

    @abstractmethod
    def load_model(self, config: BenchmarkConfig, task: str) -> None:
        ...

    @abstractmethod
    def unload(self) -> None:
        ...

    @abstractmethod
    def prefill(self, batch: MockBatch, use_cache: bool, *, config: Optional[BenchmarkConfig] = None, profiler: Any = None) -> tuple[Any, Any]:
        ...

    @abstractmethod
    def decode_step(self, next_tokens: Any, state: Any, use_cache: bool, *, profiler: Any = None) -> tuple[Any, Any]:
        ...

    def release_generation_state(self, state: Any) -> None:
        """Clean up framework-specific generation state (e.g. paged KV cache) after a run."""
        pass

    @abstractmethod
    def train_step(self, batch: MockBatch, *, profiler: Any = None) -> None:
        ...

    # ------------------------------------------------------------------
    # Batch-Size Probing (override `probe_max_batch_size` for native probe)
    # ------------------------------------------------------------------

    def fits_batch_size(
        self,
        task: str,
        batch_size: int,
        seq_len: int,
        config: BenchmarkConfig,
    ) -> bool:
        """Fast single-step feasibility check (DDP-synchronized across ranks)."""
        if batch_size < 1:
            return False
        cuda_cleanup()
        fits_local = True
        state = None
        try:
            packing = self.resolve_packing(
                config.packing_requested, self.resolved_attention, task, use_cache=config.use_cache
            )
            batch = MockBatchGenerator.make_batch(
                batch_size=batch_size,
                seq_len=seq_len,
                vocab_size=self.vocab_size,
                device=config.device,
                packing=packing,
                varlen=config.varlen_mock,
                min_len_ratio=config.varlen_min_ratio,
                include_labels=(task == "training"),
                seed=config.seed,
            )
            if task == "training":
                # Run 2 steps so AdamW optimizer states are materialized on step 1 and
                # included in peak VRAM during step 2 (true steady-state training fit).
                self.train_step(batch)
                self.train_step(batch)
            else:
                next_tok, state = self.prefill(batch, use_cache=config.use_cache, config=config)
                next_tok, state = self.decode_step(next_tok, state, use_cache=config.use_cache)
                del next_tok
            cuda_sync(config.device)
            del batch
        except RuntimeError as exc:
            if is_oom_error(exc):
                fits_local = False
            else:
                raise
        finally:
            if state is not None:
                self.release_generation_state(state)
                state = None
            cuda_cleanup()

        global_ok = dist_reduce_scalar(1.0 if fits_local else 0.0, op="min", device=config.device)
        return bool(global_ok >= 0.5)

    def probe_max_batch_size(
        self,
        task: str,
        seq_len: int,
        config: BenchmarkConfig,
        max_refine_steps: int = 3,
    ) -> int:
        if not self.fits_batch_size(task, 1, seq_len, config):
            return 0

        low = 1
        high = 2
        while high <= config.max_batch_size:
            if self.fits_batch_size(task, high, seq_len, config):
                low = high
                high *= 2
            else:
                break

        high = min(high, config.max_batch_size)
        if low == high:
            return low

        for _ in range(max_refine_steps):
            if high - low <= 1:
                break
            mid = (low + high) // 2
            if self.fits_batch_size(task, mid, seq_len, config):
                low = mid
            else:
                high = mid
        return low

    # ------------------------------------------------------------------
    # Shared Benchmark Loops (DRY; reusable by tests/perf/profiling.py)
    # ------------------------------------------------------------------

    def benchmark_generation(
        self,
        config: BenchmarkConfig,
        batch_size: int,
        variant: str,
        run_id: str,
        *,
        step_hook: Optional[Callable[[str, int], None]] = None,
        profiler: Any = None,
    ) -> BenchmarkRecord:
        import torch

        _, _, _, world = get_dist_info()
        packing = self.resolve_packing(
            config.packing_requested, self.resolved_attention, "generation", use_cache=config.use_cache
        )
        self.resolved_packing = packing
        cfg_snapshot = self._config_snapshot(config, batch_size=batch_size, seq_len=config.prompt_len)

        trajectory: list[TrajectoryPoint] = []
        oom_reached = False
        error_msg: Optional[str] = None
        tokens_generated = 0
        final_seq_len = config.prompt_len
        prefill_tps = 0.0
        extra_metrics: dict[str, Any] = {}

        cuda_cleanup()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(config.device)
        dist_barrier()
        t_total_start = time.perf_counter()

        try:
            if config.oom_mode == "stepped":
                prefill_tps, tokens_generated, final_seq_len, oom_reached, extra_metrics = (
                    self._run_generation_stepped(config, batch_size, packing, trajectory, step_hook, profiler)
                )
            else:
                prefill_tps, tokens_generated, final_seq_len, oom_reached, extra_metrics = (
                    self._run_generation_continuous(config, batch_size, packing, trajectory, step_hook, profiler)
                )
        except Exception as exc:
            if is_oom_error(exc):
                oom_reached = True
                cuda_cleanup()
            else:
                error_msg = f"{type(exc).__name__}: {exc}"

        cuda_sync(config.device)
        elapsed_s = max(time.perf_counter() - t_total_start, 1e-9)
        elapsed_s = dist_reduce_scalar(elapsed_s, op="max", device=config.device)
        total_toks_global = int(dist_reduce_scalar(tokens_generated, op="sum", device=config.device))
        oom_reached = bool(dist_reduce_scalar(1.0 if oom_reached else 0.0, op="max", device=config.device) >= 0.5)

        mem_alloc, mem_res, mem_peak = cuda_mem_stats_mb(config.device)
        if trajectory:
            mem_peak = max(mem_peak, max(p.mem_peak_mb for p in trajectory))
        mem_alloc = round(dist_reduce_scalar(mem_alloc, op="max", device=config.device), 2)
        mem_res = round(dist_reduce_scalar(mem_res, op="max", device=config.device), 2)
        mem_peak = round(dist_reduce_scalar(mem_peak, op="max", device=config.device), 2)

        decode_tps_vals = [p.tps for p in trajectory[1:]] if len(trajectory) > 1 else [p.tps for p in trajectory]
        tps_decode_mean = round(statistics.mean(decode_tps_vals), 2) if decode_tps_vals else 0.0
        status = "error" if error_msg else ("oom" if oom_reached else "ok")

        metrics: dict[str, Any] = {
            "batch_size": batch_size,
            "global_batch_size": batch_size * world,
            "world_size": world,
            "prompt_len": config.prompt_len,
            "final_seq_len": final_seq_len,
            "tokens_generated": total_toks_global,
            "tps_prefill": round(prefill_tps, 2),
            "tps_decode_mean": tps_decode_mean,
            "tps_decode_per_gpu": round(tps_decode_mean / max(world, 1), 2),
            "tps_overall": round(total_toks_global / elapsed_s, 2),
            "oom_reached": oom_reached,
            "mem_alloc_end_mb": mem_alloc,
            "mem_reserved_end_mb": mem_res,
            "mem_peak_mb": mem_peak,
            "elapsed_s": round(elapsed_s, 3),
            **extra_metrics,
        }

        return BenchmarkRecord(
            schema_version=SCHEMA_VERSION,
            run_id=run_id,
            timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            task="generation",
            variant=variant,
            framework=self.name,
            status=status,
            hardware=get_hardware_info(),
            framework_metadata=self.metadata(),
            config=cfg_snapshot,
            metrics=metrics,
            trajectory=[asdict(p) for p in trajectory],
            error=error_msg,
        )

    def _run_generation_continuous(
        self,
        config: BenchmarkConfig,
        batch_size: int,
        packing: bool,
        trajectory: list[TrajectoryPoint],
        step_hook: Optional[Callable[[str, int], None]],
        profiler: Any = None,
    ) -> tuple[float, int, int, bool, dict[str, Any]]:
        """Mode A (default): decode continuously logging every `log_every` tokens until OOM or `max_tokens`."""
        _, _, _, world = get_dist_info()
        batch = MockBatchGenerator.make_batch(
            batch_size=batch_size,
            seq_len=config.prompt_len,
            vocab_size=self.vocab_size,
            device=config.device,
            packing=packing,
            varlen=config.varlen_mock,
            min_len_ratio=config.varlen_min_ratio,
            include_labels=False,
            seed=config.seed,
        )

        # Warmup prefill + 1 decode (excluded from timings)
        wstate = None
        try:
            wtok, wstate = self.prefill(batch, use_cache=config.use_cache, config=config)
            _, wstate = self.decode_step(wtok, wstate, use_cache=config.use_cache)
            del wtok
        finally:
            if wstate is not None:
                self.release_generation_state(wstate)
                wstate = None
        cuda_sync(config.device)
        cuda_cleanup()
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(config.device)

        dist_barrier()
        t0 = time.perf_counter()
        next_tokens, state = self.prefill(batch, use_cache=config.use_cache, config=config, profiler=profiler)
        cuda_sync(config.device)
        prefill_s = dist_reduce_scalar(max(time.perf_counter() - t0, 1e-9), op="max", device=config.device)
        prefill_toks = dist_reduce_scalar(batch.total_tokens, op="sum", device=config.device)
        prefill_tps = prefill_toks / prefill_s
        if step_hook:
            step_hook("prefill", config.prompt_len)

        alloc, res, peak = cuda_mem_stats_mb(config.device)
        alloc = round(dist_reduce_scalar(alloc, op="max", device=config.device), 2)
        res = round(dist_reduce_scalar(res, op="max", device=config.device), 2)
        peak = round(dist_reduce_scalar(peak, op="max", device=config.device), 2)
        trajectory.append(
            TrajectoryPoint(
                seq_len=config.prompt_len,
                tps=round(prefill_tps, 2),
                mem_alloc_mb=alloc,
                mem_reserved_mb=res,
                mem_peak_mb=peak,
                elapsed_s=round(prefill_s, 4),
            )
        )

        max_new = max(0, config.max_tokens - config.prompt_len)
        tokens_generated = 0
        final_seq_len = config.prompt_len
        oom_reached = False
        extra: dict[str, Any] = {}
        if isinstance(state, dict) and "kv_capacity_tokens" in state:
            extra["kv_capacity_tokens"] = state["kv_capacity_tokens"]

        interval_tokens = 0
        t_interval = time.perf_counter()

        try:
            for step in range(1, max_new + 1):
                local_oom = False
                try:
                    next_tokens, state = self.decode_step(next_tokens, state, use_cache=config.use_cache, profiler=profiler)
                except RuntimeError as exc:
                    if is_oom_error(exc):
                        local_oom = True
                    else:
                        raise
                if world > 1:
                    if dist_reduce_scalar(1.0 if local_oom else 0.0, op="max", device=config.device) >= 0.5:
                        oom_reached = True
                        break
                elif local_oom:
                    oom_reached = True
                    break

                tokens_generated += batch_size
                interval_tokens += batch_size
                final_seq_len = config.prompt_len + step
                if step_hook:
                    step_hook("decode", final_seq_len)

                if step % config.log_every == 0 or step == max_new:
                    cuda_sync(config.device)
                    dt = dist_reduce_scalar(max(time.perf_counter() - t_interval, 1e-9), op="max", device=config.device)
                    itoks = dist_reduce_scalar(interval_tokens, op="sum", device=config.device)
                    alloc, res, peak = cuda_mem_stats_mb(config.device)
                    alloc = round(dist_reduce_scalar(alloc, op="max", device=config.device), 2)
                    res = round(dist_reduce_scalar(res, op="max", device=config.device), 2)
                    peak = round(dist_reduce_scalar(peak, op="max", device=config.device), 2)
                    trajectory.append(
                        TrajectoryPoint(
                            seq_len=final_seq_len,
                            tps=round(itoks / dt, 2),
                            mem_alloc_mb=alloc,
                            mem_reserved_mb=res,
                            mem_peak_mb=peak,
                            elapsed_s=round(dt, 4),
                        )
                    )
                    interval_tokens = 0
                    t_interval = time.perf_counter()
        finally:
            self.release_generation_state(state)
            del next_tokens, state, batch
            cuda_cleanup()

        return prefill_tps, tokens_generated, final_seq_len, oom_reached, extra

    def _run_generation_stepped(
        self,
        config: BenchmarkConfig,
        batch_size: int,
        packing: bool,
        trajectory: list[TrajectoryPoint],
        step_hook: Optional[Callable[[str, int], None]],
        profiler: Any = None,
    ) -> tuple[float, int, int, bool, dict[str, Any]]:
        """Mode B: step across powers-of-two context lengths, running a short decode burst at each until OOM."""
        import torch

        _, _, _, world = get_dist_info()
        lengths: list[int] = []
        cur = max(256, config.prompt_len)
        while cur <= config.max_tokens:
            lengths.append(cur)
            cur *= 2
        if not lengths:
            lengths = [config.max_tokens]

        tokens_generated = 0
        final_seq_len = 0
        prefill_tps = 0.0
        oom_reached = False

        for ctx_len in lengths:
            cuda_cleanup()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(config.device)

            batch = MockBatchGenerator.make_batch(
                batch_size=batch_size,
                seq_len=ctx_len,
                vocab_size=self.vocab_size,
                device=config.device,
                packing=packing,
                varlen=config.varlen_mock,
                min_len_ratio=config.varlen_min_ratio,
                include_labels=False,
                seed=config.seed,
            )
            state = None
            next_tokens = None
            local_oom = False
            try:
                dist_barrier()
                t_pre = time.perf_counter()
                next_tokens, state = self.prefill(batch, use_cache=config.use_cache, config=config, profiler=profiler)
                cuda_sync(config.device)
                prefill_s = dist_reduce_scalar(max(time.perf_counter() - t_pre, 1e-9), op="max", device=config.device)
                prefill_toks = dist_reduce_scalar(batch.total_tokens, op="sum", device=config.device)
                prefill_tps = prefill_toks / prefill_s
                if step_hook:
                    step_hook("prefill", ctx_len)

                burst = min(config.stepped_burst_tokens, max(1, config.max_tokens - ctx_len))
                t_dec = time.perf_counter()
                for s in range(1, burst + 1):
                    next_tokens, state = self.decode_step(next_tokens, state, use_cache=config.use_cache, profiler=profiler)
                    if step_hook:
                        step_hook("decode", ctx_len + s)
                cuda_sync(config.device)
                dec_s = dist_reduce_scalar(max(time.perf_counter() - t_dec, 1e-9), op="max", device=config.device)
                burst_toks = batch_size * burst
                burst_toks_global = dist_reduce_scalar(burst_toks, op="sum", device=config.device)
                tokens_generated += burst_toks
                final_seq_len = ctx_len + burst
                alloc, res, peak = cuda_mem_stats_mb(config.device)
                alloc = round(dist_reduce_scalar(alloc, op="max", device=config.device), 2)
                res = round(dist_reduce_scalar(res, op="max", device=config.device), 2)
                peak = round(dist_reduce_scalar(peak, op="max", device=config.device), 2)
                trajectory.append(
                    TrajectoryPoint(
                        seq_len=ctx_len,
                        tps=round(burst_toks_global / dec_s, 2),
                        mem_alloc_mb=alloc,
                        mem_reserved_mb=res,
                        mem_peak_mb=peak,
                        elapsed_s=round(dec_s, 4),
                    )
                )
            except RuntimeError as exc:
                if is_oom_error(exc):
                    local_oom = True
                else:
                    raise
            finally:
                if state is not None:
                    self.release_generation_state(state)
                del next_tokens, state, batch
                cuda_cleanup()

            if world > 1:
                if dist_reduce_scalar(1.0 if local_oom else 0.0, op="max", device=config.device) >= 0.5:
                    oom_reached = True
                    break
            elif local_oom:
                oom_reached = True
                break

        return prefill_tps, tokens_generated, final_seq_len, oom_reached, {}

    def benchmark_training(
        self,
        config: BenchmarkConfig,
        batch_size: int,
        seq_len: int,
        run_id: str,
        *,
        step_hook: Optional[Callable[[str, int], None]] = None,
        profiler: Any = None,
    ) -> BenchmarkRecord:
        import torch

        _, _, _, world = get_dist_info()
        packing = self.resolve_packing(config.packing_requested, self.resolved_attention, "training")
        self.resolved_packing = packing
        cfg_snapshot = self._config_snapshot(config, batch_size=batch_size, seq_len=seq_len)

        batch = MockBatchGenerator.make_batch(
            batch_size=batch_size,
            seq_len=seq_len,
            vocab_size=self.vocab_size,
            device=config.device,
            packing=packing,
            varlen=config.varlen_mock,
            min_len_ratio=config.varlen_min_ratio,
            include_labels=True,
            seed=config.seed,
        )

        status = "ok"
        error_msg: Optional[str] = None
        step_times: list[float] = []
        local_oom = False

        cuda_cleanup()
        try:
            for w in range(config.warmup_steps):
                self.train_step(batch)
                if step_hook:
                    step_hook("train_warmup", w)
            cuda_sync(config.device)

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(config.device)

            dist_barrier()
            for s in range(config.measure_steps):
                t0 = time.perf_counter()
                self.train_step(batch, profiler=profiler)
                cuda_sync(config.device)
                step_dt = dist_reduce_scalar(time.perf_counter() - t0, op="max", device=config.device)
                step_times.append(step_dt)
                if step_hook:
                    step_hook("train_step", s)
        except RuntimeError as exc:
            if is_oom_error(exc):
                local_oom = True
                cuda_cleanup()
            else:
                status = "error"
                error_msg = f"{type(exc).__name__}: {exc}"

        if dist_reduce_scalar(1.0 if local_oom else 0.0, op="max", device=config.device) >= 0.5:
            status = "oom"

        alloc, res, peak = cuda_mem_stats_mb(config.device)
        alloc = round(dist_reduce_scalar(alloc, op="max", device=config.device), 2)
        res = round(dist_reduce_scalar(res, op="max", device=config.device), 2)
        peak = round(dist_reduce_scalar(peak, op="max", device=config.device), 2)

        total_toks_global = int(dist_reduce_scalar(batch.total_tokens, op="sum", device=config.device))
        mean_step_s = statistics.mean(step_times) if step_times and status == "ok" else 0.0
        tps = (total_toks_global / mean_step_s) if mean_step_s > 0 else 0.0
        steps_per_sec = (1.0 / mean_step_s) if mean_step_s > 0 else 0.0

        del batch
        cuda_cleanup()

        return BenchmarkRecord(
            schema_version=SCHEMA_VERSION,
            run_id=run_id,
            timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            task="training",
            variant=f"seq_{seq_len}",
            framework=self.name,
            status=status,
            hardware=get_hardware_info(),
            framework_metadata=self.metadata(),
            config=cfg_snapshot,
            metrics={
                "batch_size": batch_size,
                "global_batch_size": batch_size * world,
                "world_size": world,
                "seq_len": seq_len,
                "tokens_per_step": total_toks_global,
                "tps": round(tps, 2),
                "tps_per_gpu": round(tps / max(world, 1), 2),
                "steps_per_sec": round(steps_per_sec, 3),
                "step_time_ms": round(mean_step_s * 1000.0, 2),
                "mem_alloc_mb": alloc,
                "mem_reserved_mb": res,
                "mem_peak_mb": peak,
            },
            trajectory=[
                asdict(
                    TrajectoryPoint(
                        seq_len=seq_len,
                        tps=round(tps, 2),
                        mem_alloc_mb=alloc,
                        mem_reserved_mb=res,
                        mem_peak_mb=peak,
                        elapsed_s=round(mean_step_s, 4),
                    )
                )
            ],
            error=error_msg,
        )

    def _config_snapshot(self, config: BenchmarkConfig, batch_size: int, seq_len: int) -> dict[str, Any]:
        _, _, _, world = get_dist_info()
        snap = asdict(config)
        snap.update(
            {
                "batch_size": batch_size,
                "global_batch_size": batch_size * world,
                "world_size": world,
                "seq_len": seq_len,
                "attention_resolved": self.resolved_attention,
                "packing_resolved": self.resolved_packing,
            }
        )
        return snap


# =============================================================================
# Primary Implementation: Matformer
# =============================================================================


@register_framework("matformer")
class MatformerFramework(Framework):
    """Matformer adapter using native model loading, TensorDC unpadding, PagedKVCache, and memory_probe."""

    def __init__(self) -> None:
        super().__init__()
        self.wrapper: Any = None
        self.train_module: Any = None  # wrapper or DDP(wrapper)
        self.optimizer: Any = None
        self._vocab_size: int = 32000
        self._active_kernels: dict[str, str] = {}
        self._optimizer_fused: bool = False

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def profile_model(self) -> Any:
        return self.wrapper.model if self.wrapper is not None else None

    @property
    def profile_optimizer(self) -> Any:
        return self.optimizer

    @property
    def profile_cache(self) -> Any:
        return self.wrapper.cache if self.wrapper is not None else None

    def _inspect_kernels(self) -> dict[str, str]:
        if self.wrapper is None:
            return {}
        info: dict[str, str] = {}
        try:
            blocks = self.wrapper._transformer_blocks()
            layer0 = blocks.layers[0]
            for label, attr in (
                ("attn_norm", "attn_norm"),
                ("mlp_norm", "mlp_norm"),
                ("mlp", "mlp"),
            ):
                mod = getattr(layer0, attr, None)
                if mod is not None:
                    info[label] = type(mod).__name__
            attn = getattr(layer0, "attn", None)
            if attn is not None:
                for label, attr in (
                    ("attn_kernel", "attn_kernel"),
                    ("rope", "rotary_embedding"),
                    ("q_norm", "q_norm"),
                ):
                    mod = getattr(attn, attr, None)
                    if mod is not None:
                        info[label] = type(mod).__name__
        except Exception:
            pass
        sel = getattr(self.wrapper, "learning_signal_selector", None)
        sigs = getattr(sel, "learning_signals", None) or []
        if sigs:
            lf = getattr(sigs[0], "loss_function", None)
            if lf is not None:
                info["loss"] = type(lf).__name__
        info["optimizer"] = f"AdamW(fused={self._optimizer_fused})" if self.optimizer is not None else "none"
        return info

    def metadata(self) -> dict[str, Any]:
        return {
            "framework_version": get_git_commit(_REPO_ROOT) or "matformer",
            "repo_git_commit": get_git_commit(_REPO_ROOT),
            "flash_attn_version": _pkg_version("flash_attn"),
            "liger_kernel_version": _pkg_version("liger_kernel"),
            "active_kernels": dict(self._active_kernels),
            "python_executable": sys.executable,
        }

    def resolve_attention(
        self,
        requested: str,
        allow_fallback: bool,
        *,
        use_cache: bool = False,
        task: str = "training",
    ) -> str:
        import torch

        has_fa = importlib.util.find_spec("flash_attn") is not None
        ampere_or_newer = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8

        if requested == "sdpa":
            return "sdpa_kv" if (task == "generation" and use_cache) else "sdpa"

        if has_fa and ampere_or_newer:
            return "flash_kv" if (task == "generation" and use_cache) else "flash"

        if allow_fallback:
            return "sdpa_kv" if (task == "generation" and use_cache) else "sdpa"

        raise RuntimeError(
            "Requested FlashAttention in Matformer, but 'flash_attn' is unavailable or GPU < SM80."
        )

    def resolve_packing(self, requested: bool, attn_impl: str, task: str, *, use_cache: bool = False) -> bool:
        if not requested:
            return False
        if task == "training":
            return True
        # Matformer supports UnpaddedTensor in generation when KV cache is off
        return not use_cache

    def load_model(self, config: BenchmarkConfig, task: str) -> None:
        os.environ["MATFORMER_SERVER"] = "0"
        os.environ["MATFORMER_REGISTRY_VERBOSE"] = "0"
        if _REPO_ROOT not in sys.path:
            sys.path.insert(0, _REPO_ROOT)

        import torch
        from matformer.matformer_configs import MatformerConfigs
        from matformer.matformer_wrapper import MatformerModelWrapper, load_model as mf_load_model
        from matformer.loading.utils import make_holder

        self.unload()
        attn_impl = self.resolve_attention(
            config.attention_requested,
            config.allow_attn_fallback,
            use_cache=config.use_cache,
            task=task,
        )
        self.resolved_attention = attn_impl
        os.environ["MATFORMER_ATTENTION_NORMAL"] = attn_impl
        _torch_kernel_env = (
            "MATFORMER_NORM_RMSNORM",
            "MATFORMER_MLP_SWIGLU",
            "MATFORMER_MLP_GEGLU",
            "MATFORMER_LOSS_CROSS_ENTROPY_LOSS",
            "MATFORMER_POSITIONAL_ENCODING_ROPE",
        )
        if config.kernel_backend == "torch":
            for k in _torch_kernel_env:
                os.environ[k] = "torch"
        else:
            for k in _torch_kernel_env:
                os.environ.pop(k, None)
        dtype = resolve_torch_dtype(config.dtype)
        self._device = config.device

        extra_cfg = None
        if task == "training":
            extra_cfg = MatformerConfigs.create_configs(
                stdin={
                    "training": {
                        "learning_signal_selector": "single",
                        "learning_signals": ["autoregressive"],
                        "lr": config.learning_rate,
                        "accumulate_grad_batches": config.grad_accum_steps,
                        "varlen_strategy": "unpadding" if config.packing_requested else "padding",
                    }
                }
            )

        hf_uri = config.model_id if "://" in config.model_id else f"hf://{config.model_id}"
        if config.random_init:
            holder = make_holder(hf_uri, map_location="cpu")
            ckpt_cfgs = holder.get_configs()
            if extra_cfg is not None:
                ckpt_cfgs.import_config(extra_cfg.asdict(include_defaults=False), sweeps_on=False)
            prev = torch.get_default_dtype()
            torch.set_default_dtype(dtype)
            try:
                with torch.device(config.device):
                    self.wrapper = MatformerModelWrapper(
                        configs=ckpt_cfgs, device=config.device, inference=(task != "training")
                    )
            finally:
                torch.set_default_dtype(prev)
            self.wrapper = self.wrapper.to(device=config.device, dtype=dtype)
        else:
            loaded = mf_load_model(
                path=hf_uri,
                configs=extra_cfg,
                map_location=config.device,
                dtype=dtype,
                inference=(task != "training"),
            )
            self.wrapper = loaded["model"]

        self._vocab_size = int(self.wrapper.config.vocab_size)
        self._loaded_task = task

        if task == "training":
            self.wrapper.train()
            is_dist, _, local_rank, _ = get_dist_info()
            if is_dist:
                from torch.nn.parallel import DistributedDataParallel as DDP

                self.train_module = DDP(
                    self.wrapper,
                    device_ids=[local_rank],
                    output_device=local_rank,
                    find_unused_parameters=False,
                )
            else:
                self.train_module = self.wrapper

            fused = config.device.startswith("cuda") and torch.cuda.is_available()
            try:
                self.optimizer = torch.optim.AdamW(
                    self.wrapper.parameters(), lr=config.learning_rate, fused=fused
                )
                self._optimizer_fused = bool(fused)
            except TypeError:
                self.optimizer = torch.optim.AdamW(self.wrapper.parameters(), lr=config.learning_rate)
                self._optimizer_fused = False
        else:
            self.wrapper.eval()
            self.train_module = None
            self.optimizer = None
            self._optimizer_fused = False

        self._active_kernels = self._inspect_kernels()

    def unload(self) -> None:
        if self.wrapper is not None and getattr(self.wrapper, "cache", None) is not None:
            self.wrapper.cache.reset_kv_cache()
            self.wrapper.cache.clear_cache()
        self.optimizer = None
        self.train_module = None
        self.wrapper = None
        self._loaded_task = None
        cuda_cleanup()

    def _to_tensor_dc(self, batch: MockBatch):
        import torch
        from matformer.dataclasses.tensors_dataclasses import NormalTensor, PaddedTensor, UnpaddedTensor

        if batch.packed:
            ids_1d = batch.input_ids.reshape(-1)
            cu = batch.cu_seqlens
            if len(batch.lengths) == batch.batch_size and all(l == batch.seq_len for l in batch.lengths):
                indices = torch.arange(batch.total_tokens, dtype=torch.long, device=ids_1d.device)
            else:
                chunks = [
                    torch.arange(i * batch.seq_len, i * batch.seq_len + l, dtype=torch.long, device=ids_1d.device)
                    for i, l in enumerate(batch.lengths)
                ]
                indices = torch.cat(chunks, dim=0)
            return UnpaddedTensor(
                tensor=ids_1d,
                indices=indices,
                cu_seqlens=cu,
                max_seq_len=batch.max_seqlen,
                original_seq_len=batch.seq_len,
                batch_size=batch.batch_size,
            )

        if batch.attention_mask is not None:
            return PaddedTensor(tensor=batch.input_ids, padding_mask=(batch.attention_mask == 0))
        return NormalTensor(tensor=batch.input_ids)

    def _allocate_kv_cache(self, batch: MockBatch, config: Optional[BenchmarkConfig]):
        import torch

        cache = self.wrapper.cache
        cache.reset_kv_cache()
        page_mult = max((l.get("page_multiple", 1) for l in cache.kv_layers.values()), default=16)
        page_size = max(16, page_mult)
        dtype = next(self.wrapper.parameters()).dtype
        device = next(self.wrapper.parameters()).device

        if config is not None and config.oom_mode == "stepped":
            pages_per_seq = -(-(batch.seq_len + config.stepped_burst_tokens + 1) // page_size)
            cap_tokens = batch.batch_size * pages_per_seq * page_size
        else:
            max_toks = config.max_tokens if config is not None else (batch.seq_len + 256)
            pages_per_seq = -(-max_toks // page_size)
            desired_tokens = batch.batch_size * pages_per_seq * page_size
            # Cap pool to available VRAM (leaving workspace for logits & activations) so
            # PagedKVCache fills the GPU instead of failing before generating token 1.
            if device.type == "cuda":
                free_bytes, _ = torch.cuda.mem_get_info(device)
                geom = cache.kv_layers[max(cache.kv_layers)]
                tok_bytes = 2 * len(cache.kv_layers) * geom["num_kv_heads"] * geom["head_dim"] * dtype.itemsize
                workspace = max(512 * 1024**2, batch.batch_size * self._vocab_size * 4 * 4)
                usable = max(0, int((free_bytes - workspace) * 0.92))
                max_fit_pages = usable // max(tok_bytes * page_size, 1)
                fit_per_seq = max_fit_pages // max(batch.batch_size, 1)
                min_per_seq = -(-(batch.seq_len + 1) // page_size)
                if fit_per_seq < min_per_seq:
                    cap_tokens = batch.batch_size * min_per_seq * page_size
                else:
                    cap_tokens = min(desired_tokens, batch.batch_size * fit_per_seq * page_size)
            else:
                cap_tokens = desired_tokens

        kv = cache.kv_cache(tokens=cap_tokens, dtype=dtype, device=device, page_size=page_size)
        return kv, kv.new_state(batch.batch_size)

    def prefill(
        self,
        batch: MockBatch,
        use_cache: bool,
        *,
        config: Optional[BenchmarkConfig] = None,
        profiler: Any = None,
    ) -> tuple[Any, Any]:
        import torch
        from matformer.dataclasses.tensors_dataclasses import NormalTensor

        with torch.inference_mode():
            if use_cache:
                with _phase_ctx(profiler, "kv_cache"):
                    kv, kv_state = self._allocate_kv_cache(batch, config)
                    kv_state.prepare([batch.seq_len] * batch.batch_size, phase="prefill")
                tdc = NormalTensor(
                    tensor=batch.input_ids,
                    attributes={"kv_state": kv_state, "seqlen_offsets": 0},
                )
                with _phase_ctx(profiler, "prefill"):
                    out = self.wrapper(tdc)
                logits = out.tensor if hasattr(out, "tensor") else out
                next_tokens = logits[:, -1:, :].argmax(dim=-1)
                return next_tokens, {
                    "kv_state": kv_state,
                    "kv_capacity_tokens": kv.capacity_tokens,
                    "batch_size": batch.batch_size,
                    "packed": False,
                }

            tdc = self._to_tensor_dc(batch)
            with _phase_ctx(profiler, "prefill"):
                out = self.wrapper(tdc)
            logits = out.tensor if hasattr(out, "tensor") else out
            if batch.packed:
                last_idx = (batch.cu_seqlens[1:] - 1).long()
                next_tokens = logits[last_idx].argmax(dim=-1, keepdim=True)
                seqs = [
                    batch.input_ids[0, int(batch.cu_seqlens[i]) : int(batch.cu_seqlens[i + 1])]
                    for i in range(batch.batch_size)
                ]
                return next_tokens, {"seqs": seqs, "packed": True, "batch_size": batch.batch_size}

            next_tokens = logits[:, -1:, :].argmax(dim=-1)
            return next_tokens, {
                "full_ids": batch.input_ids,
                "attention_mask": batch.attention_mask,
                "packed": False,
                "batch_size": batch.batch_size,
            }

    def decode_step(
        self,
        next_tokens: Any,
        state: Any,
        use_cache: bool,
        *,
        profiler: Any = None,
    ) -> tuple[Any, Any]:
        import torch
        from matformer.dataclasses.tensors_dataclasses import NormalTensor, PaddedTensor, UnpaddedTensor

        with torch.inference_mode():
            if use_cache:
                kv_state = state["kv_state"]
                bs = state["batch_size"]
                with _phase_ctx(profiler, "kv_cache"):
                    kv_state.prepare([1] * bs, phase="decode")
                tdc = NormalTensor(
                    tensor=next_tokens,
                    attributes={
                        "kv_state": kv_state,
                        "seqlen_offsets": kv_state.lengths[0] - 1,
                    },
                )
                with _phase_ctx(profiler, "decode"):
                    out = self.wrapper(tdc)
                logits = out.tensor if hasattr(out, "tensor") else out
                new_tokens = logits[:, -1:, :].argmax(dim=-1)
                return new_tokens, state

            if state.get("packed"):
                seqs = state["seqs"]
                seqs = [torch.cat([s, next_tokens[i]], dim=0) for i, s in enumerate(seqs)]
                state["seqs"] = seqs
                lengths = [int(s.numel()) for s in seqs]
                total = sum(lengths)
                max_l = max(lengths)
                flat = torch.cat(seqs, dim=0)
                cu = [0]
                for l in lengths:
                    cu.append(cu[-1] + l)
                cu_t = torch.tensor(cu, dtype=torch.int32, device=flat.device)
                if all(l == max_l for l in lengths):
                    indices = torch.arange(total, dtype=torch.long, device=flat.device)
                else:
                    indices = torch.cat(
                        [torch.arange(i * max_l, i * max_l + l, dtype=torch.long, device=flat.device) for i, l in enumerate(lengths)]
                    )
                tdc = UnpaddedTensor(
                    tensor=flat,
                    indices=indices,
                    cu_seqlens=cu_t,
                    max_seq_len=max_l,
                    original_seq_len=max_l,
                    batch_size=len(seqs),
                )
                with _phase_ctx(profiler, "decode"):
                    out = self.wrapper(tdc)
                logits = out.tensor if hasattr(out, "tensor") else out
                last_idx = (cu_t[1:] - 1).long()
                new_tokens = logits[last_idx].argmax(dim=-1, keepdim=True)
                return new_tokens, state

            full_ids = torch.cat([state["full_ids"], next_tokens], dim=1)
            state["full_ids"] = full_ids
            attn_mask = state.get("attention_mask")
            if attn_mask is not None:
                ones = torch.ones((attn_mask.shape[0], 1), dtype=attn_mask.dtype, device=attn_mask.device)
                attn_mask = torch.cat([attn_mask, ones], dim=1)
                state["attention_mask"] = attn_mask
                tdc = PaddedTensor(tensor=full_ids, padding_mask=(attn_mask == 0))
            else:
                tdc = NormalTensor(tensor=full_ids)
            with _phase_ctx(profiler, "decode"):
                out = self.wrapper(tdc)
            logits = out.tensor if hasattr(out, "tensor") else out
            new_tokens = logits[:, -1:, :].argmax(dim=-1)
            return new_tokens, state

    def release_generation_state(self, state: Any) -> None:
        if isinstance(state, dict) and state.get("kv_state") is not None:
            try:
                state["kv_state"].release()
            except Exception:
                pass
        if self.wrapper is not None and getattr(self.wrapper, "cache", None) is not None:
            self.wrapper.cache.reset_kv_cache()

    def train_step(self, batch: MockBatch, *, profiler: Any = None) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        tdc = self._to_tensor_dc(batch)
        with _phase_ctx(profiler, "forward"):
            if self.train_module is self.wrapper:
                loss = self.wrapper.training_step(tdc, 0)
            else:
                # DDP wrapper calls forward(); invoke learning signal around DDP forward
                sig = self.wrapper.learning_signal_selector.pick(tdc, 0)[0]
                inp, meta = sig.prepare_inputs(tdc)
                preds = self.train_module(inp, **sig.model_kwargs(meta))
                preds, targets = sig.select_targets(preds, tdc, meta)
                loss = sig.loss_function(preds, targets)
        with _phase_ctx(profiler, "backward"):
            loss.backward()
        with _phase_ctx(profiler, "optimizer"):
            self.optimizer.step()

    def probe_max_batch_size(
        self,
        task: str,
        seq_len: int,
        config: BenchmarkConfig,
        max_refine_steps: int = 3,
    ) -> int:
        """Delegate to Matformer's native memory probe (`search_batch_size`)."""
        from matformer.training.memory_probe import measure_step, search_batch_size
        from matformer.utils.distributed import Runtime

        packing = self.resolve_packing(
            config.packing_requested, self.resolved_attention, task, use_cache=config.use_cache
        )
        fill = config.probe_fill if task == "training" else config.gen_probe_fill
        runtime = Runtime.current(device=config.device)

        def _run_step(rows: int):
            state_box = [None]

            def _fn():
                batch = MockBatchGenerator.make_batch(
                    batch_size=rows,
                    seq_len=seq_len,
                    vocab_size=self.vocab_size,
                    device=config.device,
                    packing=packing,
                    varlen=config.varlen_mock,
                    min_len_ratio=config.varlen_min_ratio,
                    include_labels=(task == "training"),
                    seed=config.seed,
                )
                if task == "training":
                    self.train_step(batch)
                else:
                    tok, st = self.prefill(batch, use_cache=config.use_cache, config=config)
                    state_box[0] = st
                    _, st = self.decode_step(tok, st, use_cache=config.use_cache)
                    state_box[0] = st
                cuda_sync(config.device)

            def _clean(_fits: bool):
                if state_box[0] is not None:
                    self.release_generation_state(state_box[0])
                    state_box[0] = None
                if self.optimizer is not None:
                    self.optimizer.zero_grad(set_to_none=True)
                if self.wrapper is not None and getattr(self.wrapper, "cache", None) is not None:
                    self.wrapper.cache.clear_cache()

            return measure_step(_fn, config.device, cleanup=_clean)

        res = search_batch_size(
            _run_step,
            device=config.device,
            seq_len=seq_len,
            fill=fill,
            max_rows=config.max_batch_size,
            steps=2,
            initial_low=1,
            runtime=runtime,
            warmup_fn=lambda: _run_step(1),
            verbose=False,
        )
        return int(res["rows_per_rank"]) if res.get("fits") else 0


# =============================================================================
# Reference Implementation: HuggingFace Transformers
# =============================================================================


@register_framework("huggingface")
class HuggingFaceFramework(Framework):
    """Reference HuggingFace Transformers adapter (FlashAttention-2 + SDPA + FA2 packing)."""

    def __init__(self) -> None:
        super().__init__()
        self.model: Any = None
        self.train_module: Any = None
        self.optimizer: Any = None
        self._vocab_size: int = 32000
        self._last_kv: Any = None
        self._optimizer_fused: bool = False

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def profile_model(self) -> Any:
        return self.model

    @property
    def profile_optimizer(self) -> Any:
        return self.optimizer

    @property
    def profile_cache(self) -> Any:
        return self._last_kv

    def metadata(self) -> dict[str, Any]:
        import transformers

        return {
            "framework_version": transformers.__version__,
            "flash_attn_version": _pkg_version("flash_attn"),
            "repo_git_commit": get_git_commit(_REPO_ROOT),
            "active_kernels": {
                "attn_kernel": self.resolved_attention,
                "optimizer": f"AdamW(fused={self._optimizer_fused})" if self.optimizer is not None else "none",
            },
            "python_executable": sys.executable,
        }

    def resolve_attention(
        self,
        requested: str,
        allow_fallback: bool,
        *,
        use_cache: bool = False,
        task: str = "training",
    ) -> str:
        import torch

        if requested == "sdpa":
            return "sdpa"

        has_fa = importlib.util.find_spec("flash_attn") is not None
        ampere_or_newer = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
        if has_fa and ampere_or_newer:
            return "flash_attention_2"

        if allow_fallback:
            return "sdpa"
        raise RuntimeError(
            "Requested FlashAttention-2, but 'flash_attn' is unavailable or GPU < SM80 "
            "(re-run without --no-attn-fallback to fall back to SDPA)."
        )

    def resolve_packing(self, requested: bool, attn_impl: str, task: str, *, use_cache: bool = False) -> bool:
        if not requested:
            return False
        if task == "training" and attn_impl == "flash_attention_2":
            return True
        return False

    def load_model(self, config: BenchmarkConfig, task: str) -> None:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM

        self.unload()
        attn_impl = self.resolve_attention(
            config.attention_requested, config.allow_attn_fallback, use_cache=config.use_cache, task=task
        )
        self.resolved_attention = attn_impl
        dtype = resolve_torch_dtype(config.dtype)
        self._device = config.device

        if config.random_init:
            hf_cfg = AutoConfig.from_pretrained(config.model_id, trust_remote_code=True)
            hf_cfg._attn_implementation = attn_impl
            with torch.device(config.device):
                try:
                    self.model = AutoModelForCausalLM.from_config(hf_cfg, dtype=dtype)
                except TypeError:
                    self.model = AutoModelForCausalLM.from_config(hf_cfg, torch_dtype=dtype)
        else:
            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    config.model_id,
                    dtype=dtype,
                    attn_implementation=attn_impl,
                    trust_remote_code=True,
                ).to(config.device)
            except TypeError:
                self.model = AutoModelForCausalLM.from_pretrained(
                    config.model_id,
                    torch_dtype=dtype,
                    attn_implementation=attn_impl,
                    trust_remote_code=True,
                ).to(config.device)

        self._vocab_size = int(self.model.config.vocab_size)
        self._loaded_task = task

        if task == "training":
            self.model.train()
            is_dist, _, local_rank, _ = get_dist_info()
            if is_dist:
                from torch.nn.parallel import DistributedDataParallel as DDP

                self.train_module = DDP(
                    self.model,
                    device_ids=[local_rank],
                    output_device=local_rank,
                    find_unused_parameters=False,
                )
            else:
                self.train_module = self.model

            fused = config.device.startswith("cuda") and torch.cuda.is_available()
            try:
                self.optimizer = torch.optim.AdamW(
                    self.model.parameters(), lr=config.learning_rate, fused=fused
                )
                self._optimizer_fused = bool(fused)
            except TypeError:
                self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.learning_rate)
                self._optimizer_fused = False
        else:
            self.model.eval()
            self.train_module = None
            self.optimizer = None
            self._optimizer_fused = False

    def unload(self) -> None:
        self._last_kv = None
        self.optimizer = None
        self.train_module = None
        self.model = None
        self._loaded_task = None
        cuda_cleanup()

    def prefill(
        self,
        batch: MockBatch,
        use_cache: bool,
        *,
        config: Optional[BenchmarkConfig] = None,
        profiler: Any = None,
    ) -> tuple[Any, Any]:
        import torch

        kwargs: dict[str, Any] = {"input_ids": batch.input_ids, "use_cache": use_cache}
        if batch.attention_mask is not None:
            kwargs["attention_mask"] = batch.attention_mask
        if batch.packed and batch.position_ids is not None:
            kwargs["position_ids"] = batch.position_ids

        with torch.inference_mode():
            with _phase_ctx(profiler, "prefill"):
                out = self.model(**kwargs)
            next_tokens = out.logits[:, -1:, :].argmax(dim=-1)

        self._last_kv = out.past_key_values if use_cache else None
        state: dict[str, Any] = {
            "past_key_values": out.past_key_values if use_cache else None,
            "full_ids": None if use_cache else batch.input_ids,
            "attention_mask": batch.attention_mask,
        }
        return next_tokens, state

    def decode_step(
        self,
        next_tokens: Any,
        state: Any,
        use_cache: bool,
        *,
        profiler: Any = None,
    ) -> tuple[Any, Any]:
        import torch

        attn_mask = state.get("attention_mask")
        if attn_mask is not None:
            ones = torch.ones((attn_mask.shape[0], 1), dtype=attn_mask.dtype, device=attn_mask.device)
            attn_mask = torch.cat([attn_mask, ones], dim=1)
            state["attention_mask"] = attn_mask

        with torch.inference_mode():
            if use_cache:
                kwargs: dict[str, Any] = {
                    "input_ids": next_tokens,
                    "past_key_values": state["past_key_values"],
                    "use_cache": True,
                }
                if attn_mask is not None:
                    kwargs["attention_mask"] = attn_mask
                with _phase_ctx(profiler, "decode"):
                    out = self.model(**kwargs)
                state["past_key_values"] = out.past_key_values
                self._last_kv = out.past_key_values
            else:
                full_ids = torch.cat([state["full_ids"], next_tokens], dim=1)
                kwargs = {"input_ids": full_ids, "use_cache": False}
                if attn_mask is not None:
                    kwargs["attention_mask"] = attn_mask
                with _phase_ctx(profiler, "decode"):
                    out = self.model(**kwargs)
                state["full_ids"] = full_ids

            new_tokens = out.logits[:, -1:, :].argmax(dim=-1)

        return new_tokens, state

    def release_generation_state(self, state: Any) -> None:
        self._last_kv = None

    def train_step(self, batch: MockBatch, *, profiler: Any = None) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        kwargs: dict[str, Any] = {
            "input_ids": batch.input_ids,
            "labels": batch.labels,
            "use_cache": False,
        }
        if batch.packed:
            kwargs["position_ids"] = batch.position_ids
        elif batch.attention_mask is not None:
            kwargs["attention_mask"] = batch.attention_mask

        with _phase_ctx(profiler, "forward"):
            out = self.train_module(**kwargs)
        with _phase_ctx(profiler, "backward"):
            out.loss.backward()
        with _phase_ctx(profiler, "optimizer"):
            self.optimizer.step()


@register_framework("megatron")
class MegatronLMFramework(Framework):
    """Minimal Megatron-LM / megatron.core adapter (matched precision, no quantization)."""

    def __init__(self) -> None:
        super().__init__()
        self.model: Any = None
        self.optimizer: Any = None
        self._vocab_size: int = 32000
        self._megatron_path: str = os.environ.get("MEGATRON_LM_PATH", "/home/matteo/megatron/Megatron-LM")

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def metadata(self) -> dict[str, Any]:
        return {
            "framework_version": get_git_commit(self._megatron_path) or _pkg_version("megatron") or "megatron",
            "flash_attn_version": _pkg_version("flash_attn"),
            "repo_git_commit": get_git_commit(_REPO_ROOT),
            "active_kernels": {"attn_kernel": self.resolved_attention, "quantization": "none"},
            "python_executable": sys.executable,
        }

    def resolve_attention(self, requested: str, allow_fallback: bool, *, use_cache: bool = False, task: str = "training") -> str:
        if requested == "sdpa":
            return "unfused"
        if importlib.util.find_spec("flash_attn") is not None:
            return "flash"
        if allow_fallback:
            return "unfused"
        raise RuntimeError("Megatron-LM requested FlashAttention, but 'flash_attn' is unavailable.")

    def load_model(self, config: BenchmarkConfig, task: str) -> None:
        if self._megatron_path not in sys.path and Path(self._megatron_path).is_dir():
            sys.path.insert(0, self._megatron_path)
        import torch
        import torch.distributed as dist
        from transformers import AutoConfig
        from megatron.core import parallel_state
        from megatron.core.models.gpt import GPTModel
        from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
        from megatron.core.transformer.transformer_config import TransformerConfig

        self.unload()
        if not dist.is_initialized():
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            os.environ.setdefault("MASTER_PORT", "29541")
            dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo", rank=0, world_size=1)
        if not parallel_state.model_parallel_is_initialized():
            parallel_state.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)

        hf_cfg = AutoConfig.from_pretrained(config.model_id, trust_remote_code=True)
        dtype = resolve_torch_dtype(config.dtype)
        self.resolved_attention = self.resolve_attention(config.attention_requested, config.allow_attn_fallback, use_cache=config.use_cache, task=task)
        self._vocab_size = int(hf_cfg.vocab_size)
        self._device = config.device

        # Match precision strictly (bf16/fp16/fp32) with zero FP8/quantization
        tcfg = TransformerConfig(
            num_layers=int(hf_cfg.num_hidden_layers),
            hidden_size=int(hf_cfg.hidden_size),
            ffn_hidden_size=int(getattr(hf_cfg, "intermediate_size", int(hf_cfg.hidden_size) * 4)),
            num_attention_heads=int(hf_cfg.num_attention_heads),
            num_query_groups=int(getattr(hf_cfg, "num_key_value_heads", hf_cfg.num_attention_heads)),
            kv_channels=int(getattr(hf_cfg, "head_dim", int(hf_cfg.hidden_size) // int(hf_cfg.num_attention_heads))),
            normalization="RMSNorm",
            gated_linear_unit=True,
            activation_func=torch.nn.functional.silu,
            add_bias_linear=False,
            qk_layernorm=bool(getattr(hf_cfg, "model_type", "") == "qwen3"),
            bf16=(dtype == torch.bfloat16),
            fp16=(dtype == torch.float16),
            fp8=None,
            params_dtype=dtype,
            pipeline_dtype=dtype,
        )
        spec = get_gpt_layer_local_spec(qk_layernorm=tcfg.qk_layernorm)
        self.model = GPTModel(
            config=tcfg,
            transformer_layer_spec=spec,
            vocab_size=self._vocab_size,
            max_sequence_length=int(getattr(hf_cfg, "max_position_embeddings", 32768)),
            position_embedding_type="rope",
            rotary_base=int(getattr(hf_cfg, "rope_theta", 10000)),
            share_embeddings_and_output_weights=bool(getattr(hf_cfg, "tie_word_embeddings", False)),
        ).to(device=config.device, dtype=dtype)
        self._loaded_task = task

        if task == "training":
            self.model.train()
            fused = config.device.startswith("cuda") and torch.cuda.is_available()
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.learning_rate, fused=fused)
        else:
            self.model.eval()
            self.optimizer = None

    def unload(self) -> None:
        self.optimizer = None
        self.model = None
        self._loaded_task = None
        cuda_cleanup()

    def _causal_mask(self, seq_len: int, device: str):
        import torch
        return torch.triu(torch.ones((1, 1, seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1)

    def prefill(self, batch: MockBatch, use_cache: bool, *, config: Optional[BenchmarkConfig] = None, profiler: Any = None) -> tuple[Any, Any]:
        import torch
        bs, seq_len = batch.input_ids.shape
        pos = torch.arange(seq_len, device=batch.input_ids.device).unsqueeze(0).expand(bs, -1)
        mask = self._causal_mask(seq_len, str(batch.input_ids.device))
        with torch.inference_mode():
            with _phase_ctx(profiler, "prefill"):
                logits = self.model(input_ids=batch.input_ids, position_ids=pos, attention_mask=mask)
            next_tokens = logits[:, -1:, :].argmax(dim=-1)
        return next_tokens, {"full_ids": batch.input_ids}

    def decode_step(self, next_tokens: Any, state: Any, use_cache: bool, *, profiler: Any = None) -> tuple[Any, Any]:
        import torch
        full_ids = torch.cat([state["full_ids"], next_tokens], dim=1)
        state["full_ids"] = full_ids
        bs, seq_len = full_ids.shape
        pos = torch.arange(seq_len, device=full_ids.device).unsqueeze(0).expand(bs, -1)
        mask = self._causal_mask(seq_len, str(full_ids.device))
        with torch.inference_mode():
            with _phase_ctx(profiler, "decode"):
                logits = self.model(input_ids=full_ids, position_ids=pos, attention_mask=mask)
            new_tokens = logits[:, -1:, :].argmax(dim=-1)
        return new_tokens, state

    def train_step(self, batch: MockBatch, *, profiler: Any = None) -> None:
        import torch
        self.optimizer.zero_grad(set_to_none=True)
        bs, seq_len = batch.input_ids.shape
        pos = torch.arange(seq_len, device=batch.input_ids.device).unsqueeze(0).expand(bs, -1)
        mask = self._causal_mask(seq_len, str(batch.input_ids.device))
        with _phase_ctx(profiler, "forward"):
            losses = self.model(input_ids=batch.input_ids, position_ids=pos, attention_mask=mask, labels=batch.labels)
            loss = losses.mean()
        with _phase_ctx(profiler, "backward"):
            loss.backward()
        with _phase_ctx(profiler, "optimizer"):
            self.optimizer.step()


# =============================================================================
# Multi-Venv / Subprocess & DDP Isolation Layer
# =============================================================================


class FrameworkExecutor:
    """
    Executes framework actions in-process, in an isolated subprocess (multi-venv),
    or across multiple GPUs via `torch.distributed.run` (`nproc > 1`).
    """

    def __init__(
        self,
        python_map: dict[str, str],
        isolate: bool = True,
        nproc: int = 1,
        script_path: Optional[Path] = None,
    ) -> None:
        self.python_map = python_map
        self.isolate = isolate
        self.nproc = max(int(nproc), 1)
        self.script_path = Path(script_path or __file__).resolve()

    def _python_for(self, framework: str) -> Optional[str]:
        return self.python_map.get(framework)

    def invoke(self, action: str, framework: str, payload: dict[str, Any]) -> Any:
        py_exe = self._python_for(framework)
        if self.nproc > 1:
            exe = py_exe or sys.executable
            with tempfile.TemporaryDirectory(prefix="mf_bench_ddp_") as tmp:
                in_file = Path(tmp) / "req.json"
                out_file = Path(tmp) / "resp.json"
                in_file.write_text(
                    json.dumps({"action": action, "framework": framework, "payload": payload}),
                    encoding="utf-8",
                )
                cmd = [
                    exe,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    f"--nproc_per_node={self.nproc}",
                    str(self.script_path),
                    "--worker",
                    "--worker-input",
                    str(in_file),
                    "--worker-output",
                    str(out_file),
                ]
                proc = subprocess.run(cmd, text=True, capture_output=True)
                if out_file.is_file():
                    resp = json.loads(out_file.read_text(encoding="utf-8"))
                    if not resp.get("ok"):
                        raise RuntimeError(f"[{framework}:{action}] {resp.get('error')}")
                    return resp["data"]
                raise RuntimeError(
                    f"DDP worker failed for '{framework}' (nproc={self.nproc}, exit={proc.returncode}).\n"
                    f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-2500:]}"
                )

        if py_exe is not None or self.isolate:
            exe = py_exe or sys.executable
            req = json.dumps({"action": action, "framework": framework, "payload": payload})
            proc = subprocess.run(
                [exe, str(self.script_path), "--worker"],
                input=req,
                text=True,
                capture_output=True,
            )
            for line in reversed(proc.stdout.splitlines()):
                if line.startswith(_RESULT_SENTINEL):
                    resp = json.loads(line[len(_RESULT_SENTINEL) :])
                    if not resp.get("ok"):
                        raise RuntimeError(f"[{framework}:{action}] {resp.get('error')}")
                    return resp["data"]
            raise RuntimeError(
                f"Worker failed for '{framework}' ({exe}, exit={proc.returncode}).\n"
                f"STDOUT:\n{proc.stdout[-1000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
            )
        return _execute_worker_action(action, framework, payload)


def _init_worker_distributed(cfg: BenchmarkConfig) -> bool:
    world_env = int(os.environ.get("WORLD_SIZE", "1") or "1")
    if world_env <= 1:
        return False
    import torch
    import torch.distributed as dist

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        cfg.device = f"cuda:{local_rank}"
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if not dist.is_initialized():
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(minutes=30))
    cfg.world_size = dist.get_world_size()
    return True


def _destroy_worker_distributed(started: bool) -> None:
    if not started:
        return
    try:
        import torch.distributed as dist

        if dist.is_initialized():
            dist.destroy_process_group()
    except Exception:
        pass


def _execute_worker_action(action: str, framework_name: str, payload: dict[str, Any]) -> Any:
    if framework_name not in FRAMEWORK_REGISTRY:
        raise KeyError(
            f"Framework '{framework_name}' is not registered. "
            f"Available: {sorted(FRAMEWORK_REGISTRY)}."
        )
    cfg = BenchmarkConfig(**payload["config"])
    started_dist = _init_worker_distributed(cfg)
    fw = FRAMEWORK_REGISTRY[framework_name]()

    try:
        if action == "probe_max_batch_size":
            fw.load_model(cfg, task=payload["task"])
            return fw.probe_max_batch_size(payload["task"], payload["seq_len"], cfg)

        if action == "fits_batch_size":
            fw.load_model(cfg, task=payload["task"])
            return fw.fits_batch_size(payload["task"], payload["batch_size"], payload["seq_len"], cfg)

        if action == "shrink_batch_size":
            fw.load_model(cfg, task=payload["task"])
            cand = int(payload["candidate_bs"])
            seq_len = int(payload["seq_len"])
            if fw.fits_batch_size(payload["task"], cand, seq_len, cfg):
                return cand
            high = cand
            low = cand // 2
            while low >= 1 and not fw.fits_batch_size(payload["task"], low, seq_len, cfg):
                high = low
                low //= 2
            if low < 1:
                return 0
            for _ in range(2):
                if high - low <= 1:
                    break
                mid = (low + high) // 2
                if fw.fits_batch_size(payload["task"], mid, seq_len, cfg):
                    low = mid
                else:
                    high = mid
            return low

        if action == "bench_generation":
            records = []
            for scenario in payload["scenarios"]:
                sc_cfg = dataclasses.replace(
                    cfg,
                    attention_requested=scenario["attention"],
                    use_cache=scenario["use_cache"],
                )
                target_attn = fw.resolve_attention(
                    sc_cfg.attention_requested,
                    sc_cfg.allow_attn_fallback,
                    use_cache=sc_cfg.use_cache,
                    task="generation",
                )
                if fw._loaded_task != "generation" or target_attn != fw.resolved_attention:
                    fw.load_model(sc_cfg, task="generation")
                rec = fw.benchmark_generation(
                    sc_cfg,
                    batch_size=scenario["batch_size"],
                    variant=scenario["variant"],
                    run_id=payload["run_id"],
                )
                records.append(asdict(rec))
            return records

        if action == "bench_training":
            fw.load_model(cfg, task="training")
            records = []
            for seq_len in cfg.seq_lens:
                rec = fw.benchmark_training(
                    cfg,
                    batch_size=payload["batch_size"],
                    seq_len=seq_len,
                    run_id=payload["run_id"],
                )
                records.append(asdict(rec))
            return records

        raise ValueError(f"Unknown worker action: {action}")
    finally:
        fw.unload()
        _destroy_worker_distributed(started_dist)


def _worker_main(input_path: Optional[str] = None, output_path: Optional[str] = None) -> None:
    raw = Path(input_path).read_text(encoding="utf-8") if input_path else sys.stdin.read()
    rank = int(os.environ.get("RANK", "0") or "0")
    try:
        req = json.loads(raw)
        data = _execute_worker_action(req["action"], req["framework"], req["payload"])
        out = {"ok": True, "data": data}
    except Exception as exc:
        import traceback

        out = {"ok": False, "error": f"[rank {rank}] {type(exc).__name__}: {exc}\n{traceback.format_exc()}"}
    if rank == 0:
        encoded = json.dumps(out)
        if output_path:
            Path(output_path).write_text(encoded, encoding="utf-8")
        else:
            print(f"{_RESULT_SENTINEL}{encoded}", flush=True)


# =============================================================================
# Coordinator / Benchmark Suite
# =============================================================================


class BenchmarkSuite:
    """Orchestrates common batch-size probing, fair execution, and JSONL persistence."""

    def __init__(self, frameworks: list[str], executor: FrameworkExecutor, output_path: Path) -> None:
        self.frameworks = frameworks
        self.executor = executor
        self.output_path = output_path
        self.run_id = uuid.uuid4().hex[:10]

    def find_common_batch_size(self, task: str, seq_len: int, config: BenchmarkConfig) -> int:
        if config.batch_size_override is not None:
            return config.batch_size_override

        primary = self.frameworks[0]
        print(
            f"[probe] Probing primary framework '{primary}' "
            f"(task={task}, seq_len={seq_len}, nproc={self.executor.nproc})...",
            flush=True,
        )
        bs = int(
            self.executor.invoke(
                "probe_max_batch_size",
                primary,
                {"task": task, "seq_len": seq_len, "config": asdict(config)},
            )
        )
        print(f"[probe] '{primary}' max batch_size/rank = {bs}", flush=True)

        for adv in self.frameworks[1:]:
            if bs <= 0:
                break
            print(f"[probe] Checking adversarial framework '{adv}' starting from batch_size={bs}...", flush=True)
            bs = int(
                self.executor.invoke(
                    "shrink_batch_size",
                    adv,
                    {"task": task, "seq_len": seq_len, "candidate_bs": bs, "config": asdict(config)},
                )
            )
            print(f"[probe] Common batch_size/rank after '{adv}' = {bs}", flush=True)

        if bs < 1:
            raise RuntimeError(f"No common batch size >= 1 fits for task={task}, seq_len={seq_len}.")
        return bs

    def _append_records(self, records: list[dict[str, Any]]) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("a", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec) + "\n")

    def run_generation_suite(
        self,
        config: BenchmarkConfig,
        *,
        include_sdpa: bool = False,
        kv_modes: tuple[bool, ...] = (False, True),
        variants: tuple[str, ...] = ("single_seq", "batched"),
    ) -> list[dict[str, Any]]:
        # Single-sequence generation has no meaning in multi-GPU DDP mode
        eff_variants = tuple(v for v in variants if not (self.executor.nproc > 1 and v == "single_seq"))
        common_bs = 1
        if "batched" in eff_variants:
            probe_cfg = dataclasses.replace(config, use_cache=False)
            common_bs = self.find_common_batch_size("generation", config.prompt_len, probe_cfg)

        attn_modes = [config.attention_requested]
        if include_sdpa and "sdpa" not in attn_modes:
            attn_modes.append("sdpa")

        scenarios: list[dict[str, Any]] = []
        for attn in attn_modes:
            for use_cache in kv_modes:
                if "single_seq" in eff_variants:
                    scenarios.append(
                        {"attention": attn, "use_cache": use_cache, "batch_size": 1, "variant": "single_seq"}
                    )
                if "batched" in eff_variants and common_bs > 1:
                    scenarios.append(
                        {"attention": attn, "use_cache": use_cache, "batch_size": common_bs, "variant": "batched"}
                    )
                elif "batched" in eff_variants and "single_seq" not in eff_variants:
                    scenarios.append(
                        {"attention": attn, "use_cache": use_cache, "batch_size": common_bs, "variant": "batched"}
                    )

        all_records: list[dict[str, Any]] = []
        for fw in self.frameworks:
            print(
                f"[gen] Running {len(scenarios)} generation scenarios on '{fw}' "
                f"(common_bs={common_bs}, nproc={self.executor.nproc})...",
                flush=True,
            )
            recs = self.executor.invoke(
                "bench_generation",
                fw,
                {"config": asdict(config), "scenarios": scenarios, "run_id": self.run_id},
            )
            self._append_records(recs)
            all_records.extend(recs)
        return all_records

    def run_training_suite(self, config: BenchmarkConfig) -> list[dict[str, Any]]:
        max_seq = max(config.seq_lens)
        common_bs = self.find_common_batch_size("training", max_seq, config)

        all_records: list[dict[str, Any]] = []
        for fw in self.frameworks:
            print(
                f"[train] Running training sweep on '{fw}' "
                f"(bs/rank={common_bs}, nproc={self.executor.nproc}, seq_lens={config.seq_lens}, "
                f"packing={config.packing_requested})...",
                flush=True,
            )
            recs = self.executor.invoke(
                "bench_training",
                fw,
                {"config": asdict(config), "batch_size": common_bs, "run_id": self.run_id},
            )
            self._append_records(recs)
            all_records.extend(recs)
        return all_records


# =============================================================================
# JSONL Report Reader & Comparative Table Formatting
# =============================================================================


class ReportAnalyzer:
    """Extracts structured comparative and memory-growth tables from benchmark JSONL reports."""

    @staticmethod
    def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        with Path(path).open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    @staticmethod
    def _render_table(headers: list[str], rows: list[list[str]]) -> str:
        if not rows:
            return "(no matching records)"
        widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
        sep = "| " + " | ".join("-" * w for w in widths) + " |"
        head = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
        body = ["| " + " | ".join(r[i].ljust(widths[i]) for i, _ in enumerate(headers)) + " |" for r in rows]
        return "\n".join([head, sep, *body])

    @classmethod
    def format_comparison_table(
        cls,
        records: list[dict[str, Any]],
        baseline: Optional[str] = None,
    ) -> str:
        frameworks = list(dict.fromkeys(r["framework"] for r in records))
        if not frameworks:
            return "No records found."
        base_fw = baseline if baseline in frameworks else frameworks[0]
        others = [f for f in frameworks if f != base_fw]

        sections: list[str] = []

        env_rows: list[list[str]] = []
        seen_fw: set[str] = set()
        for r in records:
            fw = r["framework"]
            if fw in seen_fw:
                continue
            seen_fw.add(fw)
            hw = r.get("hardware", {})
            md = r.get("framework_metadata", {})
            env_rows.append(
                [
                    fw,
                    str(md.get("framework_version", "-")),
                    str(md.get("repo_git_commit", "-")),
                    f"{hw.get('gpu_name', '-')} x{hw.get('world_size', 1)}",
                    f"{hw.get('vram_total_mb', 0):.0f} MB",
                    str(hw.get("torch_version", "-")),
                    str(md.get("flash_attn_version", "-")),
                ]
            )
        sections.append(
            "### Environment & Versions\n"
            + cls._render_table(["Framework", "Version", "Commit", "GPU", "VRAM", "PyTorch", "FlashAttn"], env_rows)
        )

        gen_recs = [r for r in records if r["task"] == "generation"]
        if gen_recs:
            grouped: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
            for r in gen_recs:
                c = r["config"]
                key = (
                    c.get("model_id"),
                    c.get("world_size", 1),
                    r["variant"],
                    c.get("attention_requested"),
                    c.get("use_cache"),
                    c.get("oom_mode", "continuous"),
                )
                grouped.setdefault(key, {})[r["framework"]] = r

            headers = ["Model", "GPUs", "Variant", "BS", "Attn", "KV", "Pack"]
            for fw in [base_fw, *others]:
                headers.extend([f"{fw} TPS", f"{fw} PeakMB", f"{fw} MaxL"])
            for fw in others:
                headers.extend([f"TPS ({fw}/{base_fw})", f"Mem ({fw}/{base_fw})"])

            rows: list[list[str]] = []
            for (model_id, ws, variant, attn_req, kv, _mode), fw_map in grouped.items():
                ref = fw_map.get(base_fw) or next(iter(fw_map.values()))
                c_ref = ref["config"]
                bs_set = {x["config"].get("batch_size") for x in fw_map.values()}
                pack_set = {x["config"].get("packing_resolved") for x in fw_map.values()}

                bs_str = f"{c_ref.get('batch_size')}" + ("*" if len(bs_set) > 1 else "")
                attn_str = "/".join(dict.fromkeys(str(x["config"].get("attention_resolved", attn_req)) for x in fw_map.values()))
                pack_str = ("on" if c_ref.get("packing_resolved") else "off") + ("*" if len(pack_set) > 1 else "")

                row = [str(model_id), str(ws), variant, bs_str, attn_str, "on" if kv else "off", pack_str]
                for fw in [base_fw, *others]:
                    rec = fw_map.get(fw)
                    if not rec:
                        row.extend(["-", "-", "-"])
                    else:
                        m = rec["metrics"]
                        oom_tag = " (OOM)" if m.get("oom_reached") else ""
                        row.extend(
                            [
                                f"{m.get('tps_decode_mean', 0):.1f}",
                                f"{m.get('mem_peak_mb', 0):.0f}",
                                f"{m.get('final_seq_len', 0)}{oom_tag}",
                            ]
                        )
                for fw in others:
                    b_rec, o_rec = fw_map.get(base_fw), fw_map.get(fw)
                    if b_rec and o_rec and b_rec["metrics"].get("tps_decode_mean", 0) > 0:
                        spd = o_rec["metrics"]["tps_decode_mean"] / b_rec["metrics"]["tps_decode_mean"]
                        b_mem = max(b_rec["metrics"].get("mem_peak_mb", 0), 1e-6)
                        mem_pct = ((o_rec["metrics"]["mem_peak_mb"] - b_mem) / b_mem) * 100.0
                        row.extend([f"{spd:.2f}x", f"{mem_pct:+.1f}%"])
                    else:
                        row.extend(["-", "-"])
                rows.append(row)
            sections.append("### Generation Benchmark\n" + cls._render_table(headers, rows))

        tr_recs = [r for r in records if r["task"] == "training"]
        if tr_recs:
            grouped_tr: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
            for r in tr_recs:
                c = r["config"]
                key = (
                    c.get("model_id"),
                    c.get("world_size", 1),
                    c.get("seq_len"),
                    c.get("attention_requested"),
                    c.get("packing_requested"),
                )
                grouped_tr.setdefault(key, {})[r["framework"]] = r

            headers = ["Model", "GPUs", "SeqLen", "BS", "Attn", "Pack"]
            for fw in [base_fw, *others]:
                headers.extend([f"{fw} TPS", f"{fw} ms/step", f"{fw} PeakMB"])
            for fw in others:
                headers.extend([f"TPS ({fw}/{base_fw})", f"Mem ({fw}/{base_fw})"])

            rows = []
            for (model_id, ws, seq_len, attn_req, _), fw_map in sorted(
                grouped_tr.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][4])
            ):
                ref = fw_map.get(base_fw) or next(iter(fw_map.values()))
                c_ref = ref["config"]
                bs_set = {x["config"].get("batch_size") for x in fw_map.values()}
                pack_set = {x["config"].get("packing_resolved") for x in fw_map.values()}

                bs_str = f"{c_ref.get('batch_size')}" + ("*" if len(bs_set) > 1 else "")
                attn_str = "/".join(dict.fromkeys(str(x["config"].get("attention_resolved", attn_req)) for x in fw_map.values()))
                pack_str = ("on" if c_ref.get("packing_resolved") else "off") + ("*" if len(pack_set) > 1 else "")

                row = [str(model_id), str(ws), str(seq_len), bs_str, attn_str, pack_str]
                for fw in [base_fw, *others]:
                    rec = fw_map.get(fw)
                    if not rec:
                        row.extend(["-", "-", "-"])
                    elif rec["status"] != "ok":
                        row.extend([rec["status"].upper(), "-", f"{rec['metrics'].get('mem_peak_mb', 0):.0f}"])
                    else:
                        m = rec["metrics"]
                        row.extend(
                            [
                                f"{m.get('tps', 0):.1f}",
                                f"{m.get('step_time_ms', 0):.1f}",
                                f"{m.get('mem_peak_mb', 0):.0f}",
                            ]
                        )
                for fw in others:
                    b_rec, o_rec = fw_map.get(base_fw), fw_map.get(fw)
                    if b_rec and o_rec and b_rec["metrics"].get("tps", 0) > 0:
                        spd = o_rec["metrics"]["tps"] / b_rec["metrics"]["tps"]
                        b_mem = max(b_rec["metrics"].get("mem_peak_mb", 0), 1e-6)
                        mem_pct = ((o_rec["metrics"]["mem_peak_mb"] - b_mem) / b_mem) * 100.0
                        row.extend([f"{spd:.2f}x", f"{mem_pct:+.1f}%"])
                    else:
                        row.extend(["-", "-"])
                rows.append(row)
            sections.append("### Training Benchmark\n" + cls._render_table(headers, rows))

        return "\n\n".join(sections)

    @classmethod
    def format_memory_growth_table(cls, records: list[dict[str, Any]], max_points_per_run: int = 8) -> str:
        rows: list[list[str]] = []
        for r in records:
            traj = r.get("trajectory") or []
            if not traj:
                continue
            if len(traj) > max_points_per_run:
                idxs = sorted({round(i * (len(traj) - 1) / (max_points_per_run - 1)) for i in range(max_points_per_run)})
                traj = [traj[i] for i in idxs]
            c = r["config"]
            label = (
                f"{r['framework']} | {r['task']}:{r['variant']} "
                f"(gpus={c.get('world_size', 1)}, bs={c.get('batch_size')}, "
                f"attn={c.get('attention_resolved')}, kv={c.get('use_cache')})"
            )
            for pt in traj:
                rows.append(
                    [
                        label,
                        str(pt["seq_len"]),
                        f"{pt['tps']:.1f}",
                        f"{pt['mem_alloc_mb']:.0f}",
                        f"{pt['mem_peak_mb']:.0f}",
                    ]
                )
        return "### Memory & Throughput Growth vs. Sequence Length\n" + cls._render_table(
            ["Run", "SeqLen", "TPS", "Alloc MB", "Peak MB"], rows
        )


# =============================================================================
# CLI Entrypoint
# =============================================================================


def parse_venv_map(pairs: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"Invalid --venv '{item}'. Expected format: framework=/path/to/python")
        fw, py = item.split("=", 1)
        mapping[fw.strip()] = py.strip()
    return mapping


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Modular LLM Benchmarking Suite")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--worker-input", type=str, default=None, help=argparse.SUPPRESS)
    p.add_argument("--worker-output", type=str, default=None, help=argparse.SUPPRESS)

    # Compare-only mode
    p.add_argument("--compare", type=str, default=None, help="Print comparative tables from an existing JSONL file.")
    p.add_argument("--baseline", type=str, default=None, help="Baseline framework name for --compare ratios.")

    # Framework & environment selection
    p.add_argument("--mode", choices=["generation", "training", "all"], default="all")
    p.add_argument("--frameworks", nargs="+", default=["matformer", "huggingface"], help="Frameworks to benchmark (first = primary).")
    p.add_argument("--venv", action="append", default=[], help="Per-framework Python binary: name=/path/to/python")
    p.add_argument("--nproc", type=int, default=1, help="Number of GPUs / DDP processes per framework run.")
    p.add_argument("--no-isolate", action="store_true", help="Run in-process instead of isolated worker subprocesses.")
    p.add_argument("--output", type=str, default=None, help="Output JSONL report path (default: $MATFORMER_ASSETS/perf/benchmark_report.jsonl).")

    # Models & precision
    p.add_argument("--gen-model", type=str, default="Qwen/Qwen3-4B")
    p.add_argument("--train-model", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--random-init", action="store_true", help="Init from config without loading pretrained weights.")

    # Attention & packing
    p.add_argument("--attn", choices=["flash", "sdpa"], default="flash", help="Primary attention backend.")
    p.add_argument("--include-sdpa", action="store_true", help="Also run SDPA comparison in generation suite.")
    p.add_argument("--no-attn-fallback", action="store_true", help="Fail instead of falling back to SDPA.")
    p.add_argument("--packing", action=argparse.BooleanOptionalAction, default=True, help="Enable/disable sequence packing.")
    p.add_argument("--kernel-backend", choices=["auto", "torch"], default="auto", help="Non-attention kernel backend for Matformer ('torch' isolates from Liger/Flash-RoPE).")

    # Mock data & batch probing
    p.add_argument("--varlen-mock", action="store_true", help="Generate realistic variable-length mock sequences.")
    p.add_argument("--batch-size", type=int, default=None, help="Fixed batch size/rank (skips greedy common-BS probing).")
    p.add_argument("--max-batch-size", type=int, default=256)
    p.add_argument("--probe-fill", type=float, default=0.85, help="VRAM fill fraction for training batch-size probe.")
    p.add_argument("--gen-probe-fill", type=float, default=0.50, help="VRAM fill fraction for generation batch-size probe.")

    # Generation knobs
    p.add_argument("--oom-mode", choices=["continuous", "stepped"], default="continuous")
    p.add_argument("--max-tokens", type=int, default=32768, help="Safety ceiling for generation until OOM.")
    p.add_argument("--prompt-len", type=int, default=128)
    p.add_argument("--log-every", type=int, default=128, help="Continuous mode logging stride (tokens).")
    p.add_argument("--kv-modes", choices=["both", "no_kv", "kv"], default="both")
    p.add_argument("--gen-variants", choices=["both", "single", "batched"], default="both")

    # Training knobs
    p.add_argument("--seq-lens", nargs="+", type=int, default=[256, 512, 1024])
    p.add_argument("--warmup-steps", type=int, default=2)
    p.add_argument("--measure-steps", type=int, default=5)
    return p


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.worker:
        _worker_main(args.worker_input, args.worker_output)
        return

    if args.compare:
        recs = ReportAnalyzer.load_jsonl(args.compare)
        print(ReportAnalyzer.format_comparison_table(recs, baseline=args.baseline))
        print()
        print(ReportAnalyzer.format_memory_growth_table(recs))
        return

    venv_map = parse_venv_map(args.venv)
    executor = FrameworkExecutor(python_map=venv_map, isolate=not args.no_isolate, nproc=args.nproc)
    output_path = Path(args.output or default_perf_output("benchmark_report.jsonl"))
    suite = BenchmarkSuite(frameworks=args.frameworks, executor=executor, output_path=output_path)

    base_kwargs = dict(
        dtype=args.dtype,
        device=args.device,
        world_size=args.nproc,
        attention_requested=args.attn,
        allow_attn_fallback=not args.no_attn_fallback,
        packing_requested=args.packing,
        kernel_backend=args.kernel_backend,
        varlen_mock=args.varlen_mock,
        random_init=args.random_init,
        batch_size_override=args.batch_size,
        max_batch_size=args.max_batch_size,
        probe_fill=args.probe_fill,
        gen_probe_fill=args.gen_probe_fill,
    )

    kv_map = {"both": (False, True), "no_kv": (False,), "kv": (True,)}
    var_map = {"both": ("single_seq", "batched"), "single": ("single_seq",), "batched": ("batched",)}

    collected: list[dict[str, Any]] = []
    if args.mode in ("generation", "all"):
        gen_cfg = BenchmarkConfig(
            model_id=args.gen_model,
            task="generation",
            prompt_len=args.prompt_len,
            oom_mode=args.oom_mode,
            max_tokens=args.max_tokens,
            log_every=args.log_every,
            **base_kwargs,
        )
        collected.extend(
            suite.run_generation_suite(
                gen_cfg,
                include_sdpa=args.include_sdpa,
                kv_modes=kv_map[args.kv_modes],
                variants=var_map[args.gen_variants],
            )
        )

    if args.mode in ("training", "all"):
        train_cfg = BenchmarkConfig(
            model_id=args.train_model,
            task="training",
            seq_lens=args.seq_lens,
            warmup_steps=args.warmup_steps,
            measure_steps=args.measure_steps,
            **base_kwargs,
        )
        collected.extend(suite.run_training_suite(train_cfg))

    print(f"\nSaved {len(collected)} records to {output_path}\n")
    print(ReportAnalyzer.format_comparison_table(collected, baseline=args.baseline or args.frameworks[-1]))


if __name__ == "__main__":
    main()
