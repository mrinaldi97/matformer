# matformer/training/profiling.py
from __future__ import annotations

import contextlib
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import torch

from matformer.utils import env_variables
from matformer.utils.gpu import accelerator
from matformer.utils.key_templates import classify_component, match_key_patterns

_MS_PER_SEC = 1000.0
_BYTES_PER_MIB = float(1024 ** 2)

_OP_FAMILY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("attention", ("flash_fwd", "flash_bwd", "fmha", "sdpa", "scaled_dot_product", "efficient_attention", "flash_attn")),
    ("rope", ("rotary", "rope")),
    ("norm", ("rms_norm", "rmsnorm", "layer_norm", "layernorm", "liger_rms")),
    ("loss_softmax", ("cross_entropy", "nll_loss", "softmax", "log_softmax", "liger_cross_entropy")),
    ("optimizer", ("adam", "sgd", "muon", "rmsprop", "foreach", "multi_tensor", "clip_grad")),
    ("comm", ("nccl", "allreduce", "allgather", "reduce_scatter", "broadcast", "c10d")),
    ("embedding", ("embedding",)),
    ("gemm", ("gemm", "mm", "addmm", "bmm", "cublas", "cutlass", "linear", "matmul", "ampere_bf16", "sm80_xmma")),
    ("pad_index_copy", ("index", "scatter", "gather", "cat", "copy_", "nonzero", "cumsum", "pad",
                        "slice", "arange", "masked_fill", "repeat_interleave", "contiguous", "clone", "argsort", "sort")),
    ("activation", ("silu", "gelu", "swiglu", "geglu", "relu", "sigmoid", "tanh", "liger_swiglu", "liger_geglu", "mul", "add", "div")),
)


def classify_op_family(name: str) -> str:
    low = str(name or "").lower()
    for fam, toks in _OP_FAMILY_RULES:
        if any(t in low for t in toks):
            return fam
    return "other"


@dataclass
class _Component:
    calls: int = 0
    seconds: float = 0.0
    self_seconds: float = 0.0
    max_seconds: float = 0.0
    allocated_delta: float = 0.0
    allocated_max: float = 0.0
    reserved_delta: float = 0.0


@dataclass
class _EventSpan:
    name: str
    comp: str
    parent_idx: int | None
    start_ev: Any
    end_ev: Any
    wall_seconds: float
    alloc_delta: int
    res_delta: int
    is_phase: bool = False
    peak_bytes: int = 0


def _unique_tensor_bytes(tensors) -> int:
    seen: set[int] = set()
    total = 0
    for t in tensors:
        if torch.is_tensor(t) and t.is_cuda:
            ptr = t.data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                total += t.numel() * t.element_size()
    return total


def _iter_tensors(obj):
    if torch.is_tensor(obj):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_tensors(v)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            yield from _iter_tensors(v)
    else:
        for attr in ("key_cache", "value_cache", "layers", "keys", "values"):
            val = getattr(obj, attr, None)
            if val is not None:
                yield from _iter_tensors(val)


def memory_breakdown(model=None, *, optimizer=None, cache=None, device=None) -> dict[str, float]:
    """Non-invasive GPU memory breakdown (weights, buffers, grads, optimizer, KV cache, activations)."""
    acc = accelerator.for_device(device)
    stats = acc.memory_stats(device) if acc.is_accelerator and acc.is_available() else {}
    weights = buffers = grads = opt_bytes = kv_bytes = 0
    if model is not None:
        params = list(model.parameters())
        weights = _unique_tensor_bytes(params)
        buffers = _unique_tensor_bytes(model.buffers())
        grads = _unique_tensor_bytes(p.grad for p in params if p.grad is not None)
        if cache is None:
            cache = getattr(model, "cache", None)
    if optimizer is not None:
        opts = optimizer if isinstance(optimizer, (list, tuple)) else [optimizer]
        opt_tensors = [t for o in opts for st in getattr(o, "state", {}).values() for t in _iter_tensors(st)]
        opt_bytes = _unique_tensor_bytes(opt_tensors)
    if cache is not None:
        kv_obj = getattr(cache, "storage", {}).get("paged_kv") if hasattr(cache, "storage") else cache
        if kv_obj is not None and hasattr(kv_obj, "bytes"):
            kv_bytes = int(kv_obj.bytes)
        elif kv_obj is not None:
            kv_bytes = _unique_tensor_bytes(_iter_tensors(kv_obj))
    alloc = stats.get("allocated", 0)
    res = stats.get("reserved", 0)
    peak = stats.get("peak", 0)
    peak_res = acc.max_memory_reserved(device) if stats else 0
    static_sum = weights + buffers + grads + opt_bytes + kv_bytes
    return {
        "weights_mib": round(weights / _BYTES_PER_MIB, 2),
        "buffers_mib": round(buffers / _BYTES_PER_MIB, 2),
        "grads_mib": round(grads / _BYTES_PER_MIB, 2),
        "optimizer_state_mib": round(opt_bytes / _BYTES_PER_MIB, 2),
        "kv_cache_mib": round(kv_bytes / _BYTES_PER_MIB, 2),
        "allocated_mib": round(alloc / _BYTES_PER_MIB, 2),
        "reserved_mib": round(res / _BYTES_PER_MIB, 2),
        "peak_allocated_mib": round(peak / _BYTES_PER_MIB, 2),
        "peak_reserved_mib": round(peak_res / _BYTES_PER_MIB, 2),
        "activations_peak_est_mib": round(max(0, peak - static_sum) / _BYTES_PER_MIB, 2),
    }


class ComponentProfiler:
    """Non-invasive GPU/CPU profiler attaching to any nn.Module via forward hooks,
    optional named phases, memory breakdown, and optional torch.profiler op-family capture.

    Uses deferred CUDA event timing (synchronizing only on flush/stop) to avoid GPU stalls.
    """

    def __init__(self, model, include=None, exclude=None, memory: bool = True,
                 per_module: bool = False, logger=None, step: int | None = None,
                 torch_profiler: bool = False, trace_path: str | None = None,
                 device=None):
        self.model, self.include, self.exclude = model, list(include or []), list(exclude or [])
        self.memory, self.per_module, self.logger, self.step = bool(memory), bool(per_module), logger, step
        self.torch_profiler_enabled = bool(torch_profiler)
        self.trace_path = trace_path
        self.device = device
        self._acc = accelerator.for_device(device)
        self.cuda = self._acc.is_accelerator and self._acc.is_available()
        self._use_cuda_events = self.cuda and self._acc.device_type == "cuda"
        self.components: dict[str, _Component] = defaultdict(_Component)
        self.phases: dict[str, _Component] = defaultdict(_Component)
        self.phase_peaks: dict[str, float] = {}
        self.op_families: dict[str, dict[str, float]] = {}
        self._top_ops_rows: list[dict[str, Any]] = []
        self.started = self.total_seconds = 0.0
        self.memory_start, self.memory_end = {}, {}
        self._handles: list = []
        self._module_of: dict[str, Any] = {}
        self._active_stack: list[tuple[str, str, int, Any, float, int, int]] = []
        self._spans: list[_EventSpan] = []
        self._running = False
        self._tprof = None

    def modules(self):
        named = {n: m for n, m in self.model.named_modules() if n and classify_component(n, m)[1] != "other"}
        keys = match_key_patterns(named, self.include, case_sensitive=True) if self.include else list(named)
        excluded = set(match_key_patterns(keys, self.exclude, case_sensitive=True)) if self.exclude else set()
        for n in keys:
            if n not in excluded:
                yield n, named[n]

    def _cuda_mem(self) -> dict:
        return self._acc.memory_stats(self.device)

    def _record_event(self):
        if not self._use_cuda_events:
            return None
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        return ev

    def _before(self, name: str):
        comp = classify_component(name, self._module_of.get(name))[1]
        parent_idx = self._active_stack[-1][2] if self._active_stack else None
        ev = self._record_event()
        wall = time.perf_counter()
        alloc = self._acc.memory_allocated(self.device) if (self.cuda and self.memory) else 0
        res = self._acc.memory_reserved(self.device) if (self.cuda and self.memory) else 0
        span_idx = len(self._spans)
        self._spans.append(_EventSpan(name, comp, parent_idx, ev, None, 0.0, 0, 0))
        self._active_stack.append((name, comp, span_idx, ev, wall, alloc, res))

    def _after(self, name: str):
        if not self._active_stack:
            return
        top_name, _comp, span_idx, _start_ev, wall_start, alloc, res = self._active_stack.pop()
        if top_name != name:
            # Recover gracefully if an exception unwound an inner call
            while self._active_stack and top_name != name:
                top_name, _comp, span_idx, _start_ev, wall_start, alloc, res = self._active_stack.pop()
            if top_name != name:
                return
        span = self._spans[span_idx]
        span.end_ev = self._record_event()
        span.wall_seconds = max(time.perf_counter() - wall_start, 0.0)
        if self.cuda and self.memory:
            span.alloc_delta = self._acc.memory_allocated(self.device) - alloc
            span.res_delta = self._acc.memory_reserved(self.device) - res
        if not self._active_stack and len(self._spans) >= env_variables.PROFILER_EVENT_FLUSH:
            self.flush()

    @contextlib.contextmanager
    def phase(self, name: str):
        """Time a coarse phase (forward, backward, optimizer, kv_cache, data) with zero model edits."""
        ev_start = self._record_event()
        wall_start = time.perf_counter()
        alloc = self._acc.memory_allocated(self.device) if (self.cuda and self.memory) else 0
        res = self._acc.memory_reserved(self.device) if (self.cuda and self.memory) else 0
        try:
            yield
        finally:
            ev_end = self._record_event()
            wall = max(time.perf_counter() - wall_start, 0.0)
            da = (self._acc.memory_allocated(self.device) - alloc) if (self.cuda and self.memory) else 0
            dr = (self._acc.memory_reserved(self.device) - res) if (self.cuda and self.memory) else 0
            peak = self._acc.max_memory_allocated(self.device) if (self.cuda and self.memory) else 0
            self._spans.append(_EventSpan(name, name, None, ev_start, ev_end, wall, da, dr, is_phase=True, peak_bytes=peak))

    def flush(self) -> None:
        """Synchronize once and fold all buffered CUDA event spans into component/phase aggregates."""
        if not self._spans:
            return
        if self._use_cuda_events:
            self._acc.synchronize(self.device)
        durations: list[float] = []
        child_sums: dict[int, float] = defaultdict(float)
        for idx, sp in enumerate(self._spans):
            if sp.start_ev is not None and sp.end_ev is not None:
                try:
                    sec = max(float(sp.start_ev.elapsed_time(sp.end_ev)) / _MS_PER_SEC, 0.0)
                except Exception:
                    sec = sp.wall_seconds
            else:
                sec = sp.wall_seconds
            durations.append(sec)
            if sp.parent_idx is not None:
                child_sums[sp.parent_idx] += sec

        for idx, sp in enumerate(self._spans):
            sec = durations[idx]
            if sp.is_phase:
                rec = self.phases[sp.name]
                rec.calls += 1
                rec.seconds += sec
                rec.self_seconds += sec
                rec.max_seconds = max(rec.max_seconds, sec)
                if self.cuda and self.memory:
                    rec.allocated_delta += sp.alloc_delta
                    rec.allocated_max = max(rec.allocated_max, sp.alloc_delta)
                    rec.reserved_delta += sp.res_delta
                    self.phase_peaks[sp.name] = max(self.phase_peaks.get(sp.name, 0.0), sp.peak_bytes / _BYTES_PER_MIB)
                continue
            self_sec = max(0.0, sec - child_sums.get(idx, 0.0))
            targets = (
                (self.components[sp.comp], self.components[f"{sp.comp}/{sp.name}"])
                if self.per_module
                else (self.components[sp.comp],)
            )
            for rec in targets:
                rec.calls += 1
                rec.seconds += sec
                rec.self_seconds += self_sec
                rec.max_seconds = max(rec.max_seconds, sec)
            if self.cuda and self.memory:
                targets[0].allocated_delta += sp.alloc_delta
                targets[0].allocated_max = max(targets[0].allocated_max, sp.alloc_delta)
                targets[0].reserved_delta += sp.res_delta
        self._spans.clear()

    def _collect_torch_profiler(self) -> None:
        if self._tprof is None:
            return
        if self.trace_path:
            self._tprof.export_chrome_trace(str(self.trace_path))
        avgs = self._tprof.key_averages()
        fams: dict[str, dict[str, float]] = defaultdict(lambda: {"cuda_ms": 0.0, "cpu_ms": 0.0, "calls": 0})
        rows = []
        total_cuda = 0.0
        for ev in avgs:
            # Skip raw CUDA kernel rows when ATen CPU-dispatched ops already carry self_device_time_total,
            # avoiding 2x double-counting of cuBLAS/Triton kernels alongside their parent ATen ops.
            if self.cuda and getattr(ev, "device_type", None) == torch.autograd.DeviceType.CUDA:
                continue
            cuda_us = float(getattr(ev, "self_device_time_total", None) or getattr(ev, "self_cuda_time_total", 0.0) or 0.0)
            cpu_us = float(getattr(ev, "self_cpu_time_total", 0.0) or 0.0)
            calls = int(getattr(ev, "count", 0) or 0)
            cuda_ms, cpu_ms = cuda_us / 1000.0, cpu_us / 1000.0
            total_cuda += cuda_ms
            fam = classify_op_family(ev.key)
            fams[fam]["cuda_ms"] += cuda_ms
            fams[fam]["cpu_ms"] += cpu_ms
            fams[fam]["calls"] += calls
            if cuda_ms > 0.0 or cpu_ms > 0.0:
                rows.append({"op": ev.key, "family": fam, "calls": calls,
                             "cuda_ms": round(cuda_ms, 3), "cpu_ms": round(cpu_ms, 3)})
        denom = max(total_cuda, 1e-9)
        self.op_families = {
            k: {
                "cuda_ms": round(v["cuda_ms"], 3),
                "cpu_ms": round(v["cpu_ms"], 3),
                "calls": int(v["calls"]),
                "pct_cuda": round(100.0 * v["cuda_ms"] / denom, 2),
            }
            for k, v in sorted(fams.items(), key=lambda kv: kv[1]["cuda_ms"], reverse=True)
        }
        rows.sort(key=lambda r: (r["cuda_ms"], r["cpu_ms"]), reverse=True)
        self._top_ops_rows = rows

    def top_ops(self, limit: int = 15) -> list[dict[str, Any]]:
        return self._top_ops_rows[:max(int(limit), 0)]

    def memory_breakdown(self, *, optimizer=None, cache=None) -> dict[str, float]:
        return memory_breakdown(self.model, optimizer=optimizer, cache=cache, device=self.device)

    def start(self):
        if self._running:
            return self
        if self._use_cuda_events:
            self._acc.synchronize(self.device)
        self.started = time.perf_counter()
        if self.cuda and self.memory:
            self.memory_start = self._cuda_mem()
        for name, mod in self.modules():
            self._module_of[name] = mod
            self._handles.append(mod.register_forward_pre_hook(lambda _m, _i, _n=name: self._before(_n)))
            self._handles.append(mod.register_forward_hook(lambda _m, _i, _o, _n=name: self._after(_n)))
        if self.torch_profiler_enabled:
            acts = [torch.profiler.ProfilerActivity.CPU]
            if self.cuda:
                acts.append(torch.profiler.ProfilerActivity.CUDA)
            self._tprof = torch.profiler.profile(activities=acts, profile_memory=self.memory, record_shapes=False)
            self._tprof.__enter__()
        self._running = True
        return self

    def stop(self):
        for h in self._handles:
            h.remove()
        self._handles = []
        self._active_stack.clear()
        self.flush()
        if self._running:
            self.total_seconds += time.perf_counter() - self.started
        if self.cuda and self.memory:
            self.memory_end = self._cuda_mem()
        if self._tprof is not None:
            self._tprof.__exit__(None, None, None)
            self._collect_torch_profiler()
            self._tprof = None
        self._running = False
        return self

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.stop()
        if self.logger is not None:
            self.log(self.logger, step=self.step)

    def report(self) -> dict:
        self.flush()
        total = max(self.total_seconds, env_variables.PROFILER_MIN_SECONDS)
        out: dict[str, Any] = {"profile/total_seconds": self.total_seconds}
        if self.memory_start and self.memory_end:
            for k in ("allocated", "reserved", "peak"):
                out[f"profile/gpu_{k}_start_mib"] = self.memory_start[k] / _BYTES_PER_MIB
                out[f"profile/gpu_{k}_end_mib"] = self.memory_end[k] / _BYTES_PER_MIB
            out["profile/gpu_peak_growth_mib"] = max(0.0, (self.memory_end["peak"] - self.memory_start["peak"]) / _BYTES_PER_MIB)
        for comp, rec in self.components.items():
            p, calls = f"profile/{comp.replace('/', '.')}/", max(rec.calls, 1)
            out.update({
                f"{p}calls": rec.calls,
                f"{p}seconds": rec.seconds,
                f"{p}self_seconds": rec.self_seconds,
                f"{p}fraction": rec.seconds / total,
                f"{p}self_fraction": rec.self_seconds / total,
                f"{p}mean_ms": _MS_PER_SEC * rec.seconds / calls,
                f"{p}self_mean_ms": _MS_PER_SEC * rec.self_seconds / calls,
                f"{p}max_ms": _MS_PER_SEC * rec.max_seconds,
            })
            if self.cuda and self.memory:
                out.update({
                    f"{p}cuda_allocated_delta_mib": rec.allocated_delta / _BYTES_PER_MIB,
                    f"{p}cuda_allocated_max_mib": rec.allocated_max / _BYTES_PER_MIB,
                    f"{p}cuda_reserved_delta_mib": rec.reserved_delta / _BYTES_PER_MIB,
                })
        for phase, rec in self.phases.items():
            p, calls = f"profile/phase.{phase}/", max(rec.calls, 1)
            out.update({
                f"{p}calls": rec.calls,
                f"{p}seconds": rec.seconds,
                f"{p}fraction": rec.seconds / total,
                f"{p}mean_ms": _MS_PER_SEC * rec.seconds / calls,
                f"{p}max_ms": _MS_PER_SEC * rec.max_seconds,
            })
            if self.cuda and self.memory:
                out[f"{p}cuda_allocated_delta_mib"] = rec.allocated_delta / _BYTES_PER_MIB
                out[f"{p}cuda_peak_mib"] = self.phase_peaks.get(phase, 0.0)
        for fam, vals in self.op_families.items():
            out[f"profile/op_family.{fam}/cuda_ms"] = vals["cuda_ms"]
            out[f"profile/op_family.{fam}/cpu_ms"] = vals["cpu_ms"]
            out[f"profile/op_family.{fam}/pct_cuda"] = vals["pct_cuda"]
        return out

    def format_summary(self) -> str:
        self.flush()
        total = max(self.total_seconds, env_variables.PROFILER_MIN_SECONDS)
        lines = [f"Total profiled wall time: {self.total_seconds * _MS_PER_SEC:.1f} ms"]
        if self.phases:
            lines.append("\nPhases:")
            for name, rec in sorted(self.phases.items(), key=lambda kv: kv[1].seconds, reverse=True):
                lines.append(
                    f"  {name:<16} {rec.seconds * _MS_PER_SEC:8.2f} ms ({100.0 * rec.seconds / total:5.1f}%) "
                    f"calls={rec.calls} peak={self.phase_peaks.get(name, 0.0):.0f} MiB"
                )
        if self.components:
            lines.append("\nComponents (self_ms avoids nested double-counting):")
            top = [(k, v) for k, v in self.components.items() if "/" not in k]
            for name, rec in sorted(top, key=lambda kv: kv[1].self_seconds, reverse=True):
                lines.append(
                    f"  {name:<18} self={rec.self_seconds * _MS_PER_SEC:8.2f} ms "
                    f"incl={rec.seconds * _MS_PER_SEC:8.2f} ms calls={rec.calls}"
                )
        if self.op_families:
            lines.append("\nCUDA Op Families (torch.profiler):")
            for fam, vals in self.op_families.items():
                lines.append(
                    f"  {fam:<16} cuda={vals['cuda_ms']:8.2f} ms ({vals['pct_cuda']:5.1f}%) "
                    f"cpu={vals['cpu_ms']:8.2f} ms calls={vals['calls']}"
                )
        return "\n".join(lines)

    def log(self, logger=None, *, step: int | None = None, task_name: str = "profile") -> dict:
        target, metrics = logger or self.logger, self.report()
        if target is None:
            return metrics
        if hasattr(target, "log"):
            for k, v in metrics.items():
                target.log(k, v, step=step)
            if hasattr(target, "flush"):
                target.flush()
        elif hasattr(target, "log_summary"):
            target.log_summary(task_name, metrics, step=step)
        return metrics
