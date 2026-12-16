# matformer/training/profiling.py
from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass

import torch

from matformer.utils import env_variables
from matformer.utils.key_templates import classify_component, match_key_patterns

_MS_PER_SEC = 1000.0
_BYTES_PER_MIB = float(1024 ** 2)


@dataclass
class _Component:
    calls: int = 0
    seconds: float = 0.0
    max_seconds: float = 0.0
    allocated_delta: float = 0.0
    allocated_max: float = 0.0
    reserved_delta: float = 0.0


class ComponentProfiler:
    def __init__(self, model, include=None, exclude=None, memory: bool = True,
                 per_module: bool = False, logger=None, step: int | None = None):
        self.model, self.include, self.exclude = model, list(include or []), list(exclude or [])
        self.memory, self.per_module, self.logger, self.step = bool(memory), bool(per_module), logger, step
        self.cuda = torch.cuda.is_available()
        self.components: dict[str, _Component] = defaultdict(_Component)
        self.started = self.total_seconds = 0.0
        self.memory_start, self.memory_end = {}, {}
        self._handles, self._calls, self._module_of, self._running = [], defaultdict(list), {}, False

    def modules(self):
        named = {n: m for n, m in self.model.named_modules() if n and classify_component(n, m)[1] != "other"}
        keys = match_key_patterns(named, self.include, case_sensitive=True) if self.include else list(named)
        excluded = set(match_key_patterns(keys, self.exclude, case_sensitive=True)) if self.exclude else set()
        for n in keys:
            if n not in excluded:
                yield n, named[n]

    @staticmethod
    def _cuda_mem() -> dict:
        return {"allocated": torch.cuda.memory_allocated(), "reserved": torch.cuda.memory_reserved(), "peak": torch.cuda.max_memory_allocated()}

    def _before(self, name):
        event = torch.cuda.Event(enable_timing=True) if self.cuda else None
        if event is not None:
            event.record()
        alloc = torch.cuda.memory_allocated() if (self.cuda and self.memory) else 0
        res = torch.cuda.memory_reserved() if (self.cuda and self.memory) else 0
        self._calls[name].append((time.perf_counter(), event, alloc, res))

    def _after(self, name):
        if not (stack := self._calls.get(name)):
            return
        start, event, alloc, res = stack.pop()
        if event is not None:
            after = torch.cuda.Event(enable_timing=True)
            after.record()
            after.synchronize()
            seconds = max(event.elapsed_time(after) / _MS_PER_SEC, 0.0)
        else:
            seconds = time.perf_counter() - start
        comp = classify_component(name, self._module_of.get(name))[1]
        targets = (self.components[comp], self.components[f"{comp}/{name}"]) if self.per_module else (self.components[comp],)
        for rec in targets:
            rec.calls += 1
            rec.seconds += seconds
            rec.max_seconds = max(rec.max_seconds, seconds)
        if self.cuda and self.memory:
            da = torch.cuda.memory_allocated() - alloc
            targets[0].allocated_delta += da
            targets[0].allocated_max = max(targets[0].allocated_max, da)
            targets[0].reserved_delta += torch.cuda.memory_reserved() - res

    def start(self):
        if self._running:
            return self
        self.started = time.perf_counter()
        if self.cuda and self.memory:
            self.memory_start = self._cuda_mem()
        for name, mod in self.modules():
            self._module_of[name] = mod
            self._handles.append(mod.register_forward_pre_hook(lambda _m, _i, _n=name: self._before(_n)))
            self._handles.append(mod.register_forward_hook(lambda _m, _i, _o, _n=name: self._after(_n)))
        self._running = True
        return self

    def stop(self):
        for h in self._handles:
            h.remove()
        self._handles = []
        if self._running:
            self.total_seconds += time.perf_counter() - self.started
        if self.cuda and self.memory:
            self.memory_end = self._cuda_mem()
        self._running = False
        return self

    def __enter__(self): return self.start()

    def __exit__(self, *_):
        self.stop()
        if self.logger is not None:
            self.log(self.logger, step=self.step)

    def report(self) -> dict:
        total = max(self.total_seconds, env_variables.PROFILER_MIN_SECONDS)
        out = {"profile/total_seconds": self.total_seconds}
        if self.memory_start and self.memory_end:
            for k in ("allocated", "reserved", "peak"):
                out[f"profile/gpu_{k}_start_mib"] = self.memory_start[k] / _BYTES_PER_MIB
                out[f"profile/gpu_{k}_end_mib"] = self.memory_end[k] / _BYTES_PER_MIB
            out["profile/gpu_peak_growth_mib"] = max(0.0, (self.memory_end["peak"] - self.memory_start["peak"]) / _BYTES_PER_MIB)
        for comp, rec in self.components.items():
            p, calls = f"profile/{comp.replace('/', '.')}/", max(rec.calls, 1)
            out.update({f"{p}calls": rec.calls, f"{p}seconds": rec.seconds, f"{p}fraction": rec.seconds / total,
                        f"{p}mean_ms": _MS_PER_SEC * rec.seconds / calls, f"{p}max_ms": _MS_PER_SEC * rec.max_seconds})
            if self.cuda and self.memory:
                out.update({f"{p}cuda_allocated_delta_mib": rec.allocated_delta / _BYTES_PER_MIB,
                            f"{p}cuda_allocated_max_mib": rec.allocated_max / _BYTES_PER_MIB,
                            f"{p}cuda_reserved_delta_mib": rec.reserved_delta / _BYTES_PER_MIB})
        return out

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
