# matformer/utils/gpu.py
"""Accelerator-agnostic backend abstraction (CUDA, MPS, XPU, CPU, custom PyTorch accelerators).

Zero eager torch import: safe to import from torch-free CLI/client modules.
All backend operations fail gracefully on unsupported or custom accelerators while
preserving full NVIDIA/CUDA parity.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import os
import subprocess
import sys
import time
from typing import Any


_GPU_DIST_BACKENDS = frozenset({"nccl", "xccl", "hccl", "cncl"})


def _torch(*, loaded_only: bool = False):
    if loaded_only:
        return sys.modules.get("torch")
    import torch
    return torch


def _device_type_of(device: Any) -> str:
    if device is None:
        return ""
    dtype = getattr(device, "type", None)
    if isinstance(dtype, str) and dtype:
        return dtype.lower()
    text = str(device).strip().lower()
    return text.split(":", 1)[0] if text else ""


class _Timer:
    """Device-aware timer falling back cleanly to wall-clock perf_counter."""

    def __init__(self, event_factory=None) -> None:
        self._event_factory = event_factory
        self._start_event = None
        self._start_wall = 0.0

    def start(self) -> "_Timer":
        self._start_wall = time.perf_counter()
        if self._event_factory is not None:
            try:
                ev = self._event_factory()
                ev.record()
                self._start_event = ev
            except Exception:
                self._start_event = None
        return self

    def elapsed_seconds(self) -> float:
        if self._start_event is not None and self._event_factory is not None:
            try:
                end = self._event_factory()
                end.record()
                end.synchronize()
                return max(float(self._start_event.elapsed_time(end)) / 1000.0, 0.0)
            except Exception:
                pass
        return max(time.perf_counter() - self._start_wall, 0.0)


class AcceleratorBackend(ABC):
    device_type: str = "cpu"
    visible_devices_env: str | None = None
    distributed_backend: str = "gloo"

    @property
    def is_accelerator(self) -> bool:
        return self.device_type != "cpu"

    def is_device(self, device: Any) -> bool:
        return _device_type_of(device) == self.device_type

    @abstractmethod
    def is_available(self, *, loaded_only: bool = False) -> bool: ...

    def device_count(self) -> int:
        return 0

    def current_device(self) -> int:
        return 0

    def device(self, index: int | None = None):
        torch = _torch()
        return torch.device(self.device_type) if index is None or not self.is_accelerator else torch.device(self.device_type, int(index))

    def device_name(self, device: Any = None) -> str:
        return ""

    def total_memory(self, device: Any = None) -> int:
        return 0

    def memory_used(self, device: Any = None) -> int:
        return 0

    def memory_allocated(self, device: Any = None) -> int:
        return 0

    def memory_reserved(self, device: Any = None) -> int:
        return 0

    def max_memory_allocated(self, device: Any = None) -> int:
        return 0

    def max_memory_reserved(self, device: Any = None) -> int:
        return 0

    def reset_peak_memory_stats(self, device: Any = None) -> None:
        pass

    def empty_cache(self, *, loaded_only: bool = False) -> None:
        pass

    def synchronize(self, device: Any = None, *, loaded_only: bool = False) -> None:
        pass

    def get_rng_state(self, device: Any = None):
        return None

    def set_rng_state(self, state: Any, device: Any = None) -> None:
        pass

    def manual_seed(self, seed: int) -> None:
        pass

    def is_oom_error(self, exc: BaseException) -> bool:
        torch = _torch(loaded_only=True)
        oom_cls = getattr(torch, "OutOfMemoryError", None) if torch is not None else None
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
        msg = str(exc).lower()
        return any(w in msg for w in ("out of memory", "memory", "cublas", "nccl"))

    def create_timer(self) -> _Timer:
        return _Timer()

    def set_visible_devices(self, devices: Any, *, overwrite: bool = False) -> None:
        if not self.visible_devices_env or devices in (None, ""):
            return
        if not overwrite and os.environ.get(self.visible_devices_env):
            return
        val = devices if isinstance(devices, str) else ",".join(str(one) for one in devices)
        if val:
            os.environ[self.visible_devices_env] = val

    def configure_distributed_env(self) -> None:
        pass

    def collective_device(self, tensor_device: Any, fallback_device: Any = None, backend: str | None = None):
        torch = _torch()
        if backend in _GPU_DIST_BACKENDS and _device_type_of(tensor_device) != self.device_type and self.is_accelerator:
            if fallback_device is not None and self.is_device(fallback_device):
                return fallback_device
            return self.device(self.current_device())
        return tensor_device if isinstance(tensor_device, torch.device) else torch.device(tensor_device)

    def system_gpus(self) -> list[dict]:
        return []

    def memory_stats(self, device: Any = None, *, loaded_only: bool = False) -> dict:
        if not self.is_accelerator or not self.is_available(loaded_only=loaded_only):
            return {}
        return {
            "allocated": self.memory_allocated(device),
            "reserved": self.memory_reserved(device),
            "peak": self.max_memory_allocated(device),
        }

    def memory_stats_mib(self, device: Any = None, *, loaded_only: bool = False) -> dict:
        stats = self.memory_stats(device, loaded_only=loaded_only)
        if not stats:
            return {}
        return {k: round(v / 2**20) for k, v in stats.items()}


class CpuBackend(AcceleratorBackend):
    device_type = "cpu"
    visible_devices_env = None
    distributed_backend = "gloo"

    def is_available(self, *, loaded_only: bool = False) -> bool:
        return True


class TorchAcceleratorBackend(AcceleratorBackend):
    """Generic PyTorch accelerator backend supporting torch.accelerator and custom torch.<type> modules."""

    def __init__(self, device_type: str, *, visible_devices_env: str | None = None, distributed_backend: str = "gloo") -> None:
        self.device_type = str(device_type).strip().lower()
        if visible_devices_env is not None:
            self.visible_devices_env = visible_devices_env
        if distributed_backend:
            self.distributed_backend = distributed_backend

    def _mod(self, *, loaded_only: bool = False):
        torch = _torch(loaded_only=loaded_only)
        if torch is None:
            return None
        return getattr(torch, self.device_type, None)

    def _call(self, fn_name: str, *args, default=None, loaded_only: bool = False):
        mod = self._mod(loaded_only=loaded_only)
        fn = getattr(mod, fn_name, None) if mod is not None else None
        if not callable(fn):
            return default
        try:
            return fn(*args)
        except Exception:
            return default

    def _call_dev(self, fn_name: str, device: Any = None, *, default=0, loaded_only: bool = False):
        mod = self._mod(loaded_only=loaded_only)
        fn = getattr(mod, fn_name, None) if mod is not None else None
        if not callable(fn):
            return default
        try:
            return fn(device) if device is not None else fn()
        except TypeError:
            try:
                return fn()
            except Exception:
                return default
        except Exception:
            return default

    def is_available(self, *, loaded_only: bool = False) -> bool:
        torch = _torch(loaded_only=loaded_only)
        if torch is None:
            return False
        mod = getattr(torch, self.device_type, None)
        if mod is not None and callable(getattr(mod, "is_available", None)):
            try:
                return bool(mod.is_available())
            except Exception:
                return False
        acc_mod = getattr(torch, "accelerator", None)
        if acc_mod is not None and callable(getattr(acc_mod, "is_available", None)):
            try:
                if acc_mod.is_available() and acc_mod.current_accelerator().type == self.device_type:
                    return True
            except Exception:
                pass
        return False

    def device_count(self) -> int:
        if not self.is_available():
            return 0
        count = self._call("device_count", default=None)
        if count is not None:
            return int(count)
        torch = _torch()
        acc_mod = getattr(torch, "accelerator", None)
        if acc_mod is not None and callable(getattr(acc_mod, "device_count", None)):
            try:
                if acc_mod.current_accelerator().type == self.device_type:
                    return int(acc_mod.device_count())
            except Exception:
                pass
        return 1

    def current_device(self) -> int:
        if not self.is_available():
            return 0
        idx = self._call("current_device", default=None)
        if idx is not None:
            return int(idx)
        torch = _torch()
        acc_mod = getattr(torch, "accelerator", None)
        if acc_mod is not None and callable(getattr(acc_mod, "current_device_index", None)):
            try:
                if acc_mod.current_accelerator().type == self.device_type:
                    return int(acc_mod.current_device_index())
            except Exception:
                pass
        return 0

    def device_name(self, device: Any = None) -> str:
        if not self.is_available():
            return ""
        name = self._call_dev("get_device_name", device, default="")
        return str(name) if name else self.device_type

    def total_memory(self, device: Any = None) -> int:
        if not self.is_available():
            return 0
        props = self._call_dev("get_device_properties", device, default=None)
        return int(getattr(props, "total_memory", 0) or 0) if props is not None else 0

    def memory_allocated(self, device: Any = None) -> int:
        if not self.is_available():
            return 0
        return int(self._call_dev("memory_allocated", device, default=0) or 0)

    def memory_reserved(self, device: Any = None) -> int:
        if not self.is_available():
            return 0
        return int(self._call_dev("memory_reserved", device, default=0) or 0)

    def max_memory_allocated(self, device: Any = None) -> int:
        if not self.is_available():
            return 0
        return int(self._call_dev("max_memory_allocated", device, default=0) or 0)

    def max_memory_reserved(self, device: Any = None) -> int:
        if not self.is_available():
            return 0
        return int(self._call_dev("max_memory_reserved", device, default=0) or 0)

    def reset_peak_memory_stats(self, device: Any = None) -> None:
        if self.is_available():
            self._call_dev("reset_peak_memory_stats", device, default=None)

    def empty_cache(self, *, loaded_only: bool = False) -> None:
        if not self.is_available(loaded_only=loaded_only):
            return
        if self._call("empty_cache", default=_MISSING, loaded_only=loaded_only) is _MISSING:
            torch = _torch(loaded_only=loaded_only)
            acc_mod = getattr(torch, "accelerator", None) if torch is not None else None
            if acc_mod is not None and callable(getattr(acc_mod, "empty_cache", None)):
                try:
                    acc_mod.empty_cache()
                except Exception:
                    pass

    def synchronize(self, device: Any = None, *, loaded_only: bool = False) -> None:
        if not self.is_available(loaded_only=loaded_only):
            return
        if self._call_dev("synchronize", device, default=_MISSING, loaded_only=loaded_only) is _MISSING:
            torch = _torch(loaded_only=loaded_only)
            acc_mod = getattr(torch, "accelerator", None) if torch is not None else None
            if acc_mod is not None and callable(getattr(acc_mod, "synchronize", None)):
                try:
                    acc_mod.synchronize(device) if device is not None else acc_mod.synchronize()
                except Exception:
                    pass

    def get_rng_state(self, device: Any = None):
        if not self.is_available():
            return None
        return self._call_dev("get_rng_state", device, default=None)

    def set_rng_state(self, state: Any, device: Any = None) -> None:
        if state is None or not self.is_available():
            return
        mod = self._mod()
        fn = getattr(mod, "set_rng_state", None) if mod is not None else None
        if not callable(fn):
            return
        torch = _torch()
        payload = state.cpu().to(torch.uint8) if torch.is_tensor(state) else state
        try:
            fn(payload, device) if device is not None else fn(payload)
        except TypeError:
            try:
                fn(payload)
            except Exception:
                pass
        except Exception:
            pass

    def manual_seed(self, seed: int) -> None:
        if self.is_available():
            self._call("manual_seed", int(seed), default=None)

    def create_timer(self) -> _Timer:
        if not self.is_available():
            return _Timer()
        mod = self._mod()
        ev_cls = getattr(mod, "Event", None) if mod is not None else None
        if ev_cls is not None:
            return _Timer(lambda: ev_cls(enable_timing=True))
        torch = _torch()
        torch_ev = getattr(torch, "Event", None)
        if torch_ev is not None:
            return _Timer(lambda: torch_ev(device=self.device_type, enable_timing=True))
        return _Timer()


_MISSING = object()


class CudaBackend(TorchAcceleratorBackend):
    device_type = "cuda"
    visible_devices_env = "CUDA_VISIBLE_DEVICES"
    distributed_backend = "nccl"

    def __init__(self) -> None:
        super().__init__("cuda", visible_devices_env="CUDA_VISIBLE_DEVICES", distributed_backend="nccl")

    def configure_distributed_env(self) -> None:
        os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")

    def is_oom_error(self, exc: BaseException) -> bool:
        torch = _torch(loaded_only=True)
        if torch is not None:
            cuda_oom = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
            if cuda_oom is not None and isinstance(exc, cuda_oom):
                return True
        return super().is_oom_error(exc)

    def memory_used(self, device: Any = None) -> int:
        if not self.is_available():
            return 0
        info = self._call_dev("mem_get_info", device, default=None)
        if isinstance(info, tuple) and len(info) == 2:
            free, total = info
            return max(int(total) - int(free), 0)
        return 0

    def system_gpus(self) -> list[dict]:
        try:
            q = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if q.returncode != 0:
                return []
            return [
                {
                    "index": int(i),
                    "name": n.strip(),
                    "mem_used_mib": int(u),
                    "mem_total_mib": int(t),
                    "util": int(g),
                    "driver": d.strip(),
                }
                for i, n, u, t, g, d in (ln.split(",") for ln in q.stdout.strip().splitlines() if ln.strip())
            ]
        except (OSError, subprocess.SubprocessError, ValueError):
            return []


class MpsBackend(TorchAcceleratorBackend):
    device_type = "mps"
    visible_devices_env = None
    distributed_backend = "gloo"

    def __init__(self) -> None:
        super().__init__("mps", visible_devices_env=None, distributed_backend="gloo")

    def is_available(self, *, loaded_only: bool = False) -> bool:
        torch = _torch(loaded_only=loaded_only)
        if torch is None:
            return False
        mps = getattr(getattr(torch, "backends", None), "mps", None)
        return bool(mps is not None and mps.is_available())

    def memory_allocated(self, device: Any = None) -> int:
        if not self.is_available():
            return 0
        return int(self._call("current_allocated_memory", default=0) or 0)

    def memory_reserved(self, device: Any = None) -> int:
        if not self.is_available():
            return 0
        return int(self._call("driver_allocated_memory", default=0) or 0)

    def max_memory_allocated(self, device: Any = None) -> int:
        return self.memory_allocated(device)


class XpuBackend(TorchAcceleratorBackend):
    device_type = "xpu"
    visible_devices_env = "ZE_AFFINITY_MASK"
    distributed_backend = "xccl"

    def __init__(self) -> None:
        super().__init__("xpu", visible_devices_env="ZE_AFFINITY_MASK", distributed_backend="xccl")


_BACKEND_CLASSES: dict[str, type[AcceleratorBackend]] = {
    "cuda": CudaBackend,
    "mps": MpsBackend,
    "xpu": XpuBackend,
    "cpu": CpuBackend,
}


def register_accelerator(device_type: str, backend_cls: type[AcceleratorBackend]) -> None:
    _BACKEND_CLASSES[str(device_type).strip().lower()] = backend_cls


def _make_backend(device_type: str) -> AcceleratorBackend:
    key = str(device_type or "cpu").strip().lower().split(":", 1)[0]
    cls = _BACKEND_CLASSES.get(key)
    if cls is not None:
        return cls()
    return TorchAcceleratorBackend(key)


class AcceleratorManager:
    """Stateful accelerator facade resolving ambiguity on multi-accelerator systems.

    Auto-detects via MATFORMER_ACCELERATOR -> torch.accelerator -> cuda -> mps -> xpu -> cpu.
    Users can explicitly pin a backend with `accelerator.select(name)`.
    """

    def __init__(self) -> None:
        self._explicit: str | None = None
        self._instances: dict[str, AcceleratorBackend] = {}

    def _get(self, device_type: str) -> AcceleratorBackend:
        key = str(device_type or "cpu").strip().lower().split(":", 1)[0]
        if key not in self._instances:
            self._instances[key] = _make_backend(key)
        return self._instances[key]

    def select(self, device_type: str | None) -> AcceleratorBackend:
        if not device_type or str(device_type).strip().lower() == "auto":
            self._explicit = None
            return self.backend
        key = str(device_type).strip().lower().split(":", 1)[0]
        self._explicit = key
        return self._get(key)

    def detect_device(self, *, loaded_only: bool = False) -> str:
        forced = self._explicit or os.environ.get("MATFORMER_ACCELERATOR", "").strip().lower()
        if forced and forced != "auto":
            return forced.split(":", 1)[0]
        torch = _torch(loaded_only=loaded_only)
        if torch is not None:
            acc_mod = getattr(torch, "accelerator", None)
            if acc_mod is not None and callable(getattr(acc_mod, "is_available", None)):
                try:
                    if acc_mod.is_available():
                        cur = acc_mod.current_accelerator()
                        if cur is not None and cur.type:
                            return str(cur.type).lower()
                except Exception:
                    pass
            for candidate in ("cuda", "mps", "xpu"):
                if self._get(candidate).is_available(loaded_only=loaded_only):
                    return candidate
        return "cpu"

    @property
    def backend(self) -> AcceleratorBackend:
        return self._get(self.detect_device())

    def for_device(self, device: Any = None) -> AcceleratorBackend:
        if device is None or isinstance(device, int) or str(device).strip().lower() == "auto":
            return self.backend
        return self._get(_device_type_of(device) or "cpu")

    @property
    def device_type(self) -> str:
        return self.backend.device_type

    def is_available(self, *, loaded_only: bool = False) -> bool:
        b = self._get(self.detect_device(loaded_only=loaded_only))
        return b.is_accelerator and b.is_available(loaded_only=loaded_only)

    def is_accelerator_device(self, device: Any) -> bool:
        dt = _device_type_of(device)
        return bool(dt) and dt != "cpu"

    def device_count(self, device: Any = None) -> int:
        return self.for_device(device).device_count()

    def current_device(self, device: Any = None) -> int:
        return self.for_device(device).current_device()

    def device(self, index: int | None = None):
        return self.backend.device(index)

    def device_name(self, device: Any = None) -> str:
        return self.for_device(device).device_name(device)

    def total_memory(self, device: Any = None) -> int:
        return self.for_device(device).total_memory(device)

    def memory_used(self, device: Any = None) -> int:
        return self.for_device(device).memory_used(device)

    def memory_allocated(self, device: Any = None) -> int:
        return self.for_device(device).memory_allocated(device)

    def memory_reserved(self, device: Any = None) -> int:
        return self.for_device(device).memory_reserved(device)

    def max_memory_allocated(self, device: Any = None) -> int:
        return self.for_device(device).max_memory_allocated(device)

    def max_memory_reserved(self, device: Any = None) -> int:
        return self.for_device(device).max_memory_reserved(device)

    def memory_stats(self, device: Any = None, *, loaded_only: bool = False) -> dict:
        b = self._get(self.detect_device(loaded_only=loaded_only)) if device is None else self.for_device(device)
        return b.memory_stats(device, loaded_only=loaded_only)

    def memory_stats_mib(self, device: Any = None, *, loaded_only: bool = False) -> dict:
        b = self._get(self.detect_device(loaded_only=loaded_only)) if device is None else self.for_device(device)
        return b.memory_stats_mib(device, loaded_only=loaded_only)

    def reset_peak_memory_stats(self, device: Any = None) -> None:
        self.for_device(device).reset_peak_memory_stats(device)

    def empty_cache(self, device: Any = None, *, loaded_only: bool = False) -> None:
        b = self._get(self.detect_device(loaded_only=loaded_only)) if device is None else self.for_device(device)
        b.empty_cache(loaded_only=loaded_only)

    def synchronize(self, device: Any = None, *, loaded_only: bool = False) -> None:
        b = self._get(self.detect_device(loaded_only=loaded_only)) if device is None else self.for_device(device)
        b.synchronize(device, loaded_only=loaded_only)

    def get_rng_state(self, device: Any = None):
        return self.for_device(device).get_rng_state(device)

    def set_rng_state(self, state: Any, device: Any = None) -> None:
        self.for_device(device).set_rng_state(state, device)

    def manual_seed(self, seed: int, device: Any = None) -> None:
        self.for_device(device).manual_seed(seed)

    def is_oom_error(self, exc: BaseException, device: Any = None) -> bool:
        return self.for_device(device).is_oom_error(exc)

    def create_timer(self, device: Any = None) -> _Timer:
        return self.for_device(device).create_timer()

    def set_visible_devices(self, devices: Any, *, overwrite: bool = False, device: Any = None) -> None:
        b = self.for_device(device) if device is not None else (
            self._get(self._explicit) if self._explicit else self._get("cuda")
        )
        b.set_visible_devices(devices, overwrite=overwrite)

    def configure_distributed_env(self, device: Any = None) -> None:
        self.for_device(device).configure_distributed_env()

    def collective_device(self, tensor_device: Any, fallback_device: Any = None, backend: str | None = None):
        b = self.for_device(fallback_device) if fallback_device is not None else self.backend
        return b.collective_device(tensor_device, fallback_device=fallback_device, backend=backend)

    def system_gpus(self) -> list[dict]:
        # Try explicit/active backend first; fall back to CUDA nvidia-smi without forcing torch import
        if self._explicit:
            return self._get(self._explicit).system_gpus()
        forced = os.environ.get("MATFORMER_ACCELERATOR", "").strip().lower()
        if forced and forced != "auto":
            return self._get(forced).system_gpus()
        return self._get("cuda").system_gpus()


accelerator = AcceleratorManager()
