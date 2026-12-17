# matformer/utils/distributed.py
from __future__ import annotations

from contextlib import nullcontext
import os
import signal
from typing import Any, Callable, Iterable

import torch
import torch.distributed as dist

from matformer.training.utils import detect_device, precision_dtype
from matformer.utils import env_variables
from matformer.utils.gpu import accelerator as _gpu_acc


_SHARDED_STRATEGIES = frozenset({"fsdp", "model_parallel", "deepspeed", "tp", "pp"})


def is_distributed_env() -> bool:
    if any(os.environ.get(k) not in (None, "") for k in ("LOCAL_RANK", "GLOBAL_RANK", "RANK")):
        return True
    try:
        if int(os.environ.get("WORLD_SIZE") or 1) > 1:
            return True
        if int(os.environ.get("SLURM_NTASKS") or 1) > 1:
            return True
    except ValueError:
        pass
    return False


def build_strategy(name: str | None = "ddp", *, inference: bool = False):
    key = (name or "ddp").strip().lower()
    if key == "ddp":
        from lightning.fabric.strategies import DDPStrategy
        return DDPStrategy(
            gradient_as_bucket_view=env_variables.ddp_gradient_as_bucket,
            find_unused_parameters=False if inference else env_variables.ddp_find_unused_parameters,
        )
    raise NotImplementedError(f"Unsupported parallel_strategy '{name}'.")


def build_fabric(
    accelerator: str = "auto",
    devices: int = 1,
    num_nodes: int = 1,
    precision: str = "bf16-mixed",
    strategy: str | None = "ddp",
    loggers: list | None = None,
    seed: int | None = None,
    inference: bool = False,
):
    from lightning.fabric import Fabric

    if not accelerator or str(accelerator).lower() == "auto":
        accelerator = detect_device()
    if int(devices or 1) > 1 or int(num_nodes or 1) > 1 or is_distributed_env():
        _gpu_acc.configure_distributed_env(accelerator)
    strat = build_strategy(strategy, inference=inference) if isinstance(strategy, str) or strategy is None else strategy
    fabric = Fabric(
        accelerator=accelerator,
        devices=int(devices or 1),
        num_nodes=int(num_nodes or 1),
        precision=precision or "bf16-mixed",
        strategy=strat,
        loggers=loggers or [],
    )
    fabric.launch()
    if any(os.environ.get(k) not in (None, "") for k in ("LOCAL_RANK", "GLOBAL_RANK", "RANK")):
        from matformer.training.control import arm_pdeathsig
        arm_pdeathsig(signal.SIGKILL)
    if seed is not None:
        fabric.seed_everything(int(seed))
    return fabric


def _resolve_device(device: Any) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device is None or str(device).strip().lower() == "auto":
        return torch.device(detect_device())
    return torch.device(device)


def _dist_active() -> bool:
    return dist.is_available() and dist.is_initialized()


def _reduce_op(op: str):
    key = str(op or "sum").lower()
    mapping = {
        "sum": dist.ReduceOp.SUM,
        "min": dist.ReduceOp.MIN,
        "max": dist.ReduceOp.MAX,
        "prod": dist.ReduceOp.PRODUCT,
    }
    if key == "mean":
        return dist.ReduceOp.SUM, True
    if key in mapping:
        return mapping[key], False
    raise ValueError(f"Unsupported reduce op '{op}'.")


class Runtime:
    """Unified execution context for training and tasks.

    Single-device runs use a zero-overhead local instance (no Fabric, no process group);
    multi-device runs wrap a Lightning Fabric instance (or an externally initialized
    torch.distributed process group, e.g. under torchrun).
    """

    def __init__(
        self,
        *,
        fabric: Any = None,
        device: Any = None,
        strategy: str = "ddp",
        precision: str | None = None,
        dp_group: Any = None,
        dp_rank: int | None = None,
        dp_world_size: int | None = None,
        is_dp_leader: bool = True,
    ) -> None:
        self.fabric = fabric
        self.strategy_name = (strategy or "ddp").strip().lower()
        self.precision = precision
        self._dp_group = dp_group
        self._dp_rank = dp_rank
        self._dp_world_size = dp_world_size
        self._is_dp_leader = bool(is_dp_leader)
        if fabric is not None:
            self._device = fabric.device
        elif device is not None:
            self._device = _resolve_device(device)
        elif _dist_active() and _gpu_acc.is_available():
            local_rank = int(os.environ.get("LOCAL_RANK", dist.get_rank() % max(_gpu_acc.device_count(), 1)))
            self._device = _gpu_acc.device(local_rank)
        else:
            self._device = _resolve_device("auto")

    @classmethod
    def local(cls, device: Any = None, precision: str | None = None, strategy: str = "ddp") -> "Runtime":
        return cls(fabric=None, device=device, strategy=strategy, precision=precision)

    @classmethod
    def from_fabric(cls, fabric: Any, *, strategy: str = "ddp", precision: str | None = None) -> "Runtime":
        return cls(fabric=fabric, device=fabric.device, strategy=strategy, precision=precision)

    @classmethod
    def current(cls, device: Any = None, precision: str | None = None, strategy: str = "ddp") -> "Runtime":
        return cls(fabric=None, device=device, strategy=strategy, precision=precision)

    @classmethod
    def launch(
        cls,
        *,
        accelerator: str = "auto",
        devices: int = 1,
        num_nodes: int = 1,
        precision: str = "bf16-mixed",
        strategy: str | None = "ddp",
        seed: int | None = None,
        inference: bool = True,
        loggers: list | None = None,
    ) -> "Runtime":
        n_dev = max(int(devices or 1), 1)
        n_nodes = max(int(num_nodes or 1), 1)
        if _dist_active():
            return cls.current(precision=precision, strategy=strategy or "ddp")
        if n_dev <= 1 and n_nodes <= 1 and not is_distributed_env():
            return cls.local(device=accelerator, precision=precision, strategy=strategy or "ddp")
        fabric = build_fabric(
            accelerator=accelerator,
            devices=n_dev,
            num_nodes=n_nodes,
            precision=precision,
            strategy=strategy,
            loggers=loggers,
            seed=seed,
            inference=inference,
        )
        return cls.from_fabric(fabric, strategy=strategy or "ddp", precision=precision)

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return precision_dtype(self.precision or "bf16-mixed")

    @property
    def rank(self) -> int:
        if self.fabric is not None:
            return int(self.fabric.global_rank)
        return int(dist.get_rank()) if _dist_active() else 0

    @property
    def local_rank(self) -> int:
        if self.fabric is not None:
            return int(self.fabric.local_rank)
        return int(os.environ.get("LOCAL_RANK", self.rank)) if _dist_active() else 0

    @property
    def world_size(self) -> int:
        if self.fabric is not None:
            return max(int(self.fabric.world_size), 1)
        return max(int(dist.get_world_size()), 1) if _dist_active() else 1

    @property
    def is_global_zero(self) -> bool:
        if self.fabric is not None:
            return bool(self.fabric.is_global_zero)
        return self.rank == 0

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def dp_rank(self) -> int:
        return self.rank if self._dp_rank is None else int(self._dp_rank)

    @property
    def dp_world_size(self) -> int:
        return self.world_size if self._dp_world_size is None else max(int(self._dp_world_size), 1)

    @property
    def dp_group(self):
        return self._dp_group

    @property
    def is_dp_leader(self) -> bool:
        return self._is_dp_leader

    @property
    def is_sharded(self) -> bool:
        return self.is_distributed and self.strategy_name in _SHARDED_STRATEGIES

    @property
    def requires_lockstep_forward(self) -> bool:
        return self.is_sharded

    def print(self, *args, **kwargs) -> None:
        if self.is_global_zero:
            print(*args, **kwargs)

    def autocast(self):
        if self.fabric is not None:
            return self.fabric.autocast()
        return nullcontext()

    def barrier(self) -> None:
        if not self.is_distributed:
            return
        if self.fabric is not None:
            self.fabric.barrier()
        elif _dist_active():
            dist.barrier()

    def _collective_device(self, tensor: torch.Tensor) -> torch.device:
        if not _dist_active():
            return tensor.device
        backend = dist.get_backend(self.dp_group)
        fallback = self.device if _gpu_acc.is_accelerator_device(self.device) else _gpu_acc.device(self.local_rank)
        return _gpu_acc.collective_device(tensor.device, fallback_device=fallback, backend=backend)

    def all_reduce(self, tensor: torch.Tensor, op: str = "sum", *, group=None) -> torch.Tensor:
        grp = self.dp_group if group is None else group
        if self.dp_world_size <= 1 or not _dist_active():
            return tensor
        reduce_op, div_mean = _reduce_op(op)
        orig_device = tensor.device
        target = self._collective_device(tensor)
        buf = tensor.to(target) if target != orig_device else tensor.clone()
        dist.all_reduce(buf, op=reduce_op, group=grp)
        if div_mean:
            buf = buf / float(dist.get_world_size(grp) if grp is not None else self.dp_world_size)
        return buf.to(orig_device) if target != orig_device else buf

    def all_reduce_scalars(self, values: Iterable[float], op: str = "sum") -> list[float]:
        vals = [float(v) for v in values]
        if not vals or self.dp_world_size <= 1 or not _dist_active():
            return vals
        t = torch.tensor(vals, dtype=torch.float64, device=self.device if _gpu_acc.is_accelerator_device(self.device) else "cpu")
        return self.all_reduce(t, op=op).cpu().tolist()

    def gather_object(self, obj: Any, dst: int = 0, *, group=None) -> list | None:
        grp = self.dp_group if group is None else group
        if self.dp_world_size <= 1 or not _dist_active():
            return [obj] if self.dp_rank == dst else None
        is_dst = (dist.get_rank(grp) if grp is not None else dist.get_rank()) == dst
        ws = dist.get_world_size(grp) if grp is not None else dist.get_world_size()
        out = [None] * ws if is_dst else None
        dist.gather_object(obj, out, dst=dst, group=grp)
        return out

    def all_gather_object(self, obj: Any, *, group=None) -> list:
        grp = self.dp_group if group is None else group
        if self.dp_world_size <= 1 or not _dist_active():
            return [obj]
        ws = dist.get_world_size(grp) if grp is not None else dist.get_world_size()
        out = [None] * ws
        dist.all_gather_object(out, obj, group=grp)
        return out

    def broadcast_object(self, obj: Any, src: int = 0, *, group=None) -> Any:
        grp = self.dp_group if group is None else group
        if self.dp_world_size <= 1 or not _dist_active():
            return obj
        box = [obj]
        dist.broadcast_object_list(box, src=src, group=grp)
        return box[0]

    def any_active(self, active: bool) -> bool:
        if self.dp_world_size <= 1 or not _dist_active():
            return bool(active)
        t = torch.tensor(1 if active else 0, dtype=torch.int32, device=self.device if _gpu_acc.is_accelerator_device(self.device) else "cpu")
        return bool(self.all_reduce(t, op="max").item() > 0)

    def prepare_model(self, model: Any, *, inference: bool = True) -> Any:
        if not self.is_distributed or self.fabric is None:
            return model
        if inference and not self.is_sharded:
            return model
        return self.fabric.setup_module(model)

    def unwrap_for_inference(self, model: Any) -> Any:
        if self.is_sharded or model is None:
            return model
        # Unwrap _FabricModule / DDP for pure-DP inference so uneven shards never deadlock
        # on DDP's broadcast_buffers collective.
        inner = model
        for _ in range(4):
            nxt = getattr(inner, "_original_module", None) or getattr(inner, "module", None)
            if nxt is None or nxt is inner:
                break
            inner = nxt
        return inner

    def run_drain_loop(self, items: Iterable, on_chunk: Callable[[list], None], flush_every: int = 1) -> None:
        """Iterate `items` and periodically invoke `on_chunk(buf)` in lockstep across all ranks,
        continuing to send empty chunks after this rank's iterator finishes until every rank is done."""
        stride = max(int(flush_every or 1), 1)
        buf: list = []
        batches = 0
        for item in items:
            buf.append(item)
            batches += 1
            if batches >= stride:
                on_chunk(buf)
                buf = []
                batches = 0
                if self.is_distributed:
                    self.any_active(True)
        # Final local flush + drain while other ranks still have batches
        while True:
            if buf or self.is_distributed:
                on_chunk(buf)
                buf = []
            if not self.is_distributed or not self.any_active(False):
                break
