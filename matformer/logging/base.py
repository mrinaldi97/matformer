# matformer/logging/base.py
import json
import socket
from pathlib import Path

import torch.distributed as dist
from tqdm import tqdm

from matformer.logging.run_db import jsonable
from matformer.matformer_registry import registry
from matformer.training.control import datetime_now

SUMMARIES = {}
pop_summaries = lambda key: SUMMARIES.pop(key, [])


def run_dir_for(training_configs) -> Path:
    from matformer.training.ckpt_manager import CheckpointDirectoryManager
    return CheckpointDirectoryManager.resolve_root(getattr(training_configs, "save_dir", None)) / "logs" / f"{training_configs.run_name}_v{training_configs.version}"


def run_meta(configs, *, run_uid: str | None = None) -> dict:
    from matformer.training.ckpt_manager import CheckpointDirectoryManager
    t = configs.training
    save_root = CheckpointDirectoryManager.resolve_root(getattr(t, "save_dir", None))
    point, sg = getattr(configs, "active_sweep", None), getattr(t, "sweep_group", None)
    sweep = ({**point.asdict(), **({"group": sg} if sg else {})} if point is not None
             else ({"group": sg, "name": t.run_name} if sg else None))
    meta = {
        "project": t.get("project_name", "matformer"), "name": t.run_name, "version": t.version,
        "checkpoint": t.checkpoint_name, "save_dir": str(save_root.resolve()),
        "host": socket.gethostname(), "started": datetime_now(), "sweep": sweep,
    }
    if run_uid:
        meta["run_uid"] = run_uid
    return meta


def flatten_configs(configs) -> dict:
    def walk(obj, prefix=""):
        if hasattr(obj, "objects"):
            for name, child in obj.items():
                yield from walk(child, f"{prefix}/{name}".lstrip("/"))
        elif hasattr(obj, "asdict"):
            yield from walk(obj.asdict(include_defaults=True), prefix)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if not str(k).startswith("_"):
                    yield from walk(v, f"{prefix}/{k}")
        else:
            yield prefix, obj if obj is None or isinstance(obj, (str, int, float, bool)) else str(obj)
    return dict(walk(configs))


try:
    import orjson as _orjson
    dumps_bytes = lambda obj: _orjson.dumps(jsonable(obj))
except ImportError:
    dumps_bytes = lambda obj: json.dumps(jsonable(obj), ensure_ascii=False, default=str).encode("utf-8")


class LoggerBackend:
    is_sharded: bool = False

    def __init__(self, fabric=None, runtime=None, run_uid: str | None = None, resume_run: bool = False, **_):
        self._fabric = fabric
        self._runtime = runtime
        self._run_uid = run_uid
        self._resume_run = bool(resume_run)
        if runtime is not None:
            self._rank = runtime.rank
            self._world_size = runtime.world_size
            self._zero = runtime.is_global_zero
        elif fabric is not None:
            self._rank = int(fabric.global_rank)
            self._world_size = max(int(fabric.world_size), 1)
            self._zero = bool(fabric.is_global_zero)
        elif dist.is_available() and dist.is_initialized():
            self._rank = int(dist.get_rank())
            self._world_size = max(int(dist.get_world_size()), 1)
            self._zero = self._rank == 0
        else:
            self._rank = 0
            self._world_size = 1
            self._zero = True

    def _barrier(self) -> None:
        if self._runtime is not None:
            self._runtime.barrier()
        elif self._fabric is not None and self._world_size > 1:
            self._fabric.barrier()
        elif self._world_size > 1 and dist.is_available() and dist.is_initialized():
            dist.barrier()

    @staticmethod
    def build_fabric_logger(training_configs, run_uid: str | None = None, resume_run: bool = False): return None

    @staticmethod
    def gather_records(records: list, rank: int | None = None) -> list | None:
        if dist.is_available() and dist.is_initialized():
            rank = dist.get_rank() if rank is None else rank
            gathered = [None] * dist.get_world_size() if rank == 0 else None
            dist.gather_object(records, gathered, dst=0)
            return None if rank != 0 else [item for batch in gathered for item in batch]
        return records if rank in (None, 0) else None

    def log(self, metrics: dict, step): pass
    def log_summary(self, task: str, values: dict, step=None, epoch=None, task_run=None): pass
    def log_records(self, task: str, records: list, step=None, epoch=None, task_run=None): pass
    def log_hyperparameters(self, configs): pass
    def log_resume(self, info: dict): pass
    def flush(self): pass
    def close(self): pass


@registry.register("logger", "memory", "default")
class MemoryLogger(LoggerBackend):
    def __init__(self, fabric=None, configs=None, key=None, **_):
        super().__init__(fabric=fabric)
        self.key = key or (configs.training.run_name if configs is not None else None)
        self.records: list = []

    def log_summary(self, task, values, step=None, epoch=None, task_run=None):
        if self._zero and self.key is not None:
            SUMMARIES.setdefault(self.key, []).append(dict(values))

    def log_records(self, task, records, step=None, epoch=None, task_run=None):
        gathered = self.gather_records(records)
        if self._zero and gathered is not None:
            self.records.extend(gathered)


class MatformerLogger:
    def __init__(self, *backends):
        self._backends, self._bars, self._row, self._step = [], [], {}, None
        for b in backends:
            self.add(b)

    def add(self, logger):
        (self._bars if hasattr(logger, "buffer") else self._backends).append(logger)
        return self

    def __enter__(self): return self
    def __exit__(self, *_): self.close()

    def log(self, key, value, *, step=None, prog_bar=False, **_extra):
        self._step = self._step if step is None else step
        if hasattr(value, "detach"):
            value = value.detach()
        self._row[key] = value
        if prog_bar:
            for bar in self._bars:
                bar.buffer(key, value)

    def emit(self, row):
        for b in self._backends:
            b.log(row, step=self._step)

    def start_task(self, task, *, step=None, epoch=None, phase="training"):
        return {id(b): b.start_task(task, step=step, epoch=epoch, phase=phase) for b in self._backends if hasattr(b, "start_task")}

    def finish_task(self, task_run):
        for b in self._backends:
            if hasattr(b, "finish_task") and task_run:
                b.finish_task(task_run.get(id(b)))

    def log_summary(self, task, values, *, step=None, epoch=None, task_run=None):
        step = self._step if step is None else step
        for b in self._backends:
            b.log_summary(task, values, step=step, epoch=epoch, task_run=(task_run or {}).get(id(b)))

    def log_records(self, task, records, *, step=None, epoch=None, task_run=None):
        step = self._step if step is None else step
        for b in self._backends:
            b.log_records(task, records, step=step, epoch=epoch, task_run=(task_run or {}).get(id(b)))

    def flush(self):
        if self._row:
            self.emit(self._row)
            self._row = {}

    def drain(self):
        self.flush()
        for b in self._backends:
            b.flush()

    def advance(self):
        self.flush()
        if self._step is not None:
            self._step += 1
        for bar in self._bars:
            bar.advance()

    def reset(self):
        self.flush()
        for bar in self._bars:
            bar.reset()

    def set_total(self, total):
        for bar in self._bars:
            if getattr(bar, "_bar", None) is not None:
                bar._bar.total = total

    def close(self):
        self.flush()
        for item in self._bars + self._backends:
            item.close()

    def log_hyperparameters(self, configs):
        for b in self._backends:
            b.log_hyperparameters(configs)

    def log_resume(self, info: dict):
        for b in self._backends:
            b.log_resume(info)

    def scoped(self, prefix):
        return _ScopedLogger(self, prefix)


class _ScopedLogger:
    def __init__(self, parent, prefix):
        self.parent, self.prefix, self.row, self.step = parent, prefix, {}, None
        for b in parent._backends:
            if hasattr(b, "define_step_metric"):
                b.define_step_metric(prefix, f"{prefix}/step")

    def log(self, key, value, *, step=None, **_extra):
        self.step = self.step if step is None else step
        self.row[f"{self.prefix}/{key}"] = value

    def flush(self):
        if self.row:
            self.parent.emit({**self.row, f"{self.prefix}/step": self.step})
            self.row = {}

    advance = reset = close = flush
    def start_task(self, task, **kw): return self.parent.start_task(f"{self.prefix}/{task}", **kw)
    def finish_task(self, task_run): self.parent.finish_task(task_run)
    def log_summary(self, task, values, **kw): self.parent.log_summary(f"{self.prefix}/{task}", values, **kw)
    def log_records(self, task, records, **kw): self.parent.log_records(f"{self.prefix}/{task}", records, **kw)
    def log_hyperparameters(self, configs): pass
    def scoped(self, prefix): return self.parent.scoped(f"{self.prefix}/{prefix}")


@registry.register("logger", "wandb", "default", requires=["wandb"])
class WandbAdapter(LoggerBackend):
    def __init__(self, fabric=None, fabric_logger=None, configs=None, run_uid=None, resume_run=False, **_):
        super().__init__(fabric=fabric, run_uid=run_uid, resume_run=resume_run)
        self._l = fabric_logger
        self._zero = fabric_logger is not None and self._zero
        if configs is not None:
            self.log_hyperparameters(configs)

    @staticmethod
    def build_fabric_logger(training_configs, run_uid: str | None = None, resume_run: bool = False):
        from wandb.integration.lightning.fabric import WandbLogger
        kw = {"project": training_configs.get("project_name", "matformer"), "name": training_configs.get("run_name")}
        if run_uid:
            kw["id"] = run_uid
            if resume_run:
                kw["resume"] = "allow"
        return WandbLogger(**kw)

    def log(self, metrics, step): self._l.log_metrics(metrics, step=step)

    def define_step_metric(self, prefix, step_key):
        if self._zero:
            self._l.experiment.define_metric(step_key)
            self._l.experiment.define_metric(f"{prefix}/*", step_metric=step_key)

    def close(self):
        if self._zero:
            self._l.experiment.finish()

    def log_hyperparameters(self, configs):
        if self._zero:
            self._l.experiment.config.update(flatten_configs(configs), allow_val_change=True)


@registry.register("logger", "tqdm", "default", requires=["tqdm"])
class TQDMBar:
    def __init__(self, fabric=None, total=None, initial=0, desc="Training", **_):
        self._bar = tqdm(total=total, initial=initial, desc=desc, dynamic_ncols=True, miniters=1, mininterval=0,
                         disable=fabric is None or not fabric.is_global_zero)
        self._postfix = {}

    @staticmethod
    def build_fabric_logger(training_configs, run_uid: str | None = None, resume_run: bool = False): return None
    def buffer(self, key, value): self._postfix[key] = value

    def advance(self):
        self._bar.set_postfix({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in self._postfix.items()}, refresh=False)
        self._bar.update(1)

    def reset(self):
        self._bar.refresh()
        self._bar.reset()

    def close(self): self._bar.close()
