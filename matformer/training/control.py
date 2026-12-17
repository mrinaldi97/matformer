# matformer/training/control.py
"""Live training supervision via atomic mailbox and heartbeat files."""
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import socket
import time
import uuid

CONTROL_FILE = "control.json"
STATUS_FILE = "status.json"
RESULT_FILE = "control_result.json"
SAVED_FILE = "saved.json"
BEAT_SECONDS = 5.0
PAUSE_POLL_SECONDS = 0.25


def datetime_now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def arm_pdeathsig(sig: int = signal.SIGKILL, parent_pid: int | None = None) -> None:
    import ctypes, sys
    if sys.platform != "linux":
        return
    try:
        ctypes.CDLL("libc.so.6").prctl(1, int(sig))
    except OSError:
        return
    if parent_pid is not None and os.getppid() != parent_pid:
        os._exit(128 + int(sig))


def new_command_id() -> str:
    return f"{time.time_ns()}-{uuid.uuid4().hex[:8]}"


def write_atomic_json(path: Path, payload: dict) -> None:
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, default=str), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass


def read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def send_command(folder: Path, cmd: str, **payload) -> dict:
    body = {
        "cmd": cmd,
        **{k: v for k, v in payload.items() if k != "id"},
        "id": payload.get("id") or new_command_id(),
        "at": payload.get("at") or datetime.now().isoformat(timespec="microseconds"),
    }
    write_atomic_json(Path(folder) / CONTROL_FILE, body)
    return body


def build_task_command_payload(
    *,
    name: str | None = None,
    type: str | None = None,
    fields: dict | None = None,
    yaml_path: str | Path | None = None,
    overrides=None,
) -> dict:
    merged_fields = dict(fields or {})
    resolved_type, resolved_name = type, name
    if yaml_path:
        import yaml
        loaded = yaml.safe_load(Path(yaml_path).read_text("utf-8")) or {}
        if isinstance(loaded, dict) and "task" in loaded:
            tblock = loaded["task"]
            if isinstance(tblock, list) and tblock:
                tblock = tblock[0]
            if isinstance(tblock, dict):
                loaded = tblock
        if isinstance(loaded, dict):
            resolved_type = resolved_type or loaded.get("type")
            resolved_name = resolved_name or loaded.get("name")
            for k, v in loaded.items():
                if k not in ("type", "name") and k not in merged_fields:
                    merged_fields[k] = v
    if overrides:
        if isinstance(overrides, dict):
            merged_fields.update(overrides)
        else:
            import yaml
            lines = overrides if isinstance(overrides, (list, tuple)) else str(overrides).splitlines()
            for raw_line in lines:
                line = str(raw_line).strip()
                if not line or line.startswith("#"):
                    continue
                if "=" not in line:
                    raise ValueError(f"override must be key=value, got {line!r}")
                k, _, raw = line.partition("=")
                k, raw = k.strip(), raw.strip()
                if not k:
                    continue
                try:
                    merged_fields[k] = yaml.safe_load(raw)
                except Exception:
                    merged_fields[k] = raw
    return {"name": resolved_name, "type": resolved_type, "fields": merged_fields}


def _is_zero(trainer) -> bool:
    fabric = getattr(trainer, "fabric", None)
    return bool(fabric.is_global_zero) if fabric is not None else True


def _world_size(trainer) -> int:
    fabric = getattr(trainer, "fabric", None)
    return max(int(getattr(fabric, "world_size", 1) or 1), 1)


def _metric(value):
    if value is None:
        return None
    try:
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "item"):
            value = value.item()
        return float(value)
    except (TypeError, ValueError, RuntimeError):
        return None


def _memory() -> dict:
    try:
        from matformer.utils.gpu import accelerator
        return accelerator.memory_stats_mib()
    except Exception:
        return {}


class Control:
    """Per-trainer mailbox & heartbeat supervisor (DDP-safe, zero hot-path overhead)."""

    def __init__(self, mailbox: str = "", heartbeat: str = ""):
        raw_mailbox = mailbox or os.environ.get("MATFORMER_CONTROL", "")
        raw_heartbeat = heartbeat or os.environ.get("MATFORMER_STATUS", "")
        self.mailbox = Path(raw_mailbox) if raw_mailbox else None
        self.heartbeat = Path(raw_heartbeat) if raw_heartbeat else None
        self.stop = False
        self.paused = False
        self.reason = ""
        self.step = None
        self._seen = ""
        self._last_stat = None
        self._pending = None
        self._beat = 0.0
        self._start_time = None
        self._start_step = None

    def attach(self, folder) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        if self.mailbox is None:
            self.mailbox = folder / CONTROL_FILE
        if self.heartbeat is None:
            self.heartbeat = folder / STATUS_FILE

    @property
    def active(self) -> bool:
        return self.mailbox is not None

    def install_signals(self) -> None:
        for number in (signal.SIGTERM, signal.SIGINT, getattr(signal, "SIGUSR1", None)):
            if number is None:
                continue
            try:
                signal.signal(number, lambda signum, _: self._interrupted(signum))
            except (ValueError, OSError, AttributeError):
                pass

    def _interrupted(self, signum: int) -> None:
        self._pending = {
            "cmd": "save_and_stop",
            "id": new_command_id(),
            "at": f"signal-{signum}-{time.time_ns()}",
            "reason": signal.Signals(signum).name,
        }

    def _read_local(self) -> dict:
        pending, self._pending = self._pending, None
        if pending:
            return pending
        if not self.active:
            return {}
        try:
            st = self.mailbox.stat()
        except OSError:
            return {}
        sig = (st.st_mtime_ns, st.st_size)
        if sig == self._last_stat:
            return {}
        payload = read_json(self.mailbox)
        if not isinstance(payload, dict):
            return {}
        self._last_stat = sig
        token = payload.get("id") or payload.get("at")
        if not token or token == self._seen:
            return {}
        self._seen = token
        return payload

    def command(self, trainer=None) -> dict:
        if trainer is not None and _world_size(trainer) > 1:
            payload = self._read_local() if _is_zero(trainer) else None
            payload = trainer.fabric.broadcast(payload, src=0)
            return payload or {}
        return self._read_local()

    def poll(self, trainer) -> bool:
        self.step = trainer.step
        payload = self.command(trainer)
        result = self.execute(trainer, payload) if payload else None
        self.beat(trainer, force=bool(payload))
        if result is not None:
            self._write_result(trainer, result)
        return self.stop

    def wait(self, trainer) -> None:
        while self.paused and not self.stop:
            time.sleep(PAUSE_POLL_SECONDS)
            self.poll(trainer)

    def execute(self, trainer, payload: dict) -> dict:
        cmd, step, epoch = payload.get("cmd"), trainer.step, trainer.epoch
        if cmd == "save":
            return {"cmd": cmd, "path": str(self._save(trainer, step, epoch, payload.get("reason", "requested")))}
        if cmd == "save_and_stop":
            path = self._save(trainer, step, epoch, payload.get("reason", "stop"))
            self.stop, self.reason = True, payload.get("reason", "stop")
            print(f"[control] stopping: {self.reason}", flush=True)
            return {"cmd": cmd, "path": str(path)}
        if cmd == "stop":
            self.stop, self.reason = True, payload.get("reason", "stop")
            print(f"[control] stopping: {self.reason}", flush=True)
            return {"cmd": cmd, "stopped": True}
        if cmd == "pause":
            self.paused = True
            print("[control] paused at the next step boundary", flush=True)
            return {"cmd": cmd, "paused": True}
        if cmd == "resume":
            self.paused = False
            print("[control] resumed", flush=True)
            return {"cmd": cmd, "paused": False}
        if cmd == "set":
            return {
                "cmd": cmd,
                "field": payload.get("field"),
                "applied": self.apply(trainer, payload.get("field", ""), payload.get("value")),
            }
        if cmd == "flush":
            getattr(trainer.logger, "drain", trainer.logger.flush)()
            return {"cmd": cmd, "flushed": True}
        if cmd in ("task", "run_task", "eval", "evaluate"):
            task_label = payload.get("name") or payload.get("type")
            try:
                summary = trainer.run_task(payload)
            except Exception as problem:
                import traceback
                traceback.print_exc()
                return {"cmd": cmd, "task": task_label, "error": f"{type(problem).__name__}: {problem}"}
            return {"cmd": cmd, "task": task_label, "summary": summary}
        print(f"[control] unknown command: {cmd}", flush=True)
        return {"cmd": cmd, "error": f"unknown command: {cmd}"}

    def _result_dir(self):
        if self.heartbeat is not None:
            return self.heartbeat.parent
        if self.mailbox is not None:
            return self.mailbox.parent
        return None

    def _write_result(self, trainer, result: dict) -> None:
        if not _is_zero(trainer):
            return
        folder = self._result_dir()
        if folder is not None:
            write_atomic_json(
                folder / RESULT_FILE,
                {"result": result, "step": trainer.step, "epoch": trainer.epoch, "at": datetime_now()},
            )

    def _save(self, trainer, step: int, epoch: int, reason: str = ""):
        what = getattr(trainer.configs.training, "save_what", "model")
        path = trainer.save(step=step, epoch=epoch, what=what)
        folder = self._result_dir()
        if folder is not None and _is_zero(trainer):
            write_atomic_json(
                folder / SAVED_FILE,
                {"step": step, "epoch": epoch, "reason": reason, "path": str(path) if path else "", "at": datetime_now()},
            )
        return path

    def apply(self, trainer, path: str, value) -> bool:
        key = str(path).split(".")[-1]
        try:
            if key == "lr":
                rate = float(value)
                schedulers = getattr(trainer, "schedulers", None) or []
                for idx, optimizer in enumerate(trainer.optimizers):
                    sched = schedulers[idx] if idx < len(schedulers) else None
                    for g_idx, group in enumerate(optimizer.param_groups):
                        old_lr = float(group.get("lr", 0.0))
                        group["lr"] = rate
                        if sched is not None and hasattr(sched, "base_lrs") and g_idx < len(sched.base_lrs):
                            sched.base_lrs[g_idx] = (
                                sched.base_lrs[g_idx] * (rate / old_lr) if old_lr > 0 else rate
                            )
                    if sched is not None and hasattr(sched, "_last_lr") and isinstance(sched._last_lr, list):
                        sched._last_lr = [rate for _ in sched._last_lr]
                print(f"[control] lr set to {rate}", flush=True)
            elif key == "weight_decay":
                decay = float(value)
                for optimizer in trainer.optimizers:
                    for group in optimizer.param_groups:
                        if "wd" in group:
                            group["wd"] = decay
                        if "weight_decay" in group or "wd" not in group:
                            group["weight_decay"] = decay
                print(f"[control] weight_decay set to {decay}", flush=True)
            elif key in ("max_steps", "total_steps"):
                trainer.total_steps = int(float(value))
                trainer.configs.training.max_steps = trainer.total_steps
                trainer.configs.set_override(f"training.max_steps={trainer.total_steps}")
                trainer.configs.set_override(f"training.total_steps={trainer.total_steps}")
                if getattr(getattr(trainer, "logger", None), "set_total", None):
                    trainer.logger.set_total(trainer.total_steps)
                print(f"[control] max_steps set to {trainer.total_steps}", flush=True)
            elif key == "accumulate_grad_batches":
                if str(value).strip().lower() == "dynamic":
                    trainer._dynamic_accumulate = True
                    trainer._resolve_dynamic_accumulate()
                else:
                    trainer._dynamic_accumulate = False
                    trainer.configs.training.accumulate_grad_batches = max(1, int(float(value)))
            elif key == "target_tok_per_batch":
                trainer.configs.training.target_tok_per_batch = int(float(value))
                if getattr(trainer, "_dynamic_accumulate", False):
                    trainer._resolve_dynamic_accumulate()
            elif key in ("save_every_n_steps", "validate_every_n_steps", "log_speed_every_n_steps"):
                setattr(trainer.configs.training, key, int(float(value)))
            elif key == "gradient_clip_val":
                trainer.configs.training.gradient_clip_val = float(value)
            elif key == "save_what":
                trainer.configs.training.save_what = str(value)
            else:
                trainer.configs.set_override(f"{path}={value}")
        except (TypeError, ValueError) as problem:
            print(f"[control] cannot set {path}={value}: {problem}", flush=True)
            return False
        return True

    def beat(self, trainer, force: bool = False) -> None:
        if self.heartbeat is None or not _is_zero(trainer):
            return
        now = time.time()
        if not force and now - self._beat < BEAT_SECONDS:
            return
        self._beat = now
        step_n = int(trainer.step or 0)
        total_n = int(trainer.total_steps) if trainer.total_steps else None
        if self._start_time is None:
            self._start_time = now
            self._start_step = step_n
        elapsed = max(0.0, now - self._start_time)
        payload = {
            "job": os.environ.get("MATFORMER_JOB", ""),
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "step": step_n,
            "total": total_n,
            "epoch": trainer.epoch,
            "progress": step_n,
            "progress_total": total_n,
            "progress_unit": "step",
            "elapsed_seconds": round(elapsed, 1),
            "memory": _memory(),
            "paused": self.paused,
            "stop": self.stop,
            "reason": self.reason,
            "at": datetime_now(),
        }
        if total_n and total_n > 0:
            payload["progress_pct"] = round(min(100.0, 100.0 * step_n / total_n), 1)
            done_since_start = max(0, step_n - (self._start_step or 0))
            if done_since_start > 0 and elapsed > 0.5 and step_n < total_n:
                rate = done_since_start / elapsed
                payload["progress_rate"] = round(rate, 3)
                payload["progress_eta"] = round((total_n - step_n) / rate, 1)
        loss = _metric(getattr(trainer, "_last_loss", None))
        if loss is not None:
            payload["loss"] = loss
        speed = getattr(trainer, "_last_speed", None)
        if isinstance(speed, dict):
            payload["speed"] = {k: v for k, v in speed.items() if isinstance(v, (int, float))}
        schedulers = getattr(trainer, "schedulers", None) or []
        if schedulers:
            try:
                payload["lr"] = float(schedulers[0].get_last_lr()[0])
            except (AttributeError, IndexError, TypeError):
                pass
        write_atomic_json(self.heartbeat, payload)


def poll(trainer) -> bool:
    """Delegate to the trainer's attached Control instance."""
    ctrl = getattr(trainer, "control", None)
    return ctrl.poll(trainer) if ctrl is not None else False
