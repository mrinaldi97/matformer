# matformer/interface/server/jobs.py
import atexit
import re
import subprocess
import threading
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path

from matformer.interface.server import REPO
from matformer.interface.server.core import broadcast
from matformer.training.control import (
    CONTROL_FILE, RESULT_FILE, SAVED_FILE, STATUS_FILE,
    datetime_now, read_json, send_command,
)
from matformer.utils import env_variables, matformer_assets


def default_jobs_root() -> Path:
    assets = matformer_assets.assets_root()
    return (assets / "server" / "jobs") if assets is not None else (REPO / ".matformer_server" / "jobs")


ROOT = default_jobs_root()
TRAINING = "matformer.training.launch:execute"
TASK = "matformer.tasks.launch:execute"

QUEUED, STARTING, RUNNING, CANCELLING = "queued", "starting", "running", "cancelling"
DONE, FAILED, CANCELLED, INTERRUPTED = "done", "failed", "cancelled", "interrupted"
LIVE = (STARTING, RUNNING, CANCELLING)
FINISHED = (DONE, FAILED, CANCELLED, INTERRUPTED)
GPU_KINDS = ("training", "task")
TASK_MODES = ("annotate", "run", "text")

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_RANK_RE = re.compile(r"^\[rank\d+\]:\s*")
_EXC_LINE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Exit|Interrupt)\b")
_ERR_PREFIX_RE = re.compile(r"^(?:ERROR|FATAL|CRITICAL)\b[:\s]", re.IGNORECASE)
_SKIP_PREFIXES = ("Traceback ", "File ", "During handling", "The above exception", "srun:", "^", "~")
_RECORD_EXTRA = ("status", "progress", "step", "exit_code", "error", "failure_reason", "run",
                 "created", "started_at", "ended_at", "updated", "log", "runtime", "pid",
                 "slurm_id", "partition", "host", "loss", "saved_step", "reason")

MACHINES, LOCK = {}, threading.Lock()


def _indices(value) -> tuple:
    if value in (None, "", "all", "*"):
        return ()
    if isinstance(value, int):
        return (value,)
    parts = value if isinstance(value, (list, tuple)) else str(value).replace(" ", ",").split(",")
    try:
        return tuple(int(p) for p in parts if str(p).strip())
    except ValueError:
        return ()


@dataclass(frozen=True)
class Resources:
    gpus: int = 0
    nodes: int = 1
    devices: tuple = ()
    share: bool = False
    flexible: bool = False

    @classmethod
    def from_spec(cls, spec: dict = None, params: dict = None, default_gpus: int = 0) -> "Resources":
        flat = {**((spec or {}).get("options") or {}), **(spec or {}),
                **{k: v for k, v in (params or {}).items() if k not in ("options", "spec")},
                **((params or {}).get("options") or {})}
        device = str(flat.get("device") or "").lower()
        pin = _indices(flat.get("gpus")) or _indices(device.rsplit(":", 1)[1] if ":" in device else "")
        if device in ("cpu", "mps"):
            pin, gpus = (), 0
        else:
            gpus = int(flat.get("device_count") or flat.get("num_devices") or flat.get("gpus_per_node") or 0) or len(pin) or default_gpus
        if pin and gpus != len(pin):
            raise ValueError(f"'gpus={flat.get('gpus')}' pins {len(pin)} devices, which cannot be reconciled with device_count={gpus}")
        share = str(flat.get("share") or flat.get("force")).strip().lower() in ("1", "true", "yes", "on", "force", "share")
        raw_nodes = flat.get("num_nodes") or flat.get("nodes") or flat.get("nodes_count") or 1
        nodes = 0 if str(raw_nodes).strip().lower() == "auto" else int(raw_nodes)
        return cls(gpus=gpus, nodes=nodes, devices=pin,
                   share=share, flexible=not pin and not (flat.get("device_count") or flat.get("num_devices") or flat.get("gpus_per_node")))

    @property
    def is_cpu(self) -> bool:
        return self.gpus == 0

    @property
    def total(self) -> int:
        return self.gpus * max(1, self.nodes)

    def as_dict(self) -> dict:
        return {"gpus": self.gpus, "nodes": self.nodes, "devices": list(self.devices),
                "share": self.share, "cpu": self.is_cpu, "flexible": self.flexible}

    def __str__(self) -> str:
        if self.is_cpu:
            return "cpu"
        size = f"{self.gpus}gpu" + (f"@{','.join(map(str, self.devices))}" if self.devices else "")
        return size if self.nodes == 1 else f"{self.nodes}x{size}"


@dataclass
class Grant:
    devices: tuple = ()
    cpu: bool = False
    shared: bool = False

    @property
    def visible(self) -> str:
        return ",".join(map(str, self.devices))


class Slots:
    def __init__(self, gpus: list = None, max_cpu_jobs: int = None):
        self.gpus = list(gpus or [])
        self.max_cpu_jobs = max(1, int(env_variables.JOBS_MAX_CPU if max_cpu_jobs is None else max_cpu_jobs))
        self.held, self.cpu = {}, {}

    @property
    def indices(self) -> list:
        return [g["index"] for g in self.gpus]

    @property
    def free_gpus(self) -> list:
        return [i for i in self.indices if not self.held.get(i)]

    def grant(self, job_id: str, wanted: Resources) -> Grant | None:
        if wanted.is_cpu:
            if len(self.cpu) >= self.max_cpu_jobs:
                return None
            self.cpu[job_id] = True
            return Grant(cpu=True)
        if not self.gpus:
            return Grant()
        need = list(wanted.devices)
        if need:
            if not wanted.share and any(self.held.get(i) for i in need):
                return None
        else:
            free = self.free_gpus
            if len(free) >= wanted.total:
                need = free[:wanted.total]
            elif wanted.share:
                need = (free + [i for i in self.indices if i not in free])[:wanted.total]
            elif wanted.flexible and free:
                need = free
            else:
                return None
        crowded = any(self.held.get(i) for i in need)
        for i in need:
            self.held.setdefault(i, set()).add(job_id)
        return Grant(devices=tuple(need), shared=crowded)

    def release(self, job_id: str, grant: Grant):
        for i in grant.devices:
            if holders := self.held.get(i):
                holders.discard(job_id)
                if not holders:
                    self.held.pop(i, None)
        self.cpu.pop(job_id, None)

    def usage(self) -> dict:
        return {"gpus": [{"index": g["index"], "name": g.get("name"), "jobs": sorted(self.held.get(g["index"], ()))} for g in self.gpus],
                "cpu_jobs": sorted(self.cpu), "max_cpu_jobs": self.max_cpu_jobs}


def nvidia_gpus() -> list:
    from matformer.utils.gpu import accelerator
    return accelerator.system_gpus()


def _fmt_ts(ts) -> str:
    return str(ts).replace("T", " ")[:19] if ts else ""


def _fmt_duration(seconds) -> str:
    if seconds is None:
        return ""
    h, rem = divmod(max(0, int(round(float(seconds)))), 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m}m {s}s" if h else (f"{m}m {s}s" if m else f"{s}s")


def _parse_iso(ts):
    try:
        return datetime.fromisoformat(str(ts)) if ts else None
    except ValueError:
        return None


def _clip_reason(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[: max_chars - 1]
    if " " in cut and cut.rfind(" ") >= max_chars // 2:
        cut = cut[: cut.rfind(" ")]
    return cut.rstrip(" ,;:") + "…"


def parse_failure_reason(log_path, fallback_error=None, max_chars: int = 400) -> str:
    lines = []
    if log_path and (path := Path(log_path)).is_file():
        try:
            size = path.stat().st_size
            with open(path, "rb") as fh:
                if size > env_variables.JOBS_FAILURE_SCAN_BYTES:
                    fh.seek(size - env_variables.JOBS_FAILURE_SCAN_BYTES)
                raw = fh.read().decode("utf-8", errors="replace")
            lines = [c for ln in raw.splitlines() if (c := _RANK_RE.sub("", _ANSI_RE.sub("", ln)).strip())]
        except OSError:
            pass
    for pat in (_EXC_LINE_RE, _ERR_PREFIX_RE):
        if hit := next((ln for ln in reversed(lines) if pat.match(ln)), None):
            return _clip_reason(hit, max_chars)
    if fallback_error:
        return _clip_reason(str(fallback_error).strip().splitlines()[-1], max_chars)
    for ln in reversed(lines):
        if not ln.startswith(_SKIP_PREFIXES) and not set(ln) <= {"^", "~", "-", "=", " "}:
            return _clip_reason(ln, max_chars)
    return ""


def format_progress(status: str, progress, step, heartbeat: dict = None) -> tuple:
    hb = heartbeat or {}
    hb_n = hb.get("progress") if hb.get("progress") is not None else hb.get("step")
    hb_total = hb.get("progress_total") if hb.get("progress_total") is not None else hb.get("total")
    hb_pct, hb_desc, hb_unit = hb.get("progress_pct"), str(hb.get("progress_desc") or ""), str(hb.get("progress_unit") or "it")
    if hb_total and hb_n is not None:
        pct = round(float(hb_pct) if hb_pct is not None else min(100.0, 100.0 * float(hb_n) / float(hb_total)), 1)
        return f"{pct:.0f}% ({int(hb_n)}/{int(hb_total)})", pct, int(hb_n), int(hb_total), hb_desc
    if hb_pct is not None:
        pct = round(float(hb_pct), 1)
        return f"{pct:.0f}%", pct, (int(hb_n) if hb_n is not None else None), None, hb_desc
    if hb_n is not None and hb_n > 0:
        return f"{int(hb_n)} {hb_unit}", None, int(hb_n), None, hb_desc
    if status == DONE:
        return "100%", 100.0, None, None, hb_desc
    if isinstance(progress, (int, float)) and not isinstance(progress, bool) and progress > 0:
        pct = round(min(100.0, float(progress) * 100.0 if progress <= 1.0 else float(progress)), 1)
        return (f"{pct:.0f}% (step {step})" if step is not None else f"{pct:.0f}%"), pct, None, None, hb_desc
    return (f"step {step}" if step is not None else ""), None, None, None, hb_desc


def slug(text) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(text or "job")).strip("-") or "job"


class Job:
    def __init__(self, kind: str, name: str, project: str = "", spec: dict = None,
                 entry: str = TRAINING, resources: Resources = None, needs=(), force: bool = False,
                 machine: str = "local", group: str = "", request: dict = None, id: str = None,
                 folder: str = "default"):
        self.id = id or f"{slug(name)}-{datetime.now():%y%m%d%H%M%S}"
        self.kind, self.name, self.project, self.folder = kind, name or kind, project or kind, str(folder or "default")
        self.spec, self.entry, self.request = dict(spec or {}), entry or "", dict(request or {})
        wanted = resources or Resources.from_spec(self.spec, self.request)
        self.resources = replace(wanted, share=True) if force else wanted
        self.needs, self.group, self.machine = [str(o) for o in (needs or [])], group, machine
        self.status, self.progress, self.step, self.exit_code = QUEUED, 0, None, None
        self.error, self.failure_reason, self.run = None, "", None
        self.created = self.updated = datetime_now()
        self.started = self.started_at = self.ended_at = self.pid = self._on_change = self.proc = self.grant = None
        self.log, self.runtime, self.heartbeat_name = str(ROOT / f"{self.id}.log"), str(ROOT / self.id), STATUS_FILE
        self.slurm_id, self.partition, self.host = "", self.request.get("partition") or "", ""
        self.loss = self.saved_step = self.seconds_left = None
        self.reason, self.problems = "", []

    def __repr__(self):
        return f"<Job {self.id} {self.status} {self.resources}>"

    @property
    def live(self) -> bool:
        return self.status in LIVE

    @property
    def finished(self) -> bool:
        return self.status in FINISHED

    def set(self, **fields) -> "Job":
        now, status = datetime_now(), fields.get("status")
        if status == RUNNING and self.started_at is None:
            ts = fields.get("started_at") or fields.get("started") or now
            fields["started_at"] = fields["started"] = ts
        if status in FINISHED and self.ended_at is None and not fields.get("ended_at"):
            fields["ended_at"] = now
        if status == FAILED and not fields.get("failure_reason") and not self.failure_reason:
            fields["failure_reason"] = parse_failure_reason(self.log, fields.get("error") or self.error)
        vars(self).update(fields, updated=now)
        if self._on_change is not None:
            try:
                self._on_change()
            except Exception:
                pass
        broadcast("job", self.public())
        return self

    def publish(self):
        broadcast("job", self.public())

    def again(self, **changes) -> "Job":
        return Job(self.kind, self.name, self.project, self.spec, self.entry, needs=self.needs,
                   machine=self.machine, group=self.group, request=self.request,
                   resources=self.resources, folder=self.folder, **changes)

    def addressed(self, job_id: str) -> "Job":
        self.id = job_id
        self.log, self.runtime = str(ROOT / f"{job_id}.log"), str(ROOT / job_id)
        return self

    def finish(self, exit_code: int = 0):
        self.exit_code, ended = exit_code, datetime_now()
        if self.status in (CANCELLING, CANCELLED):
            return self.set(status=CANCELLED, ended_at=ended)
        if exit_code == 0:
            return self.set(status=DONE, progress=1, ended_at=ended)
        reason = parse_failure_reason(self.log, self.error)
        return self.set(status=FAILED, ended_at=ended, failure_reason=reason, error=self.error or reason or f"exit code {exit_code}")

    def prepare(self):
        Path(self.runtime).mkdir(parents=True, exist_ok=True)
        Path(self.log).parent.mkdir(parents=True, exist_ok=True)

    @property
    def control_path(self) -> Path:
        return Path(self.runtime) / CONTROL_FILE

    def send(self, payload: dict) -> dict:
        cmd = payload.get("cmd", "save")
        send_command(Path(self.runtime), cmd, **{k: v for k, v in payload.items() if k not in ("id", "cmd")})
        return {"msg": f"{cmd} sent to {self.id}", "control": str(self.control_path)}

    def mailbox(self) -> dict:
        read = lambda n: read_json(Path(self.runtime) / n) or {}
        return {"heartbeat": read(self.heartbeat_name), "saved": read(SAVED_FILE),
                "result": read(RESULT_FILE), "control": read(CONTROL_FILE)}

    def read_log(self, maximum: int = None, offset: int = None) -> tuple[str, int]:
        maximum = env_variables.JOBS_LOG_BYTES if maximum is None else maximum
        path = Path(self.log)
        if not path.is_file():
            return "", 0
        size = path.stat().st_size
        with open(path, "rb") as fh:
            if offset is None:
                if size > maximum:
                    fh.seek(size - maximum)
                return fh.read().decode("utf-8", errors="replace"), size
            pos = max(0, int(offset))
            if pos >= size:
                return "", size
            fh.seek(pos)
            data = fh.read(maximum) if maximum and maximum > 0 else fh.read()
            return data.decode("utf-8", errors="replace"), pos + len(data)

    def tail(self, maximum: int = None) -> str:
        return self.read_log(maximum)[0]

    def _read_heartbeat(self) -> dict:
        return (read_json(Path(self.runtime) / self.heartbeat_name) or {}) if self.runtime else {}

    def public(self) -> dict:
        hb = self._read_heartbeat()
        prog_text, prog_pct, prog_n, prog_total, prog_desc = format_progress(self.status, self.progress, self.step, hb)
        step = self.step if self.step is not None else hb.get("step")
        now_dt, t_start, t_end = datetime.now(), _parse_iso(self.started_at), _parse_iso(self.ended_at)
        elapsed_sec = (max(0.0, ((t_end or now_dt) - t_start).total_seconds()) if t_start is not None
                       else (float(hb["elapsed_seconds"]) if hb.get("elapsed_seconds") is not None else None))
        eta_sec = None
        if self.status in LIVE:
            if hb.get("progress_eta") is not None:
                eta_sec = float(hb["progress_eta"])
            elif self.seconds_left is not None and float(self.seconds_left) > 0:
                eta_sec = float(self.seconds_left)
            elif elapsed_sec is not None and prog_pct is not None and 0.5 <= float(prog_pct) < 100.0:
                eta_sec = elapsed_sec * (100.0 - float(prog_pct)) / float(prog_pct)
        eta_at = _fmt_ts((now_dt + timedelta(seconds=eta_sec)).isoformat(timespec="seconds")) if (eta_sec and eta_sec > 0) else ""
        out = {
            "id": self.id, "kind": self.kind, "name": self.name, "project": self.project, "folder": self.folder,
            "status": self.status, "progress": prog_text, "progress_pct": prog_pct, "progress_n": prog_n,
            "progress_total": prog_total, "progress_desc": prog_desc, "elapsed": _fmt_duration(elapsed_sec),
            "eta": _fmt_duration(eta_sec), "eta_at": eta_at, "step": step, "run": self.run, "group": self.group,
            "needs": list(self.needs), "created": self.created, "started_at": self.started_at, "ended_at": self.ended_at,
            "started": _fmt_ts(self.started_at), "ended": _fmt_ts(self.ended_at), "updated": self.updated,
            "exit": self.exit_code, "error": self.error, "failure_reason": self.failure_reason, "log": self.log,
            "runtime": self.runtime, "machine": self.machine, "cluster": self.machine == "cluster",
            "resources": self.resources.as_dict(), "force": self.resources.share,
            "held": list(self.grant.devices) if self.grant else [], "entry": self.entry,
            "slurm_id": self.slurm_id, "partition": self.partition, "host": self.host, "loss": self.loss,
            "saved_step": self.saved_step, "seconds_left": self.seconds_left, "reason": self.reason, "problems": self.problems,
        }
        if wid := (self.request.get("wizard_id") or self.spec.get("wizard_id")):
            out["wizard_id"] = wid
            ans = self.request.get("wizard_answers") if "wizard_answers" in self.request else self.spec.get("wizard_answers")
            if ans is not None:
                out["wizard_answers"] = ans
        return out

    def to_record(self) -> dict:
        return {
            "id": self.id, "kind": self.kind, "name": self.name, "project": self.project, "folder": self.folder,
            "needs": list(self.needs), "group": self.group, "machine": self.machine, "entry": self.entry,
            "spec": self.spec, "request": self.request, "resources": self.resources.as_dict(),
            **{k: getattr(self, k) for k in _RECORD_EXTRA},
        }

    @classmethod
    def from_record(cls, rec: dict) -> "Job":
        rr = rec.get("resources") or {}
        job = cls(
            kind=rec.get("kind") or "job", name=rec.get("name") or rec.get("id") or "job",
            project=rec.get("project") or "", spec=rec.get("spec") or {}, entry=rec.get("entry") or "",
            resources=Resources(gpus=int(rr.get("gpus") or 0), devices=tuple(rr.get("devices") or ()),
                                nodes=int(rr.get("nodes") or 1), share=bool(rr.get("share", False)),
                                flexible=bool(rr.get("flexible", False))),
            needs=rec.get("needs") or (), machine=rec.get("machine") or "local", group=rec.get("group") or "",
            request=rec.get("request") or {}, id=rec.get("id"), folder=rec.get("folder") or "default",
        )
        for k in _RECORD_EXTRA:
            if k in rec and (k not in ("log", "runtime", "created", "updated") or rec[k]):
                setattr(job, k, rec[k])
        job.status = rec.get("status") or DONE
        job.failure_reason = rec.get("failure_reason") or ""
        job.started_at = job.started = rec.get("started_at") or rec.get("started")
        job.slurm_id, job.partition, job.host, job.reason = (
            rec.get("slurm_id") or "", rec.get("partition") or "", rec.get("host") or "", rec.get("reason") or ""
        )
        return job


# ── Queue Facade ────────────────────────────────────────────────────────────────────────────────
def machine(name: str = ""):
    from matformer.interface.server.machine import SlurmCluster, StandaloneMachine, settings
    name = name or settings()["backend"]
    with LOCK:
        if name not in MACHINES:
            MACHINES[name] = SlurmCluster() if name == "cluster" else StandaloneMachine()
        return MACHINES[name]


def cluster_available() -> bool:
    from matformer.utils import slurm
    return slurm.available()


def machines() -> dict:
    found = {"local": machine("local")}
    if cluster_available():
        found["cluster"] = machine("cluster")
    return found


def _merged_slurm_request(spec: dict, params: dict | None = None) -> dict:
    from matformer.utils import slurm
    yaml_slurm = slurm.extract_slurm_config(spec)
    out = dict(params or {})
    if yaml_slurm:
        out = {**yaml_slurm, **out, "slurm": {**yaml_slurm, **(out.get("slurm") or {})}}
    return out


def machine_for(params: dict = None):
    flat = {**(params or {}), **((params or {}).get("options") or {}), **((params or {}).get("slurm") or {})}
    backend = str(flat.get("backend") or "").lower()
    wants_cluster = bool(flat.get("partition") or (params or {}).get("slurm"))
    if backend in ("cluster", "slurm") or (backend not in ("local", "standalone") and wants_cluster and cluster_available()):
        return machine("cluster")
    return machine("local") if backend in ("local", "standalone") else machine()


def enqueue(kind: str, name: str, project: str = "", spec: dict = None, entry: str = TRAINING,
            needs=(), force: bool = False, group: str = "", machine_name: str = "",
            request: dict = None, resources: Resources = None, default_gpus: int = None,
            folder: str = "default") -> Job:
    request = dict(request or {})
    target = machine(machine_name) if machine_name else machine_for(request)
    quiet = default_gpus if default_gpus is not None else int(kind in GPU_KINDS)
    return target.submit(Job(
        kind, name, project, spec=spec, entry=entry, needs=needs, force=force, group=group,
        machine=target.name, request=request, folder=folder,
        resources=resources or Resources.from_spec(spec, request, default_gpus=quiet),
    ))


def submit_python_job(name: str, entrypoint: str, payload: dict = None, *, gpus: int = 0,
                      kind: str = "job", folder: str = "default", project: str = "",
                      needs=(), force: bool = False, machine_name: str = "", request: dict = None) -> Job:
    if ":" not in (entrypoint or ""):
        raise ValueError(f"entrypoint must be 'module:function', got {entrypoint!r}")
    return enqueue(kind, name, project or kind, spec=dict(payload or {}), entry=entrypoint, needs=needs,
                   force=force, machine_name=machine_name, request=request,
                   resources=Resources(gpus=max(0, int(gpus or 0))), folder=folder)


def _live_session_blocking(target, job: Job) -> bool:
    if job.status != QUEUED or job.resources.gpus <= 0 or job.resources.share:
        return False
    with target.lock:
        return any(j.kind == "session" and j.live and j.grant and j.grant.devices for j in target.jobs.values())


def _validate_config_paths(configs: list[str]) -> list[str]:
    resolved = []
    for raw in configs:
        p = Path(matformer_assets.expand(str(raw))).expanduser()
        if not p.is_file():
            raise FileNotFoundError(
                f"Training config not found: '{raw}' (resolved: '{p.resolve(strict=False)}'). "
                "Pass an existing absolute path or use $CONFIGS/... / $MATFORMER_ASSETS/..."
            )
        resolved.append(str(p.resolve()))
    return resolved


def training_spec(params: dict) -> tuple:
    configs = params.get("config") or []
    configs = [configs] if isinstance(configs, str) else list(configs)
    name = params.get("name") or (Path(configs[-1]).stem if configs else "training")
    project = params.get("project", "server")
    spec = {k: v for k, v in params.items() if k not in ("name", "project")}
    spec["config"] = configs
    spec["overrides"] = list(spec.get("overrides") or []) + [f"training.run_name={name}", f"training.project_name={project}"]
    return spec, name, project


def sweep_of(spec: dict) -> list:
    from matformer.training import launch
    try:
        points = launch.build_configs(spec.get("config"), spec.get("overrides"), spec.get("options")).sweep_points(spec.get("sweep"))
    except Exception:
        return []
    return points if len(points) > 1 else []


def _training(name: str, project: str, spec: dict, params: dict, target, group: str = "") -> Job:
    overrides = list(spec.get("overrides") or [])
    if group:
        overrides += [f"training.run_name={name}", f"training.project_name={project}", f"training.sweep_group={group}"]
    return enqueue("training", name, project, dict(spec, overrides=overrides), group=group, machine_name=target.name, request=params)


def submit_training(params: dict) -> dict:
    spec, name, project = training_spec(params)
    if spec.get("config"):
        spec["config"] = _validate_config_paths(spec["config"])
    eff_params = _merged_slurm_request(spec, params)
    target, points = machine_for(eff_params), sweep_of(spec)
    if not points:
        queued = [_training(name, project, spec, eff_params, target)]
        out = {"run": queued[0].id, "jobs": [queued[0].id], "msg": f"queued {queued[0].id}"}
    else:
        queued = [_training(f"{name}-{pt.name}", project, {**spec, "sweep": str(pt.index), "name": f"{name}-{pt.name}"}, eff_params, target, group=name) for pt in points]
        out = {"run": queued[0].id, "jobs": [j.id for j in queued], "sweep": name, "runs": len(queued),
               "msg": f"queued sweep '{name}' ({len(queued)} runs)"}
    if any(_live_session_blocking(target, j) for j in queued):
        if not points:
            out["msg"] += " (waiting on active live session)"
        out["blocked_by_session"] = True
        out["warning"] = ("Sweep runs were" if points else "Training was") + (
            " queued, but cannot start yet because a live model session is holding the GPU.\n"
            "Unload the live model from the top bar when you want training to begin."
        )
    return out


def submit_task(spec: dict, name: str = None, project: str = None, **request) -> Job:
    mode = spec.get("mode") or "annotate"
    if mode not in TASK_MODES:
        raise ValueError(f"unknown task mode '{mode}' ({', '.join(TASK_MODES)})")
    if mode == "annotate" and not spec.get("input"):
        raise ValueError("annotation needs an input file or MDAT")
    if mode == "text" and not (spec.get("text") or spec.get("texts")):
        raise ValueError("text mode needs text or texts")
    if not spec.get("cfg") and not spec.get("model") and not spec.get("checkpoint"):
        raise ValueError("a task job needs a model, checkpoint, or config files")
    label = name or spec.get("name") or Path(str(spec.get("input") or "task")).stem or "task"
    req = {**{k: spec[k] for k in ("backend", "partition", "time", "account", "qos", "nodes", "gpus", "slurm") if k in spec}, **request}
    req = _merged_slurm_request(spec, req)
    return enqueue("task", label, project or mode, spec, entry=TASK, request=req)


def rows(folder: str = None) -> list:
    found = machine("local").rows(folder=folder)
    if cluster_available():
        cluster = machine("cluster")
        cluster.refresh()
        found += cluster.rows(folder=folder)
    return found


def find(job_id: str) -> tuple:
    for target in machines().values():
        if target.knows(job_id):
            return target, target.get(job_id)
    if cluster_available():
        cluster = machine("cluster")
        cluster.poll()
        if cluster.knows(job_id):
            return cluster, cluster.get(job_id)
    raise KeyError(f"unknown job '{job_id}'")


def remove(job_id: str) -> dict:
    target, job = find(job_id)
    return target.remove(job)


def archive(job_id: str, folder: str = "archive") -> dict:
    target, job = find(job_id)
    return target.archive(job, folder=folder)


def folders() -> list:
    counts = {}
    for target in machines().values():
        for e in target.folders():
            counts[e["folder"]] = counts.get(e["folder"], 0) + int(e["count"])
    return [{"folder": k, "count": counts[k]} for k in sorted(counts, key=lambda k: (0 if k == "default" else 1, k))]


def cancel(job_id: str) -> dict:
    try:
        target, job = find(job_id)
    except KeyError:
        if cluster_available():
            from matformer.utils import slurm
            return {"msg": slurm.cancel(job_id)}
        raise
    return {"msg": target.cancel(job)}


def move(job_id: str, offset=-1) -> dict:
    target, job = find(job_id)
    return {"msg": target.move(job, offset)}


def retry(job_id: str) -> dict:
    target, job = find(job_id)
    if not job.finished:
        raise RuntimeError(f"'{job.id}' is still {job.status}")
    return {"run": target.submit(job.again()).id, "of": job.id}


def command(job_id: str, payload: dict) -> dict:
    target, job = find(job_id)
    return target.command(job, payload)


def log(job_id: str, maximum: int = None, offset: int = None) -> dict:
    target, job = find(job_id)
    res = target.log(job, env_variables.JOBS_LOG_BYTES if maximum is None else maximum, offset=offset)
    return res if isinstance(res, dict) else {"text": res, "offset": len(res.encode("utf-8"))}


def heartbeat(job_id: str) -> dict:
    target, job = find(job_id)
    return target.heartbeat(job)


def usage() -> dict:
    return {name: one.usage() for name, one in machines().items()}


def hold(resources: Resources, name: str, project: str = "session", force: bool = False, machine_name: str = "") -> Job:
    return machine(machine_name).hold(resources, name, project, force=force)


def unhold(job: Job):
    if job is not None:
        machine(job.machine).unhold(job)


def shutdown_all(grace: float = 3.0) -> None:
    with LOCK:
        targets = list(MACHINES.values())
    for target in targets:
        if callable(stop_all := getattr(target, "shutdown", None)):
            stop_all(grace=grace)


atexit.register(shutdown_all)
