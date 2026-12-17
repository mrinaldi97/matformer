# matformer/interface/server/machine.py
import json
import multiprocessing
import os
import signal
import sys
import threading
import time
from pathlib import Path

from matformer.interface.server import jobs as jobs_mod
from matformer.interface.server.core import broadcast, rpc
from matformer.interface.server.jobs import (
    CANCELLED, CANCELLING, DONE, FAILED, FINISHED, INTERRUPTED,
    LIVE, QUEUED, RUNNING, STARTING, TASK, TRAINING, Grant, Job, Resources, Slots, nvidia_gpus,
)
from matformer.training.control import (
    CONTROL_FILE, STATUS_FILE, arm_pdeathsig, datetime_now, read_json, write_atomic_json,
)
from matformer.utils import env_variables

CONTEXT = multiprocessing.get_context("spawn")
SETTINGS = {"max_cpu_jobs": env_variables.JOBS_MAX_CPU, "gpus": "auto", "backend": "local"}
STATES = {
    "RUNNING": RUNNING, "COMPLETING": RUNNING, "RESIZING": RUNNING, "STAGE_OUT": RUNNING,
    "PENDING": QUEUED, "CONFIGURING": STARTING, "REQUEUE_PENDING": QUEUED, "REQUEUED": QUEUED,
    "COMPLETED": DONE, "DONE": DONE, "CANCELLED": CANCELLED,
    "FAILED": FAILED, "TIMEOUT": FAILED, "NODE_FAIL": FAILED, "PREEMPTED": FAILED,
    "BOOT_FAIL": FAILED, "DEADLINE": FAILED, "OUT_OF_MEMORY": FAILED, "GONE": FAILED,
}
_SLURM_SEEN = {}


def settings() -> dict:
    from matformer.interface.server import config
    return {**SETTINGS, **(config().get("jobs") or {})}


def _alive(ident: int, *, group: bool = False) -> bool:
    try:
        (os.killpg if group else os.kill)(int(ident), 0)
        return True
    except PermissionError:
        return True
    except (ProcessLookupError, ValueError, TypeError, OSError):
        return False


def _kill_pgid(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


class Machine:
    name = "local"
    cluster = False
    interval = env_variables.JOBS_POLL_INTERVAL

    def __init__(self, slots: Slots = None, run_loop: bool = True):
        self.slots = slots if slots is not None else Slots()
        self.lock, self._persist_lock = threading.Condition(), threading.Lock()
        self.run_loop, self.thread, self.history_path = run_loop, None, None
        self.jobs, self.queue, self._refreshed = {}, [], 0.0

    def submit(self, job: Job) -> Job:
        with self.lock:
            job.addressed(self._free_id(job.id))
            job._on_change = self._persist
            self.jobs[job.id] = job
            self.queue.append(job.id)
            self._ensure_loop()
            self.lock.notify_all()
        self._persist()
        job.publish()
        return job

    def _free_id(self, wanted: str) -> str:
        found, index = wanted, 2
        while found in self.jobs:
            found, index = f"{wanted}-r{index}", index + 1
        return found

    def get(self, job_id: str) -> Job:
        with self.lock:
            job = self.jobs.get(job_id)
        if job is None:
            raise KeyError(f"unknown job '{job_id}'")
        return job

    def knows(self, job_id: str) -> bool:
        with self.lock:
            return job_id in self.jobs

    def refresh(self):
        with self.lock:
            due = time.time() - self._refreshed >= self.interval
            if due:
                self._refreshed = time.time()
        if due:
            self.poll()

    def rows(self, folder: str = None) -> list:
        with self.lock:
            jobs, order = list(self.jobs.values()), {jid: i for i, jid in enumerate(self.queue)}
        if folder and folder != "all":
            jobs = [j for j in jobs if (j.folder or "default") == folder]
        live = sorted((j for j in jobs if j.status in LIVE), key=lambda j: j.started or "")
        waiting = sorted((j for j in jobs if j.status == QUEUED), key=lambda j: order.get(j.id, len(order)))
        rest = sorted((j for j in jobs if j.status in FINISHED), key=lambda j: j.updated, reverse=True)
        return [j.public() for j in live + waiting + rest]

    def remove(self, job: Job) -> dict:
        with self.lock:
            if job.live or job.status == QUEUED:
                raise RuntimeError(f"cannot remove active job '{job.id}' ({job.status}); cancel it first")
            self.jobs.pop(job.id, None)
            if job.id in self.queue:
                self.queue.remove(job.id)
        self._persist()
        broadcast("job_removed", {"id": job.id})
        return {"removed": job.id, "msg": f"removed {job.id}"}

    def archive(self, job: Job, folder: str = "archive") -> dict:
        if not (target := str(folder or "").strip()):
            raise ValueError("folder must be a non-empty name")
        return job.set(folder=target).public()

    def folders(self) -> list:
        with self.lock:
            counts = {}
            for j in self.jobs.values():
                if j.kind != "session":
                    k = j.folder or "default"
                    counts[k] = counts.get(k, 0) + 1
        return [{"folder": k, "count": counts[k]} for k in sorted(counts, key=lambda k: (0 if k == "default" else 1, k))]

    def _init_history(self, history_path=None, persist: bool | None = None, filename: str = "jobs_history.json"):
        use_persist = (history_path is not None) or (self.run_loop if persist is None else bool(persist))
        self.history_path = Path(history_path) if history_path is not None else ((jobs_mod.ROOT / filename) if use_persist else None)
        if self.history_path is not None:
            self._load_history()

    def _reconcile_loaded_job(self, job: Job) -> bool:
        return False

    def _persist(self):
        if self.history_path is None:
            return
        with self.lock:
            all_jobs = [j for j in self.jobs.values() if j.kind != "session"]
        active = [j for j in all_jobs if not j.finished]
        finished = sorted((j for j in all_jobs if j.finished), key=lambda j: j.updated or "", reverse=True)
        records = [j.to_record() for j in active + finished[:max(1, int(env_variables.JOBS_HISTORY_MAX))]]
        with self._persist_lock:
            write_atomic_json(self.history_path, records)

    def _load_history(self):
        raw = read_json(self.history_path) if self.history_path else None
        if not isinstance(raw, list):
            return
        dirty = False
        with self.lock:
            for rec in raw:
                if isinstance(rec, dict) and rec.get("id"):
                    job = Job.from_record(rec)
                    job._on_change = self._persist
                    if self._reconcile_loaded_job(job):
                        dirty = True
                    self.jobs[job.id] = job
        if dirty:
            self._persist()

    def running(self) -> list:
        with self.lock:
            return [j for j in self.jobs.values() if j.live]

    def queued(self) -> list:
        with self.lock:
            return [self.jobs[jid] for jid in self.queue if jid in self.jobs]

    def cancel(self, job: Job) -> str:
        with self.lock:
            if job.status == QUEUED:
                if job.id in self.queue:
                    self.queue.remove(job.id)
                action = "queued"
            elif job.live:
                job.set(status=CANCELLING)
                action = "live"
            else:
                return f"{job.id} is already {job.status}"
        if action == "queued":
            self.release(job)
            job.set(status=CANCELLED)
            return f"cancelled {job.id}"
        self.stop(job)
        return f"aborting {job.id}"

    def move(self, job: Job, offset: int) -> str:
        with self.lock:
            if job.id not in self.queue:
                return f"{job.id} is not waiting"
            at = self.queue.index(job.id)
            to = min(max(0, at + int(offset)), len(self.queue) - 1)
            self.queue.insert(to, self.queue.pop(at))
            text = f"{job.id} is position {to + 1} of {len(self.queue)}"
        job.publish()
        return text

    def command(self, job: Job, payload: dict) -> dict:
        return job.send(payload)

    def log(self, job: Job, maximum: int = None, offset: int = None) -> dict:
        text, next_offset = job.read_log(env_variables.JOBS_LOG_BYTES if maximum is None else maximum, offset=offset)
        return {"text": text, "offset": next_offset}

    def heartbeat(self, job: Job) -> dict:
        return {"job": job.public(), **job.mailbox()}

    def hold(self, resources: Resources, name: str, project: str = "session", force: bool = False) -> Job:
        job = Job("session", name, project, resources=resources, force=force, entry="", machine=self.name)
        with self.lock:
            if (grant := self.slots.grant(job.id, job.resources)) is None:
                raise RuntimeError(f"{self.name}: {job.resources} are busy (free: {self.slots.free_gpus or 'none'}); force to overlap")
            self.jobs[job.id] = job
        job.grant = grant
        return job.set(status=RUNNING)

    def unhold(self, job: Job):
        self.release(job)
        job.set(status=DONE, progress=1)
        with self.lock:
            self.jobs.pop(job.id, None)

    def release(self, job: Job):
        if job.grant:
            with self.lock:
                self.slots.release(job.id, job.grant)
            job.grant = None

    def usage(self) -> dict:
        return {"machine": self.name, "queued": len(self.queue), **self.slots.usage()}

    def _ensure_loop(self):
        if self.run_loop and (self.thread is None or not self.thread.is_alive()):
            self.thread = threading.Thread(target=self._run_loop, name=f"{self.name}-queue", daemon=True)
            self.thread.start()

    def _run_loop(self):
        while True:
            try:
                self.dispatch()
                self.poll()
            except Exception as problem:
                print(f"matformer-server[{self.name}]: queue tick failed ({type(problem).__name__}: {problem})", file=sys.stderr, flush=True)
            with self.lock:
                self.lock.wait(self.interval)

    def dispatch(self):
        with self.lock:
            starting = []
            for job_id in list(self.queue):
                job = self.jobs[job_id]
                if job.status != QUEUED or not self.deps_met(job) or (grant := self.acquire(job)) is None:
                    continue
                self.queue.remove(job_id)
                job.grant = grant
                starting.append(job)
        for job in starting:
            try:
                self.start(job)
            except Exception as problem:
                self.release(job)
                job.set(status=FAILED, error=f"{type(problem).__name__}: {problem}")

    def deps_met(self, job: Job) -> bool:
        return all(self.jobs[nid].status == DONE for nid in job.needs if nid in self.jobs)

    def acquire(self, job: Job) -> Grant:
        return self.slots.grant(job.id, job.resources)

    def start(self, job: Job):
        raise NotImplementedError

    def stop(self, job: Job):
        raise NotImplementedError

    def poll(self):
        for job in self.queued():
            if dead := [self.jobs[n] for n in job.needs if n in self.jobs and self.jobs[n].status in (FAILED, CANCELLED)]:
                with self.lock:
                    if job.id in self.queue:
                        self.queue.remove(job.id)
                job.set(status=FAILED, error=f"'{dead[0].id}' did not finish")


class StandaloneMachine(Machine):
    name = "local"

    def __init__(self, slots: Slots = None, cfg: dict = None, run_loop: bool = True,
                 history_path=None, persist: bool | None = None):
        cfg = cfg or settings()
        super().__init__(slots if slots is not None else Slots(inventory(cfg), cfg["max_cpu_jobs"]), run_loop=run_loop)
        self.watches, self._inventoried, self._hb_mtimes = RunWatch(), time.time(), {}
        self._init_history(history_path=history_path, persist=persist, filename="jobs_history.json")

    def _reconcile_loaded_job(self, job: Job) -> bool:
        if job.status in (QUEUED, STARTING, RUNNING, CANCELLING) and not (job.pid and _alive(job.pid)):
            job.status = INTERRUPTED
            job.ended_at = job.ended_at or job.updated or datetime_now()
            job.failure_reason = job.failure_reason or "interrupted (server restarted)"
            job.error = job.error or job.failure_reason
            job.pid = None
            return True
        return False

    def start(self, job: Job):
        if job.resources.nodes > 1:
            raise RuntimeError(f"{job.resources.nodes} nodes need a cluster: submit with backend='cluster'")
        job.prepare()
        job.set(status=STARTING)
        threading.Thread(target=self._execute, args=(job,), name=f"job-{job.id}", daemon=True).start()

    def _execute(self, job: Job):
        ready = CONTEXT.Event()
        proc = CONTEXT.Process(target=_child, name=f"job-{job.id}",
                               args=(job.spec, job.entry, job.log, job.runtime, job.grant.visible if job.grant else "", ready, os.getpid()))
        proc.start()
        with self.lock:
            job.proc, job.pid, job._pgid = proc, proc.pid, proc.pid
            cancelled = job.status == CANCELLING
        ready.wait(5)
        with self.lock:
            cancelled = cancelled or job.status == CANCELLING
            if not cancelled:
                job.set(status=RUNNING)
        if cancelled:
            self.stop(job)
        proc.join()
        if (pgid := getattr(job, "_pgid", None)) and _alive(pgid, group=True):
            _kill_pgid(pgid, signal.SIGKILL)
        job.proc = job.pid = None
        self._hb_mtimes.pop(job.id, None)
        self.watches.forget(job)
        self.release(job)
        job.finish(proc.exitcode or 0)

    def stop(self, job: Job):
        kill_session(job.proc, pgid=getattr(job, "_pgid", None), blocking=False)

    def shutdown(self, grace: float = 3.0):
        with self.lock:
            live = [j for j in self.jobs.values() if j.live or j.proc is not None]
            for job in live:
                if job.live:
                    job.set(status=CANCELLING)
        for job in live:
            kill_session(job.proc, pgid=getattr(job, "_pgid", None), grace=grace, blocking=True)

    def poll(self):
        super().poll()
        if not self.slots.gpus and time.time() - self._inventoried > 60:
            self._inventoried = time.time()
            self.slots.gpus = inventory(settings())
        for job in self.running():
            self.watches.update(job)
            self._poll_heartbeat(job)

    def _poll_heartbeat(self, job: Job):
        if not job.runtime:
            return
        hb_path = Path(job.runtime) / job.heartbeat_name
        try:
            mtime = hb_path.stat().st_mtime
        except OSError:
            return
        if self._hb_mtimes.get(job.id) == mtime:
            return
        self._hb_mtimes[job.id] = mtime
        hb = read_json(hb_path) or {}
        pct, step = hb.get("progress_pct"), hb.get("step")
        total = hb.get("progress_total") if hb.get("progress_total") is not None else hb.get("total")
        n_val = hb.get("progress") if hb.get("progress") is not None else step
        if pct is not None:
            job.progress = min(1.0, float(pct) / 100.0)
        elif total and n_val is not None and float(total) > 0:
            job.progress = min(1.0, float(n_val) / float(total))
        if step is not None:
            job.step = step
        if hb.get("progress_eta") is not None:
            job.seconds_left = float(hb["progress_eta"])
        job.publish()


class SlurmCluster(Machine):
    name = "cluster"
    cluster = True
    interval = env_variables.SLURM_POLL_INTERVAL

    def __init__(self, slots=None, run_loop: bool = True, history_path=None, persist: bool | None = None):
        super().__init__(slots=slots, run_loop=run_loop)
        self._init_history(history_path=history_path, persist=persist, filename="cluster_jobs_history.json")

    def acquire(self, job: Job) -> Grant:
        return Grant()

    def start(self, job: Job):
        from matformer.utils import slurm
        answer = slurm.submit_training(
            job.spec, self.request_for(job), name=job.name,
            entry=job.entry or TRAINING, matformer_id=job.id,
        )
        if answer.get("error"):
            raise RuntimeError(answer["error"])
        assigned = str(answer.get("run") or job.id)
        if assigned != job.id:
            with self.lock:
                self.jobs.pop(job.id, None)
                job.id = assigned
                self.jobs[job.id] = job
        job.slurm_id = str(answer.get("slurm_id") or "")
        job.partition = answer.get("partition") or job.partition
        self._attach_runtime(job)
        job.log = str(slurm.job_dir(job.id) / "job.out")
        job.set(status=QUEUED, problems=answer.get("problems") or [])

    def request_for(self, job: Job) -> dict:
        params = {**(job.request or {}), "gpus": job.resources.gpus}
        if job.resources.nodes > 0:
            params["nodes"] = job.resources.nodes
        elif "nodes" not in params and "nodes_count" not in params:
            params["nodes"] = "auto"
        parents = [self.jobs[n].slurm_id for n in job.needs if n in self.jobs and self.jobs[n].slurm_id]
        if parents and len(parents) == len(job.needs):
            existing = params.get("depends_on") or []
            params["depends_on"] = [*(existing if isinstance(existing, list) else [existing]), *parents]
        return params

    def stop(self, job: Job):
        from matformer.utils import slurm
        slurm.cancel(job.id if slurm.tracked().get(job.id) else (job.slurm_id or job.id))

    def command(self, job: Job, payload: dict) -> dict:
        from matformer.utils import slurm
        return slurm.command(job.id if slurm.tracked().get(job.id) else (job.slurm_id or job.id),
                             payload.get("cmd", "save"),
                             **{k: v for k, v in payload.items() if k not in ("id", "cmd")})

    def log(self, job: Job, maximum: int = None, offset: int = None) -> dict:
        maximum = env_variables.JOBS_LOG_BYTES if maximum is None else maximum
        if job.log and Path(job.log).is_file():
            return super().log(job, maximum, offset=offset)
        from matformer.utils import slurm
        text = slurm.log_text(job.id if slurm.tracked().get(job.id) else (job.slurm_id or job.id), maximum)
        return {"text": text, "offset": len(text.encode("utf-8"))}

    def poll(self):
        super().poll()
        from matformer.utils import slurm
        try:
            slurm.maintain(apply_chains=True)
            rows = slurm.status(fast=True)
        except Exception:
            return
        for row in rows:
            job = self.jobs.get(row["matformer_id"]) or self._adopt(row)
            state = STATES.get(str(row.get("state", "")).upper(), QUEUED)
            step, total = row.get("step"), row.get("total")
            progress = min(0.99, step / total) if (step and total) else job.progress
            host, sid = row.get("host") or "", str(row.get("slurm_id") or "")
            sig = (state, step, row.get("saved_step"), row.get("seconds_left"), host, sid)
            if _SLURM_SEEN.get(job.id) != sig:
                _SLURM_SEEN[job.id] = sig
                broadcast("slurm_job", _slurm_row_public(row))
            if (job.status, job.step, job.progress, job.host, job.slurm_id) == (state, step, progress, host, sid):
                continue
            job.set(status=state, step=step, progress=progress, host=host, slurm_id=sid,
                    loss=row.get("loss"), saved_step=row.get("saved_step"),
                    seconds_left=row.get("seconds_left"), reason=row.get("reason") or "")

    def _adopt(self, row: dict) -> Job:
        job = Job("training", row.get("name") or row["matformer_id"], row.get("partition") or "cluster",
                  entry="", machine=self.name, id=row["matformer_id"],
                  resources=Resources(gpus=int(row.get("gpus") or 0), nodes=int(row.get("nodes") or 1)))
        job.slurm_id, job.partition, job.log = str(row.get("slurm_id") or ""), row.get("partition") or "", row.get("log") or ""
        job._on_change = self._persist
        self._attach_runtime(job)
        with self.lock:
            self.jobs[job.id] = job
        self._persist()
        return job

    def _attach_runtime(self, job: Job):
        from matformer.utils import slurm
        job.runtime, job.heartbeat_name = str(slurm.job_dir(job.id)), STATUS_FILE


def inventory(cfg: dict) -> list:
    declared = str(cfg.get("gpus", "auto"))
    if declared != "auto":
        return [{"index": i, "name": f"gpu{i}"} for i in range(max(0, int(declared)))]
    return [{"index": g["index"], "name": g["name"]} for g in nvidia_gpus()]


def _write_spec_file(runtime: str, spec: dict) -> str:
    os.makedirs(runtime, exist_ok=True)
    spec_path = os.path.join(runtime, "spec.json")
    fd = os.open(spec_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(spec, fh, default=str)
    os.chmod(spec_path, 0o600)
    return spec_path


def _child(spec: dict, entry: str, log_path: str, runtime: str, devices: str, ready=None, parent_pid: int | None = None):
    os.environ.update(MATFORMER_SERVER="0", MATFORMER_CONTROL=os.path.join(runtime, CONTROL_FILE),
                      MATFORMER_STATUS=os.path.join(runtime, STATUS_FILE))
    if devices:
        from matformer.utils.gpu import accelerator
        accelerator.set_visible_devices(devices, overwrite=True)
    os.setsid()
    arm_pdeathsig(signal.SIGKILL, parent_pid)
    if ready is not None:
        ready.set()
    with open(log_path, "a", buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        os.environ["MATFORMER_JOB_SPEC_FILE"] = _write_spec_file(runtime, spec)
        os.environ.pop("MATFORMER_JOB_SPEC", None)
        if entry == TRAINING:
            os.execv(sys.executable, [sys.executable, "-m", "matformer.training.launch"])
        if entry == TASK:
            os.execv(sys.executable, [sys.executable, "-m", "matformer.tasks.launch"])
        module, _, function = entry.partition(":")
        getattr(__import__(module, fromlist=[function]), function)(spec)


def kill_session(proc, *, pgid: int | None = None, grace: float = None, blocking: bool = False):
    grace = env_variables.JOBS_KILL_GRACE if grace is None else grace
    pid = getattr(proc, "pid", None) if proc is not None else None
    target_pgid = pgid
    if target_pgid is None and pid is not None:
        try:
            if os.getpgid(pid) == pid:
                target_pgid = pid
        except (ProcessLookupError, PermissionError):
            pass
    if target_pgid is not None:
        _kill_pgid(target_pgid, signal.SIGTERM)
    elif proc is not None and pid is not None:
        try:
            proc.terminate()
        except (ProcessLookupError, PermissionError, OSError):
            pass
    else:
        return

    def _escalate():
        deadline = time.monotonic() + max(0.0, float(grace))
        while time.monotonic() < deadline:
            if not (proc is not None and proc.is_alive()) and not (target_pgid is not None and _alive(target_pgid, group=True)):
                break
            time.sleep(0.05)
        if target_pgid is not None and _alive(target_pgid, group=True):
            _kill_pgid(target_pgid, signal.SIGKILL)
        if proc is not None and proc.is_alive():
            try:
                proc.kill()
            except (ProcessLookupError, PermissionError, OSError):
                pass
        if proc is not None:
            proc.join(timeout=1.0)

    _escalate() if blocking else threading.Thread(target=_escalate, name="kill-session", daemon=True).start()


class RunWatch:
    def __init__(self):
        self.cursors = {}

    def update(self, job: Job):
        if job.kind != "training":
            return
        state = self.cursors.setdefault(job.id, {"seen": 0, "run": None})
        if state["run"] is None and not self._attach(job, state):
            return
        from matformer.interface.commands.runs import metrics_since
        if not (rows := metrics_since(state["db"], state["run"], state["seen"])):
            return
        series, step = {}, rows[-1]["step"]
        for row in rows:
            state["seen"], step = row["id"], row["step"]
            series.setdefault(row["key"], []).append([row["step"], row["value"]])
        hb = job._read_heartbeat()
        if hb_total := (hb.get("progress_total") if hb.get("progress_total") is not None else hb.get("total")):
            state["total"] = int(hb_total)
        total = state.get("total") or 0
        job.set(step=step, progress=min(0.99, step / total) if total else job.progress, run=state["label"])
        for key, points in series.items():
            broadcast("metric", {"run": state["label"], "key": key, "points": points, "time": rows[-1]["time"]})

    def _attach(self, job: Job, state: dict) -> bool:
        from matformer.interface.commands.runs import latest_run
        path, run_id, label = latest_run(job.project, job.name, since=job.started)
        if run_id is None:
            return False
        state.update(db=path, run=run_id, label=label, total=0)
        try:
            from matformer.logging.run_db import RunDB
            with RunDB(path) as store:
                state["total"] = int(store.parameters(run_id).get("training/total_steps") or 0)
        except Exception:
            state["total"] = 0
        return True

    def forget(self, job: Job):
        self.cursors.pop(job.id, None)


# ── SLURM RPC endpoints ─────────────────────────────────────────────────────────────────────────
def _slurm_row_public(row: dict) -> dict:
    from matformer.utils import slurm
    return {
        "job": row["matformer_id"], "slurm": row["slurm_id"], "state": row["state"],
        "partition": row["partition"], "nodes": row["nodes"], "gpus": row["gpus"],
        "step": f"{row['step']}/{row['total']}" if row.get("step") is not None else "",
        "loss": row["loss"] if row.get("loss") is not None else "",
        "saved": row.get("saved_step"), "left": slurm.from_seconds(row.get("seconds_left", -1)),
        "venv": row.get("venv", ""), "host": row.get("host", ""),
    }


def _slurm_rows() -> list:
    from matformer.utils import slurm
    return [_slurm_row_public(r) for r in slurm.status(fast=True)]


@rpc("slurm.fields")
def slurm_fields(conn, p):
    if not jobs_mod.cluster_available():
        from matformer.utils.presentations.table import Table
        empty = Table([], []).asdict()
        return {"fields": [], "cluster": None, "available": False, "partitions": empty, "venvs": empty}
    from matformer.interface.commands.slurm import SlurmCommands
    commands = SlurmCommands()
    return {
        "fields": [{**f, "section": f.get("section") or "Cluster / SLURM"} for f in commands.allocation_fields()],
        "available": True, "cluster": commands.cluster(),
        "partitions": commands.partitions().asdict(), "venvs": commands.venvs().asdict(),
    }


@rpc("slurm.watch")
def slurm_watch(conn, p):
    for row in _slurm_rows():
        conn.push("slurm_job", row)
    if jobs_mod.cluster_available():
        jobs_mod.machine("cluster")._ensure_loop()
    return {"msg": "watching cluster jobs"}
