# matformer/interface/commands/slurm.py
"""SLURM cluster, queue and job lifecycle commands."""
from __future__ import annotations

import shlex

from matformer.interface.commands.base import MatformerCommands
from matformer.matformer_registry import registry
from matformer.utils import slurm as S
from matformer.utils.presentations.table import Table


@registry.register_commands("slurm", expose_meta=True, description="SLURM cluster, queue and job lifecycle commands")
class SlurmCommands(MatformerCommands):
    namespace = "slurm"
    expose_meta = True
    skip_methods = ("submit_training",)
    positionals = {
        "submit": ("job",), "info": ("job",), "save": ("job",), "stop": ("job",),
        "setvar": ("job", "field", "value"), "requeue": ("job",), "cancel": ("job",),
        "hold": ("job",), "prioritize": ("job",), "tail": ("job",), "status": ("job",),
        "doctor": ("job",), "analyze": ("job",), "sprio": ("job",), "probe": ("partition",),
        "pip": ("venv", "packages"), "create_venv": ("name",), "configure_partition": ("partition",),
        "attach": ("job",), "venv": ("name",), "autotune_report": ("job",),
        "submit_training": ("spec", "allocation"),
    }
    flag_aliases = {"config_paths": ("--configs",), "free_only": ("--free",)}

    def cluster(self) -> dict:
        """Cluster availability, name, SLURM version, and recent errors."""
        return S.cluster()

    def setup(
        self,
        apply: bool = False,
        default_partition: str = "",
        account: str = "",
        qos: str = "",
        time: str = "",
        import_legacy: bool = False,
    ) -> dict:
        """Discover partitions/venvs and preview or write $PREFERENCES_ASSETS/slurm.ini without submitting jobs."""
        return S.configure(
            apply=bool(apply),
            default_partition=default_partition,
            account=account,
            qos=qos,
            default_time=time,
            import_legacy=bool(import_legacy),
        )

    def configure_partition(
        self,
        partition: str,
        venv: str = "",
        time: str = "",
        cpus: int = 0,
        max_nodes: int = 0,
        cost_weight: float | None = None,
    ) -> dict:
        """Set per-partition venv, defaults, limits, or cost weight in slurm.ini."""
        return S.configure_partition(
            partition,
            venv_name=venv,
            time=time,
            cpus_per_task=int(cpus or 0),
            max_nodes=int(max_nodes or 0),
            cost_weight=cost_weight,
        )

    def queue(self, states: str = "ALL", mine: bool = False) -> Table:
        """The queue: state, why a job waits, walltime used and left, nodes held."""
        cols = [
            ("id", "JobID"), ("user", "UserName"), ("name", "Name"), ("partition", "Partition"),
            ("state", "State"), ("nodes", "NumNodes"), ("gpus", lambda r: r.get("gpus", 0)),
            ("limit", "Timelimit"), ("left", lambda r: S.from_seconds(r.get("seconds_left", -1))),
            ("nodelist", "NodeList"), ("reason", lambda r: r.get("Reason") or r.get("ReasonList", "")),
        ]
        return Table.from_rows(S.queue(states=states, mine=bool(mine)), cols)

    def _status_table(self, job: str = "", *, fast: bool = False, compact: bool = False) -> Table:
        if compact:
            cols = [
                ("job", "matformer_id"), ("slurm", "slurm_id"), "state", "step", "total", "loss",
                ("saved", "saved_step"), ("left", lambda r: S.from_seconds(r["seconds_left"])), "host",
            ]
        else:
            cols = [
                ("job", "matformer_id"), ("slurm", "slurm_id"), "state", "partition", "nodes", "gpus",
                ("step", lambda r: f"{r['step']}/{r['total']}" if r["step"] is not None else ""),
                ("loss", lambda r: r["loss"] if r["loss"] is not None else ""),
                ("saved", "saved_step"), ("left", lambda r: S.from_seconds(r["seconds_left"])),
                "venv", "host",
            ]
        return Table.from_rows(S.status(job, fast=fast), cols)

    def jobs(self, fast: bool = False) -> Table:
        """Tracked cluster trainings: step, loss, last checkpoint, time left."""
        return self._status_table(fast=bool(fast), compact=False)

    def status(self, job: str = "") -> Table:
        """Live state of one job, or of all tracked jobs."""
        return self._status_table(job=job, fast=False, compact=True)

    def nodes(self, partition: str = "", free_only: bool = False) -> Table:
        """Nodes with architecture, reservation status, and free GPUs."""
        rows = [one for one in S.nodes() if not partition or partition in one["partitions"]]
        if free_only:
            rows = [one for one in rows if one["usable"] and one["gpus_free"]]
        cols = [
            "node", "state", "arch", ("gpu", "gpu_model"), "gpus_free", "cpus_free",
            ("mem_mb", "free_memory"), ("partitions", lambda r: ",".join(r["partitions"])),
            ("reason", lambda r: r["reason"] or (f"resv:{r['reservation']}" if r.get("reservation") else "")),
        ]
        return Table.from_rows(rows, cols)

    def partitions(self) -> Table:
        """Partitions: state, size, usable/reserved nodes, walltime ceiling, GPU models."""
        cols = [
            "name", "avail", "state", "nodes", ("usable", "nodes_usable"),
            "max_time", "gres", "gpus_free", "exclusive", "hidden",
        ]
        return Table.from_rows(S.partitions(), cols)

    def summary(self) -> Table:
        """The sinfo view: node states per partition, as the scheduler reports them."""
        return Table(["partition", "avail", "state", "nodes", "cpus", "memory", "gres", "reason"], S.summary())

    def gres(self) -> Table:
        """GPU inventory by model and architecture, most free first."""
        return Table(
            ["gpu_model", "arch", "nodes", "nodes_idle", "gpus", "gpus_free", "gpus_per_node", "partitions"],
            S.gres(),
        )

    def shapes(self, partition: str = "") -> Table:
        """Groups of interchangeable nodes: what a multi-node job can land on."""
        cols = [
            "arch", "gpu_model", "gpus_per_node",
            ("usable", lambda g: len(g["usable"])), ("total", "nodes"), "partitions",
            ("free_nodes", lambda g: ",".join(g["usable"][:6]) + (" …" if len(g["usable"]) > 6 else "")),
        ]
        return Table.from_rows(S.shapes(partition), cols)

    def venvs(self) -> Table:
        """Virtualenvs: architecture, python, torch, flash attention."""
        return Table.from_rows(S.venvs(), ["name", "arch", "python", "torch", "flash_attn", "path"])

    def venv(self, name: str = "") -> dict:
        """One venv in detail, resolved to its real path, footprint included."""
        found = S.venv_for("", name)
        return S.describe_venv(found.get("path", ""), size=True) if found.get("path") else found

    def create_venv(
        self,
        name: str,
        partition: str = "",
        arch: str = "",
        extras: str = "",
        python: str = "python3",
        packages: str = "",
        run_on_compute: bool = False,
        bind: bool = False,
        dry_run: bool = False,
    ) -> dict:
        """Create a partition/arch virtualenv under $VENV_ASSETS (never submits a cluster job unless run_on_compute=True)."""
        return S.create_venv(
            name,
            partition=partition,
            arch=arch,
            extras=extras or None,
            python=python,
            extra_packages=shlex.split(packages) if packages else (),
            run_on_compute=bool(run_on_compute),
            bind=bool(bind),
            dry_run=bool(dry_run),
        )

    def allocation_fields(self) -> list:
        """The knobs that decide where a training runs, with live cluster choices filled in."""
        return S.allocation_fields()

    def submit(
        self,
        job: str = "",
        partition: str = "",
        nodes: int = 1,
        gpus: int = 1,
        venv: str = "",
        time: str = "",
        config_paths: str = "",
        overrides: str = "",
        chain_depth: int = 1,
        autotune: bool = False,
        dry_run: bool = False,
        **allocation,
    ) -> dict:
        """Submit a training (or sequential job chain) to the cluster."""
        alloc = S.Allocation.from_flat(dict(
            allocation, partition=partition, nodes=nodes, gpus=gpus, venv=venv,
            time=time, chain_depth=int(chain_depth), autotune=bool(autotune),
        ))
        spec = {
            "config": shlex.split(config_paths), "overrides": shlex.split(overrides),
            "options": {}, "name": job or "training",
        }
        return S.submit(alloc, spec, name=spec["name"], dry_run=bool(dry_run))

    def submit_training(self, spec: dict, allocation: dict) -> dict:
        """Submit a programmatic launch spec plus cluster allocation."""
        return S.submit(S.Allocation.from_flat(allocation), spec, name=spec.get("name", "training"))

    def info(self, job: str) -> dict:
        """Everything known about one job: registry entry, controller state, heartbeat, chain, tuning log."""
        return S.job_info(job)

    def save(self, job: str) -> dict:
        """Force a checkpoint in a running training; it keeps going afterwards."""
        return S.save(job)

    def stop(self, job: str, save: bool = True) -> dict:
        """Ask a running training to finish cleanly without requeueing."""
        return S.stop(job, save_first=bool(save))

    def setvar(self, job: str, field: str, value: str) -> dict:
        """Change lr, max_steps or save_every_n_steps of a live training."""
        return S.setvar(job, field, value)

    def requeue(self, job: str, checkpoint: bool = True) -> dict:
        """Checkpoint (waiting for save) and requeue a job."""
        return S.requeue(job, checkpoint=bool(checkpoint))

    def cancel(self, job: str, cancel_chain: bool = True) -> dict:
        """scancel a job (and its pending chain segments by default)."""
        return S.cancel(job, cancel_chain=bool(cancel_chain))

    def hold(self, job: str, release: bool = False) -> dict:
        """Hold a pending job, or let it go."""
        return S.hold(job, release=bool(release))

    def prioritize(self, job: str, adjust: int | None = None) -> dict:
        """Ask the scheduler to look at this job sooner."""
        return S.prioritize(job, adjust)

    def tail(self, job: str, lines: int = 80) -> str:
        """The end of a job's log."""
        return S.tail(job, int(lines))

    def sprio(self, job: str = "") -> Table:
        """Priority breakdown (sprio factors) for pending jobs."""
        ids = [S.slurm_id_of(job)] if job else None
        rows = list(S.sprio(ids).values())
        return Table(["job_id", "priority", "age", "fairshare", "jobsize", "partition", "qos", "tres"], rows)

    def analyze(self, job: str = "") -> Table:
        """Analyze queue wait, REASON, sprio factors, and concrete resource adjustments."""
        cols = [
            ("job", lambda r: r["matformer_id"] or r["slurm_id"]),
            ("slurm", "slurm_id"), "state", "partition", "nodes", "gpus", "limit",
            ("wait", lambda r: S.from_seconds(r["wait_seconds"])),
            ("est_wait", lambda r: S.from_seconds(r["est_wait_seconds"])),
            "priority", "category", "impossible", "reason",
            ("suggestions", lambda r: "; ".join(r["suggestions"]) or r["fix"]),
        ]
        return Table.from_rows(S.analyze(job), cols)

    def maintain(self, apply: bool = False, autotune: bool | None = None) -> dict:
        """Preview (default) or apply sequential chain top-ups and opt-in auto-tuner actions."""
        return S.maintain(apply_chains=True, apply_autotune=autotune, dry_run=not bool(apply))

    def autotune_report(self, job: str = "") -> Table:
        """Observability log of opt-in auto-tuner evaluations and adjustments."""
        cols = ["at", ("job", "matformer_id"), "action", ("detail", lambda r: r.get("desc") or r.get("reason", "")),
                ("wait_s", lambda r: r.get("wait_seconds", ""))]
        return Table.from_rows(S.autotune_report(job), cols)

    def doctor(self, job: str = "") -> Table:
        """What is wrong, and the change that fixes it."""
        return Table(["severity", "job", "problem", "fix"], S.diagnose(job))

    def preflight(
        self,
        partition: str = "",
        nodes: int = 1,
        gpus: int = 1,
        venv: str = "",
        time: str = "",
        config_paths: str = "",
    ) -> Table:
        """Test a request before paying for it."""
        alloc = S.Allocation.from_flat({
            "partition": partition, "nodes": nodes, "gpus": gpus, "venv": venv, "time": time,
        })
        return Table(["severity", "problem", "fix"], S.preflight(alloc, {"config": shlex.split(config_paths)}))

    def probe(
        self,
        partition: str,
        nodes: int = 1,
        gpus: int = 0,
        gpu_model: str = "",
        venv: str = "",
        time: str = "00:05:00",
        exclusive: bool | None = None,
    ) -> dict:
        """Ask a node what it is: hardware, venv contents, GPUs, network, imports."""
        return S.probe(
            partition, nodes_count=int(nodes), gpus=int(gpus), gpu_model=gpu_model,
            venv_name=venv, time_limit=time, exclusive=exclusive,
        )

    def pip(
        self,
        venv: str,
        packages: str,
        upgrade: bool = False,
        run_on_compute: bool = False,
        allow_protected: bool = False,
    ) -> dict:
        """Install into a venv on a matching architecture (requires run_on_compute=True for cross-arch)."""
        return S.pip(
            venv, packages, upgrade=bool(upgrade),
            run_on_compute=bool(run_on_compute), allow_protected=bool(allow_protected),
        )

    def attach(self, job: str) -> dict:
        """How to talk to the node a job is running on."""
        return S.attach(job)

    def env(self, partition: str = "", nodes: int = 1, gpus: int = 1, venv: str = "") -> dict:
        """The exact environment a job would get, and the venv it would use."""
        alloc = S.Allocation.from_flat({"partition": partition, "nodes": nodes, "gpus": gpus, "venv": venv})
        return {"env": S.env_for(alloc), "venv": S.venv_for(alloc.partition, alloc.venv)}
