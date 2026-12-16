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
        "doctor": ("job",), "probe": ("partition",), "pip": ("venv", "packages"),
        "attach": ("job",), "venv": ("name",), "submit_training": ("spec", "allocation"),
    }
    flag_aliases = {"config_paths": ("--configs",), "free_only": ("--free",)}

    def cluster(self) -> dict:
        """Is there a cluster here, which one, and what slurm complained about lately."""
        return S.cluster()

    def queue(self, states: str = "ALL", mine: bool = False) -> Table:
        """The queue: state, why a job waits, walltime used and left, nodes held."""
        cols = [("id", "JobID"), ("user", "UserName"), ("name", "Name"), ("partition", "Partition"),
                ("state", "State"), ("nodes", "NumNodes"), ("gpus", lambda r: r.get("gpus", 0)),
                ("limit", "Timelimit"), ("left", lambda r: S.from_seconds(r.get("seconds_left", -1))),
                ("nodelist", "NodeList"), ("reason", "ReasonList")]
        return Table.from_rows(S.queue(states=states, mine=bool(mine)), cols)

    def jobs(self, fast: bool = False) -> Table:
        """The trainings this cluster is running: step, loss, last checkpoint, time left."""
        cols = [("job", "matformer_id"), ("slurm", "slurm_id"), "state", "partition", "nodes", "gpus",
                ("step", lambda r: f"{r['step']}/{r['total']}" if r["step"] is not None else ""),
                ("loss", lambda r: r["loss"] if r["loss"] is not None else ""),
                ("saved", "saved_step"), ("left", lambda r: S.from_seconds(r["seconds_left"])),
                "venv", "host"]
        return Table.from_rows(S.status(fast=fast), cols)

    def nodes(self, partition: str = "", free_only: bool = False) -> Table:
        """Nodes with their architecture and free GPUs."""
        rows = [one for one in S.nodes() if not partition or partition in one["partitions"]]
        if free_only:
            rows = [one for one in rows if not one["down"] and one["gpus_free"]]
        cols = ["node", "state", "arch", ("gpu", "gpu_model"), "gpus_free", "cpus_free",
                ("mem_mb", "free_memory"), ("partitions", lambda r: ",".join(r["partitions"])),
                ("reason", lambda r: r["reason"] if r["down"] else "")]
        return Table.from_rows(rows, cols)

    def partitions(self) -> Table:
        """Partitions: state, size, walltime ceiling, GPU models, exclusivity."""
        cols = ["name", "avail", "state", "nodes", ("usable", "nodes_usable"),
                "max_time", "gres", "gpus_free", "exclusive", "hidden"]
        return Table.from_rows(S.partitions(), cols)

    def summary(self) -> Table:
        """The sinfo view: node states per partition, as the scheduler reports them."""
        return Table(["partition", "avail", "state", "nodes", "cpus", "memory", "gres", "reason"],
                     S.summary())

    def gres(self) -> Table:
        """GPU inventory by model and architecture, most free first."""
        return Table(["gpu_model", "arch", "nodes", "nodes_idle", "gpus", "gpus_free",
                      "gpus_per_node", "partitions"], S.gres())

    def shapes(self, partition: str = "") -> Table:
        """Groups of interchangeable nodes: what a multi-node job can land on."""
        cols = ["arch", "gpu_model", "gpus_per_node",
                ("usable", lambda g: len(g["usable"])), ("total", "nodes"), "partitions",
                ("free_nodes", lambda g: ",".join(g["usable"][:6]) + (" …" if len(g["usable"]) > 6 else ""))]
        return Table.from_rows(S.shapes(partition), cols)

    def venvs(self) -> Table:
        """Virtualenvs: architecture, python, torch, flash attention."""
        return Table.from_rows(S.venvs(), ["name", "arch", "python", "torch", "flash_attn", "path"])

    def venv(self, name: str = "") -> dict:
        """One venv in detail, resolved to its real path, footprint included."""
        found = S.venv_for("", name)
        return S.describe_venv(found.get("path", ""), size=True) if found.get("path") else found

    def allocation_fields(self) -> list:
        """The knobs that decide where a training runs, with live cluster choices filled in."""
        return S.allocation_fields()

    def submit(self, job: str = "", partition: str = "", nodes: int = 1, gpus: int = 1,
               venv: str = "", time: str = "", config_paths: str = "", overrides: str = "",
               dry_run: bool = False, **allocation) -> dict:
        """Submit a training to the cluster."""
        alloc = S.Allocation.from_flat(dict(allocation, partition=partition, nodes=nodes, gpus=gpus,
                                            venv=venv, time=time))
        spec = {"config": shlex.split(config_paths), "overrides": shlex.split(overrides),
                "options": {}, "name": job or "training"}
        return S.submit(alloc, spec, name=spec["name"], dry_run=bool(dry_run))

    def submit_training(self, spec: dict, allocation: dict) -> dict:
        """Submit a programmatic launch spec plus cluster allocation."""
        return S.submit(S.Allocation.from_flat(allocation), spec, name=spec.get("name", "training"))

    def info(self, job: str) -> dict:
        """Everything known about one job: registry entry, controller state, heartbeat, files."""
        return S.job_info(job)

    def save(self, job: str) -> dict:
        """Force a checkpoint in a running training; it keeps going afterwards."""
        return S.save(job)

    def stop(self, job: str, save: bool = True) -> dict:
        """Ask a running training to finish: checkpoint, exit cleanly."""
        return S.stop(job, save_first=bool(save))

    def setvar(self, job: str, field: str, value: str) -> dict:
        """Change lr, max_steps or save_every_n_steps of a live training."""
        return S.setvar(job, field, value)

    def requeue(self, job: str, checkpoint: bool = True) -> dict:
        """Have SLURM restart a job, after a checkpoint when asked."""
        return S.requeue(job, checkpoint=bool(checkpoint))

    def cancel(self, job: str) -> dict:
        """scancel a job (matformer id, slurm id or name)."""
        return S.cancel(job)

    def hold(self, job: str, release: bool = False) -> dict:
        """Hold a pending job, or let it go."""
        return S.hold(job, release=bool(release))

    def prioritize(self, job: str, adjust: int = 1000) -> dict:
        """Ask the scheduler to look at this job sooner."""
        return S.prioritize(job, int(adjust))

    def tail(self, job: str, lines: int = 80) -> str:
        """The end of a job's log."""
        return S.tail(job, int(lines))

    def status(self, job: str = "") -> Table:
        """Live state of one job, or of all of them."""
        cols = [("job", "matformer_id"), ("slurm", "slurm_id"), "state", "step", "total", "loss",
                ("saved", "saved_step"), ("left", lambda r: S.from_seconds(r["seconds_left"])), "host"]
        return Table.from_rows(S.status(job), cols)

    def doctor(self, job: str = "") -> Table:
        """What is wrong, and the change that fixes it."""
        return Table(["severity", "job", "problem", "fix"], S.diagnose(job))

    def preflight(self, partition: str = "", nodes: int = 1, gpus: int = 1, venv: str = "",
                  time: str = "", config_paths: str = "") -> Table:
        """Test a request before paying for it."""
        alloc = S.Allocation.from_flat({"partition": partition, "nodes": nodes, "gpus": gpus,
                                        "venv": venv, "time": time})
        return Table(["severity", "problem", "fix"],
                     S.preflight(alloc, {"config": shlex.split(config_paths)}))

    def probe(self, partition: str, nodes: int = 1, gpus: int = 0, gpu_model: str = "",
              venv: str = "", time: str = "00:05:00") -> dict:
        """Ask a node what it is: hardware, venv contents, GPUs, network, imports."""
        return S.probe(partition, nodes_count=int(nodes), gpus=int(gpus), gpu_model=gpu_model,
                       venv_name=venv, time_limit=time)

    def pip(self, venv: str, packages: str, upgrade: bool = False) -> dict:
        """Install into a venv, on a machine that can actually run it."""
        return S.pip(venv, packages, upgrade=bool(upgrade))

    def attach(self, job: str) -> dict:
        """How to talk to the node a job is running on."""
        return S.attach(job)

    def env(self, partition: str = "", nodes: int = 1, gpus: int = 1, venv: str = "") -> dict:
        """The exact environment a job would get, and the venv it would use."""
        alloc = S.Allocation.from_flat({"partition": partition, "nodes": nodes, "gpus": gpus,
                                        "venv": venv})
        return {"env": S.env_for(alloc), "venv": S.venv_for(alloc.partition, alloc.venv)}
