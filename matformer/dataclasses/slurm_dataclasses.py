from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar, Dict, List, Literal, Union

from matformer.dataclasses.matformer_config import MatformerConfig
from matformer.matformer_registry import registry


@registry.register_dataclass("slurm", "default", default=True)
@dataclass
class SlurmConfig(MatformerConfig):
    """SLURM allocation, lifecycle, chaining, and opt-in auto-tuning configuration."""

    _merge_fields: ClassVar[frozenset] = frozenset({"env", "autotune_config"})

    # Hardware & partition
    partition: str = ""                    # target SLURM partition (empty: cluster default)
    nodes_count: Union[int, str] = 1       # number of nodes, or "auto"
    gpus_per_node: int = 1                 # GPUs requested per node (0 for CPU-only)
    gpu_model: str = ""                    # optional GPU GRES model filter (e.g. a100, h100, v100)
    time: str = ""                         # walltime (HH:MM:SS, D-HH:MM:SS, or "auto")
    venv: str = ""                         # virtualenv name under $VENV_ASSETS or absolute path
    exclusive: bool = True                 # request exclusive node allocation
    cpus_per_task: int = 0                 # CPUs per task (0: partition / slurm.ini default)
    tasks_per_node: int = 0                # tasks per node (0: matches gpus_per_node)
    memory: str = ""                       # memory per node (e.g. 128G; empty: partition default)
    qos: str = ""                          # SLURM QOS override
    account: str = ""                      # SLURM accounting project override
    nodelist: str = ""                     # explicit node list
    exclude: str = ""                      # nodes to exclude

    # Checkpointing, requeue & chaining
    requeue: bool = True                   # checkpoint on SIGUSR1 and requeue cleanly
    signal_warn: int = 0                   # seconds before walltime end for SIGUSR1 (0: slurm.ini default)
    chain_depth: int = 1                   # >1 keeps N sequential dependent jobs queued
    chain_max: int = 0                     # hard cap on total chained segments (0: max_requeues)
    crash_restarts: int = 0                # in-allocation retries on non-zero exit (0: slurm.ini default)
    crash_requeue: bool = False            # allow requeue after crash loop (false prevents credit burn)
    max_requeues: int = 0                  # hard cap on automatic requeues (0: slurm.ini default)
    depends_on: List[str] = field(default_factory=list)  # job IDs this job waits on
    dependency_type: Literal["afterok", "afterany", "afternotok"] = "afterok"  # SLURM dependency mode
    allow_overlap: bool = False            # allow submitting even if an active job targets the same run

    # Queue optimizer (opt-in)
    autotune: bool = False                 # opt-in active queue optimizer (ladder shrink with budget guardrail)
    autotune_config: Dict[str, Any] = field(default_factory=dict)  # per-job [autotune] overrides

    # Advanced
    extra_sbatch: List[str] = field(default_factory=list)  # verbatim #SBATCH lines
    env: Dict[str, Any] = field(default_factory=dict)      # extra environment variables exported to job

    def __post_init__(self):
        if isinstance(self.nodes_count, str):
            raw = self.nodes_count.strip().lower()
            self.nodes_count = 0 if raw == "auto" else int(raw)
        if isinstance(self.depends_on, str):
            self.depends_on = [x.strip() for x in self.depends_on.split(",") if x.strip()]

    @classmethod
    def from_flat(cls, params: dict | "SlurmConfig" | None) -> "SlurmConfig":
        from matformer.utils import slurm as S

        if isinstance(params, cls):
            params = params.as_dict()
        aliases = {
            "nodes": "nodes_count", "num_nodes": "nodes_count",
            "gpus": "gpus_per_node", "device_count": "gpus_per_node", "num_devices": "gpus_per_node",
            "gres_per_node": "gpus_per_node", "cpus": "cpus_per_task",
            "mem": "memory", "walltime": "time", "venv_name": "venv",
            "restarts": "crash_restarts", "gpu": "gpu_model", "gpu_type": "gpu_model",
        }
        known = set(cls.__dataclass_fields__) - {"name"}
        picked = {}
        for key, value in (params or {}).items():
            if value in (None, "", [], {}):
                continue
            target = aliases.get(key, key)
            if target in known:
                if target == "nodes_count" and str(value).strip().lower() == "auto":
                    picked[target] = 0
                elif target == "depends_on" and isinstance(value, str):
                    picked[target] = [x.strip() for x in value.split(",") if x.strip()]
                else:
                    picked[target] = value
        alloc = cls(**picked)
        cfg = S.config()
        alloc.partition = (
            alloc.partition
            or cfg["cluster"]["default_partition"]
            or next((p["name"] for p in S.partitions() if not p["hidden"] and not p["req_resv"]), "")
            or next((p["name"] for p in S.partitions() if not p["hidden"]), "")
        )
        psec = (cfg.get("partition") or {}).get(alloc.partition, {})
        alloc.time = alloc.time or psec.get("time") or cfg["submit"]["time"]
        alloc.cpus_per_task = alloc.cpus_per_task or int(psec.get("cpus_per_task") or cfg["submit"]["cpus_per_task"])
        alloc.signal_warn = alloc.signal_warn or int(cfg["submit"]["signal_warn"])
        alloc.account = alloc.account or cfg["cluster"]["account"]
        alloc.qos = alloc.qos or cfg["cluster"]["qos"]
        alloc.requeue = bool(alloc.requeue and cfg["submit"]["requeue"])
        alloc.crash_restarts = alloc.crash_restarts or int(cfg["submit"]["crash_restarts"])
        alloc.crash_requeue = bool(alloc.crash_requeue or cfg["submit"].get("crash_requeue", False))
        alloc.max_requeues = alloc.max_requeues or int(cfg["submit"]["max_requeues"])
        if "exclusive" not in picked and "exclusive" in psec:
            alloc.exclusive = bool(psec["exclusive"])
        if "chain_depth" not in picked:
            alloc.chain_depth = int(cfg["submit"].get("chain_depth", 1) or 1)
        alloc.chain_max = alloc.chain_max or alloc.max_requeues
        if "autotune" not in picked:
            alloc.autotune = bool((cfg.get("autotune") or {}).get("enabled", False))
        return alloc

    def as_dict(self) -> dict:
        d = asdict(self)
        d.pop("name", None)
        return d
