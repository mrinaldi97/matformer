# matformer/interface/commands/jobs.py
"""Job queue RPC commands over matformer.interface.server.jobs."""
from __future__ import annotations

from matformer.interface.commands.base import MatformerCommands
from matformer.interface.commands.command_utils import active_session_states
from matformer.interface.server import jobs
from matformer.interface.server.core import rpc
from matformer.matformer_registry import registry
from matformer.utils import env_variables


@rpc("jobs.watch")
def jobs_watch(conn, p):
    """Replay current jobs to this connection; later changes arrive as `job` events."""
    for row in jobs.rows():
        conn.push("job", row)


@rpc("mdat.start")
def mdat_start(conn, p):
    """Queue a long MDAT operation as a CPU job."""
    name = p.get("name") or (p["commands"][0]["cmd"] if p.get("commands") else "mdat")
    job = jobs.enqueue("mdat", name, p.get("project", "mdat"),
                       {"container": p["container"], "readonly": p.get("readonly", False),
                        "open": p.get("open", True), "commands": p["commands"]},
                       "matformer.interface.commands.mdat:execute", request=p)
    return {"run": job.id}


@registry.register_commands("jobs", description="The job queue: local machine and cluster")
class JobsCommands(MatformerCommands):
    namespace = "jobs"
    positionals = {"get": ("id",), "log": ("id",), "move": ("id",), "retry": ("id",),
                   "remove": ("id",), "archive": ("id",)}
    views = {
        "list": {"columns": ["id", "kind", "status", "name", "project", "folder", "progress",
                             "started", "ended", "failure_reason", "machine"], "empty": "no jobs"},
        "folders": {"columns": ["folder", "count"], "empty": "no folders"},
    }

    def list(self, folder: str = None) -> list:
        """List every job on this machine and the cluster."""
        return jobs.rows(folder=folder)

    def get(self, id: str) -> dict:
        """Return full metadata for one job."""
        _, job = jobs.find(id)
        return job.public()

    def log(self, id: str, bytes: int = env_variables.JOBS_LOG_BYTES, offset: int = None) -> dict:
        """Return terminal log output for one job."""
        return jobs.log(id, int(bytes), offset=None if offset is None else int(offset))

    def move(self, id: str, offset: int = -1) -> dict:
        """Reorder a queued job; negative offset moves it earlier."""
        return jobs.move(id, int(offset))

    def retry(self, id: str) -> dict:
        """Re-queue a finished job with its original request."""
        return jobs.retry(id)

    def remove(self, id: str) -> dict:
        """Delete a non-running job from history."""
        return jobs.remove(id)

    def kill(self, id: str) -> dict:
        """Abort a running or queued job."""
        return jobs.cancel(id)

    def archive(self, id: str, folder: str = "archive") -> dict:
        """Move a job into a folder bucket."""
        return jobs.archive(id, folder=folder)

    def folders(self) -> list:
        """List job folders with counts."""
        return jobs.folders()

    def usage(self) -> dict:
        """Report GPU/CPU slot usage and loaded live models."""
        return {**jobs.usage(), "models": active_session_states()}
