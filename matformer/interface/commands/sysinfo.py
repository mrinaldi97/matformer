# matformer/interface/commands/sysinfo.py
"""Machine status and framework registry introspection commands."""
from __future__ import annotations

import importlib.metadata
import os
import platform
import shutil
import socket
import subprocess
import sys
from pathlib import Path

from matformer.interface.commands.base import MatformerCommands
from matformer.interface.server import REPO, config, jobs as queue
from matformer.interface.server.jobs import nvidia_gpus
from matformer.matformer_registry import registry
from matformer.utils import env_variables


def repo_version_info(repo_root=None) -> dict:
    """Return git commit, branch, date, subject, and dirty status for a matformer checkout."""
    root = Path(repo_root or REPO).resolve()

    def _git(*args) -> str:
        try:
            res = subprocess.run(
                ["git", "-C", str(root), *args],
                capture_output=True, text=True, timeout=env_variables.GIT_TIMEOUT,
            )
            return res.stdout.strip() if res.returncode == 0 else ""
        except Exception:
            return ""

    log_lines = (_git("log", "-1", "--format=%H%n%h%n%ci%n%s") or "").splitlines()
    commit, short_commit, commit_date, subject = (log_lines + ["", "", "", ""])[:4]
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    dirty = bool(_git("status", "--porcelain", "--", "matformer"))
    return {
        "commit": commit or None,
        "short_commit": short_commit or (commit[:7] if commit else "unknown"),
        "branch": branch or "unknown",
        "commit_date": commit_date,
        "subject": subject,
        "dirty": dirty,
        "repo_root": str(root),
    }


def _meminfo() -> dict:
    out = {}
    with open("/proc/meminfo", encoding="utf-8") as fh:
        for line in fh:
            key, _, rest = line.partition(":")
            out[key] = int(rest.split()[0]) * 1024
    return out


def _request_stop(restart: bool) -> dict:
    from matformer.interface.server.core import SERVER
    key, verb = ("restarting", "restarting") if restart else ("stopping", "stopping")
    srv = SERVER[0]
    ok = bool(srv is not None and srv.request_stop(restart=restart))
    return {key: ok, "pid": os.getpid(), "msg": f"server {verb}" if ok else "no active server loop"}


@registry.register_commands("sys", description="The machine the process runs on")
class SysCommands(MatformerCommands):
    namespace = "sys"

    def info(self) -> dict:
        """Hostname, OS, versions, GPUs, RAM, disk, and queue usage."""
        mem = _meminfo() if sys.platform.startswith("linux") else {}
        try:
            torch_version = importlib.metadata.version("torch")
        except importlib.metadata.PackageNotFoundError:
            torch_version = None
        cfg = config()
        du = shutil.disk_usage(cfg["roots"][0])
        return {
            "name": cfg["name"], "host": socket.gethostname(),
            "os": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(), "torch": torch_version,
            "cuda": os.environ.get("CUDA_VERSION") or "see driver",
            "pid": os.getpid(), "cpus": os.cpu_count(), "cwd": os.getcwd(), "roots": cfg["roots"],
            "ram_total": mem.get("MemTotal"), "ram_free": mem.get("MemAvailable"),
            "disk_free": du.free, "disk_total": du.total, "gpus": nvidia_gpus(),
            "jobs": queue.usage(),
        }

    def mem(self) -> dict:
        """Memory of the server process: RSS plus CUDA allocator stats when loaded."""
        rss = None
        try:
            with open(f"/proc/{os.getpid()}/status", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmRSS"):
                        rss = int(line.split()[1]) * 1024
                        break
        except OSError:
            pass
        out = {"ram_used": rss}
        if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
            torch = sys.modules["torch"]
            out.update(cuda_allocated=torch.cuda.memory_allocated(),
                       cuda_reserved=torch.cuda.memory_reserved(),
                       cuda_total=torch.cuda.get_device_properties(0).total_memory)
        return out

    def gc(self) -> dict:
        """Run garbage collection and release CUDA cache back to the driver."""
        import gc
        before = self.mem().get("cuda_reserved")
        gc.collect()
        if "torch" in sys.modules:
            sys.modules["torch"].cuda.empty_cache()
            sys.modules["torch"].cuda.synchronize()
        after = self.mem().get("cuda_reserved")
        freed = (before - after) if isinstance(before, int) and isinstance(after, int) else None
        return {"msg": f"freed {freed / 2**20:.0f} MiB" if freed else "collected"}

    def version(self) -> dict:
        """Git commit, branch, dirty flag, and repo root of this MatformerServer process."""
        return {**repo_version_info(), "pid": os.getpid(), "host": socket.gethostname(), "python": sys.executable}

    def stop(self) -> dict:
        """Gracefully stop the running server loop after replying."""
        return _request_stop(restart=False)

    def restart(self) -> dict:
        """Schedule a clean server restart after replying."""
        return _request_stop(restart=True)


@registry.register_commands("reg", description="Framework registry introspection")
class RegCommands(MatformerCommands):
    namespace = "reg"
    views = {
        "categories": {
            "columns": ["category", "default", ("variants", lambda r: ", ".join(r.get("variants") or []))],
            "empty": "no registered categories",
        },
        "ini_get": {
            "path": "entries",
            "columns": ["category", "variant", "implementation"],
            "empty": "no registry.ini overrides",
        },
    }

    def categories(self) -> list:
        """Every registry category with its default variant and variants list."""
        info = registry.get_registry_info(include_implementations=False)
        return [{"category": name, "default": cat["default_variant"], "variants": sorted(cat["variants"])}
                for name, cat in sorted(info.items())]

    def info(self, category: str = None, variant: str = None):
        """Full registry tree for one category (variants, definitions, implementations, priorities)."""
        return registry.get_registry_info(category=category, variant=variant, relative_filepath=True)

    def ini_get(self) -> dict:
        """Read registry.ini overrides and available (category, variant) implementations."""
        return registry.ini_summary()

    def ini_set(self, category: str, variant: str, implementation: str) -> dict:
        """Set or update a registry.ini override and reload live registry preferences."""
        if implementation is None:
            raise ValueError("category, variant, and implementation are required")
        return registry.set_ini_override(category, variant, implementation)

    def ini_delete(self, category: str, variant: str) -> dict:
        """Remove a registry.ini override and reload live registry preferences."""
        return registry.set_ini_override(category, variant, None)
