# matformer/interface/commands/training.py
"""Training launch, sweeps, memory probes, and live job control commands."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from matformer.interface.commands.base import MatformerCommands
from matformer.interface.commands.command_utils import resolve_path, run_roots, sweep_points_payload
from matformer.matformer_registry import registry
from matformer.training.control import build_task_command_payload, read_json
from matformer.utils import env_variables
from matformer.utils.presentations.table import Table


@registry.register_commands("train", description="Training launch, sweeps, probes and live job control")
class TrainCommands(MatformerCommands):
    namespace = "train"

    def options(self) -> dict:
        """Training launch switches read from the launcher schema."""
        from matformer.training.spec_fields import spec_fields
        return {"fields": spec_fields()}

    def start(self, config: List[str] = None, overrides: List[str] = None,
              options: Dict[str, Any] = None, sweep: Optional[str] = None,
              gpus: Optional[str] = None, name: Optional[str] = None,
              project: str = "server", **request) -> dict:
        """Queue a training (or sweep) from config files, overrides, and options."""
        from matformer.interface.server import jobs
        return jobs.submit_training({**request, "config": config, "overrides": overrides,
                                     "options": options, "sweep": sweep, "gpus": gpus,
                                     "name": name, "project": project})

    def probe(self, config: List[str] = None, overrides: List[str] = None,
              options: Dict[str, Any] = None, sweep: Optional[str] = None,
              gpus: Optional[str] = None, name: Optional[str] = None,
              project: str = "server", probe: Dict[str, Any] = None, **request) -> dict:
        """Measure the largest batch a config fits, writing memory_probe.json."""
        return self.start(config=config, overrides=overrides, options=options, sweep=sweep,
                          gpus=gpus, name=name, project=project, probe=probe or {}, **request)

    def probeOptions(self) -> dict:
        """Memory probe parameters and defaults."""
        from matformer.training.spec_fields import probe_fields
        return {"fields": probe_fields()}

    def sweep(self, config: List[str] = None, overrides: List[str] = None,
              options: Dict[str, Any] = None, sweep: Optional[str] = None, **request) -> dict:
        """Preview sweep points declared by a set of configs without running them."""
        from matformer.interface.server import jobs
        from matformer.training import launch
        spec, _, _ = jobs.training_spec({**request, "config": config, "overrides": overrides,
                                         "options": options, "sweep": sweep})
        configs = launch.build_configs(spec.get("config"), spec.get("overrides"), spec.get("options"))
        return sweep_points_payload(configs.sweep_points(spec.get("sweep")))

    def abort(self, id: str) -> dict:
        """Stop a queued or running training job."""
        from matformer.interface.server import jobs
        return jobs.cancel(id)

    def command(self, id: str, cmd: str, **request) -> dict:
        """Send a live control command to a running training job."""
        from matformer.interface.server import jobs
        return jobs.command(id, {"cmd": cmd, **request})

    def heartbeat(self, id: str) -> dict:
        """Read-only live heartbeat, last checkpoint, and command response of a running job."""
        from matformer.interface.server import jobs
        return jobs.heartbeat(id)

    def pause(self, id: str) -> dict:
        """Pause at the next optimizer-step boundary."""
        return self.command(id, "pause")

    def resume(self, id: str) -> dict:
        """Continue a paused training run."""
        return self.command(id, "resume")

    def save(self, id: str) -> dict:
        """Write a checkpoint now and keep training."""
        return self.command(id, "save")

    def stop(self, id: str, save: bool = True) -> dict:
        """Finish cleanly, checkpointing first by default."""
        return self.command(id, "save_and_stop" if save else "stop")

    def set(self, id: str, field: str, value: str) -> dict:
        """Change a live training scalar (lr, weight_decay, max_steps, ...)."""
        return self.command(id, "set", field=field, value=value)

    def task(self, id: str, name: Optional[str] = None, type: Optional[str] = None,
             fields: Dict[str, Any] = None, yaml_path: Optional[str] = None,
             overrides: Optional[str] = None, **request) -> dict:
        """Trigger an ad-hoc task on a running training job from YAML, overrides, or fields."""
        resolved_yaml = resolve_path(self, yaml_path, skip_uri=False) if yaml_path else None
        payload = build_task_command_payload(
            name=name, type=type, fields=fields, yaml_path=resolved_yaml, overrides=overrides,
        )
        return self.command(id, "task", **payload, **request)


def _probe_roots() -> list[Path]:
    return run_roots(include_general_roots=True, include_repo=True)


def _found_probes(cmd, limit: int = env_variables.PROBE_REPORTS_LIMIT, root: Optional[str] = None) -> list[Path]:
    from matformer.interface.server import REPO, config
    from matformer.training.memory_probe import find_probe_reports
    roots = (
        [resolve_path(cmd, root, roots=_probe_roots(), skip_uri=False)]
        if root
        else [Path(one).expanduser() for one in list(config()["run_roots"]) + [str(REPO)]]
    )
    return find_probe_reports(roots, limit=limit)


def _resolve_probe_file(cmd, path: Optional[str], root: Optional[str] = None) -> Optional[Path]:
    target = (
        resolve_path(cmd, path, roots=_probe_roots(), skip_uri=False)
        if path
        else (_found_probes(cmd, 1, root) or [None])[0]
    )
    if target is not None and target.is_dir():
        target = resolve_path(cmd, str(target / "memory_probe.json"), roots=_probe_roots(), skip_uri=False)
    return target


@registry.register_commands("memory", description="Memory and speed probe reports")
class MemoryCommands(MatformerCommands):
    namespace = "memory"

    def reports(self, limit: int = env_variables.PROBE_REPORTS_LIMIT, root: Optional[str] = None) -> Table:
        """List saved memory probe reports with peak VRAM and throughput."""
        rows = []
        for path in _found_probes(self, int(limit), root):
            report = read_json(path)
            if report:
                rows.append({
                    "at": report.get("at", ""), "run": path.parent.name,
                    "gpu": report.get("gpu", ""), "rows": report.get("rows_per_rank"),
                    "tokens": report.get("tokens_per_rank"), "peak MiB": report.get("peak_mib"),
                    "vram MiB": report.get("vram_mib"),
                    "tok/s": round(report.get("speed_tokens_per_second") or 0), "path": str(path),
                })
        return Table(["at", "run", "gpu", "rows", "tokens", "peak MiB", "vram MiB", "tok/s", "path"], rows)

    def report(self, path: Optional[str] = None, root: Optional[str] = None, json: bool = False):
        """Show one saved memory probe report and each search attempt."""
        target = _resolve_probe_file(self, path, root)
        if target is None or not target.is_file():
            raise ValueError("no memory_probe.json under the configured run roots; pass `path` or `root`")
        report = read_json(target)
        if json:
            return report
        rows = [{"metric": key, "value": value} for key, value in report.items() if key != "probes"]
        rows += [{"metric": f"attempt at {one.get('rows')} rows",
                  "value": f"{one.get('peak_mib')} MiB · {'fits' if one.get('fits') else 'OOM'}"}
                 for one in report.get("probes", [])]
        return Table(["metric", "value"], rows)

    def delete(self, path: str) -> dict:
        """Delete a saved memory_probe.json report."""
        target = _resolve_probe_file(self, path)
        if target is None or target.name != "memory_probe.json" or not target.is_file():
            raise ValueError(f"not a saved memory_probe.json file: {path}")
        target.unlink()
        return {"deleted": str(target), "msg": f"deleted {target.name}"}
