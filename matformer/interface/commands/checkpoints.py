# matformer/interface/commands/checkpoints.py
"""Unified `checkpoints` RPC CommandSet over CheckpointDirectoryManager and holders."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Optional

from matformer.interface.commands.base import MatformerCommands
from matformer.interface.commands.command_utils import (
    is_server_mode,
    parse_lines,
    parse_list,
    resolve_path,
    sweep_points_payload,
)
from matformer.matformer_registry import registry
from matformer.training.ckpt_manager import CheckpointDirectoryManager
from matformer.utils.presentations.table import Table

_LIST_COLS = ["project", "run_name", "model_name", "sweep", "version", "step",
              "size_human", "mtime", "has_plugins", "filename"]


def _all_opt(value: Optional[str]) -> Optional[str]:
    return None if value in (None, "", "all") else value


def _ckpt_filters(*, model_name=None, sweep=None, project=None, run_name=None,
                  every_n_steps=None, versions=None, last=None) -> dict:
    out = {
        "model_name": str(model_name).strip() or None if model_name is not None else None,
        "sweep": _all_opt(sweep),
        "project": _all_opt(project),
        "run_name": _all_opt(run_name),
    }
    if every_n_steps is not None:
        out["every_n_steps"] = int(every_n_steps or 0)
    if versions is not None:
        if versions in (None, ""):
            out["versions"] = None
        elif isinstance(versions, int):
            out["versions"] = [versions]
        elif isinstance(versions, (list, tuple)):
            out["versions"] = [int(v) for v in versions]
        else:
            parts = [p.strip() for p in re.split(r"[\s,]+", str(versions)) if p.strip()]
            out["versions"] = [int(p) for p in parts] or None
    if last is not None:
        out["last"] = int(last or 0)
    return out


@registry.register_commands("checkpoints", description="Inspect, load, export, resume, and sweep checkpoint folders")
class CheckpointCommands(MatformerCommands):
    namespace = "checkpoints"
    positionals = {
        "inspect": ("path",), "list": ("path",), "latest": ("project", "run_name"),
        "config": ("path",), "load": ("path",), "export": ("path", "output"),
        "resume_train": ("path",), "sweep_preview": ("path",), "sweep_run": ("path",), "runs": ("path",),
    }
    views = {"runs": {"columns": ["id", "project", "run", "sweep", "status", "steps", "started"],
                      "empty": "no linked runs found"}}

    def _resolve(self, path: str, *, write: bool = False) -> Path:
        if not (path and str(path).strip()):
            raise ValueError("checkpoint folder path is required")
        return resolve_path(self, path, write=write, skip_uri=False)

    def _ensure_ckpt_dir(self, path: str) -> Path:
        target = self._resolve(path)
        if not target.is_dir():
            raise ValueError(f"'{path}' is not a directory")
        if not CheckpointDirectoryManager.is_checkpoint_dir(target):
            raise ValueError(f"'{path}' is not a recognized Matformer checkpoint folder "
                             f"(no *_v_*_s_*.ckpt files or matformer_resume.csv found)")
        return target

    def _linked_runs(self, folder: Path) -> list:
        try:
            from matformer.interface.commands.runs import RunsCommands
            return RunsCommands().list(save_dir=str(folder))
        except Exception:
            return []

    def _resolve_target_ckpt(self, path: str, *, version: Optional[int] = None, step: Optional[int] = None,
                             model_name: Optional[str] = None, sweep: Optional[str] = None,
                             project: Optional[str] = None, run_name: Optional[str] = None) -> Path:
        if isinstance(path, str) and path.startswith(("latest://", "ckpt://")):
            return CheckpointDirectoryManager.resolve_uri(path)
        target = self._resolve(path)
        if target.is_file():
            return target
        return CheckpointDirectoryManager.resolve_checkpoint(
            self._ensure_ckpt_dir(path), version=version, step=step,
            **_ckpt_filters(model_name=model_name, sweep=sweep, project=project, run_name=run_name),
        )

    def latest(self, project: Optional[str] = None, run_name: Optional[str] = None,
               sweep: Optional[str] = None, version: Optional[int] = None,
               step: Optional[int] = None, model_name: Optional[str] = None,
               root: Optional[str] = None) -> dict:
        """Resolve the latest checkpoint path under $CHECKPOINT_ASSETS (or `root`)."""
        ckpt = CheckpointDirectoryManager.latest(
            project, run_name, sweep=sweep, version=version, step=step,
            model_name=model_name, root=self._resolve(root) if root else None,
        )
        parsed = CheckpointDirectoryManager.parse(ckpt.name)
        return {
            "path": str(ckpt), "filename": ckpt.name,
            "model_name": parsed[0] if parsed else ckpt.stem,
            "version": parsed[1] if parsed else None, "step": parsed[2] if parsed else None,
        }

    def inspect(self, path: str, model_name: Optional[str] = None, sweep: Optional[str] = None,
                project: Optional[str] = None, run_name: Optional[str] = None) -> dict:
        """Inspect a checkpoint folder: projects, runs, models, sweeps, versions, steps, and linked runs."""
        target = self._ensure_ckpt_dir(path)
        info = CheckpointDirectoryManager.inspect(
            target, **_ckpt_filters(model_name=model_name, sweep=sweep, project=project, run_name=run_name)
        )
        info["runs"] = self._linked_runs(target)
        return info

    def list(self, path: str, model_name: Optional[str] = None, every_n_steps: int = 0,
             versions: Any = None, last: int = 0, sweep: Optional[str] = None,
             project: Optional[str] = None, run_name: Optional[str] = None) -> Table:
        """List selected checkpoints in a checkpoint folder."""
        target = self._ensure_ckpt_dir(path)
        rows = CheckpointDirectoryManager.select(
            target, as_entries=True,
            **_ckpt_filters(model_name=model_name, every_n_steps=every_n_steps,
                            versions=versions, last=last, sweep=sweep, project=project, run_name=run_name),
        )
        return Table(_LIST_COLS, rows, empty_text="no checkpoints selected")

    def config(self, path: str, version: Optional[int] = None, step: Optional[int] = None,
               model_name: Optional[str] = None, sweep: Optional[str] = None,
               project: Optional[str] = None, run_name: Optional[str] = None) -> dict:
        """Read the embedded configuration from a checkpoint file or folder."""
        from matformer.loading.matformer_holder import MatformerCheckpointHolder
        ckpt = self._resolve_target_ckpt(path, version=version, step=step, model_name=model_name,
                                         sweep=sweep, project=project, run_name=run_name)
        return MatformerCheckpointHolder.read_config(ckpt)

    def load(self, path: str, version: Optional[int] = None, step: Optional[int] = None,
             model_name: Optional[str] = None, sweep: Optional[str] = None,
             project: Optional[str] = None, run_name: Optional[str] = None,
             task: Optional[str] = None, device: Optional[str] = None, force: bool = False) -> dict:
        """Load a specific checkpoint (or latest from a folder) into the live Task session."""
        from matformer.interface.commands.tasks import ACTIVE, ServerTaskHost, TaskCommands
        ckpt = self._resolve_target_ckpt(path, version=version, step=step, model_name=model_name,
                                         sweep=sweep, project=project, run_name=run_name)
        cmds = ACTIVE[-1] if ACTIVE else TaskCommands(host=ServerTaskHost() if is_server_mode(self) else None)
        return cmds.load(model=str(ckpt), task=task, device=device, force=bool(force))

    def export(self, path: str, output: str, version: Optional[int] = None, step: Optional[int] = None,
               model_name: Optional[str] = None, sweep: Optional[str] = None,
               project: Optional[str] = None, run_name: Optional[str] = None,
               weights_only: bool = False, strip_training_state: bool = True) -> dict:
        """Export a checkpoint as a standalone model (.ckpt, .pt, or .safetensors)."""
        ckpt = self._resolve_target_ckpt(path, version=version, step=step, model_name=model_name,
                                         sweep=sweep, project=project, run_name=run_name)
        return CheckpointDirectoryManager.export_checkpoint(
            ckpt, self._resolve(output, write=True),
            weights_only=bool(weights_only), strip_training_state=bool(strip_training_state),
        )

    def resume_train(self, path: str, version: Optional[int] = None, step: Optional[int] = None,
                     model_name: Optional[str] = None, sweep: Optional[str] = None,
                     config: Any = None, overrides: Any = None, reset: Optional[str] = None,
                     start_from_scratch: bool = False, name: Optional[str] = None,
                     project: str = "gui", options: Optional[Dict[str, Any]] = None,
                     gpus: Optional[str] = None, **extra) -> dict:
        """Queue a training run continuing from a selected checkpoint."""
        from matformer.interface.server import jobs
        ckpt = self._resolve_target_ckpt(path, version=version, step=step, model_name=model_name, sweep=sweep)
        opts = {**(options or {}), "checkpoint": str(ckpt)}
        if reset:
            opts["what_to_reset"] = reset
        if start_from_scratch:
            opts["start_from_scratch"] = True
        return jobs.submit_training({
            **extra, "config": [str(self._resolve(c)) for c in parse_list(config)],
            "overrides": parse_lines(overrides, strip_comments=True), "options": opts,
            "gpus": gpus, "name": name or f"resume-{ckpt.stem}", "project": project or "gui",
        })

    def sweep_preview(self, path: str, every_n_steps: int = 0, versions: Any = None,
                      last: int = 0, model_name: Optional[str] = None, sweep: Optional[str] = None,
                      project: Optional[str] = None, run_name: Optional[str] = None,
                      task_type: str = "static_model_analysis", cfg: Any = None, overrides: Any = None) -> dict:
        """Preview the checkpoints and sweep points that a checkpoint sweep will evaluate."""
        target = self._ensure_ckpt_dir(path)
        filters = _ckpt_filters(model_name=model_name, sweep=sweep, project=project, run_name=run_name,
                                every_n_steps=every_n_steps, versions=versions, last=last)
        configs, entry = CheckpointDirectoryManager.build_sweep_configs(
            target,
            cfg=[str(self._resolve(c)) for c in parse_list(cfg)],
            overrides=parse_lines(overrides, strip_comments=True),
            **filters,
        )
        points = configs.sweep_points()
        if points:
            return sweep_points_payload(points, task=task_type)
        picked = CheckpointDirectoryManager.select(
            target, model_name=entry.get("model_name"),
            every_n_steps=int(entry.get("every_n_steps", 0)), versions=entry.get("versions"),
            last=int(entry.get("last", 0)), sweep=entry.get("sweep"),
            project=entry.get("project"), run_name=entry.get("run_name"),
        )
        pts_out = [{"index": i, "name": Path(p).stem, "values": {"checkpoint.default.path": p},
                    "describe": f"checkpoint.default.path={Path(p).name}"}
                   for i, p in enumerate(picked, 1)]
        return {"task": task_type, "runs": len(pts_out),
                "dimensions": sorted({k for pt in pts_out for k in (pt.get("values") or {})}),
                "points": pts_out}

    def sweep_run(self, path: str, task_type: str = "static_model_analysis",
                  every_n_steps: int = 0, versions: Any = None, last: int = 0,
                  model_name: Optional[str] = None, sweep: Optional[str] = None,
                  project_filter: Optional[str] = None, run_filter: Optional[str] = None,
                  cfg: Any = None, overrides: Any = None, task_fields: Optional[Dict[str, Any]] = None,
                  mode: Optional[str] = None, input: Optional[str] = None, column: str = "text",
                  label: Optional[str] = None, limit: Optional[int] = None, dataset: Optional[str] = None,
                  project: str = "checkpoint_eval", run_name: Optional[str] = None,
                  sweep_group: Optional[str] = None, device: Optional[str] = None) -> dict:
        """Enqueue a checkpoint sweep logged directly to RunDB."""
        from matformer.interface.server import jobs
        from matformer.tasks.launch import build_checkpoint_sweep_spec
        target = self._ensure_ckpt_dir(path)
        filters = _ckpt_filters(model_name=model_name, every_n_steps=every_n_steps, versions=versions,
                                last=last, sweep=sweep, project=project_filter, run_name=run_filter)
        picked = CheckpointDirectoryManager.select(target, **filters)
        if not picked or (len(picked) == 1 and Path(picked[0]).is_dir()):
            raise ValueError(f"No checkpoints match the selected filter in '{path}'")
        spec, proj, rname, sgroup = build_checkpoint_sweep_spec(
            target, task_type=task_type, filters=filters,
            cfg=[str(self._resolve(c)) for c in parse_list(cfg)],
            overrides=parse_lines(overrides, strip_comments=True),
            task_fields=task_fields, mode=mode,
            input_path=str(self._resolve(input)) if input else None,
            column=column, label=label, limit=limit, dataset=dataset,
            project=project, run_name=run_name, sweep_group=sweep_group, device=device,
        )
        job = jobs.submit_task(spec, name=rname, project=proj)
        return {"job": job.id, "id": job.id, "name": job.name, "project": proj, "run_name": rname,
                "sweep_group": sgroup, "count": len(picked),
                "msg": f"queued checkpoint sweep '{rname}' ({len(picked)} checkpoints) -> job {job.id}"}

    def runs(self, path: str) -> list:
        """List RunDB runs associated with this checkpoint folder."""
        return self._linked_runs(self._ensure_ckpt_dir(path))
