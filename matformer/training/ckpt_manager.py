# matformer/training/ckpt_manager.py
from __future__ import annotations

import csv
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Iterable, NamedTuple


_SAFE_SEGMENT = re.compile(r"[^A-Za-z0-9.+_-]+")
_VERSION_DIR = re.compile(r"^v(\d+)$")
_URI_SCHEMES = ("latest://", "ckpt://")
_SKIP_DIRS = {"logs", "__pycache__"}


class _CkptRecord(NamedTuple):
    project: str
    run_name: str
    sweep: str
    model_name: str
    version: int
    step: int
    path: Path


def _sanitize(value) -> str:
    if value is None:
        return ""
    return _SAFE_SEGMENT.sub("_", str(value).strip()).strip("._-")


def _human_size(n: int) -> str:
    val = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(val) < 1024 or unit == "TiB":
            return f"{int(val)} B" if unit == "B" else f"{val:.1f} {unit}"
        val /= 1024
    return f"{n} B"


def _safe_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _iter_files(root: Path, filename_pred, *, max_depth: int = 5) -> Iterable[Path]:
    """Bounded, symlink-safe directory walk skipping hidden folders, logs, and *_plugins folders."""
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        folder, depth = stack.pop()
        subdirs: list[tuple[Path, int]] = []
        files: list[Path] = []
        try:
            with os.scandir(folder) as it:
                for entry in it:
                    name = entry.name
                    if name.startswith("."):
                        continue
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_file(follow_symlinks=False):
                            if filename_pred(name):
                                files.append(Path(entry.path))
                        elif entry.is_dir(follow_symlinks=False) and depth < max_depth:
                            if name in _SKIP_DIRS or name.endswith("_plugins"):
                                continue
                            subdirs.append((Path(entry.path), depth + 1))
                    except OSError:
                        continue
        except OSError:
            continue
        files.sort()
        yield from files
        subdirs.sort(key=lambda pair: pair[0].name, reverse=True)
        stack.extend(subdirs)


class CheckpointDirectoryManager:
    """
    Manages checkpoint filenames, versioning, project/run/sweep hierarchy, and a resume log.

    Layout:
        {root_path}/{project_name}/{run_name}/[sweeps/{sweep}/]v{version}/{model_name}_v_{version}_s_{step}.ckpt
        {root_path}/{project_name}/{run_name}/[sweeps/{sweep}/]v{version}/{model_name}_v_{version}_s_{step}_plugins/

    When ``save_path`` is omitted, ``root_path`` defaults to ``$MATFORMER_ASSETS/checkpoints``
    (or ``./checkpoints`` if ``MATFORMER_ASSETS`` is not configured).

    Resume log (matformer_resume.csv):
        project, run_name, model_name, version, step, filename, timestamp, sweep, sweep_description
    """

    version_string = "_v_"
    step_string    = "_s_"
    extension      = ".ckpt"
    resume_file    = "matformer_resume.csv"
    sweeps_subdir  = "sweeps"
    resume_header  = [
        "project", "run_name", "model_name", "version", "step",
        "filename", "timestamp", "sweep", "sweep_description",
    ]

    def __init__(
        self,
        save_path: str | Path | None = None,
        model_name: str = "checkpoint",
        version: int | None = None,
        sweep=None,
        project_name: str | None = None,
        run_name: str | None = None,
    ):
        self.root_path = self.resolve_root(save_path)
        self.project_name = _sanitize(project_name)
        self.run_name = _sanitize(run_name)
        self.sweep_name, self.sweep_description = self._normalize_sweep(sweep)
        self.save_path = self._build_save_path(
            self.root_path, self.project_name, self.run_name, self.sweep_name
        )
        self.model_name = model_name
        self.current_step = 0
        self.current_version = version if version is not None else self._latest_version()

    @classmethod
    def default_root(cls) -> Path:
        from matformer.utils import matformer_assets
        return matformer_assets.area("checkpoints") or Path("./checkpoints")

    @classmethod
    def resolve_root(cls, save_path: str | Path | None = None) -> Path:
        if save_path is None or str(save_path).strip() == "":
            return cls.default_root()
        from matformer.utils import matformer_assets
        return Path(matformer_assets.expand(str(save_path))).expanduser()

    @classmethod
    def _build_save_path(cls, root: Path, project: str, run_name: str, sweep: str) -> Path:
        base = root
        if project:
            base = base / project
        if run_name:
            base = base / run_name
        if sweep:
            base = base / cls.sweeps_subdir / sweep
        return base

    @staticmethod
    def _normalize_sweep(sweep) -> tuple[str, str]:
        if sweep is None or sweep == "":
            return "", ""
        if isinstance(sweep, dict):
            raw_name = sweep.get("name") or sweep.get("group") or ""
            desc = sweep.get("describe") or "  ".join(
                f"{k}={v}" for k, v in (sweep.get("values") or {}).items()
            ) or str(raw_name)
        elif hasattr(sweep, "name"):
            raw_name = getattr(sweep, "name", "") or ""
            desc = sweep.describe() if hasattr(sweep, "describe") else str(raw_name)
        else:
            raw_name = str(sweep).strip()
            desc = raw_name
        return _sanitize(raw_name), str(desc).strip()

    @classmethod
    def _extract_hierarchy(cls, root: Path, target: Path) -> tuple[str, str, str]:
        """Extract (project, run_name, sweep) from a checkpoint or CSV path relative to root."""
        try:
            parts = list(target.relative_to(root).parts[:-1])
        except ValueError:
            return "", "", ""
        if parts and _VERSION_DIR.match(parts[-1]):
            parts.pop()
        sweep = ""
        if len(parts) >= 2 and parts[-2] == cls.sweeps_subdir:
            sweep = parts.pop()
            parts.pop()
        if len(parts) >= 2:
            return parts[0], "/".join(parts[1:]), sweep
        if len(parts) == 1:
            return "", parts[0], sweep
        return "", "", sweep

    def version_dir(self, version: int | None = None) -> Path:
        v = self.current_version if version is None else int(version)
        return self.save_path / f"v{v}"

    def _scan(self) -> list[tuple[int, int, Path]]:
        """Parse all on-disk checkpoints for this manager -> [(version, step, path)]."""
        if not self.save_path.is_dir():
            return []
        out, prefix = [], self.model_name + self.version_string
        folders = [self.save_path] + sorted(
            d for d in self.save_path.iterdir()
            if d.is_dir() and _VERSION_DIR.match(d.name)
        )
        for folder in folders:
            for p in folder.glob(f"{prefix}*{self.extension}"):
                if (parsed := self.parse(p.name)):
                    out.append((parsed[1], parsed[2], p))
        return out

    @classmethod
    def parse(cls, filename: str):
        """The (model_name, version, step) one checkpoint filename states, None when it is not ours."""
        try:
            name, _, tail = Path(filename).stem.partition(cls.version_string)
            if not name or not tail:
                return None
            version, sep, step = tail.partition(cls.step_string)
            if not sep:
                return None
            return name, int(version), int(step)
        except ValueError:
            return None

    @classmethod
    def _scan_dir(
        cls,
        location,
        model_name: str | None = None,
        sweep: str | None = None,
        project: str | None = None,
        run_name: str | None = None,
    ) -> list[_CkptRecord]:
        """Scan a checkpoint tree -> sorted list of _CkptRecord."""
        path = cls.resolve_root(location)
        if not path.is_dir():
            return []
        want_proj = _sanitize(project) if project not in (None, "", "all") else None
        want_run = _sanitize(run_name) if run_name not in (None, "", "all") else None
        want_sweep = None if sweep in (None, "all") else ("" if sweep == "" else _sanitize(sweep))
        found: list[_CkptRecord] = []
        for one in _iter_files(path, lambda n: n.endswith(cls.extension)):
            parsed = cls.parse(one.name)
            if not parsed:
                continue
            mname, ver, step = parsed
            if model_name and mname != model_name:
                continue
            proj, run, sw = cls._extract_hierarchy(path, one)
            if want_proj is not None and proj != want_proj:
                continue
            if want_run is not None and run != want_run:
                continue
            if want_sweep is not None and sw != want_sweep:
                continue
            found.append(_CkptRecord(proj, run, sw, mname, ver, step, one))
        found.sort(key=lambda r: (r.project, r.run_name, r.sweep, r.model_name, r.version, r.step))
        return found

    @classmethod
    def is_checkpoint_dir(cls, location) -> bool:
        path = cls.resolve_root(location)
        if not path.is_dir():
            return False
        try:
            if (path / cls.resume_file).is_file():
                return True
        except OSError:
            return False
        for one in _iter_files(path, lambda n: n == cls.resume_file or n.endswith(cls.extension)):
            if one.name == cls.resume_file or cls.parse(one.name) is not None:
                return True
        return False

    @classmethod
    def read_resume_log(cls, location) -> list[dict]:
        path = cls.resolve_root(location)
        if not path.is_dir():
            return []
        root_csv = path / cls.resume_file
        csv_files = [root_csv] if root_csv.is_file() else list(
            _iter_files(path, lambda n: n == cls.resume_file, max_depth=4)
        )
        rows = []
        for csv_path in csv_files:
            def_proj, def_run, def_sweep = cls._extract_hierarchy(path, csv_path)
            try:
                with open(csv_path, "r", encoding="utf-8", newline="") as fh:
                    reader = csv.reader(fh)
                    header = next(reader, None)
                    if not header:
                        continue
                    cols = [c.strip() for c in header]
                    for raw in reader:
                        if not raw:
                            continue
                        rec = {cols[i]: (raw[i] if i < len(raw) else "") for i in range(len(cols))}
                        rows.append({
                            "project": rec.get("project", "") or def_proj,
                            "run_name": rec.get("run_name", "") or def_run,
                            "model_name": rec.get("model_name", ""),
                            "version": int(rec["version"]) if str(rec.get("version", "")).isdigit() else rec.get("version", ""),
                            "step": int(rec["step"]) if str(rec.get("step", "")).isdigit() else rec.get("step", ""),
                            "filename": rec.get("filename", ""),
                            "timestamp": rec.get("timestamp", ""),
                            "sweep": rec.get("sweep", "") or def_sweep,
                            "sweep_description": rec.get("sweep_description", ""),
                        })
            except OSError:
                continue
        return rows

    @classmethod
    def _record_to_entry(cls, rec: _CkptRecord) -> dict:
        try:
            st = rec.path.stat()
            size, mtime = st.st_size, time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime))
        except OSError:
            size, mtime = 0, ""
        pdir = rec.path.with_name(
            f"{rec.model_name}{cls.version_string}{rec.version}{cls.step_string}{rec.step}_plugins"
        )
        has_plugins = pdir.is_dir() and any(pdir.glob("*.pt"))
        return {
            "project": rec.project,
            "run_name": rec.run_name,
            "model_name": rec.model_name,
            "sweep": rec.sweep,
            "version": rec.version,
            "step": rec.step,
            "filename": rec.path.name,
            "path": str(rec.path),
            "size": size,
            "size_human": _human_size(size),
            "mtime": mtime,
            "has_plugins": has_plugins,
            "plugins_dir": str(pdir) if has_plugins else "",
        }

    @classmethod
    def inspect(
        cls,
        location,
        model_name: str | None = None,
        sweep: str | None = None,
        project: str | None = None,
        run_name: str | None = None,
    ) -> dict:
        path = cls.resolve_root(location)
        is_dir = cls.is_checkpoint_dir(path)
        found = cls._scan_dir(
            path, model_name=model_name, sweep=sweep, project=project, run_name=run_name
        ) if is_dir else []
        entries = [cls._record_to_entry(rec) for rec in found]
        projects = sorted({e["project"] for e in entries if e["project"]})
        runs = sorted({e["run_name"] for e in entries if e["run_name"]})
        models = sorted({e["model_name"] for e in entries})
        sweeps = sorted({e["sweep"] for e in entries if e["sweep"]})
        versions = sorted({e["version"] for e in entries})
        latest = max(entries, key=lambda e: (e["version"], e["step"], e["mtime"])) if entries else None
        return {
            "path": str(path),
            "is_checkpoint_dir": is_dir,
            "projects": projects,
            "run_names": runs,
            "models": models,
            "sweeps": sweeps,
            "versions": versions,
            "count": len(entries),
            "latest": latest,
            "checkpoints": entries,
            "resume_log": cls.read_resume_log(path) if is_dir else [],
        }

    @classmethod
    def resolve_checkpoint(
        cls,
        location,
        version: int | None = None,
        step: int | None = None,
        model_name: str | None = None,
        sweep: str | None = None,
        project: str | None = None,
        run_name: str | None = None,
    ) -> Path:
        if isinstance(location, str) and location.startswith(_URI_SCHEMES):
            return cls.resolve_uri(location)
        path = cls.resolve_root(location)
        if path.is_file():
            return path
        found = cls._scan_dir(
            path, model_name=model_name, sweep=sweep, project=project, run_name=run_name
        )
        if not found:
            raise FileNotFoundError(f"No checkpoints found in {path}")
        if version is not None:
            found = [r for r in found if r.version == int(version)]
            if not found:
                raise FileNotFoundError(f"No checkpoint with version {version} in {path}")
        else:
            latest_v = max(r.version for r in found)
            found = [r for r in found if r.version == latest_v]
        if step is not None:
            exact = [r for r in found if r.step == int(step)]
            if not exact:
                avail = ", ".join(str(r.step) for r in found[:10])
                raise FileNotFoundError(f"No checkpoint at step {step} in {path} (available: {avail})")
            return exact[-1].path
        return max(found, key=lambda r: (r.version, r.step, _safe_mtime(r.path))).path

    @classmethod
    def latest(
        cls,
        project: str | None = None,
        run_name: str | None = None,
        *,
        sweep: str | None = None,
        version: int | None = None,
        step: int | None = None,
        model_name: str | None = None,
        root: str | Path | None = None,
    ) -> Path:
        """
        Syntactic sugar to retrieve the latest checkpoint from the nested hierarchy.

        Examples::
            CheckpointDirectoryManager.latest("my_project", "my_run")
            CheckpointDirectoryManager.latest("my_project/my_run")
            CheckpointDirectoryManager.latest("my_project/my_run/lr_1e-4")
            CheckpointDirectoryManager.latest("my_project/my_run/v2")
            CheckpointDirectoryManager.latest()  # latest under $CHECKPOINT_ASSETS
        """
        if project and run_name is None and "/" in str(project):
            parts = [p for p in str(project).strip("/").split("/") if p]
            if parts and _VERSION_DIR.match(parts[-1]) and version is None:
                version = int(_VERSION_DIR.match(parts.pop()).group(1))
            project = parts[0] if len(parts) >= 1 else None
            run_name = parts[1] if len(parts) >= 2 else None
            if len(parts) >= 3 and sweep is None:
                sweep = parts[3] if (parts[2] == cls.sweeps_subdir and len(parts) >= 4) else parts[2]
        base = cls.resolve_root(root)
        if sweep is None and (project or run_name):
            try:
                return cls.resolve_checkpoint(
                    base, version=version, step=step, model_name=model_name,
                    sweep="", project=project, run_name=run_name,
                )
            except FileNotFoundError:
                pass
        return cls.resolve_checkpoint(
            base,
            version=version,
            step=step,
            model_name=model_name,
            sweep=sweep,
            project=project,
            run_name=run_name,
        )

    @classmethod
    def resolve_uri(cls, uri: str, root: str | Path | None = None) -> Path:
        """Resolve ``latest://project/run[/sweep][/vN]`` or ``ckpt://...`` to a checkpoint Path."""
        spec = str(uri).strip()
        for scheme in _URI_SCHEMES:
            if spec.startswith(scheme):
                spec = spec[len(scheme):]
                break
        spec = spec.strip("/")
        if not spec:
            return cls.latest(root=root)
        return cls.latest(spec, root=root)

    @classmethod
    def export_checkpoint(
        cls,
        ckpt_path,
        out_path,
        *,
        weights_only: bool = False,
        strip_training_state: bool = True,
    ) -> dict:
        import torch
        src = Path(ckpt_path)
        dst = Path(out_path)
        if not src.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            blob = torch.load(src, map_location="cpu", weights_only=False, mmap=True)
        except RuntimeError:
            blob = torch.load(src, map_location="cpu", weights_only=False)
        state = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
        ext = dst.suffix.lower()
        if ext == ".safetensors":
            from safetensors.torch import save_file
            tensors = {k: v.detach().cpu().contiguous() for k, v in state.items() if torch.is_tensor(v)}
            save_file(tensors, str(dst))
            mode = "safetensors"
        elif weights_only or ext == ".pt":
            tensors = {k: v.detach().cpu() for k, v in state.items() if torch.is_tensor(v)}
            torch.save(tensors, dst)
            mode = "weights_only"
        else:
            if isinstance(blob, dict) and strip_training_state:
                out_blob = {k: v for k, v in blob.items()
                            if k not in ("optimizer", "scheduler", "datamodule", "training_meta")}
                if "state_dict" in out_blob:
                    out_blob["state_dict"] = {
                        k: (v.detach().cpu() if torch.is_tensor(v) else v)
                        for k, v in out_blob["state_dict"].items()
                    }
            else:
                out_blob = blob
            torch.save(out_blob, dst)
            mode = "standalone_ckpt"
        size = dst.stat().st_size
        return {"source": str(src), "output": str(dst), "mode": mode,
                "size": size, "size_human": _human_size(size),
                "msg": f"exported {dst.name} ({_human_size(size)})"}

    def _latest_version(self) -> int:
        return max((v for v, _, _ in self._scan()), default=1)

    @classmethod
    def select(
        cls,
        location,
        model_name: str | None = None,
        every_n_steps: int = 0,
        versions=None,
        last: int = 0,
        sweep: str | None = None,
        project: str | None = None,
        run_name: str | None = None,
        *,
        as_entries: bool = False,
    ) -> list:
        path = cls.resolve_root(location)
        if not path.is_dir():
            return [] if as_entries else [str(location)]
        found = cls._scan_dir(
            path, model_name=model_name, sweep=sweep, project=project, run_name=run_name
        )
        if not found:
            return [] if as_entries else [str(location)]
        if versions:
            wanted_v = {int(v) for v in versions}
            found = [r for r in found if r.version in wanted_v]
        else:
            newest: dict[tuple[str, str, str, str], int] = {}
            for r in found:
                key = (r.project, r.run_name, r.sweep, r.model_name)
                newest[key] = max(newest.get(key, r.version), r.version)
            found = [r for r in found if r.version == newest[(r.project, r.run_name, r.sweep, r.model_name)]]
        if every_n_steps:
            stepped = [r for r in found if r.step % int(every_n_steps) == 0]
            if not stepped:
                raise ValueError(
                    f"every_n_steps={every_n_steps} selects none of the checkpoints "
                    f"in {path} (steps: {', '.join(str(r.step) for r in found[:8])})"
                )
            found = stepped
        if last and found:
            found = found[-int(last):]
        if as_entries:
            return [cls._record_to_entry(r) for r in found]
        return [str(r.path) for r in found] if found else [str(location)]

    @classmethod
    def build_sweep_configs(
        cls,
        location,
        *,
        cfg=None,
        overrides=None,
        tokenizer: str | None = None,
        model_name: str | None = None,
        every_n_steps: int = 0,
        versions=None,
        last: int = 0,
        sweep: str | None = None,
        project: str | None = None,
        run_name: str | None = None,
    ):
        from matformer.matformer_configs import MatformerConfigs
        files = [cfg] if isinstance(cfg, str) else list(cfg or [])
        configs = MatformerConfigs.create_configs(files, overrides=overrides or None)
        if tokenizer:
            configs.import_config({"tokenizer": {"pretrained_name": tokenizer}})
        if location in (None, ""):
            return configs, None
        entry: dict = {"type": "matformer", "name": "default", "path": str(location)}
        for key, val in (
            ("project", project),
            ("run_name", run_name),
            ("model_name", model_name),
            ("every_n_steps", int(every_n_steps or 0)),
            ("versions", versions),
            ("last", int(last or 0)),
            ("sweep", sweep),
        ):
            if val not in (None, "", [], 0):
                entry[key] = val
        configs.import_config({"checkpoint": [entry]})
        return configs, entry

    def _ckpt_path(self, step: int) -> Path:
        name = f"{self.model_name}{self.version_string}{self.current_version}{self.step_string}{step}{self.extension}"
        return self.version_dir() / name

    def _version_ckpts(self) -> list[tuple[int, Path]]:
        return [(s, p) for v, s, p in self._scan() if v == self.current_version]

    def latest_checkpoint(self, version: int | None = None) -> Path | None:
        """Latest checkpoint path for this manager (defaults to latest version on disk)."""
        scanned = self._scan()
        if not scanned:
            return None
        target_v = max(v for v, _, _ in scanned) if version is None else int(version)
        matching = [(s, p) for v, s, p in scanned if v == target_v]
        return max(matching, key=lambda x: x[0])[1] if matching else None

    def set_version(self, version: int):
        self.current_version = version

    def advance_version(self):
        self.current_version += 1
        self.current_step = 0

    def return_save_path(self, step: int) -> Path:
        self.current_step = step
        self.version_dir().mkdir(parents=True, exist_ok=True)
        return self._ckpt_path(step)

    def _append_resume_row(self, csv_path: Path, filename: str, step: int, ts: str):
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not csv_path.exists()
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if is_new:
                writer.writerow(self.resume_header)
            writer.writerow([
                self.project_name, self.run_name, self.model_name, self.current_version,
                step, filename, ts, self.sweep_name, self.sweep_description,
            ])

    def mark_saved(self, step: int, path: Path):
        """Append to the resume log (both run/sweep folder and root folder). Call on rank 0 only."""
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            local_rel = str(path.relative_to(self.save_path))
        except ValueError:
            local_rel = path.name
        self._append_resume_row(self.save_path / self.resume_file, local_rel, step, ts)
        if self.save_path != self.root_path:
            try:
                root_rel = str(path.relative_to(self.root_path))
            except ValueError:
                root_rel = path.name
            self._append_resume_row(self.root_path / self.resume_file, root_rel, step, ts)

    def resume(self) -> tuple[Path | None, int]:
        """Last checkpoint of current version, or (None, 0) if none exists."""
        ckpts = self._version_ckpts()
        if not ckpts:
            return None, 0
        step, path = max(ckpts, key=lambda x: x[0])
        self.current_step = step
        return path, step

    def start_from_scratch(self) -> tuple[None, int]:
        """Advance version, reset step. Load path is None (no weights to load)."""
        self.advance_version()
        return None, 0

    def restart_from_step(self, desired_step: int) -> tuple[Path | None, int]:
        """Closest checkpoint >= desired_step in current version, then advance version."""
        ckpts = self._version_ckpts()
        above = [(s, p) for s, p in ckpts if s >= desired_step]
        step, path = min(above or ckpts, key=lambda x: x[0]) if ckpts else (0, None)
        self.advance_version()
        self.current_step = step
        return path, step

    def plugins_dir(self, step: int) -> Path:
        """Companion plugins folder stored alongside the checkpoint inside v{version}/."""
        d = self.version_dir() / (
            f"{self.model_name}{self.version_string}{self.current_version}{self.step_string}{step}_plugins"
        )
        d.mkdir(parents=True, exist_ok=True)
        return d

    def decide_checkpoint(self, checkpoint=None, start_from_scratch=False, start_from_step=None):
        """
        Decide what this run starts from. Returns (load_path, step, reason).

        - checkpoint: explicit Matformer .ckpt, checkpoint folder, or ``latest://project/run`` URI.
          Continues that run's state in a new version; to fine-tune from it, set
          what_to_reset to "optimizer,lr_scheduler,datamodule,steps".
        - start_from_scratch: new version, nothing loaded.
        - start_from_step: closest checkpoint >= that step in the current version, then new version.
        - otherwise: resume the latest checkpoint of the current version, or scratch if none.
        """
        if checkpoint:
            if isinstance(checkpoint, str) and checkpoint.startswith(_URI_SCHEMES):
                target = self.resolve_uri(checkpoint)
            else:
                target = self.resolve_root(checkpoint)
                if target.is_dir() and self.is_checkpoint_dir(target):
                    target = self.resolve_checkpoint(target)
            if not target.is_file():
                raise FileNotFoundError(f"Explicit checkpoint not found: {checkpoint}")
            self.advance_version()
            return target, 0, f"explicit checkpoint {target}"
        if start_from_scratch:
            path, step = self.start_from_scratch()
            return path, step, "From scratch (new version)"
        path, step = (self.restart_from_step(start_from_step) if start_from_step
                      else self.resume())
        reason = f"{path} at step {step}" if path else "From scratch (nothing to resume)"
        return path, step, reason


latest_checkpoint = CheckpointDirectoryManager.latest
