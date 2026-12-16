# matformer/interface/commands/fs.py
"""Real filesystem commands, jailed to the roots declared in server.ini (a datasets folder, the
repo, a checkpoints dir... the user may even grant "/"). Plus the favourites lists (fav_models /
fav_datasets), kept in one small JSON file: few lines, human-editable, no database."""
from __future__ import annotations

import csv
import grp
import json
import os
import pwd
import shlex
import shutil
import stat as statmod
import subprocess
import time
from datetime import datetime
from pathlib import Path

from matformer.interface.commands.base import MatformerCommands
from matformer.interface.commands.command_utils import (
    human_size,
    submit_python_job,
    write_text_file,
)
from matformer.interface.server import REPO, config
from matformer.matformer_registry import registry
from matformer.utils import env_variables, matformer_assets
from matformer.utils.presentations.table import Table

KINDS = ("models", "datasets")
PROTECTED_REPO_DIRS = ("matformer", ".git", ".venv")
PROTECTED_REPO_SUFFIXES = (".py", ".toml", ".lock")
_DEFAULT_SYNC_CATEGORIES = ("stores", "checkpoints", "configs", "datasets", "logs", "plugins")


def _allowed_roots(roots=None) -> list[Path]:
    return [Path(r).expanduser().resolve() for r in (config()["roots"] if roots is None else roots)]


def _is_protected(target: Path) -> bool:
    if ".git" in target.parts:
        return True
    repo = REPO.resolve()
    if target == repo or target in repo.parents:
        return True
    for name in PROTECTED_REPO_DIRS:
        base = repo / name
        if target == base or base in target.parents:
            return True
    return target.parent == repo and target.suffix in PROTECTED_REPO_SUFFIXES


def resolve(path: str, *, write: bool = False, roots=None, reject_root: bool | str = False) -> Path:
    """Absolute, symlink-free path; refuses anything outside the allowed roots.
    MATFORMER_ASSETS tokens ('$DATA_ASSETS/IRONITA/train.jsonl') are expanded first.
    Relative paths resolve against the first configured root. When ``write=True``,
    repository code and ``.git`` are rejected."""
    allowed = _allowed_roots(roots)
    if not allowed:
        raise PermissionError("no allowed roots configured")
    candidate = Path(matformer_assets.expand(path or "")).expanduser()
    base = allowed[0] if allowed[0].is_dir() else allowed[0].parent
    candidate = (candidate if candidate.is_absolute() else base / candidate).resolve(strict=False)
    if not any(candidate == r or r in candidate.parents for r in allowed):
        raise PermissionError(f"'{path}' is outside the allowed roots: {[str(r) for r in allowed]}")
    if write and _is_protected(candidate):
        raise PermissionError(f"'{path}' is protected against modification")
    if reject_root and candidate in allowed:
        verb = reject_root if isinstance(reject_root, str) else "modify"
        raise PermissionError(f"cannot {verb} root '{candidate}'")
    return candidate


def _favs():
    file = Path(config()["fav_file"]).expanduser()
    data = json.loads(file.read_text("utf-8")) if file.exists() else {}
    return file, {kind: data.get(kind, []) for kind in KINDS}


def _save_favs(file: Path, favs: dict):
    write_text_file(file, json.dumps(favs, indent=1))


def _detect_mdat(folder: Path) -> str | None:
    """Fast check whether a directory looks like an MDAT container or standalone dataset."""
    try:
        if (folder / "container.db").is_file() or (folder / "mdat_container.db").is_file():
            return "container"
        if (folder / "metadata.db").is_file():
            return "dataset" if ((folder / "data.dat").exists() or (folder / "meta.dat").exists()) else "container"
        if (folder / "data.mdb").is_file() or (folder / "data.dat").exists():
            return "dataset"
    except OSError:
        pass
    return None


def _detect_ckpt_dir(folder: Path) -> bool:
    """Fast O(1) non-recursive check: never walk subdirectories during fs.list/fs.info."""
    try:
        return (folder / "matformer_resume.csv").is_file()
    except OSError:
        return False


_resolve_asset_category = matformer_assets.resolve_area


def _parse_direction(direction: str) -> str:
    val = str(direction or "push").strip().lower()
    if val not in ("push", "pull"):
        raise ValueError(f"direction must be 'push' or 'pull' (got '{val}')")
    return val


def _rsync_local(raw: str, *, write: bool = False) -> str:
    resolved = str(resolve(raw, write=write))
    return resolved + ("/" if str(raw).endswith("/") and Path(resolved).is_dir() else "")


def _build_rsync_cmd(src: str, dst: str, *, ssh_host: str = None, ssh_port: int = 22,
                     ssh_key: str = None, delete: bool = False, dry_run: bool = False,
                     relative: bool = False) -> list[str]:
    if not shutil.which("rsync"):
        raise RuntimeError("rsync binary is not installed on this server")
    cmd = ["rsync", "-az", "--stats"]
    if relative:
        cmd.append("--relative")
    if dry_run:
        cmd.append("--dry-run")
    if delete:
        cmd.append("--delete")
    if ssh_host:
        ssh_cmd = f"ssh -p {int(ssh_port or 22)} -o BatchMode=yes -o StrictHostKeyChecking=accept-new"
        if ssh_key:
            ssh_cmd += f" -i {shlex.quote(os.path.expanduser(ssh_key))}"
        cmd += ["-e", ssh_cmd]
    return [*cmd, src, dst]


def execute_rsync_job(spec: dict) -> dict:
    """Abortable job entrypoint for fs.rsync and fs.sync_assets."""
    commands = list(spec.get("commands") or []) or ([spec["cmd"]] if spec.get("cmd") else [])
    if not commands:
        raise ValueError("execute_rsync_job needs 'commands' or 'cmd'")
    timeout = env_variables.RSYNC_TIMEOUT or None
    summaries = []
    for cmd in commands:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.stdout:
            print(proc.stdout, flush=True)
        if proc.returncode != 0:
            if proc.stderr:
                print(proc.stderr, flush=True)
            raise RuntimeError((proc.stderr or proc.stdout or f"rsync exited {proc.returncode}").strip())
        picked = [ln for ln in (proc.stdout or "").splitlines()
                  if "Number of" in ln or "Total transferred" in ln]
        summaries.append("\n".join(picked) or (proc.stdout or "").strip())
    return {
        "msg": "rsync completed",
        "summary": "\n".join(s for s in summaries if s),
        "commands": len(commands),
    }


def _submit_rsync(commands: list[list[str]], *, name: str | None, prefix: str, kind: str,
                  direction: str, dry_run: bool, as_job: bool, extra: dict | None = None) -> dict:
    meta = {"direction": direction, "dry_run": bool(dry_run), **(extra or {})}
    if as_job:
        job_name = name or f"{prefix}-{direction}-{datetime.now():%H%M%S}"
        return submit_python_job(
            job_name, "matformer.interface.commands.fs:execute_rsync_job",
            {"commands": commands}, kind=kind, project="fs", extra=meta,
        )
    res = execute_rsync_job({"commands": commands})
    return {**res, **meta} if extra else res


def _yaml_preview(target: Path, kind: str, cfg_dict, *, text: str | None = None,
                  editable: bool = False, **extra) -> dict:
    import yaml
    body = text if text is not None else yaml.safe_dump(cfg_dict, sort_keys=False, allow_unicode=True)
    return {"path": str(target), "kind": kind, "config": cfg_dict, "text": body,
            "editable": editable, **extra}


def _id_name(lookup, num: int) -> str:
    try:
        return lookup(num)[0]
    except KeyError:
        return str(num)


@registry.register_commands("fs", description="Filesystem access jailed to the configured roots")
class FsCommands(MatformerCommands):
    namespace = "fs"
    positionals = {"list": ("path",), "read": ("path",), "write": ("path",), "rename": ("path",),
                   "delete": ("path",), "mkdir": ("path",), "info": ("path",), "preview": ("path",),
                   "complete": ("prefix",)}
    views = {
        "roots": {"columns": ["name", "path"], "empty": "no roots configured"},
        "list": {"columns": ["kind", "name", "size", "mtime", "mdat"], "empty": "(empty folder)"},
    }

    def roots(self) -> list:
        """The folders this server allows the GUI to explore."""
        return [{"path": r, "name": Path(r).name or r} for r in config()["roots"]]

    def list(self, path: str = "") -> list:
        """Rows for one folder: [{name, kind: dir|file, size, mtime, mdat}], dirs first."""
        node = resolve(path)
        rows = []
        with os.scandir(node) as it:
            for entry in it:
                try:
                    is_link = entry.is_symlink()
                    try:
                        st = entry.stat(follow_symlinks=True)
                        is_dir = statmod.S_ISDIR(st.st_mode)
                    except OSError:
                        st = entry.stat(follow_symlinks=False)
                        is_dir = False
                    if is_dir and not is_link:
                        p = Path(entry.path)
                        mdat = _detect_mdat(p)
                        ckpt_dir = False if mdat else _detect_ckpt_dir(p)
                    else:
                        mdat, ckpt_dir = None, False
                    rows.append({
                        "name": entry.name, "kind": "dir" if is_dir else "file",
                        "size": 0 if is_dir else st.st_size,
                        "mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime)),
                        "mdat": mdat or "", "ckpt_dir": ckpt_dir,
                    })
                except OSError:
                    continue
        return sorted(rows, key=lambda r: (r["kind"] != "dir", r["name"].lower()))

    def complete(self, prefix: str = "") -> list:
        """Path autocomplete inside configured roots for file manager address bar."""
        raw = (prefix or "").strip()
        if not raw or "://" in raw:
            return []
        p = Path(matformer_assets.expand(raw)).expanduser()
        parent, stem = (p, "") if (raw.endswith("/") or (p.is_dir() and raw == str(p))) else (p.parent, p.name.lower())
        try:
            parent = resolve(str(parent))
        except Exception:
            return []
        matches = []
        try:
            for entry in os.scandir(parent):
                if not stem or entry.name.lower().startswith(stem):
                    matches.append(str(Path(entry.path)) + ("/" if entry.is_dir() else ""))
                    if len(matches) >= 30:
                        break
        except OSError:
            pass
        return sorted(matches)

    def info(self, path: str) -> dict:
        """Detailed file/directory properties (size, owner, permissions, mtime, MDAT status)."""
        target = resolve(path)
        st = target.lstat()
        is_dir, is_link = target.is_dir(), target.is_symlink()
        out = {
            "name": target.name or str(target),
            "path": str(target),
            "kind": "directory" if is_dir else ("symlink" if is_link else "file"),
            "size": st.st_size,
            "size_human": human_size(st.st_size),
            "modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
            "owner": f"{_id_name(pwd.getpwuid, st.st_uid)}:{_id_name(grp.getgrgid, st.st_gid)}",
            "permissions": statmod.filemode(st.st_mode),
        }
        if is_link:
            out["symlink_target"] = str(target.resolve(strict=False))
        if is_dir:
            try:
                with os.scandir(target) as it:
                    out["items"] = sum(1 for _ in it)
            except OSError:
                out["items"] = 0
            mdat = _detect_mdat(target)
            if mdat:
                out["mdat"] = mdat
            elif _detect_ckpt_dir(target):
                out["checkpoint_dir"] = "yes"
        return out

    def preview(self, path: str, lines: int = 40) -> dict:
        """Inspect a checkpoint/plugin/YAML config, JSONL/CSV/JSON data file, or plain text head."""
        import yaml
        target = resolve(path)
        ext = target.suffix.lower()
        limit = max(1, min(int(lines or 40), 200))
        if ext in (".yaml", ".yml"):
            text = target.read_text("utf-8", errors="replace")
            try:
                parsed = yaml.safe_load(text)
            except Exception as exc:
                return _yaml_preview(target, "yaml_config", None, text=text, editable=True, parse_error=str(exc))
            return _yaml_preview(target, "yaml_config", parsed, text=text, editable=True)
        if ext in (".ckpt", ".pt"):
            from matformer.loading.matformer_holder import MatformerCheckpointHolder
            return MatformerCheckpointHolder.read_config(target)
        if ext == ".jsonl":
            rows = []
            with target.open("r", encoding="utf-8", errors="replace") as fh:
                for i, raw in enumerate(fh):
                    if i >= limit:
                        break
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        obj = json.loads(raw)
                        rows.append(obj if isinstance(obj, dict) else {"value": obj})
                    except json.JSONDecodeError:
                        rows.append({"raw": raw[:200]})
            cols = list(dict.fromkeys(k for r in rows for k in r))[:12]
            for r in rows:
                for k in cols:
                    v = r.get(k, "")
                    s = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)
                    r[k] = s[:160] + ("…" if len(s) > 160 else "")
            return Table(cols or ["row"], rows, empty_text="(empty jsonl)").asdict()
        if ext in (".csv", ".tsv"):
            rows = []
            with target.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                reader = csv.DictReader(fh, delimiter="\t" if ext == ".tsv" else ",")
                cols = list(reader.fieldnames or [])[:12]
                for i, r in enumerate(reader):
                    if i >= limit:
                        break
                    rows.append({k: str(r.get(k, ""))[:160] for k in cols})
            return Table(cols or ["row"], rows, empty_text="(empty csv)").asdict()
        with target.open("r", encoding="utf-8", errors="replace") as fh:
            out_lines = [line.rstrip("\n") for _, line in zip(range(limit), fh)]
        return {"path": str(target), "kind": "text", "text": "\n".join(out_lines)}

    def rsync(self, src: str, dst: str, ssh_host: str = None, ssh_port: int = 22,
              ssh_key: str = None, direction: str = "push", delete: bool = False,
              dry_run: bool = False, as_job: bool = False, name: str = None) -> dict:
        """Copy a file or folder between this server and another SSH host (or local path) via rsync."""
        direction = _parse_direction(direction)
        if ssh_host and direction == "pull":
            src_arg, dst_arg = f"{ssh_host}:{src}", _rsync_local(dst, write=True)
        elif ssh_host:
            src_arg, dst_arg = _rsync_local(src), f"{ssh_host}:{dst}"
        else:
            src_arg, dst_arg = _rsync_local(src), _rsync_local(dst, write=True)
        cmd = _build_rsync_cmd(src_arg, dst_arg, ssh_host=ssh_host, ssh_port=ssh_port,
                               ssh_key=ssh_key, delete=delete, dry_run=dry_run)
        return _submit_rsync([cmd], name=name, prefix="rsync", kind="rsync",
                             direction=direction, dry_run=dry_run, as_job=as_job)

    def sync_assets(self, remote_host: str, remote_assets: str,
                    categories: list[str] | None = None, items: list[str] | None = None,
                    direction: str = "push", ssh_port: int = 22, ssh_key: str | None = None,
                    dry_run: bool = False, delete: bool = False, as_job: bool = True,
                    name: str = None) -> dict:
        """Selectively sync chosen MATFORMER_ASSETS categories or relative paths with a remote server."""
        if not remote_host or not str(remote_host).strip():
            raise ValueError("fs.sync_assets needs remote_host")
        if not remote_assets or not str(remote_assets).strip():
            raise ValueError("fs.sync_assets needs remote_assets")
        direction = _parse_direction(direction)
        local_root_raw = matformer_assets.assets_root()
        if local_root_raw is None:
            raise ValueError("MATFORMER_ASSETS is not configured on this server")
        local_root = local_root_raw.resolve()
        remote_base = str(remote_assets).strip().rstrip("/")
        explicit = bool(categories or items)
        raw_targets = [_resolve_asset_category(c) for c in (categories or ([] if explicit else _DEFAULT_SYNC_CATEGORIES))]
        for item in (items or []):
            rel_str = str(item or "").strip().lstrip("/")
            if not rel_str:
                continue
            rel_path = Path(rel_str)
            if ".." in rel_path.parts:
                raise PermissionError(f"invalid relative asset path: '{item}'")
            clean_rel = rel_path.as_posix().rstrip("/")
            if clean_rel:
                raw_targets.append(clean_rel)
        targets = list(dict.fromkeys(raw_targets))
        if not targets:
            raise ValueError("fs.sync_assets has no categories or items to sync")
        commands: list[list[str]] = []
        synced_targets: list[str] = []
        for rel in targets:
            local_target = (local_root / rel).resolve(strict=False)
            if local_target != local_root and local_root not in local_target.parents:
                raise PermissionError(f"'{rel}' escapes MATFORMER_ASSETS root")
            if direction == "push":
                if not local_target.exists():
                    if explicit:
                        raise FileNotFoundError(f"asset path not found: {local_target}")
                    continue
                src_arg, dst_arg = f"{local_root}/./{rel}", f"{remote_host}:{remote_base}/"
            else:
                local_root.mkdir(parents=True, exist_ok=True)
                src_arg, dst_arg = f"{remote_host}:{remote_base}/./{rel}", f"{local_root}/"
            commands.append(_build_rsync_cmd(
                src_arg, dst_arg, ssh_host=remote_host, ssh_port=ssh_port,
                ssh_key=ssh_key, delete=delete, dry_run=dry_run, relative=True,
            ))
            synced_targets.append(rel)
        if not commands:
            raise FileNotFoundError(f"no local asset folders exist under {local_root}")
        return _submit_rsync(commands, name=name, prefix="sync-assets", kind="sync_assets",
                             direction=direction, dry_run=dry_run, as_job=as_job,
                             extra={"targets": synced_targets})

    def read(self, path: str) -> dict:
        """Text content of a file (for the config editor)."""
        file = resolve(path)
        if file.stat().st_size > env_variables.FS_MAX_READ:
            raise ValueError(f"{file.name} is too large to open in the editor")
        return {"path": str(file), "text": file.read_text("utf-8", errors="replace")}

    def write(self, path: str, text: str) -> dict:
        """Save text over an existing-or-new file inside the roots."""
        file = write_text_file(resolve(path, write=True), text)
        return {"msg": f"saved {file}"}

    def rename(self, path: str, to: str) -> dict:
        """Rename or move a file or folder inside the configured roots."""
        src = resolve(path, write=True, reject_root="rename")
        dst = resolve(to, write=True)
        if dst.exists():
            raise ValueError(f"{dst} already exists")
        os.rename(src, dst)
        return {"msg": f"renamed to {dst.name}"}

    def delete(self, path: str) -> dict:
        """Delete a file or a folder, inside the roots only."""
        target = resolve(path, write=True, reject_root="delete")
        shutil.rmtree(target) if target.is_dir() else target.unlink()
        return {"msg": f"deleted {target.name}"}

    def mkdir(self, path: str) -> dict:
        """Create a directory (and missing parents) inside the configured roots."""
        target = resolve(path, write=True)
        target.mkdir(parents=True, exist_ok=True)
        return {"msg": f"created {target}"}


@registry.register_commands("fav", description="Favourite models and datasets")
class FavCommands(MatformerCommands):
    namespace = "fav"

    def list(self) -> dict:
        """{'models': [...], 'datasets': [...]} — local paths or external ids (hf://...)."""
        return _favs()[1]

    def add(self, kind: str, item: str) -> dict:
        """Remember a model/dataset (path or URI)."""
        file, favs = _favs()
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if item not in favs[kind]:
            favs[kind].append(item)
            _save_favs(file, favs)
        return favs

    def delete(self, kind: str, item: str) -> dict:
        """Forget one favourite."""
        file, favs = _favs()
        if item in favs.get(kind, []):
            favs[kind].remove(item)
            _save_favs(file, favs)
        return favs
