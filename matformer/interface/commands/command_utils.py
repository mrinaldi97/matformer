# matformer/interface/commands/command_utils.py
"""Shared non-trivial infrastructure helpers for MatformerCommands modules."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from matformer.interface.commands.base import _parse_bool
from matformer.utils import env_variables, matformer_assets


def is_server_mode(cmd) -> bool:
    return bool(getattr(cmd, "ctx", None) and cmd.ctx.server_mode)


def resolve_path(
    cmd,
    path: str,
    *,
    write: bool = False,
    roots=None,
    skip_uri: bool = True,
    allow_jobs_root: bool = False,
) -> Path:
    """Resolve a user path with asset expansion and, in server mode, filesystem jail enforcement."""
    text = str(path or "").strip()
    if skip_uri and "://" in text:
        return Path(text)
    if is_server_mode(cmd):
        from matformer.interface.commands.fs import resolve as fs_resolve
        eff_roots = roots
        if allow_jobs_root and eff_roots is None:
            from matformer.interface.server import config as server_config
            from matformer.interface.server.jobs import default_jobs_root
            eff_roots = list(server_config().get("roots") or []) + [str(default_jobs_root())]
        return fs_resolve(text, write=write, roots=eff_roots)
    return Path(matformer_assets.expand(text)).expanduser().resolve(strict=False)


def resolve_path_str(
    cmd,
    path: str,
    *,
    write: bool = False,
    roots=None,
    skip_uri: bool = True,
    allow_jobs_root: bool = False,
) -> str:
    text = str(path or "").strip()
    if not text:
        return ""
    if skip_uri and "://" in text:
        return text
    return str(resolve_path(cmd, text, write=write, roots=roots, skip_uri=skip_uri,
                            allow_jobs_root=allow_jobs_root))


def config_home_dir() -> Path:
    from matformer.interface.server import REPO
    return Path(matformer_assets.area("configs") or (REPO / "configs"))


def run_roots(*, include_general_roots: bool = False, include_repo: bool = False) -> list[Path]:
    """Deduplicated list of configured run/checkpoint/asset roots."""
    from matformer.interface.server import REPO, config as server_config
    cfg = server_config()
    candidates = list(cfg.get("run_roots") or [])
    if include_general_roots:
        for r in cfg.get("roots") or []:
            p = Path(r).expanduser().resolve()
            if str(p) != "/":
                candidates.append(str(p))
    assets = matformer_assets.assets_root()
    if assets is not None:
        candidates.append(str(assets))
    if include_repo:
        candidates.append(str(REPO))
    return list(dict.fromkeys(
        Path(matformer_assets.expand(str(raw))).expanduser().resolve() for raw in candidates
    ))


def human_size(n: int | float) -> str:
    val = float(n or 0)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(val) < 1024 or unit == "TB":
            return f"{int(val)} B" if unit == "B" else f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{val:.1f} TB"


def write_text_file(path: Path | str, text: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return target


def opt_int(value: Any, *, allow_zero: bool = False) -> Optional[int]:
    if value in (None, ""):
        return None
    n = int(value)
    return None if (not allow_zero and n == 0) else n


def parse_bool(value: Any, default: bool = True) -> bool:
    if value is None or value == "":
        return default
    return _parse_bool(value)


def parse_list(value: Any, *, sep: str = ",") -> list[str]:
    if value in (None, ""):
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(x).strip() for x in value if str(x).strip()]
    return [part.strip() for part in str(value).split(sep) if part.strip()]


def parse_lines(value: Any, *, strip_comments: bool = False) -> list[str]:
    if value in (None, ""):
        return []
    items = value if isinstance(value, (list, tuple)) else str(value).splitlines()
    return [s for item in items if (s := str(item).strip()) and not (strip_comments and s.startswith("#"))]


def active_task_commands(create: bool = True):
    """Return the TaskCommands holding a session (or latest active / new singleton)."""
    from matformer.interface.commands.tasks import ACTIVE
    from matformer.matformer_registry import registry
    for found in reversed(ACTIVE):
        if found._state.get("session") is not None:
            return found
    if ACTIVE:
        return ACTIVE[-1]
    return registry.create_commands("task") if create else None


def active_session():
    from matformer.interface.commands.tasks import active_session as _active_session
    return _active_session()


def active_model(required: bool = True):
    try:
        return active_session().model
    except RuntimeError:
        if required:
            raise
        return None


def active_session_states() -> list[dict]:
    from matformer.interface.commands.tasks import ACTIVE
    return [
        {
            "source": one._state["source"],
            "task": one._state["session"].task_name,
            "device": str(one._state["session"].model.device),
            "busy": one.busy,
            "job": one._state["lease"].id if one._state.get("lease") else None,
        }
        for one in ACTIVE
        if one._state.get("session") is not None
    ]


def build_tokenizer(repo: str, implementation: Optional[str] = None):
    from matformer.dataclasses.model_dataclasses import TokenizerConfig
    from matformer.matformer_registry import registry
    kw = {"config": TokenizerConfig(pretrained_name=repo)}
    if implementation is not None:
        kw["preferred"] = implementation
    return registry.create("tokenizer", "huggingface", **kw)


def compact_value(val: Any, limit: Optional[int] = None) -> str:
    lim = env_variables.COMMAND_PREVIEW_CHARS if limit is None else limit
    if hasattr(val, "shape") and hasattr(val, "dtype"):
        return f"<{type(val).__name__} shape={tuple(val.shape)} dtype={val.dtype}>"
    if isinstance(val, (bytes, bytearray)):
        return f"<bytes len={len(val)}>"
    text = (json.dumps(val, ensure_ascii=False, default=str) if isinstance(val, (dict, list)) else str(val)).replace("\n", "\\n")
    return text if (not lim or len(text) <= lim) else (text[: max(0, lim - 1)] + "…")


def format_record_detail(record: Any, *, full: bool = False, title: str = "") -> str:
    max_txt = env_variables.COMMAND_DETAIL_CHARS
    max_json = env_variables.COMMAND_JSON_DETAIL_CHARS
    if not isinstance(record, dict):
        s = str(record)
        return s if (full or len(s) <= max_txt) else s[:max_txt] + "\n… [truncated]"
    lines = [title] if title else []
    for k, v in record.items():
        if (hasattr(v, "shape") and hasattr(v, "dtype")) or isinstance(v, (bytes, bytearray)):
            lines.append(f"[{k}] {compact_value(v, limit=0)}")
        elif isinstance(v, (dict, list)):
            s = json.dumps(v, ensure_ascii=False, indent=2 if full else None, default=str)
            if not full and len(s) > max_json:
                s = s[:max_json] + "…"
            lines.append(f"[{k}]\n{s}" if "\n" in s else f"[{k}] {s}")
        else:
            s = str(v)
            if not full and len(s) > max_txt:
                s = s[:max_txt] + f"\n… [truncated, {len(s)} chars total]"
            lines.append(f"[{k}]\n{s}" if ("\n" in s or len(s) > 100) else f"[{k}] {s}")
    return "\n\n".join(lines)


def sweep_points_payload(points, *, compact: bool = False, **extra) -> dict:
    """Standardized sweep preview payload shared by train, task, and checkpoint commands."""
    pts = [
        {"index": pt.index, "name": pt.name, "describe": pt.describe()}
        if compact else dict(pt.asdict(), describe=pt.describe())
        for pt in points
    ]
    return {
        "runs": len(pts),
        "dimensions": sorted({k for pt in points for k in pt.values}),
        "points": pts,
        **extra,
    }


def submit_python_job(
    name: str,
    entrypoint: str,
    spec: dict,
    *,
    kind: str,
    project: str,
    extra: Optional[dict] = None,
) -> dict:
    from matformer.interface.server import jobs
    job = jobs.submit_python_job(name, entrypoint, spec, kind=kind, project=project)
    return {"id": job.id, "job": job.id, "name": job.name, "status": job.status, "as_job": True, **(extra or {})}
