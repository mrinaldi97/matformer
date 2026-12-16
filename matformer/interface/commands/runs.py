# matformer/interface/commands/runs.py
"""Runs served from the SQLite run database.

The server does not parse log files: it opens the databases a run may be in (the shared logs area,
the configured run roots, or an explicit file) and asks ``RunDB``. Listing, hyperparameters, metric
series, task summaries and records all come from the same read API the logger writes with.
``runs.watch`` polls the metrics table for new rows and pushes them as ``metric`` events, so the
GUI's live and historical plots have exactly one intake."""
from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from pathlib import Path

from matformer.interface.commands.base import MatformerCommands
from matformer.interface.commands.command_utils import parse_list, run_roots
from matformer.interface.commands.fs import resolve as fs_resolve
from matformer.interface.server import config as _server_config
from matformer.interface.server.core import broadcast
from matformer.matformer_registry import registry
from matformer.training.control import RESULT_FILE, SAVED_FILE, STATUS_FILE, read_json, send_command
from matformer.utils import env_variables, matformer_assets
from matformer.utils.presentations.metrics import clean_series, downsampling_needed, ema, series_summary
from matformer.logging.run_db import RunDB, VALID_XAXES, run_label

config = _server_config
TAILERS = {}
LOCK = threading.Lock()


def _run_roots(*, include_general_roots: bool = False) -> list[Path]:
    if config is _server_config:
        return run_roots(include_general_roots=include_general_roots)
    cfg = config()
    raw = list(cfg.get("run_roots") or [])
    if include_general_roots:
        raw.extend(r for r in (cfg.get("roots") or []) if Path(r).expanduser().resolve() != Path("/"))
    assets = matformer_assets.assets_root()
    if assets is not None:
        raw.append(str(assets))
    return list(dict.fromkeys(Path(matformer_assets.expand(str(r))).expanduser().resolve() for r in raw))


def _resolve_db(db: str) -> Path:
    return fs_resolve(db, roots=_run_roots())


def _resolve_run_path(path: str, *, write: bool = False) -> Path:
    return fs_resolve(path, write=write, roots=_run_roots(include_general_roots=True))


def _norm_project(project) -> str | None:
    return None if project in (None, "", "all projects") else str(project)


def database_files():
    """Every database a connected server may hold runs in: explicit roots, then the assets logs."""
    candidates = [Path(root).expanduser() for root in config()["run_roots"]]
    root = matformer_assets.assets_root()
    if root is not None:
        candidates.append(root / "logs")
    found = []
    for candidate in candidates:
        items = ([candidate] if candidate.suffix == ".db" else
                 (sorted(candidate.rglob("*.db")) if candidate.is_dir() else []))
        found.extend(p.resolve() for p in items)
    return list(dict.fromkeys(found))


def _iter_stores(db: str | None = None, *, strict_db: bool = False):
    paths = [_resolve_db(db)] if db else database_files()
    for path in paths:
        if strict_db and db:
            with RunDB(path) as store:
                yield path, store
            continue
        try:
            with RunDB(path) as store:
                yield path, store
        except Exception:
            continue


def _runs():
    """(database path, run row) for every run in every database, newest first."""
    found = [(path, row) for path, store in _iter_stores() for row in store.runs()]
    return sorted(found, key=lambda item: item[1]["started"] or "", reverse=True)


def _locate(ref, db=None):
    """(database path, run id) of one run, looked up by id/label. An explicit ``db`` must live
    inside the configured run roots."""
    for path, store in _iter_stores(db):
        row = store.resolve(ref)
        if row is not None:
            return path, row["id"]
    raise KeyError(f"run '{ref}' not found" + (f" in {db}" if db else ""))


@contextmanager
def _open_run(run: str, db: str | None = None):
    path, run_id = _locate(run, db)
    with RunDB(path) as store:
        yield path, store, run_id


def _run_folder(ref, db=None, *, write: bool = False):
    """The run's own folder (save_dir/logs/<name>_v<version>): where the trainer leaves its
    heartbeat, its last control answer and, if it was asked, its saves."""
    with _open_run(ref, db) as (_path, store, run_id):
        row = store.resolve(run_id)
    folder = Path(row["save_dir"]) / "logs" / f"{row['name']}_v{row['version']}"
    return _resolve_run_path(str(folder), write=write)


@registry.register_commands("runs", description="Training runs in the SQLite run databases")
class RunsCommands(MatformerCommands):
    namespace = "runs"
    positionals = {"config": ("run",), "metrics": ("run",), "get": ("run",), "tasks": ("run",),
                   "summaries": ("run",), "records": ("run",), "status": ("run",),
                   "control": ("run",), "delete": ("run",), "plot": ("metric",),
                   "series": ("runs",), "export_jsonl": ("run",),
                   "watch": ("run",), "unwatch": ("run",)}
    views = {
        "list": {
            "columns": ["id", "project", "run", "status", "steps", "total_steps", "started"],
            "empty": "no runs",
        },
        "query": {
            "columns": ["id", "project", "run", "status", "steps", "total_steps"],
            "extra_columns": {"version", "host", "started", "ended", "elapsed", "dir", "db", "sweep"},
            "empty": "no matching runs",
        },
        "tasks": {
            "columns": ["id", "task", "phase", "step", "epoch", "records"],
            "empty": "no task executions",
        },
        "filter_params": {
            "columns": ["id", "project", "run", "status", "steps", "group", "started"],
            "empty": "no matching runs",
        },
    }

    def list(self, db: str = None, project: str = None, run: str = None,
             sweep: str = None, save_dir: str = None) -> list:
        """One row per run, filtered by project/run/sweep/save_dir when asked, plus its status."""
        rows = [store.run_summary(row)
                for _path, store in _iter_stores(db, strict_db=True)
                for row in store.runs()]
        if not db:
            rows.sort(key=lambda item: item["started"] or "", reverse=True)
        if project:
            rows = [row for row in rows if row["project"] == project]
        if run:
            rows = [row for row in rows if run in row["run"]]
        if sweep:
            rows = [row for row in rows if row["sweep"] == sweep or row.get("sweep_point") == sweep]
        if save_dir:
            target = str(Path(save_dir).expanduser().resolve())
            rows = [row for row in rows if row.get("dir") and (
                str(Path(row["dir"]).expanduser().resolve()) == target
                or str(Path(row["dir"]).expanduser().resolve()).startswith(target + os.sep)
            )]
        return rows

    def sweeps(self, db: str = None, project: str = None) -> list:
        """Every sweep group (or sweep point name) seen in the run databases."""
        return sorted({row["sweep"] for row in self.list(db=db, project=project) if row.get("sweep")})

    def query(self, metric: str = None, db: str = None, project: str = None, run: str = None,
              sweep: str = None) -> list:
        """Runs matching a project/sweep/run filter, optionally with the last value of one metric."""
        rows = self.list(db=db, project=project, run=run, sweep=sweep)
        if metric:
            for row in rows:
                with _open_run(row["id"], row["db"]) as (_path, store, run_id):
                    points = store.metrics(run_id, keys=[metric]).get(metric) or []
                row[metric] = points[-1][1] if points else None
        return rows

    def config(self, run: str, db: str = None) -> dict:
        """The flattened hyperparameters of a run."""
        with _open_run(run, db) as (_path, store, run_id):
            return store.parameters(run_id)

    def hyperparams(self, keys: list = None, db: str = None, project: str = None) -> dict:
        """Distinct hyperparameter values and run counts across the run databases."""
        proj_filter = _norm_project(project)
        merged = {}
        for _db_path, store in _iter_stores(db):
            for key, entries in store.hyperparam_values(keys=keys, project=proj_filter).items():
                bucket = merged.setdefault(key, {})
                for entry in entries:
                    raw = entry["raw"]
                    if raw in bucket:
                        bucket[raw]["count"] += entry["count"]
                    else:
                        bucket[raw] = {"value": entry["value"], "count": entry["count"]}
        values_out = {
            key: sorted(merged[key].values(), key=lambda x: (-x["count"], str(x["value"])))
            for key in sorted(merged)
        }
        return {"keys": sorted(values_out), "values": values_out}

    def filter_params(self, predicates: dict = None, group_by: str = None,
                      db: str = None, project: str = None) -> dict:
        """Query runs by hyperparameter predicates and optionally group them by one key."""
        proj_filter = _norm_project(project)
        group_key = str(group_by).strip() if group_by else None
        if group_key in ("", "(none)"):
            group_key = None
        preds = dict(predicates or {})
        rows_out, groups_out = [], {}
        for _db_path, store in _iter_stores(db):
            res = store.query_runs_by_params(predicates=preds, group_by=group_key)
            group_vals = res.get("group_values") or {}
            for row in res.get("runs") or []:
                if proj_filter and row["project"] != proj_filter:
                    continue
                pub = store.run_summary(row)
                if group_key:
                    gval = group_vals.get(row["id"])
                    glabel = "(unset)" if gval is None else str(gval)
                    pub["group"] = glabel
                    groups_out.setdefault(glabel, []).append(pub["id"])
                else:
                    pub["group"] = ""
                rows_out.append(pub)
        rows_out.sort(key=lambda item: item.get("started") or "", reverse=True)
        return {"runs": rows_out, "groups": groups_out, "predicates": preds, "group_by": group_key}

    def metrics(self, run: str, keys: list = None, db: str = None) -> dict:
        """Full metric history: {key: [[step, value], ...]}."""
        with _open_run(run, db) as (_path, store, run_id):
            return store.metrics(run_id, keys=keys)

    def series(self, runs: list, keys: list = None, max_points: int = env_variables.RUNS_PLOT_MAX_POINTS,
               smooth: float = 0.0, x_axis: str = "step", db: str = None) -> dict:
        """Return cleaned, EMA-smoothed, min/max-downsampled metric series and raw summaries."""
        if x_axis not in VALID_XAXES:
            raise ValueError(f"invalid x_axis '{x_axis}'; expected one of {', '.join(VALID_XAXES)}")
        smooth_val = float(smooth or 0.0)
        if not (0.0 <= smooth_val <= 0.99):
            raise ValueError(f"smooth must be in [0.0, 0.99], got {smooth_val}")
        max_pts = int(max_points)
        if max_pts < 0:
            raise ValueError(f"max_points must be >= 0, got {max_pts}")
        refs = [runs] if isinstance(runs, str) else list(runs or [])
        patterns = parse_list(keys) or None
        by_db, missing = {}, []
        for ref in refs:
            try:
                db_path, run_id = _locate(ref, db)
            except KeyError:
                missing.append(ref)
                continue
            by_db.setdefault(db_path, []).append((ref, run_id))
        series_out, summary_out, all_keys = {}, {}, set()
        for db_path, items in by_db.items():
            with RunDB(db_path) as store:
                for _ref, run_id in items:
                    row = store.resolve(run_id)
                    if row is None:
                        continue
                    label = run_label(row)
                    raw_map = store.metrics(run_id, patterns=patterns, x_axis=x_axis)
                    run_series, run_summary = {}, {}
                    for key in sorted(raw_map):
                        clean = clean_series(raw_map[key])
                        if not clean:
                            continue
                        all_keys.add(key)
                        run_summary[key] = series_summary(clean)
                        run_series[key] = downsampling_needed(ema(clean, smooth_val), max_pts, mode="minmax")
                    series_out[label], summary_out[label] = run_series, run_summary
        out = {
            "series": series_out, "summary": summary_out, "keys": sorted(all_keys),
            "x_axis": x_axis, "smooth": smooth_val, "max_points": max_pts,
        }
        if missing:
            out["missing"] = missing
        return out

    def export_jsonl(self, run: str = None, project: str = None, path: str = None,
                     include_records: bool = False, db: str = None) -> dict:
        """Export one or more runs (meta, params, metrics, tasks, optional records) to JSONL."""
        if run:
            refs = [run] if isinstance(run, str) else list(run)
            targets = [_locate(ref, db) for ref in refs]
        else:
            proj_filter = _norm_project(project)
            targets = [
                (db_path, row["id"])
                for db_path, store in _iter_stores(db)
                for row in store.runs()
                if not proj_filter or row["project"] == proj_filter
            ]
        if not targets:
            raise ValueError("no matching runs to export")

        def _emit(done: int, total: int, phase: str, label: str = None):
            if self.ctx:
                payload = {"done": done, "total": total, "phase": phase}
                if label:
                    payload["run"] = label
                self.ctx.emit("export_progress", payload)

        target_path = _resolve_run_path(path, write=True) if path else None
        return RunDB.export_runs_jsonl(
            targets, path=target_path, include_records=include_records, on_progress=_emit,
        )

    def get(self, run: str, db: str = None) -> dict:
        """Everything stored for one run: identity, parameters, metrics, tasks, summaries and records."""
        with _open_run(run, db) as (_path, store, run_id):
            return {"run": store.run_summary(run_id),
                    "parameters": store.parameters(run_id),
                    "metrics": store.metrics(run_id),
                    "tasks": store.task_runs(run_id, include_details=True),
                    "summaries": store.summaries(run_id),
                    "annotations": store.annotations(run_id),
                    "records": store.record_count(run_id)}

    def annotate(self, run: str, text: str, kind: str = "note", author: str = None,
                 author_kind: str = "human", step: int = None, epoch: int = None,
                 tags: list = None, meta: dict = None, db: str = None) -> dict:
        """Attach an annotation to a run (optional step/epoch and kind)."""
        with _open_run(run, db) as (_path, store, run_id):
            return store.add_annotation(
                run_id, text, kind=kind, author=author, author_kind=author_kind,
                step=step, epoch=epoch, tags=tags, meta=meta,
            )

    def annotations(self, run: str, kind: str = None, author_kind: str = None,
                    step_min: int = None, step_max: int = None, limit: int = 100,
                    db: str = None) -> list:
        """List annotations attached to a run, optionally filtered by kind, author_kind, or step."""
        with _open_run(run, db) as (_path, store, run_id):
            return store.annotations(
                run_id, kind=kind, author_kind=author_kind,
                step_min=step_min, step_max=step_max, limit=limit,
            )

    def delete_annotation(self, run: str, annotation_id: int, db: str = None) -> dict:
        """Delete one annotation from a run by id."""
        with _open_run(run, db) as (_path, store, run_id):
            return {"removed": store.delete_annotation(annotation_id, ref=run_id)}

    def tasks(self, run: str, task: str = None, phase: str = None, db: str = None) -> list:
        """The tasks executed inside a run with duration, record count, and summary."""
        with _open_run(run, db) as (_path, store, run_id):
            return store.task_runs(run_id, task=task, phase=phase, include_details=True)

    def summaries(self, run: str, db: str = None) -> dict:
        """The end-of-task results of a run: {task: [{task_run_id, phase, step, epoch, key, value}]}."""
        with _open_run(run, db) as (_path, store, run_id):
            return store.summaries(run_id)

    def records(self, run: str, task: str = None, task_run=None, limit: int = 100,
                offset: int = 0, db: str = None) -> dict:
        """The per-item records a task kept, paged. ``task_run`` selects one execution."""
        with _open_run(run, db) as (_path, store, run_id):
            return store.records(run_id, task=task, task_run=task_run, limit=limit, offset=offset)

    def status(self, run: str, db: str = None) -> dict:
        """The live heartbeat of a run: step, total, epoch, memory, loss, speed, lr."""
        folder = _run_folder(run, db)
        answer = {"run": run, "dir": str(folder)}
        for key, filename in (("status", STATUS_FILE), ("control_result", RESULT_FILE), ("saved", SAVED_FILE)):
            answer[key] = read_json(folder / filename)
        return answer

    def control(self, run: str, cmd: str = None, db: str = None, **request) -> dict:
        """Send one command to a live run's mailbox (stop, pause, resume, save, set, task)."""
        if not cmd:
            raise ValueError("say what to do: {run: ..., cmd: 'set', field: 'lr', value: 1e-4}")
        return {"run": run, "sent": send_command(_run_folder(run, db, write=True), cmd, **request)}

    def delete(self, run: str, db: str = None) -> dict:
        """Forget a run and everything stored with it. Files on disk are untouched."""
        with _open_run(run, db) as (_path, store, run_id):
            return {"removed": store.delete_run(run_id)}

    def plot(self, metric: str, runs: list = None, project: str = None, db: str = None,
             path: str = None) -> dict:
        """Plot one metric over several runs (or all runs of a project) into a PNG."""
        from matformer.utils.presentations.viz_objects import Plot
        chosen = runs or [run_label(row) for _path, row in _runs()
                          if not project or row["project"] == project]
        series = []
        for ref in chosen:
            try:
                with _open_run(ref, db) as (_db_path, store, run_id):
                    points = clean_series(store.metrics(run_id, keys=[metric]).get(metric) or [])
                    if points:
                        series.append((run_label(store.resolve(run_id)), points))
            except KeyError:
                continue
        if not series:
            raise ValueError(f"no run has the metric '{metric}'")
        fig_plot = Plot(kind="line", title=metric, x_label="step", y_label=metric)
        for label, points in series:
            fig_plot.add_series(label, [p[0] for p in points], [p[1] for p in points], kind="line")
        folder = (_resolve_run_path(path, write=True) if path
                  else (matformer_assets.area("experiments") or Path.home() / ".matformer"))
        folder.mkdir(parents=True, exist_ok=True)
        safe_name = metric.replace("/", "_").replace("\\", "_").replace("..", "_")
        target = (folder / f"{safe_name}.png").resolve(strict=False)
        if target.parent != folder.resolve(strict=False):
            raise PermissionError(f"invalid metric name for plot: '{metric}'")
        target.write_bytes(fig_plot.to_png_bytes(figsize=(8.0, 4.5)))
        return {"path": str(target), "runs": len(series)}

    def watch(self, run: str, db: str = None) -> dict:
        """Subscribe to one run: the current history first, then every new metric row as an event."""
        with _open_run(run, db) as (path, store, run_id):
            label = run_label(store.resolve(run_id))
            history = store.metrics(run_id)
            latest = store.metrics_since(run_id)
            after = latest[-1]["id"] if latest else 0
        if self.ctx:
            for key, points in history.items():
                self.ctx.emit("metric", {"run": label, "key": key, "points": points})
        conn = self.ctx.extra.get("conn") if self.ctx else None
        on_close = self.ctx.extra.get("on_close") if self.ctx else None
        watcher = id(conn) if conn is not None else None
        register_cleanup = False
        with LOCK:
            tailer = TAILERS.get(label)
            if tailer is None or not tailer.is_alive():
                tailer = Tailer(label, path, run_id, after=after)
                TAILERS[label] = tailer
                tailer.start()
            if watcher is not None and watcher not in tailer.watchers:
                tailer.watchers.add(watcher)
                register_cleanup = callable(on_close)
        if register_cleanup:
            on_close(lambda _l=label, _w=watcher: _detach_watcher(_l, _w))
        return {"msg": f"watching {label}"}

    def unwatch(self, run: str) -> dict:
        """Unsubscribe from live metric updates for a watched run."""
        conn = self.ctx.extra.get("conn") if self.ctx else None
        watcher = id(conn) if conn is not None else None
        _detach_watcher(run, watcher, force=(watcher is None))
        return {"msg": f"not watching {run}"}


@registry.register_commands("projects", description="Projects in the run databases")
class ProjectsCommands(MatformerCommands):
    namespace = "projects"

    def list(self) -> list:
        """Every project that has at least one run."""
        return sorted({row["project"] for _path, row in _runs()})

    def delete(self, project: str) -> dict:
        """Forget every run of a project, across every database the server can see."""
        return {"removed": sum(store.delete_project(project) for _path, store in _iter_stores())}


def _catalog():
    from matformer.logging.run_db import Catalog
    return Catalog()


@registry.register_commands("catalog", description="The shared run catalog of the fleet")
class CatalogCommands(MatformerCommands):
    namespace = "catalog"
    views = {
        "list": {
            "columns": ["server", "id", "project", "run", "status", "steps"],
            "empty": "catalog is empty",
        },
    }

    def merge(self, server: str, rows: list) -> dict:
        """Adopt another machine's list of one server's runs: that server's rows are replaced."""
        return {"merged": _catalog().replace_server(server, rows)}

    def upsert(self, rows: list) -> dict:
        """Absorb a catalog snapshot additively without forgetting unseen runs."""
        return {"merged": _catalog().upsert(rows)}

    def list(self) -> list:
        """Return every run currently recorded in the shared fleet catalog."""
        return _catalog().all()


def _detach_watcher(label: str, watcher=None, *, force: bool = False):
    tailer = None
    with LOCK:
        current = TAILERS.get(label)
        if current is None:
            return
        if watcher is not None:
            current.watchers.discard(watcher)
        if force or not current.watchers:
            tailer = TAILERS.pop(label, None)
    if tailer is not None:
        tailer.stop_flag.set()


class Tailer(threading.Thread):
    """Polls the metrics table for one run and broadcasts the rows it has not sent yet."""

    def __init__(self, label, path, run_id, after=None):
        super().__init__(name=f"tail-{label}", daemon=True)
        self.label, self.path, self.run_id = label, path, run_id
        self.after = after
        self.stop_flag = threading.Event()
        self.watchers = set()

    def run(self):
        with RunDB(self.path) as store:
            if self.after is None:
                latest = store.metrics_since(self.run_id)
                self.after = latest[-1]["id"] if latest else 0
            while not self.stop_flag.wait(0.25):
                grouped = {}
                for row in store.metrics_since(self.run_id, self.after):
                    self.after = row["id"]
                    grouped.setdefault(row["key"], []).append([row["step"], row["value"]])
                for key, points in grouped.items():
                    broadcast("metric", {"run": self.label, "key": key, "points": points})


def latest_run(project, name, since=None):
    """(database path, run id, public label) of the newest run with this project and name,
    optionally only counting runs that started at or after ``since`` (ISO timestamp)."""
    for path, row in _runs():
        if (row["project"] == project and row["name"] == name
                and (since is None or (row["started"] or "") >= since)):
            return path, row["id"], run_label(row)
    return None, None, None


def metrics_since(path, run_id, after=0):
    with RunDB(path) as store:
        return store.metrics_since(run_id, after)
