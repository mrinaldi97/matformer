# matformer/logging/run_db.py
import dataclasses
import fnmatch
import json
import math
import re
import sqlite3
import time
from datetime import datetime
from pathlib import Path

from matformer.training.control import datetime_now
from matformer.utils import env_variables, matformer_assets
from matformer.utils.presentations.metrics import clean_series, normalize_key_filter, series_summary

DB_NAME = "matformer.db"
VALID_XAXES = ("step", "epoch", "time")
ANNOTATION_AUTHOR_KINDS = ("human", "agent", "program")
SPECIAL_ANNOTATION_TYPES = ("before_training", "after_training", "intervention", "anomaly")
CATALOG_DB = Path.home() / ".matformer" / "catalog.db"
_CATALOG_COLS = ("server", "id", "project", "run", "version", "host", "started", "dir", "steps", "total_steps", "synced")
_CATALOG_ROW_KEYS = frozenset(_CATALOG_COLS[1:-1])

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY, project TEXT NOT NULL, name TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1, checkpoint TEXT, host TEXT, save_dir TEXT,
    started TEXT, ended TEXT, elapsed REAL, status TEXT DEFAULT 'running', sweep TEXT,
    run_uid TEXT,
    UNIQUE(project, name, version)
);
CREATE TABLE IF NOT EXISTS parameters (
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    key TEXT NOT NULL, value TEXT, PRIMARY KEY(run_id, key)
);
CREATE INDEX IF NOT EXISTS idx_parameters_kv ON parameters(key, value);
CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    step INTEGER, epoch INTEGER, key TEXT NOT NULL, value REAL, time REAL
);
CREATE INDEX IF NOT EXISTS metrics_key ON metrics(run_id, key, step);
CREATE TABLE IF NOT EXISTS task_runs (
    id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    task TEXT NOT NULL, phase TEXT NOT NULL DEFAULT 'training',
    step INTEGER, epoch INTEGER, started TEXT, ended TEXT, elapsed REAL
);
CREATE INDEX IF NOT EXISTS task_runs_run ON task_runs(run_id, task, phase);
CREATE TABLE IF NOT EXISTS task_summaries (
    id INTEGER PRIMARY KEY, task_run_id INTEGER NOT NULL REFERENCES task_runs(id) ON DELETE CASCADE,
    key TEXT NOT NULL, value TEXT, time REAL
);
CREATE INDEX IF NOT EXISTS summaries_task ON task_summaries(task_run_id);
CREATE TABLE IF NOT EXISTS task_records (
    id INTEGER PRIMARY KEY, task_run_id INTEGER NOT NULL REFERENCES task_runs(id) ON DELETE CASCADE,
    item INTEGER NOT NULL, data TEXT NOT NULL, time REAL
);
CREATE INDEX IF NOT EXISTS records_task ON task_records(task_run_id);
CREATE TABLE IF NOT EXISTS annotations (
    id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    kind TEXT NOT NULL DEFAULT 'note', author TEXT, author_kind TEXT NOT NULL DEFAULT 'human',
    step INTEGER, epoch INTEGER, text TEXT NOT NULL, tags TEXT, meta TEXT, created TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS annotations_run ON annotations(run_id, kind, step);
CREATE TABLE IF NOT EXISTS run_resumes (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    resumed_at TEXT NOT NULL,
    step INTEGER, epoch INTEGER,
    host TEXT, prev_host TEXT,
    world_size INTEGER, prev_world_size INTEGER,
    device_count INTEGER, num_nodes INTEGER,
    batch_size INTEGER, accumulate_grad_batches INTEGER,
    global_tok_per_batch INTEGER, precision TEXT,
    checkpoint TEXT, attached_existing INTEGER NOT NULL DEFAULT 1,
    meta TEXT
);
CREATE INDEX IF NOT EXISTS run_resumes_run ON run_resumes(run_id, step);
"""
CATALOG_SCHEMA = """CREATE TABLE IF NOT EXISTS runs (
    server TEXT, id TEXT, project TEXT, run TEXT, version TEXT, host TEXT,
    started TEXT, dir TEXT, steps INTEGER, total_steps INTEGER, synced REAL,
    PRIMARY KEY (server, id))"""

_loads = lambda v: json.loads(v) if v is not None else None


def database_path(training=None) -> Path:
    explicit = getattr(training, "log_db", None) if training is not None else None
    save_dir = getattr(training, "save_dir", None) if training is not None else None
    if explicit:
        path = Path(matformer_assets.expand(str(explicit))).expanduser()
        return Path(save_dir) / path if (not path.is_absolute() and save_dir) else path
    project = getattr(training, "project_name", None) if training is not None else None
    safe_proj = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(project or "").strip()).strip("._-")
    filename = f"{safe_proj}.db" if safe_proj else DB_NAME
    if (root := matformer_assets.assets_root(create=True)) is not None:
        return root / "logs" / filename
    return (Path(save_dir) / "logs" if save_dir else Path.cwd() / "logs") / filename


def jsonable(value):
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: jsonable(getattr(value, f.name)) for f in dataclasses.fields(value) if not f.name.startswith("_")}
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    return value


def to_json(value) -> str:
    return json.dumps(jsonable(value), default=str, ensure_ascii=False)


def as_number(value):
    if isinstance(value, bool):
        return int(value)
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def run_label(row) -> str:
    ver = row["version"] if "version" in row.keys() else None
    return f"{row['project']}/{row['name']}" + ("" if ver in (None, 1) else f"@v{ver}")


class RunDB:
    def __init__(self, path):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(self.path, timeout=env_variables.RUNDB_SQLITE_TIMEOUT, check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        for p in ("journal_mode=WAL", "synchronous=NORMAL", "temp_store=MEMORY",
                  f"cache_size=-{env_variables.RUNDB_SQLITE_CACHE_KB}", "foreign_keys=ON"):
            self.con.execute(f"PRAGMA {p}")
        self.con.executescript(SCHEMA)
        cols = {r[1] for r in self.con.execute("PRAGMA table_info('runs')")}
        if "run_uid" not in cols:
            self.con.execute("ALTER TABLE runs ADD COLUMN run_uid TEXT")
        self.con.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_runs_uid ON runs(run_uid) WHERE run_uid IS NOT NULL")
        self.con.commit()

    def _query(self, base: str, filters=(), tail: str = "", args=()):
        clauses, params = [], list(args)
        for cond, val in filters:
            if val is not None:
                clauses.append(cond)
                params.extend(val if isinstance(val, tuple) else (val,))
        sql = base + ((" AND " if " WHERE " in base else " WHERE ") + " AND ".join(clauses) if clauses else "") + tail
        return self.con.execute(sql, params)

    def _scalar(self, sql: str, args=(), default=None):
        row = self.con.execute(sql, args).fetchone()
        return row[0] if row is not None else default

    def _run_id(self, ref) -> int | None:
        return row["id"] if (row := self.resolve(ref)) is not None else None

    def _finish(self, table: str, row_id: int, status: str | None = None) -> None:
        if (started := self._scalar(f"SELECT started FROM {table} WHERE id=?", (row_id,))) is None:
            return
        ended = datetime.now()
        try:
            elapsed = (ended - datetime.fromisoformat(started)).total_seconds()
        except (TypeError, ValueError):
            elapsed = None
        cols, vals = ("ended=?, elapsed=?, status=?", (ended.isoformat(timespec="seconds"), elapsed, status, row_id)) if status is not None else ("ended=?, elapsed=?", (ended.isoformat(timespec="seconds"), elapsed, row_id))
        self.con.execute(f"UPDATE {table} SET {cols} WHERE id=?", vals)
        self.con.commit()

    def _insert_many(self, sql: str, rows) -> None:
        self.con.executemany(sql, rows)
        self.con.commit()

    def start_run(self, meta: dict, *, resume_uid: str | None = None, resume: bool = False) -> int:
        now, ver = meta.get("started") or datetime_now(), int(meta.get("version") or 1)
        uid = meta.get("run_uid") or resume_uid
        common = (meta.get("checkpoint"), meta.get("host"), meta.get("save_dir"), to_json(meta.get("sweep")))
        if resume and uid:
            if (rid := self._scalar("SELECT id FROM runs WHERE run_uid=?", (uid,))) is not None:
                self.con.execute(
                    "UPDATE runs SET checkpoint=?, host=?, save_dir=?, sweep=?, status='running', ended=NULL WHERE id=?",
                    (*common, rid),
                )
                self.con.commit()
                return rid
        existing = self.con.execute(
            "SELECT id, run_uid FROM runs WHERE project=? AND name=? AND version=?",
            (meta["project"], meta["name"], ver),
        ).fetchone()
        if existing is not None:
            if uid is None or resume or existing["run_uid"] in (None, uid):
                rid = existing["id"]
                self.con.execute(
                    "UPDATE runs SET checkpoint=?, host=?, save_dir=?, sweep=?, status='running', ended=NULL, "
                    "run_uid=COALESCE(run_uid, ?) WHERE id=?",
                    (*common, uid, rid),
                )
                self.con.commit()
                return rid
            max_v = self._scalar(
                "SELECT MAX(version) FROM runs WHERE project=? AND name=?",
                (meta["project"], meta["name"]),
                default=ver,
            )
            ver = max(ver, int(max_v or 0)) + 1
        cur = self.con.execute(
            "INSERT INTO runs(project, name, version, checkpoint, host, save_dir, started, status, sweep, run_uid) "
            "VALUES (?,?,?,?,?,?,?,'running',?,?)",
            (meta["project"], meta["name"], ver, *common[:3], now, common[3], uid),
        )
        self.con.commit()
        return cur.lastrowid

    def finish_run(self, run_id: int, status: str = "finished") -> None:
        self._finish("runs", run_id, status=status)

    def has_run_uid(self, uid: str | None) -> bool:
        if not uid:
            return False
        return self._scalar("SELECT 1 FROM runs WHERE run_uid=?", (str(uid),)) is not None

    @staticmethod
    def find_run_uid_in_assets(uid: str | None, *, exclude_path: Path | None = None) -> Path | None:
        if not uid:
            return None
        root = matformer_assets.assets_root(create=False)
        logs_dir = (root / "logs") if root is not None else None
        if logs_dir is None or not logs_dir.is_dir():
            return None
        excl = exclude_path.resolve() if exclude_path is not None else None
        for db_file in sorted(logs_dir.glob("*.db")):
            if excl is not None and db_file.resolve() == excl:
                continue
            try:
                con = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True, timeout=1.0)
                try:
                    cols = {r[1] for r in con.execute("PRAGMA table_info('runs')")}
                    if "run_uid" in cols and con.execute("SELECT 1 FROM runs WHERE run_uid=?", (str(uid),)).fetchone():
                        return db_file
                finally:
                    con.close()
            except sqlite3.Error:
                continue
        return None

    def record_resume(self, ref, info: dict) -> dict:
        if (rid := self._run_id(ref)) is None:
            raise KeyError(f"run '{ref}' not found")
        now = info.get("resumed_at") or datetime_now()
        step = int(info["step"]) if info.get("step") is not None else None
        epoch = int(info["epoch"]) if info.get("epoch") is not None else None
        host = info.get("host")
        prev_host = info.get("prev_host")
        ws = int(info["world_size"]) if info.get("world_size") is not None else None
        prev_ws = int(info["prev_world_size"]) if info.get("prev_world_size") is not None else None
        dev = int(info["device_count"]) if info.get("device_count") is not None else None
        nodes = int(info["num_nodes"]) if info.get("num_nodes") is not None else None
        bs = int(info["batch_size"]) if info.get("batch_size") is not None else None
        acc = int(info["accumulate_grad_batches"]) if info.get("accumulate_grad_batches") is not None else None
        gtok = int(info["global_tok_per_batch"]) if info.get("global_tok_per_batch") is not None else None
        prec = info.get("precision")
        ckpt = info.get("checkpoint")
        attached = 1 if info.get("attached_existing", True) else 0
        extra = info.get("meta")
        cur = self.con.execute(
            "INSERT INTO run_resumes(run_id, resumed_at, step, epoch, host, prev_host, world_size, prev_world_size, "
            "device_count, num_nodes, batch_size, accumulate_grad_batches, global_tok_per_batch, precision, "
            "checkpoint, attached_existing, meta) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (rid, now, step, epoch, host, prev_host, ws, prev_ws, dev, nodes, bs, acc, gtok, prec,
             ckpt, attached, to_json(extra) if extra is not None else None),
        )
        self.con.commit()
        parts = [f"Resumed at step {step} (epoch {epoch}) on {host or 'unknown'}"]
        if prev_host and host and prev_host != host:
            parts.append(f"from {prev_host}")
        if ws is not None:
            parts.append(f"world_size={prev_ws}->{ws}" if prev_ws is not None and prev_ws != ws else f"world_size={ws}")
        if bs is not None and acc is not None:
            parts.append(f"bs={bs} accum={acc}")
        if gtok is not None:
            parts.append(f"tok/batch={gtok}")
        self.add_annotation(
            rid,
            ", ".join(parts),
            kind="resume",
            author="trainer",
            author_kind="program",
            step=step,
            epoch=epoch,
            tags=["resume"],
            meta={k: v for k, v in info.items() if v is not None},
            created=now,
        )
        row = dict(self.con.execute("SELECT * FROM run_resumes WHERE id=?", (cur.lastrowid,)).fetchone())
        row["meta"] = _loads(row.get("meta"))
        row["attached_existing"] = bool(row["attached_existing"])
        return row

    def resumes(self, ref) -> list[dict]:
        if (rid := self._run_id(ref)) is None:
            return []
        rows = []
        for r in self.con.execute("SELECT * FROM run_resumes WHERE run_id=? ORDER BY id", (rid,)):
            item = dict(r)
            item["meta"] = _loads(item.get("meta"))
            item["attached_existing"] = bool(item["attached_existing"])
            rows.append(item)
        return rows

    def add_parameters(self, run_id: int, values: dict) -> None:
        self._insert_many("INSERT OR REPLACE INTO parameters(run_id, key, value) VALUES (?,?,?)",
                          [(run_id, str(k), to_json(v)) for k, v in values.items()])

    def add_metrics(self, rows) -> None:
        self._insert_many("INSERT INTO metrics(run_id, step, epoch, key, value, time) VALUES (?,?,?,?,?,?)", rows)

    def start_task(self, run_id, task, phase="training", step=None, epoch=None) -> int:
        cur = self.con.execute("INSERT INTO task_runs(run_id, task, phase, step, epoch, started) VALUES (?,?,?,?,?,?)",
                               (run_id, str(task), phase, step, epoch, datetime_now()))
        self.con.commit()
        return cur.lastrowid

    def finish_task(self, task_run_id: int) -> None:
        self._finish("task_runs", task_run_id)

    def add_summaries(self, rows) -> None:
        self._insert_many("INSERT INTO task_summaries(task_run_id, key, value, time) VALUES (?,?,?,?)", rows)

    def add_records(self, rows) -> None:
        self._insert_many("INSERT INTO task_records(task_run_id, item, data, time) VALUES (?,?,?,?)", rows)

    def resolve(self, ref):
        if isinstance(ref, dict):
            ref = ref.get("id") or ref.get("run") or ref.get("label") or ref.get("name")
        if isinstance(ref, int) or (isinstance(ref, str) and ref.isdigit()):
            return self.con.execute("SELECT * FROM runs WHERE id=?", (int(ref),)).fetchone()
        text, ver = str(ref), None
        if (by_uid := self.con.execute("SELECT * FROM runs WHERE run_uid=?", (text,)).fetchone()) is not None:
            return by_uid
        if "@v" in text:
            text, _, v = text.partition("@v")
            ver = int(v) if v.isdigit() else None
        project, name = text.split("/", 1) if "/" in text else (None, text)
        return self._query("SELECT * FROM runs", (("name=?", name), ("project=?", project), ("version=?", ver)),
                           " ORDER BY started DESC LIMIT 1").fetchone()

    def runs(self):
        return self.con.execute("SELECT * FROM runs ORDER BY started DESC").fetchall()

    def parameters(self, ref) -> dict:
        rid = self._run_id(ref)
        return {} if rid is None else {r["key"]: _loads(r["value"]) for r in self.con.execute("SELECT key, value FROM parameters WHERE run_id=?", (rid,))}

    def hyperparam_values(self, keys=None, project: str | None = None) -> dict:
        base = "SELECT p.key, p.value, COUNT(DISTINCT p.run_id) AS n FROM parameters p" + (" JOIN runs r ON r.id = p.run_id" if project is not None else "")
        wanted = ([keys] if isinstance(keys, str) else list(keys)) if keys else None
        filters = (("r.project = ?", str(project) if project is not None else None),
                   (f"p.key IN ({','.join('?' * len(wanted))})", tuple(wanted)) if wanted else ("", None))
        out = {}
        for r in self._query(base, filters, " GROUP BY p.key, p.value ORDER BY p.key, n DESC, p.value"):
            out.setdefault(r["key"], []).append({"value": _loads(r["value"]), "raw": r["value"], "count": r["n"]})
        return out

    @staticmethod
    def _param_match_forms(expected) -> list:
        forms: dict[str, None] = {}
        for val in (expected if isinstance(expected, (list, tuple, set)) else (expected,)):
            forms[to_json(val)] = None
            if isinstance(val, str) and (t := val.strip()):
                try:
                    forms[to_json(json.loads(t.lower() if t.lower() in ("true", "false") else t))] = None
                except (TypeError, ValueError):
                    pass
        return list(forms)

    def query_runs_by_params(self, predicates: dict = None, group_by: str | None = None) -> dict:
        filters = [(f"EXISTS (SELECT 1 FROM parameters p WHERE p.run_id = runs.id AND p.key = ? AND p.value IN ({','.join('?' * len(f))}))",
                    (str(k), *f)) for k, exp in (predicates or {}).items() if (f := self._param_match_forms(exp))]
        rows = self._query("SELECT * FROM runs", filters, " ORDER BY started DESC").fetchall()
        groups, group_values = {}, {}
        if group_by and rows:
            ids = [r["id"] for r in rows]
            raw_map = {r["run_id"]: _loads(r["value"]) for r in self.con.execute(
                f"SELECT run_id, value FROM parameters WHERE key=? AND run_id IN ({','.join('?' * len(ids))})", [str(group_by), *ids]
            )}
            for row in rows:
                gval = raw_map.get(row["id"])
                group_values[row["id"]] = gval
                groups.setdefault("(unset)" if gval is None else str(gval), []).append(run_label(row))
        return {"runs": rows, "groups": groups, "group_values": group_values}

    def metrics(self, ref, keys=None, *, x_axis: str = "step", patterns=None) -> dict:
        if x_axis not in VALID_XAXES:
            raise ValueError(f"invalid x_axis '{x_axis}'; expected one of {', '.join(VALID_XAXES)}")
        if (rid := self._run_id(ref)) is None:
            return {}
        pats, has_globs = normalize_key_filter(patterns if patterns is not None else keys)
        extra = ((f"key IN ({','.join('?' * len(pats))})", tuple(pats)),) if (pats and not has_globs) else ()
        rows = self._query("SELECT key, step, epoch, value, time FROM metrics", (("run_id=?", rid), *extra),
                           " ORDER BY step, id" if x_axis == "step" else " ORDER BY id").fetchall()
        t0 = min((float(r["time"]) for r in rows if r["time"] is not None and math.isfinite(float(r["time"]))), default=0.0) if x_axis == "time" else 0.0
        out = {}
        for r in rows:
            if has_globs and not any(fnmatch.fnmatch(r["key"], p) for p in pats):
                continue
            raw_x = ((float(r["time"]) - t0) if r["time"] is not None else r["step"]) if x_axis == "time" else (
                (r["epoch"] if r["epoch"] is not None else r["step"]) if x_axis == "epoch" else r["step"]
            )
            out.setdefault(r["key"], []).append([raw_x, r["value"]])
        return out

    def metric_names(self, ref):
        rid = self._run_id(ref)
        return [] if rid is None else [r["key"] for r in self.con.execute("SELECT DISTINCT key FROM metrics WHERE run_id=? ORDER BY key", (rid,))]

    def last_step(self, ref):
        rid = self._run_id(ref)
        return None if rid is None else self._scalar("SELECT MAX(step) FROM metrics WHERE run_id=?", (rid,))

    def metrics_since(self, ref, after: int = 0):
        rid = self._run_id(ref)
        return [] if rid is None else self.con.execute(
            "SELECT id, step, key, value, time FROM metrics WHERE run_id=? AND id>? ORDER BY id", (rid, int(after))
        ).fetchall()

    def task_runs(self, ref, task=None, phase=None, *, include_details: bool = False):
        if (rid := self._run_id(ref)) is None:
            return []
        rows = [dict(r) for r in self._query("SELECT * FROM task_runs", (("run_id=?", rid), ("task=?", task or None), ("phase=?", phase or None)), " ORDER BY id")]
        if include_details:
            for item in rows:
                item.update(summary=self.task_summary(item["id"]), records=self.record_count(rid, task_run=item["id"]))
        return rows

    def task_summary(self, task_run_id) -> dict:
        return {r["key"]: _loads(r["value"]) for r in self.con.execute("SELECT key, value FROM task_summaries WHERE task_run_id=? ORDER BY id", (int(task_run_id),))}

    def summaries(self, ref) -> dict:
        if (rid := self._run_id(ref)) is None:
            return {}
        out = {}
        for r in self.con.execute("SELECT t.id, t.task, t.phase, t.step, t.epoch, s.key, s.value FROM task_summaries s JOIN task_runs t ON t.id=s.task_run_id WHERE t.run_id=? ORDER BY s.id", (rid,)):
            out.setdefault(r["task"], []).append({"task_run_id": r["id"], "phase": r["phase"], "step": r["step"],
                                                  "epoch": r["epoch"], "key": r["key"], "value": _loads(r["value"])})
        return out

    def records(self, ref, task=None, task_run=None, limit=None, offset=0):
        if (rid := self._run_id(ref)) is None:
            return []
        lim = env_variables.RUNDB_RECORDS_LIMIT if limit is None else int(limit)
        base = "SELECT t.task, t.phase, t.step, t.epoch, t.id AS task_run_id, r.item, r.data FROM task_records r JOIN task_runs t ON t.id=r.task_run_id"
        cur = self._query(base, (("t.run_id=?", rid), ("t.task=?", task or None),
                                 ("t.id=?", int(task_run) if task_run is not None else None)),
                          f" ORDER BY r.id LIMIT {lim} OFFSET {int(offset)}")
        return [{**{k: r[k] for k in ("task", "phase", "step", "epoch", "task_run_id", "item")}, "data": json.loads(r["data"])} for r in cur]

    def record_count(self, ref, task_run=None) -> int:
        if (rid := self._run_id(ref)) is None:
            return 0
        if task_run is not None:
            return self._scalar("SELECT COUNT(*) FROM task_records WHERE task_run_id=?", (int(task_run),), 0)
        return self._scalar("SELECT COUNT(*) FROM task_records r JOIN task_runs t ON t.id=r.task_run_id WHERE t.run_id=?", (rid,), 0)

    @staticmethod
    def _decode_annotation(item) -> dict:
        row = dict(item)
        row["tags"], row["meta"] = (json.loads(row["tags"]) if row.get("tags") else []), _loads(row.get("meta"))
        return row

    def add_annotation(self, ref, text: str, *, kind: str = "note", author: str | None = None,
                       author_kind: str = "human", step: int | None = None, epoch: int | None = None,
                       tags=None, meta=None, created: str | None = None) -> dict:
        if (rid := self._run_id(ref)) is None:
            raise KeyError(f"run '{ref}' not found")
        ak, k, body = str(author_kind or "human").strip().lower(), str(kind or "note").strip(), str(text if text is not None else "").strip()
        if ak not in ANNOTATION_AUTHOR_KINDS:
            raise ValueError(f"invalid author_kind '{author_kind}'; expected one of {', '.join(ANNOTATION_AUTHOR_KINDS)}")
        if not k or not body:
            raise ValueError("annotation kind and text must be non-empty")
        cur = self.con.execute(
            "INSERT INTO annotations(run_id, kind, author, author_kind, step, epoch, text, tags, meta, created) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (rid, k, str(author) if author is not None else None, ak,
             int(step) if step is not None else None, int(epoch) if epoch is not None else None,
             body, to_json([str(t) for t in tags]) if tags else None,
             to_json(meta) if meta is not None else None, created or datetime_now()),
        )
        self.con.commit()
        return self._decode_annotation(self.con.execute("SELECT * FROM annotations WHERE id=?", (cur.lastrowid,)).fetchone())

    def annotations(self, ref, *, kind: str | None = None, author_kind: str | None = None,
                    step_min: int | None = None, step_max: int | None = None, limit: int | None = None) -> list[dict]:
        if (rid := self._run_id(ref)) is None:
            return []
        filters = (("run_id=?", rid), ("kind=?", str(kind).strip() if kind else None),
                   ("author_kind=?", str(author_kind).strip().lower() if author_kind else None),
                   ("step IS NOT NULL AND step>=?", int(step_min) if step_min is not None else None),
                   ("step IS NOT NULL AND step<=?", int(step_max) if step_max is not None else None))
        tail = " ORDER BY id" + (f" LIMIT {int(limit)}" if (limit is not None and int(limit) > 0) else "")
        return [self._decode_annotation(r) for r in self._query("SELECT * FROM annotations", filters, tail)]

    def annotation_count(self, ref) -> int:
        rid = self._run_id(ref)
        return 0 if rid is None else int(self._scalar("SELECT COUNT(*) FROM annotations WHERE run_id=?", (rid,), 0))

    def delete_annotation(self, annotation_id: int, ref=None) -> bool:
        if ref is not None:
            if (rid := self._run_id(ref)) is None:
                return False
            cur = self.con.execute("DELETE FROM annotations WHERE id=? AND run_id=?", (int(annotation_id), rid))
        else:
            cur = self.con.execute("DELETE FROM annotations WHERE id=?", (int(annotation_id),))
        self.con.commit()
        return cur.rowcount > 0

    def delete_run(self, ref) -> bool:
        if (rid := self._run_id(ref)) is None:
            return False
        self.con.execute("DELETE FROM runs WHERE id=?", (rid,))
        self.con.commit()
        return True

    def delete_project(self, project: str) -> int:
        cur = self.con.execute("DELETE FROM runs WHERE project=?", (project,))
        self.con.commit()
        return cur.rowcount

    def projects(self):
        return [r[0] for r in self.con.execute("SELECT DISTINCT project FROM runs ORDER BY project")]

    def sweeps(self):
        return [r[0] for r in self.con.execute("SELECT sweep FROM runs WHERE sweep IS NOT NULL AND sweep != 'null'")]

    def run_summary(self, row) -> dict:
        if not isinstance(row, sqlite3.Row) and (row := self.resolve(row)) is None:
            raise KeyError("run not found")
        sweep, rid = _loads(row["sweep"]) or {}, row["id"]
        return {
            "id": run_label(row), "project": row["project"], "run": row["name"], "version": row["version"],
            "host": row["host"], "started": row["started"], "ended": row["ended"], "elapsed": row["elapsed"],
            "status": row["status"], "dir": row["save_dir"], "db": str(self.path),
            "sweep": sweep.get("group") or sweep.get("name"), "sweep_point": sweep.get("name"),
            "total_steps": self.parameters(rid).get("training/total_steps") or 0,
            "steps": self.last_step(rid), "annotations": self.annotation_count(rid),
        }

    def close(self): self.con.close()
    def __enter__(self): return self
    def __exit__(self, *_): self.close()

    @staticmethod
    def _iter_run_export(store: "RunDB", row, run_id, metric_chunk: int, include_records: bool, page_size: int):
        label = run_label(row)
        yield {"type": "run", "run": label, "meta": store.run_summary(row), "parameters": store.parameters(run_id)}
        for key, pts in sorted(store.metrics(run_id, x_axis="step").items()):
            if not (clean := clean_series(pts)):
                continue
            summary = series_summary(clean)
            for off in range(0, len(clean), metric_chunk):
                obj = {"type": "metric", "run": label, "key": key, "points": clean[off:off + metric_chunk]}
                if len(clean) > metric_chunk:
                    obj["offset"] = off
                if off == 0:
                    obj["summary"] = summary
                yield obj
        for task_row in store.task_runs(run_id, include_details=True):
            yield {"type": "task", "run": label, "task": task_row}
        if include_records:
            off = 0
            while recs := store.records(run_id, limit=page_size, offset=off):
                for rec in recs:
                    yield {"type": "record", "run": label, "record": rec}
                if len(recs) < page_size:
                    break
                off += len(recs)

    @staticmethod
    def export_runs_jsonl(targets, *, path: Path | str | None = None, include_records: bool = False,
                          chunk_size: int | None = None, text_chunk_chars: int | None = None,
                          record_page_size: int | None = None, on_progress=None) -> dict:
        m_chunk = env_variables.RUNS_EXPORT_CHUNK_SIZE if chunk_size is None else max(1, int(chunk_size))
        t_chunk = env_variables.RUNS_EXPORT_TEXT_CHUNK_CHARS if text_chunk_chars is None else int(text_chunk_chars)
        p_size = env_variables.RUNS_EXPORT_RECORD_PAGE_SIZE if record_page_size is None else int(record_page_size)
        total, target_path = len(targets), (Path(path) if path else None)
        if on_progress:
            on_progress(0, total, "starting", None)
        chunks, buf, buf_len, lines, nbytes = [], [], 0, 0, 0
        handle = None
        if target_path is not None:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            handle = open(target_path, "w", encoding="utf-8")
        try:
            for idx, (db_path, run_id) in enumerate(targets):
                with RunDB(db_path) as store:
                    if (row := store.resolve(run_id)) is None:
                        continue
                    for obj in RunDB._iter_run_export(store, row, run_id, m_chunk, include_records, p_size):
                        line = json.dumps(obj, ensure_ascii=False, default=str) + "\n"
                        lines += 1
                        nbytes += len(line.encode("utf-8"))
                        if handle is not None:
                            handle.write(line)
                        else:
                            buf.append(line)
                            buf_len += len(line)
                            if buf_len >= t_chunk:
                                chunks.append("".join(buf))
                                buf.clear()
                                buf_len = 0
                if on_progress:
                    on_progress(idx + 1, total, "exporting", run_label(row))
        finally:
            if handle is not None:
                handle.close()
        if handle is None and buf:
            chunks.append("".join(buf))
        if on_progress:
            on_progress(total, total, "done", None)
        res = {"runs": total, "lines": lines, "bytes": nbytes}
        return {**res, "path": str(target_path)} if target_path is not None else {**res, "chunks": chunks}


class Catalog:
    def __init__(self, path=CATALOG_DB):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as c:
            c.execute(CATALOG_SCHEMA)

    def _insert(self, con, rows, server=None) -> int:
        now = time.time()
        con.executemany(
            "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [(server or r.get("server") or "?", *(r.get(k) for k in _CATALOG_COLS[1:-1]), now) for r in rows],
        )
        return len(rows)

    def replace_server(self, server, rows) -> int:
        with sqlite3.connect(self.path) as c:
            c.execute("DELETE FROM runs WHERE server=?", (server,))
            return self._insert(c, rows, server=server)

    def upsert(self, rows) -> int:
        with sqlite3.connect(self.path) as c:
            return self._insert(c, rows)

    def forget(self, server, run_id) -> None:
        with sqlite3.connect(self.path) as c:
            c.execute("DELETE FROM runs WHERE server=? AND id=?", (server, run_id))

    def all(self) -> list[dict]:
        with sqlite3.connect(self.path) as c:
            return [dict(zip(_CATALOG_COLS, row)) for row in c.execute("SELECT * FROM runs ORDER BY started DESC").fetchall()]

    def as_rows(self) -> list[dict]:
        return [{k: v for k, v in r.items() if k in _CATALOG_ROW_KEYS} for r in self.all()]
