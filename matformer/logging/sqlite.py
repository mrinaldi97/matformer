# matformer/logging/sqlite.py
import time

from matformer.logging.base import LoggerBackend, flatten_configs, run_meta
from matformer.logging.run_db import RunDB, as_number, database_path, to_json
from matformer.matformer_registry import registry
from matformer.utils import env_variables


@registry.register("logger", "sqlite", "default")
class SQLiteLogger(LoggerBackend):
    FLUSH_ROWS = env_variables.SQLITE_FLUSH_ROWS
    FLUSH_SECONDS = env_variables.SQLITE_FLUSH_SECONDS

    def __init__(self, fabric=None, configs=None, run_uid=None, resume_run=False, **kw):
        super().__init__(fabric=fabric, run_uid=run_uid, resume_run=resume_run, **kw)
        self._db, self._run_id = None, None
        self._attached_existing = False
        self._metrics, self._summaries, self._records = [], [], []
        self._last_flush = time.monotonic()
        if configs is not None and self._zero:
            self._open(configs)

    def _open(self, configs):
        self._db = RunDB(database_path(configs.training))
        if self._resume_run and self._run_uid:
            self._attached_existing = self._db.has_run_uid(self._run_uid)
            if not self._attached_existing:
                other = RunDB.find_run_uid_in_assets(self._run_uid, exclude_path=self._db.path)
                if other is not None:
                    print(
                        f"WARNING: resumed run_uid '{self._run_uid}' was not found in {self._db.path}, "
                        f"but exists in {other}. Creating a linked RunDB entry in {self._db.path}."
                    )
                else:
                    print(
                        f"WARNING: resumed run_uid '{self._run_uid}' was not found in RunDB ({self._db.path}) "
                        f"or any RunDB under matformer_assets. Starting a new RunDB entry stamped with this run_uid."
                    )
        self._run_id = self._db.start_run(
            run_meta(configs, run_uid=self._run_uid),
            resume_uid=self._run_uid,
            resume=self._resume_run,
        )
        self.log_hyperparameters(configs)

    def log_resume(self, info: dict):
        if self._db is not None and self._run_id is not None:
            self._db.record_resume(self._run_id, {**info, "attached_existing": self._attached_existing})

    def log(self, metrics, step):
        if self._db is None:
            return
        scoped_step = next((n for k, v in metrics.items()
                            if k.endswith("/step") and (n := as_number(v)) is not None), None)
        step = scoped_step if scoped_step is not None else step
        now = time.time()
        for key, value in metrics.items():
            if (number := as_number(value)) is not None:
                self._metrics.append((self._run_id, step, None, str(key), number, now))
        self._maybe_flush()

    def start_task(self, task, phase="training", step=None, epoch=None):
        return self._db.start_task(self._run_id, task, phase=phase, step=step, epoch=epoch) \
            if self._db is not None else None

    def finish_task(self, task_run):
        if self._db is not None and task_run is not None:
            self._db.finish_task(task_run)

    def _task_run(self, task, task_run, phase, step, epoch):
        if self._db is None:
            return None
        if task_run is None:
            task_run = self._db.start_task(self._run_id, task, phase=phase, step=step, epoch=epoch)
            self._db.finish_task(task_run)
        return task_run

    def log_summary(self, task, summary, step=None, epoch=None, task_run=None, phase="manual"):
        if self._db is None:
            return
        task_run = self._task_run(task, task_run, phase, step, epoch)
        now = time.time()
        self._summaries.extend((task_run, str(k), to_json(v), now) for k, v in summary.items())
        self._maybe_flush()

    def log_records(self, task, records, step=None, epoch=None, task_run=None, phase="manual"):
        gathered = self.gather_records(records)
        if self._db is None or gathered is None:
            return
        task_run = self._task_run(task, task_run, phase, step, epoch)
        now = time.time()
        self._records.extend(
            (task_run, rec.get("id", i) if isinstance(rec, dict) else i, to_json(rec), now)
            for i, rec in enumerate(gathered)
        )
        self._maybe_flush()

    def log_hyperparameters(self, configs):
        if self._db is not None:
            self._db.add_parameters(self._run_id, flatten_configs(configs))

    def _maybe_flush(self):
        pending = len(self._metrics) + len(self._summaries) + len(self._records)
        if pending and (pending >= self.FLUSH_ROWS
                        or time.monotonic() - self._last_flush >= self.FLUSH_SECONDS):
            self.flush()

    def flush(self):
        if self._db is None:
            return
        for attr, fn in (("_metrics", self._db.add_metrics),
                         ("_summaries", self._db.add_summaries),
                         ("_records", self._db.add_records)):
            rows = getattr(self, attr)
            if rows:
                fn(rows)
                setattr(self, attr, [])
        self._last_flush = time.monotonic()

    def close(self):
        if self._db is None:
            return
        self.flush()
        self._db.finish_run(self._run_id)
        self._db.close()
        self._db, self._run_id = None, None
