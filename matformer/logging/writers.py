# matformer/logging/writers.py
import json
import os
import shutil
import time
from pathlib import Path

from matformer.logging.base import LoggerBackend, dumps_bytes, flatten_configs, run_dir_for, run_meta
from matformer.logging.run_db import jsonable
from matformer.matformer_registry import registry


@registry.register("logger", "jsonl", "default")
class JsonlLogger(LoggerBackend):
    def __init__(self, path=None, fabric=None, runtime=None, configs=None, mode="wb",
                 summary_path=None, sharded: bool | None = None, run_uid=None, resume_run=False, **_):
        super().__init__(fabric=fabric, runtime=runtime, run_uid=run_uid, resume_run=resume_run)
        self._run_dir = self._metrics_fh = self._records_fh = self._summary_fh = None
        self._summary_path = Path(summary_path) if summary_path else None
        self._mode = mode if "b" in mode else f"{mode}b"
        self.is_sharded = bool(
            (path is not None and self._world_size > 1) if sharded is None
            else (sharded and path is not None and self._world_size > 1)
        )
        self._closed = False
        self._wrote_records = False
        if path is not None:
            self.path = Path(path)
            self._summary_path = self._summary_path or Path(f"{self.path}.summary.jsonl")
        elif self._zero and configs is not None:
            self._open_run(configs)

    def _shard_path(self, rank: int) -> Path:
        return self.path.with_name(f"{self.path.name}.rank{rank}.part")

    def _open_run(self, configs):
        self._run_dir = run_dir_for(configs.training)
        self._run_dir.mkdir(parents=True, exist_ok=True)
        base = run_meta(configs, run_uid=self._run_uid)
        meta = {
            "project": base["project"], "run": base["name"], "checkpoint_name": base["checkpoint"],
            "version": base["version"], "save_dir": base["save_dir"], "host": base["host"],
            "pid": os.getpid(), "started": base["started"],
        }
        if base.get("run_uid"):
            meta["run_uid"] = base["run_uid"]
        if base["sweep"] is not None:
            meta["sweep"] = base["sweep"]
        meta_path = self._run_dir / "meta.json"
        if self._resume_run and meta_path.exists():
            meta["started"] = json.loads(meta_path.read_text("utf-8")).get("started", base["started"])
        meta_path.write_text(json.dumps(meta, indent=1, default=str), "utf-8")
        self.log_hyperparameters(configs)
        self._metrics_fh = open(self._run_dir / "run.jsonl", "ab" if self._resume_run else "wb")
        self._summary_path = self._summary_path or (self._run_dir / "summary.jsonl")

    def log(self, metrics, step):
        if self._metrics_fh is None:
            return
        row = {"step": step, "t": time.time(),
               "m": {k: (v if v is None or isinstance(v, (str, int, bool))
                         else float(v) if isinstance(v, float) else str(v))
                     for k, v in metrics.items()}}
        self._metrics_fh.write(dumps_bytes(row) + b"\n")
        self._metrics_fh.flush()

    def log_records(self, task, records, step=None, epoch=None, task_run=None):
        if self.is_sharded:
            if not records:
                return
            if self._records_fh is None:
                target = self.path if self._zero else self._shard_path(self._rank)
                target.parent.mkdir(parents=True, exist_ok=True)
                self._records_fh = target.open(self._mode)
            for rec in records:
                self._records_fh.write(dumps_bytes(rec) + b"\n")
            self._records_fh.flush()
            self._wrote_records = True
            return
        gathered = self.gather_records(records)
        if not self._zero or gathered is None:
            return
        if self._records_fh is None:
            target = getattr(self, "path", None) or (self._run_dir / "records.jsonl" if self._run_dir is not None else None)
            if target is not None:
                target.parent.mkdir(parents=True, exist_ok=True)
                self._records_fh = target.open(self._mode if getattr(self, "path", None) is not None else "ab")
        if self._records_fh is None:
            return
        for rec in gathered:
            self._records_fh.write(dumps_bytes(rec) + b"\n")
        self._records_fh.flush()

    def log_summary(self, task, values, step=None, epoch=None, task_run=None):
        if not self._zero or self._summary_path is None:
            return
        self._summary_path.parent.mkdir(parents=True, exist_ok=True)
        if self._summary_path.suffix == ".json":
            self._summary_path.write_text(json.dumps(values, indent=2, default=str) + "\n", encoding="utf-8")
            return
        if self._summary_fh is None:
            self._summary_fh = self._summary_path.open(self._mode)
        self._summary_fh.write(dumps_bytes(values) + b"\n")
        self._summary_fh.flush()

    def log_hyperparameters(self, configs):
        if self._run_dir is not None:
            (self._run_dir / "config.json").write_text(
                json.dumps(flatten_configs(configs), indent=1, default=str), "utf-8")

    def log_resume(self, info: dict):
        if self._run_dir is None:
            return
        meta_path = self._run_dir / "meta.json"
        meta = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else {}
        meta.setdefault("resumes", []).append(jsonable(info))
        meta_path.write_text(json.dumps(meta, indent=1, default=str), "utf-8")

    def flush(self):
        for fh in (self._metrics_fh, self._records_fh, self._summary_fh):
            if fh is not None:
                fh.flush()

    def close(self):
        if self._closed:
            return
        self._closed = True
        for attr in ("_metrics_fh", "_records_fh", "_summary_fh"):
            if (fh := getattr(self, attr)) is not None:
                fh.close()
                setattr(self, attr, None)
        if self.is_sharded:
            self._barrier()
            if self._zero:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                merge_mode = "ab" if self._wrote_records else self._mode
                with self.path.open(merge_mode) as dst:
                    for rank in range(1, self._world_size):
                        shard = self._shard_path(rank)
                        if shard.is_file():
                            with shard.open("rb") as src:
                                shutil.copyfileobj(src, dst)
                            shard.unlink()
            self._barrier()


@registry.register("logger", "mdat", "default")
class MdatLogger(LoggerBackend):
    def __init__(self, path, data_column="text", keys_only=False, key_field="_mdat_key",
                 map_sizes=None, overwrite=True, fabric=None, runtime=None,
                 sharded: bool | None = None, **_):
        super().__init__(fabric=fabric, runtime=runtime)
        self.path = Path(path)
        self.data_column = None if keys_only else data_column
        self.keys_only, self.key_field = keys_only, key_field
        self._writer = self._summary_fh = None
        self._summary_path = Path(f"{self.path}.summary.jsonl")
        self.is_sharded = bool((self._world_size > 1) if sharded is None else (sharded and self._world_size > 1))
        self._closed = False
        if not self._zero and not self.is_sharded:
            return
        from matformer.data.mdat.mdat import mdat_writer
        target = self.path if self._zero else self._shard_path(self._rank)
        if overwrite and target.exists() and target.is_dir() and (
                (target / "mdat_container.db").exists() or (target / "mdat.db").exists()):
            shutil.rmtree(target)
        self._writer = mdat_writer(str(target), data_column=self.data_column,
                                   keys_only=keys_only, map_sizes=map_sizes or {})

    def _shard_path(self, rank: int) -> Path:
        return self.path.with_name(f"{self.path.name}.rank{rank}.part")

    def _payload(self, record):
        record = jsonable(record)
        attributes = record.pop("attributes", None)
        metadata = dict((attributes if isinstance(attributes, dict) else {}).get("metadata") or {})
        source_key = metadata.pop(self.key_field, None)
        if source_key is None:
            source_key = record.pop("id", None)
            if source_key is not None:
                source_key = int(source_key) - 1
        else:
            record.pop("id", None)
        annotations = {k: v for k, v in record.items()
                       if k not in ("input_ids", "worker_has_finished")}
        if self.keys_only:
            return {"key": source_key, **annotations}
        if self.data_column and self.data_column not in metadata and "text" in metadata:
            metadata[self.data_column] = metadata.pop("text")
        metadata.setdefault("key", source_key)
        metadata.update(annotations)
        return metadata

    def log_records(self, task, records, step=None, epoch=None, task_run=None):
        if self.is_sharded:
            if self._writer is None or not records:
                return
            for rec in records:
                self._writer.write(self._payload(rec))
            return
        gathered = self.gather_records(records)
        if self._writer is None or gathered is None:
            return
        for rec in gathered:
            self._writer.write(self._payload(rec))

    def log_summary(self, task, values, step=None, epoch=None, task_run=None):
        if not self._zero:
            return
        if self._summary_fh is None:
            self._summary_fh = self._summary_path.open("wb")
        self._summary_fh.write(dumps_bytes(values) + b"\n")
        self._summary_fh.flush()

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._summary_fh is not None:
            self._summary_fh.close()
            self._summary_fh = None
        if self.is_sharded:
            if not self._zero and self._writer is not None:
                self._writer.close()
                self._writer = None
            self._barrier()
            if self._zero and self._writer is not None:
                from matformer.data.mdat.mdat import mdat_reader
                for rank in range(1, self._world_size):
                    shard = self._shard_path(rank)
                    if shard.is_dir():
                        with mdat_reader(str(shard), data_column=self.data_column,
                                         keys_only=self.keys_only, include_key=False) as reader:
                            for row in reader:
                                self._writer.write(dict(row))
                        shutil.rmtree(shard, ignore_errors=True)
                self._writer.close()
                self._writer = None
            self._barrier()
            return
        if self._writer is not None:
            self._writer.close()
            self._writer = None
