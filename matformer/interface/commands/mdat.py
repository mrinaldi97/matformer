# matformer/interface/commands/mdat.py
"""UI-agnostic MDat command facade and queued execution runner."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Literal, Optional

from matformer.data.mdat.container import MDatContainer
from matformer.data.mdat.mdat import MDat
from matformer.data.mdat.mdat_common import DatasetNotFound, MDatNotFound
from matformer.data.mdat.strategy import PretokenizationStrategy
from matformer.interface.commands.base import internal
from matformer.interface.commands.command_utils import (
    compact_value,
    format_record_detail,
    human_size,
    opt_int,
    resolve_path_str,
    write_text_file,
)
from matformer.interface.commands.data import DataCommands
from matformer.matformer_registry import registry
from matformer.utils.env_variables import MDAT_PRETOK_BATCH_SIZE, MDAT_PREVIEW_MAX_BYTES
from matformer.utils.presentations.table import Table


@registry.register_commands("mdat", expose_meta=True, description="MDat dataset and container management")
class MDatCommands(DataCommands):
    """UI-agnostic facade: one open container at a time, returning printable strings or Tables."""

    namespace = "mdat"
    description = "MDat container, dataset, strategy, and view commands"
    expose_meta = True
    aliases = {
        "ls": "ls_datasets",
        "info": "info_dataset",
        "new": "new_dataset",
        "head": "head_view",
        "range": "range_view",
    }
    positionals = {
        "info_dataset": ("name",),
        "history": ("dataset",),
        "desync": ("dataset",),
        "peek": ("dataset",),
        "shuffle": ("view",),
        "view_template": ("output",),
        "view_add": ("name",),
        "iterate": ("n",),
        "range_view": ("end",),
        "pretok": ("dataset",),
        "ingest": ("dataset", "type", "source"),
        "append": ("dataset", "type", "source"),
    }
    flag_aliases = {
        "readonly": ("--ro",),
        "json_path": ("--json",),
        "processes": ("--procs",),
        "data_key": ("--key",),
    }

    _parse_selection = staticmethod(MDatContainer.parse_selection)

    def __init__(self) -> None:
        super().__init__()
        self.ds: Optional[MDatContainer] = None
        self.path: Optional[str] = None
        self.readonly: bool = False

    @internal
    def call(self, method_name: str, params=None, ctx=None):
        with self._lock:
            return super().call(method_name, params, ctx=ctx)

    # ------------------------------------------------------------- session
    def _require(self, *, writable: bool = False, action: str = "modify") -> MDatContainer:
        if self.ds is None:
            raise ValueError("No container open. Use: open PATH")
        if writable and self.readonly:
            raise PermissionError(f"Container opened readonly: reopen without --ro to {action}")
        return self.ds

    def _default_dataset(self, name: Optional[str]) -> str:
        names = self._require().list_datasets()
        if name:
            if name not in names:
                raise DatasetNotFound(f"'{name}' not in this container ({names})")
            return name
        if len(names) == 1:
            return names[0]
        raise ValueError(f"Datasets available: {names} — specify one")

    def _dataset(self, dataset: Optional[str] = None, *, writable: bool = False, action: str = "modify"):
        ds = self._require(writable=writable, action=action)
        name = self._default_dataset(dataset)
        return ds, name, ds._ensure_loaded(name)

    def _read_json(self, path: str) -> Any:
        with open(resolve_path_str(self, path), "r", encoding="utf-8") as f:
            return json.load(f)

    def open(self, path: str, readonly: bool = False, view: Optional[str] = None,
             shuffle: bool = False, distributed: bool = False, create: bool = False) -> str:
        """Open a container or standalone dataset folder (closing any previously open container)."""
        with self._lock:
            if self.ds is not None:
                self.close()
            resolved = resolve_path_str(self, path, write=bool(create))
            if not os.path.exists(resolved) and create:
                self.ds = MDatContainer.create_new(resolved)
            elif not os.path.exists(resolved):
                raise MDatNotFound(f"No such path: {resolved} (use `create {resolved}` to make a container)")
            else:
                self.ds = MDatContainer.load_dataset(
                    resolved, readonly=readonly, ds_view=view, shuffle=shuffle, distributed=distributed
                )
            self.path, self.readonly = resolved, readonly
            drows = self.ds.summary()["datasets"]
            names = [r["name"] for r in drows]
            kind = "standalone MDat" if (len(drows) == 1 and not drows[0]["linked"]) else "container (MDatContainer)"
            return (
                f"Opened {kind}: {resolved}\n"
                f"  datasets: {names or '(none)'}\n"
                f"  views: {self.ds.list_views()} (active: {self.ds.current_view})\n"
                f"  documents in active view: {len(self.ds)}"
            )

    def create(self, path: str, dsmap_bits: int = 8, modalities: Optional[List[str]] = None) -> str:
        """Create an empty container at PATH."""
        with self._lock:
            if self.ds is not None:
                self.close()
            resolved = resolve_path_str(self, path, write=True)
            self.ds = MDatContainer.create_new(resolved, dsmap_bits=dsmap_bits, modalities=modalities or ["text"])
            self.path, self.readonly = resolved, False
            return f"Created container at {resolved}"

    def new_dataset(self, path: str, compression: int = 0, raw: bool = False) -> str:
        """Create a standalone dataset folder (self-contained, linkable anywhere)."""
        resolved = resolve_path_str(self, path, write=True)
        ds = MDat.create_standalone(resolved, compression_levels={"data": compression, "meta": compression}, raw=raw)
        return f"Created standalone {'raw ' if raw else ''}MDat '{ds.name}' at {resolved} (use `link {resolved}` from any container)"

    def close(self) -> str:
        """Close the current container."""
        with self._lock:
            if self.ds is not None:
                try:
                    self.ds.close()
                except Exception:
                    pass
            self.ds = self.path = None
            self.readonly = False
            return "Closed"

    def status(self) -> str:
        """Report open container path, active view, strategy, modality, counters, and iteration state."""
        ds = self._require()
        return "\n".join([
            f"path: {self.path}",
            f"readonly: {self.readonly}",
            f"active view: {getattr(ds, 'current_view', None)} (shuffled: {getattr(ds, '_active_view_shuffled', False)})",
            f"strategy: {ds.current_strategy.strategy_name if ds.current_strategy else None} mult: {ds.chunk_multiplier}",
            f"modality: {getattr(ds, 'current_iteration_modality', None)}",
            f"documents: {len(ds)}  tokens: {ds.total_tokens}  chunks: {ds.total_chunks}",
            f"iteration count: {getattr(ds, '_iteration_count', 0)} "
            f"(document_index: {getattr(ds, 'document_index', 0)}, chunk_step: {getattr(ds, 'current_chunk_step', 0)})",
        ])

    # ------------------------------------------------------------- datasets
    def ls_datasets(self):
        """Tabular listing of datasets in the open container."""
        rows = []
        for d in self._require().summary()["datasets"]:
            kind = f"LINK -> {d['source_rel_path']}" if d["linked"] else "internal"
            if d["raw"]:
                kind = f"{kind} (raw)"
            rows.append({
                "name": d["name"],
                "docs": d["documents"],
                "size": human_size(d["raw_bytes"]),
                "kind": kind,
                "transform": d["active_transform_fn"] or "-",
                "strategies": ", ".join(d["strategies"]) or "-",
            })
        return Table(["name", "docs", "size", "kind", "transform", "strategies"], rows)

    def stats(self) -> Table:
        """One row per (dataset, strategy) with token/chunk counts and transform function."""
        rows = [
            {
                "dataset": st["dataset"],
                "strategy": st["strategy"],
                "tokens": st["tokens"],
                "chunks": st["chunks"],
                "transform_fn": st["transform_fn"] or "-",
                "finalized": "MISSING" if st["missing_files"] else ("yes" if st["finalized_at"] else "no"),
            }
            for st in self._require().summary()["strategy_stats"]
        ]
        return Table(["dataset", "strategy", "tokens", "chunks", "transform_fn", "finalized"], rows)

    def summary(self) -> Table:
        """Compact overview of the open container: datasets, views, strategies, and health."""
        s = self._require().summary()
        views_txt = ", ".join(
            f"{v['name']}{'*' if v['active'] else ''}({'ok' if v['shuffle_valid'] else 'stale' if v['shuffled'] else 'unshuffled'})"
            for v in s["views"]
        )
        return Table.kv({
            "path": s["path"],
            "active_view": str(s["active_view"]),
            "datasets": f"{len(s['datasets'])} ({sum(d['documents'] for d in s['datasets'])} docs)",
            "views": views_txt,
            "strategies": ", ".join(s["strategies"]) or "-",
            "transforms": ", ".join(s.get("transforms") or []) or "-",
            "link_issues": str(len(s["link_issues"])),
            "desynced": str(len(s["desynced"])),
        }, columns=("section", "detail"))

    def info_dataset(self, name: Optional[str] = None) -> dict:
        """Dataset details: documents, generation, uuid, folder, columns, strategies."""
        return self._dataset(name)[2].info()

    def link(self, path: str, alias: Optional[str] = None) -> str:
        """Link a standalone dataset folder into the open container."""
        row = self._require().link_dataset(resolve_path_str(self, path), alias=alias)
        return (f"Linked dataset '{row['name']}' -> {row['source_rel_path']} "
                f"({row['document_number'] or 0} documents, uuid {str(row['uuid'])[:8]})")

    def relink(self, alias: str, new_path: str) -> str:
        """Update the relative path of a linked dataset after moving its folder."""
        row = self._require().relink_dataset(alias, resolve_path_str(self, new_path))
        return f"Relinked '{alias}' -> {row['source_rel_path']} ({row['document_number'] or 0} documents)"

    def unlink(self, alias: str, auto_repair: bool = False) -> str:
        """Drop a linked dataset (external folder untouched)."""
        self._require().unlink_dataset(alias, auto_repair=auto_repair)
        return (f"Unlinked '{alias}' and repaired views."
                if auto_repair else f"Unlinked '{alias}'. Run `repair` to rebuild views/shuffle files.")

    def remove(self, name: str, delete_data: bool = False, auto_repair: bool = False) -> str:
        """Remove a dataset from the container."""
        self._require().remove_dataset(name, delete_data=delete_data, auto_repair=auto_repair)
        return (f"Removed '{name}' and repaired views."
                if auto_repair else f"Removed '{name}' from the container. Run `repair` to rebuild views/shuffle files.")

    def add(self, name: str, compression: int = 0) -> str:
        """LEGACY_INTERNAL_COMPAT: prefer new_dataset + link."""
        self._require().add_dataset(name, compression_levels={"data": compression, "meta": compression})
        return f"Added internal dataset '{name}' (legacy layout; prefer: new + link)"

    # --------------------------------------------------------------- ingest
    def _ingest_or_append(self, op: Literal["ingest", "append"], dataset: Optional[str],
                          type: str, source: str, data_key: Optional[str], resume: bool, raw: bool):
        _ds, name, entry = self._dataset(dataset, writable=True, action=op)
        res = getattr(entry, op)(
            type, resolve_path_str(self, source),
            data_key=None if raw else data_key, progress_bar=True, resume=resume, raw=raw,
        )
        self.open(self.path, readonly=self.readonly)
        return name, res

    def ingest(self, dataset: Optional[str] = None,
               type: Literal["jsonl", "csv", "lmdb", "hf", "atlas"] = "jsonl",
               source: str = "", data_key: str = "text", resume: bool = False,
               raw: bool = False) -> str:
        """Ingest data from jsonl/csv/lmdb/hf/atlas into a dataset (raw=True archives full dicts)."""
        _name, res = self._ingest_or_append("ingest", dataset, type, source, data_key, resume, raw)
        return f"ingest: {res}"

    def prepare(self, source: str, type: Literal["jsonl", "csv", "lmdb", "hf", "atlas"] = "jsonl",
                dataset: Optional[str] = None, data_key: str = "text",
                strategy: Optional[str] = None, strategy_json: Optional[str] = None,
                shuffle: bool = True, parallel: bool = True, processes: Optional[int] = None,
                raw: bool = False, transform_fn: Optional[str] = None) -> str:
        """One-step prepare: ingest a source file, optionally register & run a strategy, and shuffle."""
        ds = self._require(writable=True, action="prepare")
        target = self._default_dataset(dataset)
        strat_dict = (
            self._read_json(strategy_json)
            if (strategy and strategy_json and strategy not in ds.list_strategies())
            else None
        )
        res = ds.prepare_dataset(
            target, resolve_path_str(self, source), type,
            data_key=data_key, strategy=strategy, strategy_dict=strat_dict,
            shuffle=shuffle, parallel=parallel, num_processes=processes,
            raw=raw, transform_fn=(transform_fn or "").strip() or None, progress_bar=True,
        )
        self.open(self.path, readonly=self.readonly)
        return (f"Prepared '{target}': {res['document_number']} docs"
                + (f", strategy={strategy}" if strategy else "")
                + (", shuffled" if shuffle else ""))

    def append(self, dataset: Optional[str] = None,
               type: Literal["jsonl", "csv", "lmdb", "hf", "atlas"] = "jsonl",
               source: str = "", data_key: Optional[str] = None, resume: bool = False,
               raw: bool = False) -> str:
        """Append new documents after the last row of an existing dataset."""
        name, res = self._ingest_or_append("append", dataset, type, source, data_key, resume, raw)
        return (f"append: {res}\n"
                f"NOTE: shuffle files that include '{name}' are stale and pretokenizations "
                f"are desynced; run `sync` and `shuffle`/`repair` before training.")

    def history(self, dataset: Optional[str] = None):
        """Ingestion/append log: date, operation, source, rows, status."""
        _ds, _name, entry = self._dataset(dataset)
        return Table.from_rows(
            entry.ingestion_history(),
            [("date", "created_at"), "operation", "source", ("rows", "rows_inserted"), ("start", "start_key"), "status"],
        )

    def batch_import(self, folder: str, data_key: str = "text", pattern: str = "*.jsonl",
                     recursive: bool = False, compression: int = 0) -> str:
        """One dataset per file (named after the file stem), ingested as jsonl."""
        res = self._require().batch_import(
            resolve_path_str(self, folder), data_key=data_key, pattern=pattern,
            recursive=recursive, compression=compression, progress_bar=True,
        )
        return f"Batch import: {len(res['imported'])}/{res['total']} files done"

    # ------------------------------------------------------------ transforms
    def transforms(self) -> Table:
        """List registered transform functions (Jinja2 templates or Python callables)."""
        return Table.from_rows(
            self._require().list_transform_fns(),
            ["name", "kind", ("description", lambda tf: tf.get("description") or ""),
             ("source", lambda tf: compact_value(tf.get("source") or "", limit=100))],
        )

    def transform_add(
        self,
        name: str,
        source: str,
        kind: Literal["auto", "jinja", "python"] = "auto",
        description: str = "",
    ) -> str:
        """Register (or update) a named Jinja2 template or Python transform function in the MDAT."""
        saved = self._require(writable=True, action="register a transform").register_transform_fn(
            name, source, kind=kind, description=description
        )
        return f"Transform '{saved['name']}' ({saved['kind']}) registered"

    def transform_del(self, name: str) -> str:
        """Remove a registered transform function from the MDAT."""
        self._require(writable=True, action="delete a transform").remove_transform_fn(name)
        return f"Transform '{name}' removed"

    def transform_set(
        self,
        dataset: Optional[str] = None,
        name: Optional[str] = None,
        default: bool = True,
    ) -> str:
        """Set a dataset's default (persisted) or temporary transform function (empty name clears)."""
        ds = self._require(writable=default, action="persist default transform")
        target, fn_name = self._default_dataset(dataset), (name or "").strip() or None
        if default:
            ds.set_default_transform_fn(target, fn_name)
            return f"Dataset '{target}' default transform set to {fn_name or '(none)'}"
        ds.set_transform_fn(target, fn_name)
        return f"Dataset '{target}' temporary transform set to {fn_name or '(default)'}"

    def transform_preview(
        self,
        dataset: Optional[str] = None,
        name: Optional[str] = None,
        source: Optional[str] = None,
        kind: Literal["auto", "jinja", "python"] = "auto",
        key: int = 0,
    ) -> str:
        """Preview a registered transform or inline Jinja2/Python source on one dataset row."""
        ds = self._require()
        target = self._default_dataset(dataset)
        rendered = ds.preview_transform(
            target,
            fn_name=(name or "").strip() or None,
            key=int(key or 0),
            source=source if (source and str(source).strip()) else None,
            kind=kind,
        )
        return str(rendered)

    # ------------------------------------------------------------ strategies
    def strategies(self):
        """List registered pretokenization strategies with tokenizer, chunk size, splitter, and transform."""
        rows = [
            {
                "strategy": s["strategy"],
                "tokenizer": s["tokenizer"] or "-",
                "chunk_size": s["chunk_size"] if s["chunk_size"] is not None else "-",
                "splitter": s["splitter"] or "-",
                "transform_fn": s["transform_fn"] or "-",
                "active": "*" if s["active"] else "",
            }
            for s in self._require().summary()["strategy_details"]
        ]
        return Table(["strategy", "tokenizer", "chunk_size", "splitter", "transform_fn", "active"], rows)

    def strat_create(
        self,
        name: str,
        tokenizer: str = "",
        chunk_size: int = 512,
        splitter: Literal["split_and_tokenize_by_nltk_sentences", "chunk_continuous_tensors"] = "split_and_tokenize_by_nltk_sentences",
        language: str = "english",
        modality: str = "text",
        transform_fn: Optional[str] = None,
        dataset: Optional[str] = None,
        run_now: bool = False,
        parallel: bool = False,
    ) -> str:
        """Register a pretokenization strategy from plain parameters (no JSON file needed)."""
        ds = self._require(writable=True, action="register a strategy")
        tf_clean = (transform_fn or "").strip() or None
        spec = PretokenizationStrategy.build_manifest(
            name=name, tokenizer=tokenizer, chunk_size=chunk_size, splitter=splitter,
            language=language, modality=modality, transform_fn=tf_clean,
        )
        ds.register_strategy(spec["strategy_name"], spec)
        msg = f"Strategy '{spec['strategy_name']}' registered ({splitter}, chunk_size={spec['chunk_size']})"
        if tf_clean:
            msg += f" [transform={tf_clean}]"
        if run_now:
            if dataset:
                self.pretok(dataset=dataset, strategy=spec["strategy_name"], parallel=parallel, transform_fn=tf_clean)
                msg += f"; pretokenized '{dataset}'"
            else:
                self.pretok_all(strategy=spec["strategy_name"], parallel=parallel, transform_fn=tf_clean)
                msg += "; pretokenized all datasets"
        return msg

    def strat_add(self, name: str, json_path: str) -> str:
        """Register a strategy from its JSON config."""
        self._require().register_strategy(name, self._read_json(json_path))
        return f"Strategy '{name}' registered"

    def strat_del(self, name: str, delete_files: bool = False) -> str:
        """Deregister a strategy (optionally deleting its output files)."""
        self._require().deregister_strategy(name, delete_files=delete_files)
        return (f"Strategy '{name}' deregistered"
                + (" (output folders deleted)" if delete_files else "")
                + "; linked datasets keep their own copy (reappears on next sync).")

    def set_strategy(self, name: str, seq_len: Optional[int] = None) -> str:
        """Activate a strategy and compute totals."""
        ds = self._require()
        ds.set_strategy(name, max_seq_len=seq_len)
        return (f"Strategy: {name}  multiplier: {ds.chunk_multiplier}  max_seq_len: {seq_len}  "
                f"tokens: {ds.total_tokens}  chunks: {ds.total_chunks}  "
                f"iterations (divided chunks): {ds.total_divided_chunks}")

    def _run_pretok(self, strategy: Optional[str], *, dataset: Optional[str] = None,
                    all_datasets: bool = False, parallel: bool, processes: Optional[int],
                    batch: int, compression: int, resume: bool, transform_fn: Optional[str]):
        ds = self._require(writable=True, action="pretokenize")
        if not strategy:
            raise ValueError("--strategy is required")
        names = ds.list_datasets() if all_datasets else [self._default_dataset(dataset)]
        tf_clean = (transform_fn or "").strip() or None
        results = [
            (n, ds._ensure_loaded(n).pretokenize(
                strategy, parallel=parallel, num_processes=processes, batch_size=batch,
                compression_level=compression, progress_bar=True, resume=resume, transform_fn=tf_clean,
            ))
            for n in names
        ]
        return tf_clean, results

    def pretok(self, dataset: Optional[str] = None, strategy: Optional[str] = None,
               parallel: bool = True, processes: Optional[int] = None, batch: int = MDAT_PRETOK_BATCH_SIZE,
               compression: int = 0, resume: bool = False, transform_fn: Optional[str] = None) -> str:
        """Pretokenize one dataset with a registered strategy."""
        _, results = self._run_pretok(strategy, dataset=dataset, parallel=parallel, processes=processes,
                                      batch=batch, compression=compression, resume=resume, transform_fn=transform_fn)
        name, res = results[0]
        used_tf = (res or {}).get("transform_fn")
        return (f"Pretokenized '{name}' with '{strategy}'"
                + (f" [transform={used_tf}]" if used_tf else "")
                + (" (resumed)" if resume else ""))

    def pretok_all(self, strategy: Optional[str] = None, parallel: bool = True,
                   processes: Optional[int] = None, batch: int = MDAT_PRETOK_BATCH_SIZE,
                   compression: int = 0, resume: bool = False, transform_fn: Optional[str] = None) -> str:
        """Pretokenize every dataset in the container with a registered strategy."""
        tf_clean, results = self._run_pretok(strategy, all_datasets=True, parallel=parallel, processes=processes,
                                             batch=batch, compression=compression, resume=resume, transform_fn=transform_fn)
        done = [name for name, _ in results]
        return (f"Pretokenized {len(done)} datasets with '{strategy}'"
                + (f" [transform={tf_clean}]" if tf_clean else "")
                + f": {done}")

    # ----------------------------------------------------------------- views
    def views(self):
        """List views with totals and shuffled status."""
        rows = [
            {
                "view": v["name"],
                "docs": v["documents"],
                "size": human_size(v["raw_bytes"]),
                "shuffle": (
                    "NOT shuffled" if not v["shuffled"]
                    else "shuffled" if v["shuffle_valid"]
                    else "STALE (documents appended)"
                ),
                "active": "*" if v["active"] else "",
            }
            for v in self._require().summary()["views"]
        ]
        return Table(["view", "docs", "size", "shuffle", "active"], rows)

    def view_template(self, output: str = "view.json") -> str:
        """Write a view JSON template."""
        ds = self._require()
        template = {"view_name": "example", "selection": {n: "preserved" for n in ds.list_datasets()}, "shuffle": True}
        write_text_file(resolve_path_str(self, output, write=True), json.dumps(template, indent=2))
        return (f"Template written to {output}. Selection values: 'preserved', 'skipped', "
                "N (documents), 0.N (proportion), '80M'/'2G' (bytes)")

    def view_create(
        self,
        name: str,
        mode: Literal["all", "head", "range"] = "all",
        datasets: Optional[Any] = None,
        count: Optional[int] = None,
        start: Optional[int] = None,
        end: Optional[int] = None,
        source: Optional[str] = None,
        action: str = "preserved",
        auto_shuffle: bool = True,
        activate: bool = True,
    ) -> str:
        """Create a view from plain parameters (mode: all, head, or range; no JSON file needed)."""
        res = self._require(writable=True, action="create a view").create_view(
            name, mode=mode, datasets=datasets, count=count, start=start, end=opt_int(end),
            source=(source or "").strip() or None, action=action, auto_shuffle=bool(auto_shuffle), activate=bool(activate),
        )
        if res["mode"] == "head":
            summary = f"Head view '{res['view']}' created ({res['count']} docs from '{res['source']}')"
        elif res["mode"] == "range":
            summary = f"Range view '{res['view']}' created ([{res['start']}:{res['end']}] of '{res['source']}')"
        else:
            summary = f"View '{res['view']}' created ({res['selected']}/{res['total']} datasets, shuffle={res['shuffle']})"
        return summary + (" [active]" if res["active"] else "")

    def view_add(self, name: Optional[str] = None, selection: Optional[str] = None,
                 json_path: Optional[str] = None, shuffle: bool = True) -> str:
        """Create a view from --selection or --json FILE."""
        ds = self._require()
        if json_path:
            view_dict = self._read_json(json_path)
            view_dict.setdefault("view_name", name)
            name = view_dict.get("view_name")
            if name is None:
                raise ValueError("view name required (view-add NAME --selection ... or --json FILE)")
            ds.register_new_view(view_dict)
        else:
            if not name or not selection:
                raise ValueError("provide --selection 'ds=value,...' or --json FILE")
            ds.create_view(name, selection=selection, auto_shuffle=shuffle)
        return f"View '{name}' created. Use `views` to list."

    def view_del(self, name: str) -> str:
        """Delete a view (with its shuffle file)."""
        self._require().remove_view(name)
        return f"View '{name}' removed (shuffle file and precomputes included)"

    def head_view(self, name: str, n: int, source: Optional[str] = None) -> str:
        """Head view (first N docs, no reshuffle)."""
        ds = self._require()
        src = source or ds.current_view
        ds.create_head_view(n, name, source_view=src)
        return f"Head view '{name}' created ({n} docs from '{src}')"

    def range_view(self, name: str, start: int, end: Optional[int] = None,
                   source: Optional[str] = None) -> str:
        """Range view (documents [START, END) of a shuffled view)."""
        ds = self._require()
        src = source or ds.current_view
        ds.create_range_view(name, source_view=src, start=start, end=end)
        return f"Range view '{name}' created ([{start}:{end}] of '{src}')"

    def use(self, view: str) -> str:
        """Activate a view."""
        ds = self._require()
        ds.set_view(view)
        return f"Active view: {view} ({len(ds)} documents, shuffled: {ds._active_view_shuffled})"

    def shuffle(self, view: Optional[str] = None) -> str:
        """Shuffle a view (requires writable container)."""
        ds = self._require()
        view = view or ds.current_view
        fmt = ds.shuffle(view)
        ds.set_view(view)
        return f"View '{view}' shuffled (pointer struct: {fmt}, {len(ds)} documents)"

    def repair(self) -> str:
        """Re-sync linked datasets, drop distributed rows, reshuffle all affected views."""
        return f"Repair: {self._require().repair()}"

    def desync(self, dataset: Optional[str] = None):
        """List pretokenization gaps (dataset, strategy, missing range); empty means synced."""
        ds = self._require()
        if dataset:
            _ds, name, entry = self._dataset(dataset)
            gaps = [(name, s, start, end) for s, start, end in entry.desynced_strategies()]
        else:
            gaps = ds.desynced_strategies()
        return Table(["dataset", "strategy", "missing"],
                     [{"dataset": n, "strategy": s, "missing": f"{a}-{b}"} for n, s, a, b in gaps])

    def sync(self, dataset: Optional[str] = None, strategy: Optional[str] = None,
             parallel: bool = True, processes: Optional[int] = None, batch: int = MDAT_PRETOK_BATCH_SIZE,
             compression: int = 0) -> str:
        """Pretokenize only the rows appended since a strategy last ran."""
        ds = self._require(writable=True, action="sync")
        if strategy is None:
            raise ValueError("--strategy is required")
        results = ds.sync_strategy(strategy, dataset=dataset, parallel=parallel,
                                   num_processes=processes, batch_size=batch, compression=compression)
        return "\n".join(f"{name}: {res}" for name, res in results) if results else f"No dataset has strategy '{strategy}'"

    def check(self) -> Table:
        """Check linked datasets, shuffle freshness, and strategy coverage."""
        s = self._require().summary(check_files=True)
        rows = [
            {"kind": "link", "target": alias, "status": "OUT_OF_SYNC", "detail": "; ".join(probs)}
            for alias, probs in s["link_issues"].items()
        ]
        for v in s["views"]:
            if v["shuffled"] and not v["shuffle_valid"]:
                rows.append({"kind": "view", "target": v["name"], "status": "STALE_SHUFFLE", "detail": "run shuffle or repair"})
        for name, strategy, start, end in s["desynced"]:
            rows.append({"kind": "strategy", "target": f"{name}:{strategy}", "status": "DESYNCED",
                         "detail": f"missing [{start}:{end})"})
        for name, strategy, files in s["missing_pretok"]:
            rows.append({"kind": "pretok", "target": f"{name}:{strategy}", "status": "MISSING_FILES",
                         "detail": f"missing {', '.join(files)}"})
        for name, role in s["missing_storage"]:
            rows.append({"kind": "storage", "target": f"{name}:{role}", "status": "MISSING_FILES",
                         "detail": f"missing {role}.dat"})
        if not rows:
            rows.append({"kind": "container", "target": s["path"], "status": "OK", "detail": "all in sync"})
        return Table(["kind", "target", "status", "detail"], rows)

    # -------------------------------------------------------------- training
    def modality(self, name: str, meta: bool = False, raw: bool = False) -> str:
        """Set iteration modality (document|text|raw|tokens|chunks|chunked_tokens|chunked_features|chunked_for_recurrence)."""
        ds = self._require()
        ds.set_iteration_modality(name, with_meta=meta, return_raw=raw)
        return f"Modality: {name} (len: {len(ds)})"

    def doc(self, dataset: Optional[str] = None, key: int = 0, include_chunks: bool = True,
            full: bool = False, raw_text: bool = False, transform_fn: Optional[str] = None,
            raw: bool = False) -> str:
        """Full content of one document plus its metadata, labels, extra columns, and chunks."""
        _ds, name, entry = self._dataset(dataset)
        key_int = int(key)
        info = entry.inspect_document(
            key_int, include_chunks=include_chunks, transform_fn=(transform_fn or "").strip() or None, raw=raw
        )
        if raw:
            return json.dumps(info, ensure_ascii=False, indent=2, default=str)
        data = info["data"]
        if data is not None and not isinstance(data, str):
            data = str(data) if (full or raw_text) else compact_value(data, limit=MDAT_PREVIEW_MAX_BYTES)
        if raw_text:
            return str(data or "")
        rec: Dict[str, Any] = ({"data": data} if data is not None else {}) | info["fields"]
        if info["chunks"] is not None:
            ct = info["chunks"]
            lines = [f"strategy: {info['strategy']}  ({len(ct)} chunks)"]
            for idx, toks in enumerate(ct[:8]):
                preview = " ".join(str(t) for t in toks[:16]) + (" …" if len(toks) > 16 else "")
                lines.append(f"  chunk {idx}: {len(toks)} tok  [{preview}]")
            if len(ct) > 8:
                lines.append(f"  ... ({len(ct) - 8} more chunks)")
            rec["chunks"] = "\n".join(lines)
        elif info["chunks_error"]:
            rec["chunks"] = info["chunks_error"]
        return format_record_detail(rec, full=full, title=f"=== {name} #{key_int} ===")

    def peek(self, dataset: Optional[str] = None, key: Optional[int] = None, n: int = 3,
             chunks: bool = False, offset: Optional[int] = None, meta: bool = False,
             mode: Optional[str] = None, transform_fn: Optional[str] = None):
        """Show documents: one (--key), a page in order (--offset), or n random ones."""
        _ds, _name, entry = self._dataset(dataset)
        raw_mode = False
        if mode:
            chunks, meta, raw_mode = ("chunks" in mode), ("meta" in mode), (mode == "raw")
        rows = entry.peek(
            key=key, n=n, offset=offset, chunks=chunks, meta=meta,
            raw=raw_mode, transform_fn=(transform_fn or "").strip() or None,
        )
        cols = ["key", "chunks", "document"] if chunks else ["key", "document"]
        if meta:
            cols.append("meta")
        return Table(cols, rows)

    def tokens(self) -> str:
        """Totals for the active view (documents/tokens/chunks/iterations)."""
        ds = self._require()
        return (f"view: {ds.current_view}  documents: {ds.total_documents}  "
                f"tokens: {ds.total_tokens}  chunks: {ds.total_chunks}  "
                f"divided chunks (iterations @ mult {ds.chunk_multiplier}): {ds.total_divided_chunks}")

    def precompute_dist(self, num_workers: int, chunk_multiplier: Optional[int] = None) -> str:
        """Precompute distributed lengths for NUM_WORKERS."""
        ds = self._require()
        if ds.current_strategy is None:
            raise ValueError("Activate a pretokenization strategy before precomputing distributed lengths.")
        if chunk_multiplier is not None and int(chunk_multiplier) > 0:
            ds.chunk_multiplier = int(chunk_multiplier)
        ds.precompute_chunks_distributed(num_workers=int(num_workers))
        return (f"Precomputed distributed lengths for {int(num_workers)} workers "
                f"(view={ds.current_view}, strategy={ds.current_strategy.strategy_name}, mult={ds.chunk_multiplier})")

    def dist_len(self, num_devices: int) -> str:
        """Distributed length for NUM_DEVICES devices."""
        return f"Distributed length for {num_devices} devices: {self._require().get_distributed_length_before_training(num_devices)}"

    def export(self, view: str, output: str, limit: Optional[int] = None,
               wanted: str = "document", format: Literal["jsonl", "txt"] = "jsonl") -> str:
        """Export a view to JSONL or plain text (one document per line)."""
        out_path = resolve_path_str(self, output, write=True)
        n = self._require().export_view(out_path, view=view, wanted=wanted, limiter=opt_int(limit), format=format)
        return f"Exported view '{view}' -> {out_path} ({n} documents, {format})"

    def state_save(self, output: str) -> str:
        """Save the iteration state (document index, chunk step...) to JSON."""
        write_text_file(resolve_path_str(self, output, write=True), json.dumps(self._require().get_state_dict(), indent=1))
        return f"State saved to {output}"

    def state_load(self, input_file: str) -> str:
        """Restore an iteration state from JSON."""
        self._require().restore_state_dict(self._read_json(input_file))
        return "State restored: next `iterate`/training continues from that document"

    def iterate(self, n: int = 5) -> str:
        """Consume N items through the training iteration path."""
        ds = self._require()
        out = []
        try:
            for i, item in enumerate(ds):
                obj = item["object"]
                size = len(obj) if isinstance(obj, (list, bytes)) else "doc"
                out.append(f"  step {i}: modality={ds.current_iteration_modality} size={size}")
                if i + 1 >= n:
                    break
        finally:
            ds.stop_prefetch()
        return "\n".join(out)


def execute(spec: dict) -> None:
    """Non-interactive entry point for queued MDAT jobs."""
    cmds = MDatCommands()
    if spec.get("open", True):
        cmds.open(spec["container"], readonly=bool(spec.get("readonly")))
    for call in spec.get("commands") or []:
        print(f"mdat> {call['cmd']} {call.get('args') or {}}", flush=True)
        result = cmds.call(call["cmd"], call.get("args") or {})
        if result is not None:
            print(result, flush=True)
