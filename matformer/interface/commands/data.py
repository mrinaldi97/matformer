# matformer/interface/commands/data.py
"""Core data commands for lazy and generative datasets plus shared formatting helpers."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Literal, Optional

from matformer.data.mdat.strategy import PretokenizationStrategy
from matformer.interface.commands.base import MatformerCommands
from matformer.interface.commands.command_utils import (
    build_tokenizer,
    compact_value,
    format_record_detail,
    is_server_mode,
    opt_int,
    resolve_path_str,
    write_text_file,
)
from matformer.matformer_registry import registry
from matformer.utils import matformer_assets
from matformer.utils.env_variables import (
    DATA_SCHEMA_SCAN_LIMIT,
    MDAT_PEEK_CHARS,
    MDAT_PREVIEW_MAX_BYTES,
)
from matformer.utils.presentations.table import Table

_build_strategy_dict = PretokenizationStrategy.build_manifest


def _opt_dict(value, label: str = "mapping"):
    if value in (None, ""):
        return None
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        parsed = json.loads(value)
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"{label} must be a dict or JSON object string")


def _optional_strategy(pretokenize: bool, tokenizer: str, chunk_size: int, splitter: str):
    if not pretokenize:
        return None, None
    sname = f"strat_{int(chunk_size)}"
    return sname, PretokenizationStrategy.build_manifest(
        name=sname, tokenizer=tokenizer, chunk_size=chunk_size, splitter=splitter
    )


def _format_mdat_summary(
    prefix: str,
    out_path: str,
    *,
    raw: bool = False,
    strategy_name: Optional[str] = None,
    shuffled: bool = False,
) -> str:
    return (
        f"{prefix} -> {out_path}"
        + (" [raw]" if raw else "")
        + (f" (strategy={strategy_name})" if strategy_name else "")
        + (" [shuffled]" if shuffled else "")
    )


@registry.register_commands("data", expose_meta=True, description="Lazy and generative dataset inspection, conversion, and pretokenization")
class DataCommands(MatformerCommands):
    """Dataset-level commands for lazy file/HF streams and rule-based generative datasets."""

    namespace = "data"
    description = "Lazy and generative dataset inspection, sampling, conversion, and pretokenization"
    expose_meta = True

    def _lazy_dataset(
        self,
        path: str,
        file_format: str = "auto",
        split: str = "train",
        text_column: str = "text",
        label_column: str = "",
    ):
        from matformer.data.lazy_dataset import LazyIterableDataset
        src = LazyIterableDataset.resolve_source(path, file_format)
        resolved = resolve_path_str(self, src["path"]) if src["format"] != "hf" else src["path"]
        return LazyIterableDataset.from_source(
            path, file_format,
            split=split, text_column=text_column, label_column=label_column,
            resolved_path=resolved,
        )

    def _generative_dataset(
        self,
        engine: str = "prolog",
        program: Optional[str] = None,
        path: Optional[str] = None,
        entry: str = "generate",
        num_samples: Optional[int] = None,
        seed: Optional[int] = None,
        variables: Any = None,
        external_data: Any = None,
        text_column: str = "text",
    ):
        from matformer.data.generative_dataset import GenerativeDataset
        from matformer.dataclasses.data_dataclasses import GenerativeDataModuleConfig
        cfg = GenerativeDataModuleConfig(
            data_root=resolve_path_str(self, path) if (path and str(path).strip()) else "",
            engine=(engine or "prolog").strip().lower(),
            program=program if (isinstance(program, str) and program.strip()) else None,
            entry=(str(entry).strip() if entry else "") or "generate",
            num_samples=opt_int(num_samples),
            seed=opt_int(seed, allow_zero=True),
            variables=_opt_dict(variables, "variables") or {},
            external_data=_opt_dict(external_data, "external_data"),
            text_column=text_column or "text",
            tokenize=False,
            precompute_len=False,
        )
        return GenerativeDataset(cfg)

    def pretokenize_lazy(
        self,
        source: str,
        output: str,
        tokenizer: str,
        file_format: Literal["jsonl", "csv", "hf", "mdat", "conll", "conllu"] = "jsonl",
        output_format: Literal["jsonl", "mdat"] = "jsonl",
        text_column: str = "text",
        max_seq_len: Optional[int] = None,
        pack_seq_len: Optional[int] = None,
        pack_separator_id: Optional[int] = None,
        limit: Optional[int] = None,
        partition_start: Optional[int] = None,
        partition_end: Optional[int] = None,
        keep_text: bool = False,
        add_bos: bool = False,
        add_eos: bool = False,
        prompt_prefix: Optional[str] = None,
    ) -> str:
        """Pretokenize a lazy dataset (JSONL/CSV/HF/MDAT) into JSONL or MDAT."""
        from matformer.data.matformer_data_module import LazyDataModule
        from matformer.dataclasses.data_dataclasses import LazyDataModuleConfig

        cfg = LazyDataModuleConfig(
            data_root=source if file_format == "hf" else resolve_path_str(self, source),
            file_format=file_format,
            text_column=text_column,
            max_seq_len=max_seq_len,
            add_bos=add_bos,
            add_eos=add_eos,
            prompt_prefix=prompt_prefix,
            precompute_len=False,
        )
        summary = LazyDataModule(cfg, tokenizer=build_tokenizer(tokenizer)).pretokenize(
            resolve_path_str(self, output, write=True),
            output_format=output_format,
            limit=limit,
            partition_start=partition_start,
            partition_end=partition_end,
            pack_seq_len=pack_seq_len,
            pack_separator_id=pack_separator_id,
            keep_text=keep_text,
        )
        return (
            f"Pretokenized {summary['records']} records -> {summary['output_path']} ({summary['output_format']}); "
            f"tokens: total={summary['total_tokens']} min={summary['min_tokens']} "
            f"mean={summary['mean_tokens']:.1f} max={summary['max_tokens']}"
        )

    def lazy_peek(
        self,
        path: str,
        file_format: str = "auto",
        split: str = "train",
        n: int = 25,
        offset: int = 0,
        text_column: str = "text",
        label_column: str = "",
    ) -> Table:
        """Preview a page of records from a lazy dataset (JSONL/JSON/CSV/TSV/CoNLL/HF/MDAT)."""
        start, count = max(int(offset or 0), 0), max(int(n or 25), 1)
        samples = self._lazy_dataset(path, file_format, split, text_column, label_column).sample(n=count, start=start)
        rows = []
        for idx, rec in enumerate(samples, start=start):
            tcol = text_column if text_column in rec else next(iter(rec), "")
            lcol = next((c for c in (label_column, "label", "labels") if c and c in rec), "")
            others = {k: v for k, v in rec.items() if k not in (tcol, lcol)}
            raw_val = rec.get(tcol, "")
            n_bytes = len(raw_val) if isinstance(raw_val, bytes) else len(str(raw_val).encode("utf-8", errors="replace"))
            rows.append({
                "row": idx,
                "bytes": n_bytes,
                "text": compact_value(raw_val, limit=MDAT_PEEK_CHARS),
                "label": compact_value(rec.get(lcol, ""), limit=60) if lcol else "",
                "fields": compact_value(others, limit=MDAT_PEEK_CHARS) if others else "",
            })
        return Table(["row", "bytes", "text", "label", "fields"], rows)

    def lazy_doc(
        self,
        path: str,
        row: int = 0,
        file_format: str = "auto",
        split: str = "train",
        text_column: str = "text",
        label_column: str = "",
        full: bool = False,
        raw_text: bool = False,
    ) -> str:
        """Inspect one full record from a lazy dataset by 0-based row index."""
        idx = max(int(row or 0), 0)
        ds = self._lazy_dataset(path, file_format, split, text_column, label_column)
        resolved, fmt = ds.data_config.data_root, ds.data_config.file_format
        records = ds.sample(n=1, start=idx)
        if not records:
            raise IndexError(f"Row {idx} out of range for '{resolved}'.")
        primary, rest = None, dict(records[0])
        if text_column and text_column in rest:
            val = rest.pop(text_column)
            primary = " ".join(str(x) for x in val) if isinstance(val, list) else str(val)
        elif rest:
            primary = str(rest.get(next(iter(rest)), ""))
        if raw_text:
            return str(primary or "")
        detail: Dict[str, Any] = ({"text": primary} if primary is not None else {}) | rest
        return format_record_detail(
            detail, full=full, title=f"=== {os.path.basename(resolved) or resolved} ({fmt}) #{idx} ==="
        )

    def lazy_info(
        self,
        path: str,
        file_format: str = "auto",
        split: str = "train",
        text_column: str = "text",
        label_column: str = "",
        max_scan: int = DATA_SCHEMA_SCAN_LIMIT,
    ) -> Table:
        """Schema, row count (up to max_scan), text length stats, and label distribution."""
        s = self._lazy_dataset(path, file_format, split, text_column, label_column).inspect_schema(max_scan=max_scan)
        info: Dict[str, Any] = {"source": s["source"], "format": s["format"]}
        if s["format"] == "hf":
            info["split"] = s["split"] or "train"
        info["rows"] = f"{s['rows']}+ (capped at {s['max_scan']})" if s["capped"] else str(s["rows"])
        info["columns"] = ", ".join(f"{k} ({t})" for k, t in s["columns"].items()) or "-"
        if s["text_lengths"]:
            tl = s["text_lengths"]
            info[f"length ({text_column})"] = f"min={tl['min']}  mean={tl['mean']:.1f}  max={tl['max']}"
        if s["label_column"] and s["label_counts"]:
            items = list(s["label_counts"].items())
            top = ", ".join(f"{k}:{v}" for k, v in items[:12])
            if len(items) > 12:
                top += f" … ({len(items)} classes)"
            info[f"labels ({s['label_column']})"] = top
        return Table.kv(info, columns=("property", "value"))

    def lazy_to_mdat(
        self,
        source_path: str,
        output_dir: str,
        file_format: str = "auto",
        split: str = "train",
        name: str = "",
        text_column: str = "text",
        label_column: str = "",
        tokenizer: str = "",
        chunk_size: int = 512,
        splitter: str = "split_and_tokenize_by_nltk_sentences",
        pretokenize: bool = False,
        shuffle: bool = True,
        limit: Optional[int] = None,
        raw: bool = False,
    ) -> str:
        """Convert a lazy dataset into a standalone MDAT folder (or named dataset in a container)."""
        ds = self._lazy_dataset(source_path, file_format, split, text_column, label_column)
        out_path = resolve_path_str(self, output_dir, write=True)
        strategy_name, strategy_dict = _optional_strategy(pretokenize, tokenizer, chunk_size, splitter)
        res = ds.to_mdat(
            out_path,
            dataset=name or None,
            data_column=text_column or "text",
            limit=opt_int(limit),
            shuffle=bool(shuffle),
            strategy_name=strategy_name,
            strategy_dict=strategy_dict,
            pretokenize=bool(pretokenize),
            raw=bool(raw),
        )
        return _format_mdat_summary(
            f"Converted {res['records']} records", res["output_path"],
            raw=raw, strategy_name=strategy_name, shuffled=bool(res.get("shuffled")),
        )

    # -------------------------------------------------------- generative data
    def gen_examples(self) -> Table:
        """List bundled Prolog/Python generative dataset programs."""
        from matformer.data.generative_dataset import list_generative_examples
        return Table.from_rows(list_generative_examples(), ["name", "engine", "entry", "title", "path"])

    def gen_inspect(
        self,
        engine: str = "prolog",
        program: Optional[str] = None,
        path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Load a generative script (inline, file path, or example name) and parse its @var schema."""
        from matformer.data.generative_dataset import inspect_generative_script

        candidate = None
        if not (isinstance(program, str) and program.strip()) and (path and str(path).strip()):
            try:
                candidate = resolve_path_str(self, str(path).strip())
            except PermissionError:
                candidate = ""
        return inspect_generative_script(
            engine=engine, program=program, path=path,
            isolated=is_server_mode(self), candidate_path=candidate,
        )

    def prolog_packs(
        self,
        program: Optional[str] = None,
        path: Optional[str] = None,
    ) -> Table:
        """List installed SWI-Prolog packs plus @pack/@env dependency status for a script."""
        from matformer.data.generative_dataset import check_prolog_dependencies, list_installed_prolog_packs

        src = program if (isinstance(program, str) and program.strip()) else None
        if src is None and (path and str(path).strip()):
            src = self.gen_inspect(engine="prolog", path=path).get("program")
        isolated = is_server_mode(self)
        deps = check_prolog_dependencies(src, isolated=isolated) if src else None
        installed = list_installed_prolog_packs(isolated=isolated)
        rows = []
        if deps:
            for p in deps["packs"]:
                rows.append({
                    "kind": "required_pack", "name": p["name"],
                    "status": "installed" if p["installed"] else "MISSING",
                    "detail": p.get("doc") or f"source={p['source']}",
                })
            for e in deps["envs"]:
                rows.append({
                    "kind": "env", "name": e["var"],
                    "status": f"ok ({e['source']})" if e["exists"] else "MISSING",
                    "detail": e["path"] if e["exists"] else e["warning"],
                })
        for inst in installed:
            rows.append({"kind": "installed_pack", "name": inst["name"], "status": "installed", "detail": inst["directory"]})
        return Table(["kind", "name", "status", "detail"], rows)

    def prolog_pack_install(
        self,
        source: str = "",
        env_var: str = "",
        env_path: str = "",
        upgrade: bool = False,
    ) -> str:
        """Install a SWI-Prolog pack (name, URL, .zip/.tgz, or .pl) and/or configure a persistent resource env var."""
        from matformer.data.generative_dataset import install_prolog_pack, save_prolog_env_override

        parts = []
        clean_src, clean_var = (str(source).strip() or None if source else None), (str(env_var).strip() or None if env_var else None)
        if clean_src:
            parts.append(install_prolog_pack(clean_src, upgrade=bool(upgrade), isolated=is_server_mode(self)))
        if clean_var:
            resolved = save_prolog_env_override(clean_var, str(env_path or "").strip())
            parts.append(f"Set {clean_var} = {resolved} (persisted)")
        if not parts:
            raise ValueError("Provide a pack 'source' to install and/or 'env_var' + 'env_path'.")
        return "; ".join(parts)

    def gen_save_program(self, path: str, program: str) -> str:
        """Save or upload a generative program (.pl or .py) on the server (bare filenames default to $MATFORMER_ASSETS/programs/)."""
        raw = str(path).strip() if path else ""
        if not raw:
            raise ValueError("Output path is required.")
        expanded = matformer_assets.expand(raw)
        if not os.path.isabs(expanded) and os.sep not in expanded and "/" not in expanded:
            assets = matformer_assets.assets_root()
            if assets is not None:
                expanded = str(assets / "programs" / expanded)
        out_path = resolve_path_str(self, expanded, write=True)
        write_text_file(out_path, program or "")
        return f"Saved program ({len(program or '')} chars) -> {out_path}"

    def gen_export(
        self,
        output: str = "",
        engine: Literal["prolog", "python"] = "prolog",
        program: Optional[str] = None,
        path: Optional[str] = None,
        entry: str = "generate",
        num_samples: int = 100,
        seed: Optional[int] = None,
        variables: Optional[Any] = None,
        external_data: Optional[Any] = None,
        text_column: str = "text",
        format: Literal["jsonl", "txt"] = "jsonl",
    ) -> str:
        """Export generated samples to JSONL/TXT on disk (or return the content when output is empty)."""
        count = max(int(num_samples or 100), 1)
        out_raw = str(output).strip() if output else ""
        out_path = resolve_path_str(self, out_raw, write=True) if out_raw else None
        ds = self._generative_dataset(
            engine=engine, program=program, path=path, entry=entry, num_samples=count,
            seed=seed, variables=variables, external_data=external_data, text_column=text_column,
        )
        res = ds.export_samples(output_path=out_path, n=count, start=0, format=format, isolated=is_server_mode(self))
        return res["content"] if not out_path else f"Exported {res['records']} records ({format}) -> {out_path}"

    def gen_sample(
        self,
        engine: Literal["prolog", "python"] = "prolog",
        program: Optional[str] = None,
        path: Optional[str] = None,
        entry: str = "generate",
        n: int = 5,
        start: int = 0,
        seed: Optional[int] = None,
        variables: Optional[Any] = None,
        external_data: Optional[Any] = None,
        text_column: str = "text",
    ) -> Table:
        """Generate and preview N samples from a Prolog or Python generative dataset."""
        count, offset = max(int(n or 5), 1), max(int(start or 0), 0)
        ds = self._generative_dataset(
            engine=engine, program=program, path=path, entry=entry, num_samples=offset + count,
            seed=seed, variables=variables, external_data=external_data, text_column=text_column,
        )
        samples = ds.sample(n=count, start=offset, isolated=is_server_mode(self))
        tcol = text_column or "text"
        rows = []
        for idx, rec in enumerate(samples, start=offset):
            primary = rec.get(tcol, "") if isinstance(rec, dict) else rec
            others = {k: v for k, v in rec.items() if k != tcol} if isinstance(rec, dict) else {}
            rows.append({
                "sample": idx,
                "text": compact_value(primary, limit=MDAT_PREVIEW_MAX_BYTES),
                "fields": compact_value(others, limit=MDAT_PEEK_CHARS) if others else "",
            })
        return Table(["sample", "text", "fields"], rows)

    def gen_to_mdat(
        self,
        output_dir: str,
        engine: Literal["prolog", "python"] = "prolog",
        program: Optional[str] = None,
        path: Optional[str] = None,
        entry: str = "generate",
        num_samples: int = 100,
        seed: Optional[int] = None,
        variables: Optional[Any] = None,
        external_data: Optional[Any] = None,
        name: str = "",
        text_column: str = "text",
        raw: bool = False,
        tokenizer: str = "",
        chunk_size: int = 512,
        splitter: str = "split_and_tokenize_by_nltk_sentences",
        pretokenize: bool = False,
        shuffle: bool = True,
    ) -> str:
        """Materialize samples from a generative dataset directly into a standalone MDAT folder."""
        out_path = resolve_path_str(self, output_dir, write=True)
        n = max(int(num_samples or 100), 1)
        ds = self._generative_dataset(
            engine=engine, program=program, path=path, entry=entry, num_samples=n,
            seed=seed, variables=variables, external_data=external_data, text_column=text_column,
        )
        strategy_name, strategy_dict = _optional_strategy(pretokenize, tokenizer, chunk_size, splitter)
        res = ds.to_mdat(
            out_path,
            dataset=name or None,
            data_column=text_column or "text",
            limit=n,
            shuffle=bool(shuffle),
            strategy_name=strategy_name,
            strategy_dict=strategy_dict,
            pretokenize=bool(pretokenize),
            raw=bool(raw),
        )
        return _format_mdat_summary(
            f"Generated {res['records']} records ({engine})", res["output_path"],
            raw=raw, strategy_name=strategy_name, shuffled=bool(res.get("shuffled")),
        )
