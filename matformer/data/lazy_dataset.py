import csv
import json
import os
from typing import Any, Dict, Iterator, List, Optional
from warnings import warn
from matformer.data.streaming_dataset import (
    DEFAULT_MISSING_LABEL_VALUES,
    LabelResolver,
    StreamingIterableDataset,
)


class LazyIterableDataset(StreamingIterableDataset):
    EXT_FORMATS: Dict[str, str] = {
        ".jsonl": "jsonl",
        ".ndjson": "jsonl",
        ".json": "json",
        ".csv": "csv",
        ".tsv": "tsv",
        ".conll": "conll",
        ".conllu": "conllu",
    }

    @staticmethod
    def _load_json_rows(fh) -> List[Any]:
        data = json.load(fh)
        if isinstance(data, dict):
            return data.get("data") or data.get("rows") or [data]
        if isinstance(data, list):
            return data
        return [{"value": data}]

    @classmethod
    def resolve_source(cls, path: str | os.PathLike, file_format: str = "auto") -> Dict[str, Any]:
        raw = os.fspath(path).strip() if path is not None else ""
        if not raw:
            raise ValueError("Dataset path or hf:// URI is required.")
        fmt = (file_format or "auto").strip().lower()
        hf_spec = raw[5:] if raw.startswith("hf://") else (raw if fmt == "hf" else None)
        if hf_spec is None:
            from matformer.utils import matformer_assets
            expanded = os.path.abspath(os.path.expanduser(matformer_assets.expand(raw)))
            if fmt != "auto":
                return {"path": expanded, "format": fmt, "hf_config": None}
            if os.path.isdir(expanded):
                from matformer.data.mdat.mdat_common import is_mdat_catalog_folder
                if is_mdat_catalog_folder(expanded) or os.path.exists(os.path.join(expanded, "data.dat")):
                    return {"path": expanded, "format": "mdat", "hf_config": None}
                raise ValueError(f"Directory '{expanded}' is not an MDAT folder; select a file or set format explicitly.")
            ext = os.path.splitext(expanded)[1].lower()
            if ext in cls.EXT_FORMATS:
                return {"path": expanded, "format": cls.EXT_FORMATS[ext], "hf_config": None}
            if not os.path.exists(expanded) and "/" in raw and not raw.startswith(("/", ".", "~")):
                hf_spec = raw
            else:
                raise ValueError(
                    f"Cannot infer format for '{raw}'. Use .jsonl, .json, .csv, .tsv, .conll, .conllu, an MDAT folder, or hf://repo."
                )
        repo, _, cfg = hf_spec.partition("::")
        return {"path": repo, "format": "hf", "hf_config": cfg or None}

    @classmethod
    def from_source(
        cls,
        path: str | os.PathLike,
        file_format: str = "auto",
        *,
        split: str = "train",
        text_column: str = "text",
        label_column: str = "",
        resolved_path: Optional[str] = None,
    ) -> "LazyIterableDataset":
        from matformer.dataclasses.data_dataclasses import LazyDataModuleConfig
        src = cls.resolve_source(path, file_format)
        fmt = src["format"]
        data_root = resolved_path if (resolved_path and fmt != "hf") else src["path"]
        cfg = LazyDataModuleConfig(
            data_root=data_root,
            file_format=fmt,
            split=split or "train",
            hf_config=src["hf_config"],
            text_column=text_column or "text",
            label_column=label_column or ("labels" if fmt in ("conll", "conllu") else None),
            tokenize=False,
            precompute_len=False,
        )
        return cls(cfg)

    @classmethod
    def inspect_file_columns(cls, path: str | os.PathLike, sample_n: int = 25) -> List[str]:
        p = os.fspath(path)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"dataset file not found: {p}")
        ext = os.path.splitext(p)[1].lower()
        if ext in (".csv", ".tsv"):
            with open(p, "r", encoding="utf-8", errors="replace", newline="") as fh:
                header = next(csv.reader(fh, delimiter="\t" if ext == ".tsv" else ","), [])
            return list(dict.fromkeys(str(c).strip() for c in header if str(c).strip()))
        if ext == ".parquet":
            import pyarrow.parquet as pq
            return list(dict.fromkeys(str(c).strip() for c in pq.read_schema(p).names if str(c).strip()))
        if ext in (".conll", ".conllu"):
            with open(p, "r", encoding="utf-8", errors="replace") as fh:
                for _, line in zip(range(50), fh):
                    if line.startswith("# global.columns ="):
                        return list(dict.fromkeys(c.lower() for c in line.split("=", 1)[1].strip().split() if c))
            return ["tokens", "text", "upos", "xpos", "feats", "head", "deprel", "ner", "labels"]
        from matformer.dataclasses.data_dataclasses import LazyDataModuleConfig
        fmt = cls.EXT_FORMATS.get(ext, "jsonl")
        ds = cls(LazyDataModuleConfig(data_root=p, file_format=fmt, tokenize=False, precompute_len=False))
        cols: Dict[str, None] = {}
        limit = max(int(sample_n or 25), 1)
        try:
            for idx, row in enumerate(ds._raw_iterator(start=0)):
                if isinstance(row, dict):
                    for k in row:
                        sk = str(k).strip()
                        if sk:
                            cols[sk] = None
                if idx + 1 >= limit:
                    break
        except json.JSONDecodeError:
            pass
        return list(cols)

    def compute_length(self) -> int:
        label_len = self._resolved_label_length()
        if label_len is not None:
            return label_len

        fmt = self.data_config.file_format
        if fmt == "hf":
            start = self._partition_start()
            end = self._partition_end()
            window = self._hf_load_split(streaming=False, start=start, end=end)
            offset = 0 if "[" in self.data_config.split else start
            self._total_end = offset + len(window)
            return self._count_below(self._total_end) - self._count_below(offset)
        if fmt == "mdat":
            from matformer.data.mdat.mdat import mdat_reader
            with mdat_reader(
                self.data_config.data_root,
                dataset=getattr(self.data_config, "mdat_dataset", None),
                keys_only=True,
            ) as reader:
                total = len(reader)
        else:
            with open(self.data_config.data_root, "r", encoding="utf-8", newline="" if fmt in ("csv", "tsv") else None) as f:
                if fmt in ("csv", "tsv"):
                    total = sum(1 for _ in csv.DictReader(f, delimiter="\t" if fmt == "tsv" else ","))
                elif fmt == "json":
                    total = len(self._load_json_rows(f))
                elif fmt in ("conll", "conllu"):
                    total = sum(1 for _ in self._conll_raw_iterator())
                else:
                    total = sum(1 for line in f if line.strip())

        start = min(self._partition_start(), total)
        end = self._partition_end()
        end = total if end is None else min(end, total)
        end = max(end, start)
        self._total_end = end
        return self._count_below(end) - self._count_below(start)

    def _raw_iterator(self, start: int = 0) -> Iterator[Dict[str, Any]]:
        fmt = self.data_config.file_format
        if fmt == "hf":
            yield from self._hf_raw_iterator(start=start)
        elif fmt in ("jsonl", "json", "csv", "tsv"):
            yield from self._file_raw_iterator(start=start)
        elif fmt in ("conll", "conllu"):
            yield from self._conll_raw_iterator(start=start)
        elif fmt == "mdat":
            yield from self._mdat_raw_iterator(start=start)
        else:
            raise ValueError(
                f"Unsupported file_format '{fmt}'. Choose one of: 'hf', 'jsonl', 'json', 'csv', 'tsv', 'conll', 'conllu', 'mdat'."
            )

    @staticmethod
    def _hf_select(ds, start: int, end: Optional[int]):
        total = len(ds)
        start = min(max(start, 0), total)
        end = total if end is None else min(max(end, start), total)
        return ds.select(range(start, end))

    def _hf_load_split(self, streaming: bool, start: int = 0, end: Optional[int] = None):
        from datasets import load_dataset
        split = self.data_config.split
        kwargs = {}
        if self.data_config.hf_config:
            kwargs["name"] = self.data_config.hf_config
        if "[" in split:
            ds = load_dataset(self.data_config.data_root, split=split, streaming=streaming, **kwargs)
            if start > 0:
                ds = ds.skip(start) if streaming else self._hf_select(ds, start, None)
            return ds
        if not streaming:
            return self._hf_select(load_dataset(self.data_config.data_root, split=split, **kwargs), start, end)
        try:
            ds = load_dataset(self.data_config.data_root, split=split, streaming=True, **kwargs)
        except Exception:
            warn(f"Dataset '{self.data_config.data_root}' does not support streaming; "
                 f"loading it fully and selecting rows [{start}:{end}] with Dataset.select().")
            return self._hf_select(load_dataset(self.data_config.data_root, split=split, **kwargs), start, end)
        if start:
            ds = ds.skip(start)
        if end is not None:
            ds = ds.take(max(end - start, 0))
        return ds

    def _hf_raw_iterator(self, start: int = 0) -> Iterator[Dict[str, Any]]:
        ds = self._hf_load_split(streaming=True, start=start, end=self._partition_end())
        yield from ds

    def _mdat_raw_iterator(self, start: int = 0) -> Iterator[Dict[str, Any]]:
        from matformer.data.mdat.mdat import mdat_reader
        with mdat_reader(
            self.data_config.data_root,
            dataset=getattr(self.data_config, "mdat_dataset", None),
            data_column=self.data_config.text_column,
            include_key=False,
            transform_fn=getattr(self.data_config, "transform_fn", None),
        ) as reader:
            for key, row in enumerate(reader):
                if key < start:
                    continue
                row["_mdat_key"] = key
                yield row

    def _file_raw_iterator(self, start: int = 0) -> Iterator[Dict[str, Any]]:
        fmt = self.data_config.file_format
        if fmt == "json":
            with open(self.data_config.data_root, "r", encoding="utf-8") as f:
                for idx, item in enumerate(self._load_json_rows(f)):
                    if idx >= start:
                        yield item if isinstance(item, dict) else {"value": item}
            return
        with open(self.data_config.data_root, "r", encoding="utf-8", newline="" if fmt in ("csv", "tsv") else None) as f:
            if fmt in ("csv", "tsv"):
                for idx, row in enumerate(csv.DictReader(f, delimiter="\t" if fmt == "tsv" else ",")):
                    if idx >= start:
                        yield dict(row)
            else:
                idx = 0
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if idx >= start:
                        yield json.loads(line)
                    idx += 1

    def _conll_raw_iterator(self, start: int = 0) -> Iterator[Dict[str, Any]]:
        is_conllu = self.data_config.file_format == "conllu"
        tokens: List[str] = []
        labels: List[str] = []
        idx = 0
        with open(self.data_config.data_root, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    if tokens:
                        if idx >= start:
                            yield {self.data_config.text_column: tokens, self.data_config.label_column: labels}
                        tokens, labels = [], []
                        idx += 1
                    continue
                parts = line.split("\t")
                if "-" in parts[0]:
                    continue
                tokens.append(parts[1])
                labels.append(parts[3] if is_conllu else parts[4])
        if tokens and idx >= start:
            yield {self.data_config.text_column: tokens, self.data_config.label_column: labels}
