"""CPU unit tests for LazyDataset, classification data, metadata flow, MDAT, RunDB, and loggers."""
import json
import os
import warnings
from pathlib import Path

import pytest
import torch

from matformer.data.lazy_dataset import LazyIterableDataset
from matformer.data.matformer_data_module import LazyDataModule, MatformerDataModule
from matformer.data.mdat import MDat, mdat_reader, mdat_writer
from matformer.interface.commands.mdat import MDatCommands
from matformer.data.mdat.container import MDatContainer
from matformer.data.mdat.splitters import (
    BatchedSentenceSplitter,
    split_and_tokenize_by_nltk_sentences,
)
from matformer.dataclasses.data_dataclasses import DataConfig, LazyDataModuleConfig, MDATDataModuleConfig
from matformer.dataclasses.tensors_dataclasses import PaddedTensor, UnpaddedTensor
from matformer.matformer_configs import MatformerConfigs
from matformer.matformer_registry import registry
from matformer.matformer_tokenizers import MatformerTokenizer
from matformer.tasks.task import MatformerTask, TaskConfig
from matformer.logging import (
    JsonlLogger, MatformerLogger, MdatLogger, MemoryLogger, SQLiteLogger, pop_summaries,
)
from matformer.generation.chat_template import ChatTemplate
from matformer.logging.run_db import RunDB, database_path, run_label


class _CharBackend:
    name_or_path = "stub-char"
    bos_token, eos_token, pad_token, mask_token = "<bos>", "<eos>", "<pad>", "<mask>"
    bos_token_id, eos_token_id, pad_token_id, mask_token_id = 1, 2, 0, 3
    vocab_size = 65536
    _SPECIALS = {"<bos>": 1, "<eos>": 2, "<pad>": 0, "<mask>": 3}

    def convert_tokens_to_ids(self, token):
        return self._SPECIALS.get(token)

    def __call__(self, texts, add_special_tokens=False, **kwargs):
        seqs = [[ord(c) for c in t] for t in texts]
        return {"input_ids": seqs, "attention_mask": [[1] * len(s) for s in seqs]}

    def decode(self, ids):
        return "".join(chr(i) for i in ids if i > 3)

    def batch_decode(self, batch):
        return [self.decode(ids) for ids in batch]


def _char_tokenizer() -> MatformerTokenizer:
    return MatformerTokenizer(tokenizer=_CharBackend())


# ── 1. Metadata flow & LazyDataset classification ───────────────────────────────────────────────

def test_metadata_columns_filtering_and_collate_flow(tmp_path):
    plain = DataConfig()
    assert plain.keep_metadata is False and plain.metadata_columns is None

    filtered = DataConfig(metadata_columns=["harmful"])
    assert filtered.keep_metadata is True
    assert filtered.filter_metadata({"harmful": 1, "text": "giant" * 50}) == {"harmful": 1}
    mdat_meta = {"submdat_name": "s1", "key": 7, "meta": {"harmful": 1, "source": "web"}}
    assert filtered.filter_metadata(mdat_meta) == {"harmful": 1}

    jsonl = tmp_path / "rows.jsonl"
    rows = [
        {"text": "hello " + ("x" * 60), "harmful": 1, "category": "a", "unused": "big"},
        {"text": "world " + ("y" * 60), "harmful": 0, "category": "b", "unused": "big2"},
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    tok = _char_tokenizer()
    cfg = LazyDataModuleConfig(
        data_root=str(jsonl), file_format="jsonl", max_seq_len=16,
        metadata_columns=["harmful", "category"], add_bos=False, add_eos=False,
    )
    items = list(LazyIterableDataset(config=cfg, tokenizer=tok))
    assert items[0]["metadata"] == {"harmful": 1, "category": "a"}

    dm = MatformerDataModule(cfg, num_devices=1)
    batch = dm.collate_fn(items)
    assert isinstance(batch, UnpaddedTensor)
    assert torch.equal(batch.meta_tensor("harmful"), torch.tensor([1, 0]))
    assert batch.meta("category") == ["a", "b"]

    cfg.varlen_strategy = "padding"
    cfg.tokenizer = tok.config
    padded = dm.collate_fn(items)
    assert isinstance(padded, PaddedTensor)
    assert torch.equal(padded.meta_tensor("harmful"), torch.tensor([1, 0]))

    # Non-dict & nested MDAT items
    m_cfg = MDATDataModuleConfig(max_seq_len=8, metadata_columns=["harmful"])
    m_cfg.varlen_strategy = "unpadding"
    m_dm = MatformerDataModule(m_cfg, num_devices=1)
    raw = m_dm.collate_fn([[10, 11, 12], [13, 14]])
    assert raw.attributes["metadata"] == [None, None] and raw.meta("harmful", default=-1) == [-1, -1]
    mixed = m_dm.collate_fn([
        {"object": [10, 11], "metadata": {"submdat_name": "ds", "meta": {"harmful": 1, "giant": "z" * 100}}},
        [12, 13],
    ])
    assert mixed.attributes["metadata"] == [{"harmful": 1}, None]


def test_lazy_classification_label_inference_validation_regression_and_resume(tmp_path, capsys):
    csv_path = tmp_path / "cls.csv"
    lines = ["text,ironic,category"]
    cats = ["ANALOGY", "HYPERBOLE", "OTHER", "ANALOGY", "HYPERBOLE", "OTHER"]
    for i in range(12):
        cat = cats[i % len(cats)] if i % 2 == 0 else "null"
        lines.append(f"sample sentence {i},{i % 2},{cat}")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tok = _char_tokenizer()

    def build_dm(**kw):
        cfg = LazyDataModuleConfig(
            data_root=str(csv_path), file_format="csv", text_column="text",
            tokenize=True, task="sentence-level", max_seq_len=32, batch_size=2,
            num_workers=0, varlen_strategy=kw.pop("varlen_strategy", "unpadding"),
            add_bos=False, add_eos=False, **kw,
        )
        cfg.model = None
        cfg.tokenizer = tok.config
        dm = LazyDataModule(cfg, tokenizer=tok)
        dm.setup()
        return dm

    # Explicit binary mapping without full scan
    dm_bin = build_dm(label_column="ironic", label2id={0: 0, 1: 1})
    batch = next(iter(dm_bin.train_dataloader()))
    assert batch.attributes["labels"].dtype == torch.long and batch.attributes["labels"].shape == (2,)
    assert "FULL SCAN" not in capsys.readouterr().out

    # Inferred multiclass mapping skips null rows + computes class weights
    dm_cat = build_dm(label_column="category", label2id=None, precompute_len=True)
    l2i, i2l = dm_cat.get_label_maps()
    assert set(l2i) == {"ANALOGY", "HYPERBOLE", "OTHER"} and len(dm_cat) == 6
    assert sum(dm_cat.get_label_distribution().values()) == 6
    assert len(dm_cat.get_class_weights()) == 3

    # Validation error on incomplete label2id when scanning
    with pytest.raises(ValueError, match="not defined in label2id"):
        build_dm(label_column="category", label2id={"ANALOGY": 0}, scan_labels=True)

    # Lazy unknown label raises KeyError during iteration
    dm_bad = build_dm(label_column="category", label2id={"NOPE": 0}, precompute_len=False, scan_labels=False)
    with pytest.raises(KeyError):
        list(dm_bad.train_dataloader())

    # Padded alignment & resume state_dict
    dm_pad = build_dm(label_column="ironic", label2id={0: 0, 1: 1}, varlen_strategy="padding")
    it = iter(dm_pad.train_dataloader())
    b0 = next(it)
    assert isinstance(b0, PaddedTensor) and b0.attributes["labels"].shape == (2,)
    assert (~b0.padding_mask).any(dim=1).all()
    state = dm_pad.state_dict()
    assert state["per_rank"][0]["global_idx"] > 0
    dm_pad.load_state_dict(state)

    # Multi-rank lengths sum to usable rows
    ds_cfg = LazyDataModuleConfig(
        data_root=str(csv_path), file_format="csv", text_column="text",
        label_column="category", tokenize=False, task="sentence-level", precompute_len=True,
    )
    ds_cfg.model = None
    assert sum(LazyIterableDataset(config=ds_cfg, rank=r, world_size=3).compute_length() for r in range(3)) == 6

    # Regression stays float32 and skips nulls
    reg_csv = tmp_path / "reg.csv"
    reg_csv.write_text("text,score\nfirst,0.25\nsecond,0.75\nthird,null\n", encoding="utf-8")
    reg_cfg = LazyDataModuleConfig(
        data_root=str(reg_csv), file_format="csv", label_column="score",
        task="regression", max_seq_len=16, batch_size=4, num_workers=0, add_bos=False, add_eos=False,
    )
    reg_cfg.model = None
    dm_reg = LazyDataModule(reg_cfg, tokenizer=tok)
    dm_reg.setup()
    assert len(dm_reg) == 2
    rb = next(iter(dm_reg.train_dataloader()))
    assert rb.attributes["labels"].dtype == torch.float32
    assert rb.attributes["labels"].tolist() == pytest.approx([0.25, 0.75])


def test_lazy_prompt_prefix_truncation_warning_and_pretokenize(tmp_path, monkeypatch):
    tok = _char_tokenizer()
    jsonl = tmp_path / "prompts.jsonl"
    jsonl.write_text(json.dumps({"text": "world"}) + "\n", encoding="utf-8")

    # prompt_prefix without and with chat template
    cfg = LazyDataModuleConfig(data_root=str(jsonl), file_format="jsonl", prompt_prefix="hello ", add_bos=False, add_eos=False)
    assert tok.decode(list(LazyIterableDataset(config=cfg, tokenizer=tok))[0]["object"]) == "hello world"

    tok.chat_template = ChatTemplate("{% for m in messages %}<{{ m['role'] }}>{{ m['content'] }}</{{ m['role'] }}>{% endfor %}")
    cfg_chat = LazyDataModuleConfig(data_root=str(jsonl), file_format="jsonl", prompt_prefix="hello ", use_chat_template=True)
    assert tok.decode(list(LazyIterableDataset(config=cfg_chat, tokenizer=tok))[0]["object"]) == "<user>hello world</user>"

    # Truncation warning fires once and counts truncated rows
    long_jsonl = tmp_path / "long.jsonl"
    long_jsonl.write_text("\n".join(json.dumps({"text": t}) for t in ("short", "0123456789ABCDEF", "ABCDEFGHIJKLMNOP")) + "\n")
    ds = LazyIterableDataset(
        config=LazyDataModuleConfig(data_root=str(long_jsonl), file_format="jsonl", max_seq_len=8, add_bos=False, add_eos=False),
        tokenizer=tok,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        items = list(ds)
    assert len([w for w in caught if "truncated" in str(w.message)]) == 1
    assert ds._truncated_count == 2 and [len(it["object"]) for it in items] == [5, 8, 8]

    # Pretokenize JSONL & MDAT (unpacked + packed) + MDatCommands.pretokenize_lazy
    src = tmp_path / "src.jsonl"
    src.write_text("\n".join(json.dumps({"text": f"hello_{i}", "score": i}) for i in range(4)) + "\n")
    dm = LazyDataModule(LazyDataModuleConfig(data_root=str(src), file_format="jsonl", add_bos=False, add_eos=False), tokenizer=tok)

    out_jsonl = str(tmp_path / "pretok.jsonl")
    summ = dm.pretokenize(out_jsonl, partition_start=1, limit=2, keep_text=False)
    assert summ["records"] == 2
    recs = [json.loads(l) for l in open(out_jsonl)]
    assert [r["score"] for r in recs] == [1, 2] and all("text" not in r for r in recs)

    out_packed = str(tmp_path / "packed.jsonl")
    summ_p = dm.pretokenize(out_packed, pack_seq_len=10, pack_separator_id=2, drop_last=True)
    assert summ_p["records"] == 3 and summ_p["min_tokens"] == 10

    out_mdat = str(tmp_path / "pretok.mdat")
    dm.pretokenize(out_mdat, output_format="mdat", limit=3, keep_text=False)
    with mdat_reader(out_mdat) as reader:
        mrecs = list(reader)
    assert [r["score"] for r in mrecs] == [0, 1, 2]
    assert [it["object"] for it in LazyIterableDataset(config=LazyDataModuleConfig(data_root=out_mdat, file_format="mdat", tokenize=False))] == [r["input_ids"] for r in mrecs]

    orig_create = registry.create
    monkeypatch.setattr(registry, "create", lambda c, v, *a, **k: _char_tokenizer() if c == "tokenizer" else orig_create(c, v, *a, **k))
    msg = MDatCommands().pretokenize_lazy(str(src), str(tmp_path / "cmd_out.jsonl"), tokenizer="stub", prompt_prefix="> ")
    assert "Pretokenized 4 records" in msg


# ── 2. MDAT Splitter, Writer/Reader & Linked Container ──────────────────────────────────────────

def test_mdat_splitter_consolidation_and_edge_cases():
    variants = set(registry.registry["mdat_splitter"].variants.keys())
    assert {"split_and_tokenize_by_nltk_sentences", "BatchedSentenceSplitter"} <= variants
    assert "SmallSplitter" not in variants and "split_and_tokenize_by_nltk_sentences_aligned" not in variants
    assert BatchedSentenceSplitter is split_and_tokenize_by_nltk_sentences

    tok = _char_tokenizer()
    sp = split_and_tokenize_by_nltk_sentences(language="english", chunk_size=20, tokenizer=tok)
    cases = [
        "", "   \n\t  ", "First sentence. Second without period",
        "Trailing spaces.   \n", "Dr. Smith met Prof. Jones. They talked.",
        " ".join(f"word{i}" for i in range(30)), b"Bytes input. Works too!  ",
    ]
    out_batch = sp.batched(cases)
    for raw, out in zip(cases, out_batch):
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        assert out["tokens"] == [ord(c) for c in text]
        cur = 0
        for s, e in out["chunks"]:
            assert s == cur and 0 < e - s <= 20
            cur = e
        assert cur == len(out["tokens"])
    assert sp.batched([]) == []
    with pytest.raises(TypeError):
        sp(12345)


def test_mdat_writer_reader_and_container_linked_workflow(tmp_path, monkeypatch):
    # Basic writer/reader CRUD + keys_only + MdatLogger
    path = str(tmp_path / "corpus.mdat")
    with mdat_writer(path, data_column="text") as w:
        for i in range(5):
            assert w.write({"text": str(i), "idx": i}) == i
    with mdat_writer(path) as w:
        assert w.edit({0: {"text": "zero", "idx": 0}}) == 1
        assert w.delete([1, 3]) == 2
    with mdat_reader(path) as r:
        assert len(r) == 3 and [x["text"] for x in r] == ["zero", "2", "4"]

    ko_path = str(tmp_path / "ann.mdat")
    logger = MdatLogger(ko_path, keys_only=True)
    logger.log_records("annotate", [{"id": 1, "label": "A", "attributes": {"metadata": {"_mdat_key": 0}}}])
    logger.log_summary("annotate", {"rows": 1})
    logger.close()
    assert os.path.exists(ko_path + ".summary.jsonl")
    with mdat_reader(ko_path, keys_only=True) as r:
        assert list(r) == [{"key": 0, "label": "A"}]

    # Standalone + Container link + pretokenize + recurrence iter + append/sync/repair
    orig_create = registry.create
    monkeypatch.setattr(registry, "create", lambda c, v, *a, **k: _char_tokenizer() if c == "tokenizer" else orig_create(c, v, *a, **k))

    raw1 = tmp_path / "part1.jsonl"
    raw1.write_text("\n".join(json.dumps({"text": f"Sentence one {i}. Sentence two {i}.", "g": i % 2}) for i in range(6)) + "\n")
    ds_dir = str(tmp_path / "standalone_ds")
    sbm = MDat.create_standalone(ds_dir)
    assert sbm.ingest("jsonl", str(raw1), data_key="text", progress_bar=False)["document_number"] == 6

    strat = {
        "strategy_name": "char32", "tokenizer_type": "huggingface", "tokenizer_name": "stub-char",
        "bos_token_id": 1, "eos_token_id": 2, "mask_token_id": 3, "pad_token_id": 0, "vocab_size": 65536,
        "splitter_class": "split_and_tokenize_by_nltk_sentences", "splitter_init": {"language": "english"},
        "modality": "text", "chunk_size": 32, "wants_from_db": ["data"], "wants_raw": True,
        "returns": ["tokens", "chunks"], "supports_batch": True, "required_databases": ["tokens", "chunks"],
    }
    sbm.container.register_strategy("char32", strat)
    assert sbm.pretokenize("char32", parallel=False, progress_bar=False)["processed_docs"] == 6
    sbm.container.close()

    cont_dir = str(tmp_path / "container")
    cont = MDatContainer.create_new(cont_dir)
    cont.link_dataset(ds_dir, alias="corpus")
    assert cont.db.get_strategy_row("char32")["pad_token_id"] == 0
    cont.shuffle("default")
    cont.set_view("default")
    cont.set_strategy("char32", max_seq_len=32)
    cont.batch_size = 2
    cont.set_iteration_modality("chunked_for_recurrence", with_meta=True)
    it = iter(cont)
    rec_items = [next(it) for _ in range(3)]
    cont.stop_prefetch()
    assert all("metadata" in x and "meta" in x["metadata"] for x in rec_items)

    raw2 = tmp_path / "part2.jsonl"
    raw2.write_text("\n".join(json.dumps({"text": f"Appended doc {i} with enough bytes."}) for i in range(3)) + "\n")
    sbm_rw = MDat.open_standalone(ds_dir, readonly=False)
    sbm_rw.append("jsonl", str(raw2), data_key="text", progress_bar=False)
    assert sbm_rw.desynced_strategies() == [("char32", 6, 9)]
    sbm_rw.container.close()

    assert "corpus" in cont.check_linked_datasets(verbose=False)
    cont.sync_strategy("char32", parallel=False)
    assert "default" in cont.repair()
    assert cont.check_linked_datasets(verbose=False) == {}
    cont.close()

    cmds = MDatCommands()
    assert "Opened container" in cmds.open(cont_dir, readonly=True)
    tbl = cmds.ls_datasets()
    assert dict(zip(tbl.columns, tbl.rows[0]))["docs"] == 9
    cmds.close()

    # Bad metadata keeps data/meta counts in sync
    sbm_bad = MDat.create_standalone(str(tmp_path / "sync_ds"))
    written, _, _, errs, _ = sbm_bad._write_documents(
        iter([{"text": "Valid doc one with bytes."}, {"text": "Bad meta doc.", "bad": object()}, {"text": "Valid doc two with bytes."}]),
        data_key="text", logger_fn=sbm_bad._ingest_logger(None), start_key=0,
    )
    assert written == 2 and errs["hasDataError"] == 1
    assert len(sbm_bad.storage_db["data"]) == len(sbm_bad.storage_db["meta"]) == 2
    sbm_bad.container.close()


# ── 3. RunDB & Unified Logger ───────────────────────────────────────────────────────────────────

class _FakeBatch:
    attributes = {}
    padding_mask = None
    def __len__(self): return 2
    def pad(self): return self
    def detach(self): return self


def test_run_db_and_unified_loggers(tmp_path):
    cfg = MatformerConfigs.create_configs(stdin={"training": {
        "save_dir": str(tmp_path), "run_name": "run_a", "checkpoint_name": "checkpoint",
        "project_name": "project_a", "logger": "sqlite", "log_db": str(tmp_path / "runs.db"),
    }})
    backend = SQLiteLogger(configs=cfg)
    backend.log({"train/loss": 0.5, "note": "ignored"}, step=0)
    logger = MatformerLogger(backend)

    task = object.__new__(MatformerTask)
    task.config = TaskConfig(name="test", save_batch=True, flatten_dict=True)
    task.logger, task.save_results, task.single_item_id = logger, True, 0
    task.sweep, task.is_training = None, True
    task.training_metadata = {"project_name": "project_a", "run_name": "run_a"}
    task.compute = lambda: {"accuracy": 1.0}
    task._position = lambda: (3, 1)

    task._start_execution()
    task.save_batch(_FakeBatch(), {"prediction": ["x", "y"]})
    task.compute_summary()
    task._end_execution()
    logger.close()

    with RunDB(database_path(cfg.training)) as store:
        row = store.resolve("run_a")
        assert run_label(row) == "project_a/run_a" and row["status"] == "finished"
        metrics = store.metrics(row["id"])
        assert metrics["train/loss"] == [[0, 0.5]] and metrics["test/accuracy"] == [[3, 1.0]]
        assert "note" not in metrics
        execs = store.task_runs(row["id"])
        assert len(execs) == 1 and store.task_summary(execs[0]["id"])["accuracy"] == 1.0
        assert [r["data"]["prediction"] for r in store.records(row["id"], task_run=execs[0]["id"])] == ["x", "y"]

    out_file = tmp_path / "preds.jsonl"
    mem = MemoryLogger(key="exp1")
    fan = MatformerLogger(JsonlLogger(path=out_file), mem)
    task.logger, task.execution, task.is_training, task.single_item_id = fan, None, False, 0
    task._position = lambda: (None, None)
    with fan:
        task.save_batch(_FakeBatch(), {"prediction": ["pos", "neg"]})
        task.compute_summary()
    assert [json.loads(l)["prediction"] for l in out_file.read_text().splitlines()] == ["pos", "neg"]
    assert pop_summaries("exp1") == [{"accuracy": 1.0}]
    assert [r["prediction"] for r in mem.records] == ["pos", "neg"]
