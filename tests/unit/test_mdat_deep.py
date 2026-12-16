"""Comprehensive CPU unit tests for MDAT audit, state_dict/world-size resume,
labels/metadata flow, multimodal ColumnSpec & continuous chunking, and commands."""
from collections import Counter
import json
import os
import shutil

import numpy as np
import pytest
import torch

from matformer.data.lazy_dataset import LabelResolver, LazyIterableDataset
from matformer.data.matformer_data_module import LazyDataModule, MDATDataModule, MatformerDataModule
from matformer.data.mdat import ColumnSpec, MDat, MDatContainer, mdat_reader, mdat_writer
from matformer.interface.commands.mdat import MDatCommands
from matformer.data.mdat.lmdb_store import LMDBDataset
from matformer.data.mdat.mdat_common import (
    DatasetAlreadyExists,
    DatasetMissesStrategy,
    DatasetNotFound,
    SubMdatAlreadyExists,
    SubMdatMissesStrategy,
    SubmDatNotFound,
    TooManyDatasets,
    TooManySubmDats,
)
from matformer.data.mdat.splitters import ContinuousTensorSplitter, chunk_continuous_tensors
from matformer.dataclasses.data_dataclasses import DataConfig, LazyDataModuleConfig, MDATDataModuleConfig
from matformer.dataclasses.tensors_dataclasses import PaddedTensor, UnpaddedTensor
from matformer.matformer_registry import registry
from matformer.matformer_tokenizers import MatformerTokenizer
from matformer.utils import env_variables as env
from matformer.utils.presentations.table import Table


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


def _char_strategy(name="char16", chunk_size=16):
    return {
        "strategy_name": name,
        "tokenizer_type": "huggingface",
        "tokenizer_name": "stub-char",
        "bos_token_id": 1,
        "eos_token_id": 2,
        "mask_token_id": 3,
        "pad_token_id": 0,
        "vocab_size": 65536,
        "splitter_class": "split_and_tokenize_by_nltk_sentences",
        "splitter_init": {"language": "english"},
        "modality": "text",
        "chunk_size": chunk_size,
        "wants_from_db": ["data"],
        "wants_raw": True,
        "returns": ["tokens", "chunks"],
        "supports_batch": True,
        "required_databases": ["tokens", "chunks"],
    }


def _patch_char_tokenizer(monkeypatch):
    orig_create = registry.create
    monkeypatch.setattr(
        registry,
        "create",
        lambda c, v, *a, **k: _char_tokenizer() if c == "tokenizer" else orig_create(c, v, *a, **k),
    )


def _build_multi_chunk_dataset(tmp_path, monkeypatch, n_docs=10, chunk_size=16, name="corpus"):
    """Build a shuffled, pretokenized standalone MDat where each doc spans 2..5 chunks."""
    _patch_char_tokenizer(monkeypatch)
    jsonl = tmp_path / f"{name}.jsonl"
    rows = []
    for i in range(n_docs):
        n_sents = 2 + (i % 4)
        text = " ".join(f"Doc{i:02d}S{s}abcdefgh." for s in range(n_sents))
        rows.append({"text": text, "doc_id": i, "harmful": i % 2, "topic": f"t{i % 3}"})
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    ds_dir = str(tmp_path / name)
    ds = MDat.from_file(
        ds_dir,
        str(jsonl),
        dataset_type="jsonl",
        strategy_name="char16",
        strategy_dict=_char_strategy("char16", chunk_size=chunk_size),
        shuffle=True,
        parallel=False,
        progress_bar=False,
    )
    ds.container.set_view("default")
    ds.container.set_strategy("char16", max_seq_len=chunk_size)
    ds.container.precompute_chunks_distributed(num_workers=12)
    ds.container.close()
    return ds_dir


# ── 1. Canonical Naming, Aliases & Env Variables ────────────────────────────────────────────────

def test_canonical_naming_aliases_and_env_constants(tmp_path, monkeypatch):
    assert DatasetNotFound is SubmDatNotFound
    assert DatasetMissesStrategy is SubMdatMissesStrategy
    assert DatasetAlreadyExists is SubMdatAlreadyExists
    assert TooManyDatasets is TooManySubmDats
    assert env.MDAT_PRETOK_MAP_SIZE == (1 << 41)
    assert env.MDAT_LMDB_BATCH_SIZE == 50000
    assert env.MDAT_MAX_PRECOMPUTED_MULTIPLIER == 100
    assert env.MDAT_MIN_DOC_BYTES == 10
    assert env.MDAT_PREFETCH_BUFFER == 32768
    assert env.MDAT_DIST_PRECOMPUTE_WORKERS == 840

    ds_dir = _build_multi_chunk_dataset(tmp_path, monkeypatch, n_docs=4, name="canon_ds")
    cont = MDatContainer.load_dataset(ds_dir, readonly=True)
    assert cont.list_datasets() == ["canon_ds"]
    assert cont.list_submdat() == ["canon_ds"]
    ds = cont.get_dataset("canon_ds")
    assert ds is cont.get_submdat("canon_ds")
    assert ds.name == "canon_ds" and ds.submdat_name == "canon_ds"
    assert ds.dataset_path == ds.submdat_path
    assert ds.dataset_id == ds.submdat_id
    cont.close()


# ── 2. Single-Chunk Mid-Document State Dict Resume & Multi-Epoch Reset ──────────────────────────

@pytest.mark.parametrize("chunk_multiplier", [1, 2])
@pytest.mark.parametrize("with_prefetch", [False, True])
def test_single_chunk_mid_document_state_dict_resume(tmp_path, monkeypatch, chunk_multiplier, with_prefetch):
    ds_dir = _build_multi_chunk_dataset(tmp_path, monkeypatch, n_docs=8, chunk_size=16, name=f"s_{chunk_multiplier}_{with_prefetch}")
    max_seq_len = 16 * chunk_multiplier

    def open_cont():
        c = MDatContainer.load_dataset(ds_dir, readonly=True, prefetch_buffer=64 if with_prefetch else 0)
        c.set_view("default")
        c.set_strategy("char16", max_seq_len=max_seq_len)
        c.set_iteration_modality("chunked_tokens")
        return c

    # Reference uninterrupted epoch
    ref = open_cont()
    full_chunks = [tuple(x["object"]) for x in ref.__iter__(with_prefetch=with_prefetch)]
    ref.close()
    assert len(full_chunks) >= 10

    # Save at multiple mid-document cut points and verify exact token-for-token continuation
    for cut in (1, 2, 5, len(full_chunks) - 1):
        c1 = open_cont()
        it1 = c1.__iter__(with_prefetch=with_prefetch)
        pre = [tuple(next(it1)["object"]) for _ in range(cut)]
        state = json.loads(json.dumps(c1.get_state_dict()))  # must be JSON-serializable
        c1.close()

        c2 = open_cont()
        c2.restore_state_dict(state)
        post = [tuple(x["object"]) for x in c2.__iter__(with_prefetch=with_prefetch)]
        assert pre + post == full_chunks, f"Mismatch at cut={cut} mult={chunk_multiplier} prefetch={with_prefetch}"

        # Epoch 2 after resume MUST restart cleanly from index 0
        epoch2 = [tuple(x["object"]) for x in c2.__iter__(with_prefetch=with_prefetch)]
        assert epoch2 == full_chunks
        c2.close()


def test_recurrence_state_dict_json_serializable_and_exact(tmp_path, monkeypatch):
    ds_dir = _build_multi_chunk_dataset(tmp_path, monkeypatch, n_docs=6, chunk_size=16, name="rec_ds")

    def open_rec(batch_size=2):
        c = MDatContainer.load_dataset(ds_dir, readonly=True, batch_size=batch_size, prefetch_buffer=0)
        c.set_view("default")
        c.set_strategy("char16", max_seq_len=16)
        c.set_iteration_modality("chunked_for_recurrence")
        return c

    ref = open_rec(batch_size=2)
    full = [(tuple(x["object"]), x["is_same_document"]) for x in ref.__iter__(with_prefetch=False)]
    ref.close()

    c1 = open_rec(batch_size=2)
    it1 = c1.__iter__(with_prefetch=False)
    pre = []
    for _ in range(5):
        item = next(it1)
        pre.append((tuple(item["object"]), item["is_same_document"]))
    state = json.loads(json.dumps(c1.get_state_dict()))
    assert "_recurrent_doc_indices" in state and len(state["_recurrent_doc_indices"]) == 2
    c1.close()

    c2 = open_rec(batch_size=2)
    c2.restore_state_dict(state)
    post = [(tuple(x["object"]), x["is_same_document"]) for x in c2.__iter__(with_prefetch=False)]
    assert pre + post == full

    # Clean next epoch reset
    epoch2 = [(tuple(x["object"]), x["is_same_document"]) for x in c2.__iter__(with_prefetch=False)]
    assert epoch2 == full
    c2.close()


# ── 3. Lossless World-Size Change Resume (1->2, 2->4, 4->2, 4->1, 3->2, chained) ────────────────

@pytest.mark.parametrize("w_old,w_new,steps_per_old_rank", [
    (1, 2, [5]),
    (2, 4, [3, 5]),
    (4, 2, [2, 4, 1, 3]),
    (4, 1, [3, 1, 4, 2]),
    (3, 2, [4, 2, 5]),
])
def test_world_size_change_resume_zero_loss_zero_duplication(tmp_path, monkeypatch, w_old, w_new, steps_per_old_rank):
    ds_dir = _build_multi_chunk_dataset(tmp_path, monkeypatch, n_docs=14, chunk_size=16, name=f"ws_{w_old}_{w_new}")

    def make_rank(world_size, rank):
        c = MDatContainer.load_dataset(ds_dir, readonly=True, prefetch_buffer=0)
        c.dist = world_size > 1
        c.world_size = world_size
        c.rank_size = rank
        c.set_view("default")
        c.set_strategy("char16", max_seq_len=16)
        c.set_iteration_modality("chunked_tokens")
        return c

    # Reference single-rank full epoch
    ref = make_rank(1, 0)
    full_counter = Counter(tuple(x["object"]) for x in ref.__iter__(with_prefetch=False))
    ref.close()
    assert sum(full_counter.values()) >= 30

    # Phase 1: run W_old ranks to uneven mid-document points
    pre_chunks = []
    per_rank_states = []
    for r in range(w_old):
        c = make_rank(w_old, r)
        it = c.__iter__(with_prefetch=False)
        for _ in range(steps_per_old_rank[r]):
            item = next(it)
            if not item.get("worker_has_finished"):
                pre_chunks.append(tuple(item["object"]))
        per_rank_states.append(json.loads(json.dumps(c.get_state_dict())))
        c.close()

    ckpt_state = {"per_rank": per_rank_states}

    # Phase 2: restore onto W_new ranks and drain to end of epoch
    post_chunks = []
    step_counts = []
    for r in range(w_new):
        c = make_rank(w_new, r)
        c.restore_state_dict(ckpt_state)
        count = 0
        for item in c.__iter__(with_prefetch=False):
            count += 1
            if not item.get("worker_has_finished"):
                post_chunks.append(tuple(item["object"]))
        step_counts.append(count)
        c.close()

    # All new ranks in distributed mode must agree on exact step count
    if w_new > 1:
        assert len(set(step_counts)) == 1, f"Ranks disagreed on step counts: {step_counts}"

    combined = Counter(pre_chunks + post_chunks)
    assert combined == full_counter, (
        f"World size {w_old}->{w_new}: missing={full_counter - combined}, extra={combined - full_counter}"
    )


def test_chained_world_size_change_2_to_4_to_1(tmp_path, monkeypatch):
    ds_dir = _build_multi_chunk_dataset(tmp_path, monkeypatch, n_docs=12, chunk_size=16, name="ws_chain")

    def make_rank(w, r):
        c = MDatContainer.load_dataset(ds_dir, readonly=True, prefetch_buffer=0)
        c.dist = w > 1
        c.world_size = w
        c.rank_size = r
        c.set_view("default")
        c.set_strategy("char16", max_seq_len=16)
        c.set_iteration_modality("chunked_tokens")
        return c

    ref = make_rank(1, 0)
    full_counter = Counter(tuple(x["object"]) for x in ref.__iter__(with_prefetch=False))
    ref.close()

    seen = []
    # 2 ranks -> 3 steps each
    states_2 = []
    for r in range(2):
        c = make_rank(2, r)
        it = c.__iter__(with_prefetch=False)
        for _ in range(3):
            it_val = next(it)
            if not it_val.get("worker_has_finished"):
                seen.append(tuple(it_val["object"]))
        states_2.append(c.get_state_dict())
        c.close()

    # 4 ranks -> 2 steps each
    states_4 = []
    for r in range(4):
        c = make_rank(4, r)
        c.restore_state_dict({"per_rank": states_2})
        it = c.__iter__(with_prefetch=False)
        for _ in range(2):
            it_val = next(it)
            if not it_val.get("worker_has_finished"):
                seen.append(tuple(it_val["object"]))
        states_4.append(c.get_state_dict())
        c.close()

    # 1 rank -> drain to end
    c1 = make_rank(1, 0)
    c1.restore_state_dict({"per_rank": states_4})
    for it_val in c1.__iter__(with_prefetch=False):
        seen.append(tuple(it_val["object"]))
    c1.close()

    assert Counter(seen) == full_counter


# ── 4. LMDB MapFullError Auto-Growth, Parallel Pretok, Multi-Link Sync, Relink & Views ─────────

def test_lmdb_map_full_auto_growth(tmp_path):
    db_path = str(tmp_path / "tiny.dat")
    db = LMDBDataset.open(db_path, readonly=False, map_size=1 << 14, batch_size=20)
    payload = b"x" * 2048
    for i in range(120):
        db.write(payload, key=i)
    assert db.map_size > (1 << 14)
    db.close()

    db_ro = LMDBDataset.open(db_path, readonly=True)
    assert len(db_ro) == 120 and db_ro[0] == payload and db_ro[119] == payload
    db_ro.close()


def test_parallel_pretokenization_and_worker_error_propagation(tmp_path):
    # Real spawned multiprocessing pretokenization using ContinuousTensorSplitter
    specs = [ColumnSpec(name="audio_latents", kind="tensor", dtype="float32", shape=[-1, 4], modality="audio")]
    ds_dir = str(tmp_path / "mp_audio")
    with mdat_writer(ds_dir, data_column=None, keys_only=True, modality="audio", columns=specs) as w:
        for i in range(12):
            w.write({"audio_latents": np.full((6 + (i % 5), 4), float(i), dtype=np.float32), "idx": i})

    ds = MDat.open_standalone(ds_dir, readonly=False)
    strat = {
        "strategy_name": "audio_mp",
        "tokenizer_type": "none",
        "tokenizer_name": "",
        "splitter_class": "chunk_continuous_tensors",
        "splitter_init": {"dtype": "float32", "modality_id": 1},
        "modality": "audio",
        "chunk_size": 4,
        "wants_from_db": ["audio_latents"],
        "wants_raw": True,
        "returns": ["features", "chunks", "token_modality_ids"],
        "supports_batch": True,
        "required_databases": ["features", "chunks", "token_modality_ids"],
    }
    ds.container.register_strategy("audio_mp", strat)
    res = ds.pretokenize("audio_mp", parallel=True, num_processes=2, batch_size=3, progress_bar=False)
    assert res["processed_docs"] == 12 and res["total_chunks"] > 12
    ds.container.close()

    # Worker error propagation without hanging (missing feature key raises KeyError in worker)
    bad_dir = str(tmp_path / "mp_bad")
    with mdat_writer(bad_dir, data_column="text") as w:
        for i in range(4):
            w.write({"text": f"plain text document {i} without features"})
    bad_ds = MDat.open_standalone(bad_dir, readonly=False)
    bad_strat = dict(strat, strategy_name="bad_mp", wants_from_db=["meta"], wants_raw=False)
    bad_ds.container.register_strategy("bad_mp", bad_strat)
    with pytest.raises(KeyError):
        bad_ds.pretokenize("bad_mp", parallel=True, num_processes=2, batch_size=2, progress_bar=False)
    bad_ds.container.close()


def test_multi_linked_datasets_sync_relink_mdat_root_and_views(tmp_path, monkeypatch):
    _patch_char_tokenizer(monkeypatch)
    root = tmp_path / "mdat_root"
    root.mkdir()
    monkeypatch.setenv("MATFORMER_MDAT_ROOT", str(root))

    d1_path = str(root / "ds_one")
    d2_path = str(root / "ds_two")
    for idx, p in enumerate((d1_path, d2_path), start=1):
        jl = tmp_path / f"src_{idx}.jsonl"
        jl.write_text("\n".join(json.dumps({"text": f"Dataset {idx} doc {j} with enough text."}) for j in range(5)) + "\n")
        ds = MDat.from_file(p, str(jl), strategy_name="char16", strategy_dict=_char_strategy("char16"), shuffle=True)
        ds.container.close()

    cont_dir = str(tmp_path / "multi_cont")
    cont = MDatContainer.create_new(cont_dir)
    cont.link_dataset(d1_path, alias="one")
    cont.link_dataset(d2_path, alias="two")
    # Stored paths are portable relative to MATFORMER_MDAT_ROOT
    assert cont.db.get_dataset_row("one")["source_rel_path"] == "ds_one"
    assert cont.db.get_dataset_row("two")["source_rel_path"] == "ds_two"

    # Append to second linked dataset (local_id=2 != external config_id=1) and sync via container!
    jl_app = tmp_path / "append_2.jsonl"
    jl_app.write_text("\n".join(json.dumps({"text": f"Appended to two doc {j} enough text."}) for j in range(3)) + "\n")
    ds2 = MDat.open_standalone(d2_path, readonly=False)
    ds2.append("jsonl", str(jl_app), data_key="text", progress_bar=False)
    ds2.container.close()

    synced = cont.sync_strategy("char16", dataset="two", parallel=False)
    assert len(synced) == 1 and synced[0][0] == "two"
    cont.shuffle("default")

    # default_action="skipped" view + head + range + remove_view
    cont.register_new_view({"view_name": "only_one", "selection": {"one": "preserved"}, "shuffle": True},
                           default_action="skipped")
    cont.set_view("only_one")
    assert len(cont) == 5
    cont.create_head_view(3, "head3", source_view="only_one")
    cont.create_range_view("mid2", source_view="only_one", start=1, end=3)
    cont.set_view("mid2")
    assert len(cont) == 2
    cont.remove_view("mid2")
    assert "mid2" not in cont.list_views()

    # Move ds_two to a new directory outside MATFORMER_MDAT_ROOT and relink
    moved_d2 = str(tmp_path / "moved_ds_two")
    shutil.move(d2_path, moved_d2)
    cont.relink_dataset("two", moved_d2)
    assert cont.check_linked_datasets(verbose=False) == {}

    # Unlink with auto_repair=True
    cont.unlink_dataset("one", auto_repair=True)
    assert cont.list_datasets() == ["two"]
    assert cont.view_is_shuffled_valid("default")
    cont.close()


# ── 5. Labels, Contrastive Metadata Flow & LazyDataModule.to_mdat() ─────────────────────────────

def test_labels_metadata_flow_and_lazy_to_mdat(tmp_path, monkeypatch):
    _patch_char_tokenizer(monkeypatch)
    # Verify label fields live on base DataConfig
    base_cfg = DataConfig(task="sentence-level", label_column="harmful", varlen_strategy="padding")
    assert base_cfg.task == "sentence-level" and base_cfg.label_column == "harmful"

    # Build a JSONL with string labels, missing rows, and typed contrastive metadata
    jsonl_path = tmp_path / "contrastive.jsonl"
    rows = []
    for i in range(9):
        lbl = ["NEG", "POS", "NEU"][i % 3] if i != 4 else "null"
        rows.append({
            "text": f"Sentence {i} part A. Sentence {i} part B. Extra words here.",
            "label": lbl,
            "harmful": i % 2,
            "topic": f"topic_{i % 3}",
        })
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Convert LazyDataModule -> standalone MDat
    lazy_cfg = LazyDataModuleConfig(
        data_root=str(jsonl_path),
        file_format="jsonl",
        text_column="text",
        task="sentence-level",
        label_column="label",
    )
    lazy_dm = LazyDataModule(lazy_cfg, tokenizer=_char_tokenizer())
    mdat_dir = str(tmp_path / "from_lazy")
    summ = lazy_dm.to_mdat(
        mdat_dir,
        shuffle=True,
        strategy_name="char24",
        strategy_dict=_char_strategy("char24", chunk_size=24),
        pretokenize=True,
        drop_missing_labels=False,  # keep null row so MDATDataModule itself exercises skipping missing labels!
    )
    assert summ["records"] == 9 and summ["shuffled"] is True

    # Load through MDATDataModule with label inference + contrastive metadata filtering
    m_cfg = MDATDataModuleConfig(
        data_root=mdat_dir,
        mdat_strategy="char24",
        iteration_modality="chunked_tokens",
        max_seq_len=24,
        batch_size=4,
        task="sentence-level",
        label_column="label",
        metadata_columns=["harmful", "topic"],
        varlen_strategy="unpadding",
    )
    dm = MDATDataModule(m_cfg, num_devices=1)
    dm.setup()
    l2i, i2l = dm.get_label_maps()
    assert set(l2i.keys()) == {"NEG", "NEU", "POS"}
    assert sum(dm.get_label_distribution().values()) == 8  # null row skipped
    assert dm.get_num_labels() == 3
    assert len(dm.get_class_weights()) == 3

    batches = list(dm.train_dataloader())
    assert len(batches) > 0
    for batch in batches:
        assert isinstance(batch, UnpaddedTensor)
        assert batch.attributes["labels"].dtype == torch.long
        assert len(batch.attributes["labels"]) == batch.batch_size
        harmful_t = batch.meta_tensor("harmful")
        assert harmful_t.shape == (batch.batch_size,)
        assert all(t.startswith("topic_") for t in batch.meta("topic"))
    dm.mdat.close()

    # Regression task through MDATDataModule
    reg_dir = str(tmp_path / "reg_mdat")
    with mdat_writer(reg_dir, data_column="text") as w:
        for i, score in enumerate([0.25, 0.75, "null", 1.5]):
            w.write({"text": f"Regression sample {i} with enough tokens to chunk.", "score": score})
    ds_reg = MDat.open_standalone(reg_dir, readonly=False)
    ds_reg.container.register_strategy("char24", _char_strategy("char24", chunk_size=24))
    ds_reg.pretokenize("char24", parallel=False, progress_bar=False)
    ds_reg.shuffle("default")
    ds_reg.container.close()

    reg_cfg = MDATDataModuleConfig(
        data_root=reg_dir,
        mdat_strategy="char24",
        iteration_modality="chunked_tokens",
        max_seq_len=24,
        batch_size=8,
        task="regression",
        label_column="score",
        keep_metadata=True,
    )
    reg_dm = MDATDataModule(reg_cfg, num_devices=1)
    reg_dm.setup()
    rb = next(iter(reg_dm.train_dataloader()))
    assert rb.attributes["labels"].dtype == torch.float32
    assert set(round(x, 2) for x in rb.attributes["labels"].tolist()) <= {0.25, 0.75, 1.5}
    # keep_metadata=True (without metadata_columns) also supports batch.meta("score") directly!
    assert len(rb.meta("score")) == rb.batch_size
    reg_dm.mdat.close()


def test_mdat_token_level_labels_and_modality_ids_alignment(tmp_path, monkeypatch):
    _patch_char_tokenizer(monkeypatch)
    ds_dir = str(tmp_path / "tok_lbl_ds")
    with mdat_writer(ds_dir, data_column="text") as w:
        for i in range(4):
            w.write({"text": f"ABCDEFGHIJKLMNOPQRSTUVWX{i}", "tag": i})

    # Place a custom splitter in <ds_dir>/functions/ emitting tokens, chunks, token_labels, token_modality_ids
    fn_file = tmp_path / "tok_lbl_ds" / "functions" / "aligned_splitter.py"
    fn_file.write_text(
        "class test_aligned_tok_splitter:\n"
        "    def __init__(self, chunk_size, tokenizer=None):\n"
        "        self.chunk_size = chunk_size\n"
        "    def __call__(self, doc):\n"
        "        toks = [ord(c) for c in doc]\n"
        "        n = len(toks)\n"
        "        chunks = [(s, min(s + self.chunk_size, n)) for s in range(0, n, self.chunk_size)]\n"
        "        return {\n"
        "            'tokens': toks,\n"
        "            'chunks': chunks,\n"
        "            'token_labels': [i % 3 for i in range(n)],\n"
        "            'token_modality_ids': [0 if i < n // 2 else 1 for i in range(n)],\n"
        "        }\n"
        "    def batched(self, batch):\n"
        "        return [self(d) for d in batch]\n",
        encoding="utf-8",
    )
    ds = MDat.open_standalone(ds_dir, readonly=False)
    strat = {
        "strategy_name": "aligned10",
        "tokenizer_type": "huggingface",
        "tokenizer_name": "stub-char",
        "bos_token_id": 1,
        "eos_token_id": 2,
        "mask_token_id": 3,
        "pad_token_id": 0,
        "vocab_size": 65536,
        "splitter_class": "test_aligned_tok_splitter",
        "splitter_init": {},
        "modality": "text",
        "chunk_size": 10,
        "wants_from_db": ["data"],
        "wants_raw": True,
        "returns": ["tokens", "chunks", "token_labels", "token_modality_ids"],
        "supports_batch": True,
        "required_databases": ["tokens", "chunks", "token_labels", "token_modality_ids"],
    }
    ds.container.register_strategy("aligned10", strat)
    ds.pretokenize("aligned10", parallel=False, progress_bar=False)
    ds.shuffle("default")
    ds.container.close()

    for varlen in ("unpadding", "padding"):
        cfg = MDATDataModuleConfig(
            data_root=ds_dir,
            mdat_strategy="aligned10",
            iteration_modality="chunked_tokens",
            max_seq_len=10,
            batch_size=4,
            task="token-level",
            token_label_column="token_labels",
            modality_mask=True,
            varlen_strategy=varlen,
        )
        cfg.tokenizer = _char_tokenizer().config
        dm = MDATDataModule(cfg, num_devices=1)
        dm.setup()
        batch = next(iter(dm.train_dataloader()))
        assert "labels" in batch.following_attributes
        assert "token_modality_ids" in batch.following_attributes
        assert "modality_mask" in batch.attributes
        assert batch.following_attributes["labels"].shape == batch.tensor.shape
        assert batch.following_attributes["token_modality_ids"].shape == batch.tensor.shape
        if varlen == "unpadding":
            # BOS (index 0) and EOS get IGNORE_INDEX on token_labels
            padded = batch.pad()
            assert padded.following_attributes["labels"][:, 0].eq(env.IGNORE_INDEX).all()
            assert padded.following_attributes["token_modality_ids"].shape == padded.tensor.shape
        else:
            unpadded = batch.unpad()
            assert unpadded.following_attributes["labels"].shape == unpadded.tensor.shape
            assert unpadded.following_attributes["token_modality_ids"].shape == unpadded.tensor.shape
        dm.mdat.close()


# ── 6. Multimodal ColumnSpec, Continuous Autoencoder Tensor Chunking & Commands ──────────────────

def test_multimodal_column_specs_continuous_chunking_and_commands(tmp_path):
    # Create a real external file for file_mode="blob" and file_mode="path"
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    sample_file = media_dir / "clip0.bin"
    sample_file.write_bytes(b"FAKE_WAV_HEADER_123456")

    specs = [
        ColumnSpec(name="audio_latents", kind="tensor", dtype="float32", shape=[-1, 6], modality="audio", modality_id=1),
        ColumnSpec(name="clip_emb", kind="tensor", dtype="float16", shape=[8], modality="image", modality_id=2),
        ColumnSpec(name="raw_blob", kind="file", file_mode="blob"),
        ColumnSpec(name="ext_path", kind="file", file_mode="path"),
        ColumnSpec(name="raw_bytes", kind="bytes"),
    ]

    ds_dir = str(tmp_path / "mm_ds")
    expected_latents = []
    expected_embs = []
    with mdat_writer(ds_dir, data_column="text", modality="text", columns=specs) as w:
        for i in range(6):
            lat = np.arange((5 + i * 2) * 6, dtype=np.float32).reshape(5 + i * 2, 6)
            emb = np.full((8,), float(i), dtype=np.float16)
            expected_latents.append(lat)
            expected_embs.append(emb)
            w.write({
                "text": f"Short{i}",  # <=10 bytes: allowed because non-text columns exist!
                "label": i % 2,
                "audio_latents": torch.from_numpy(lat),
                "clip_emb": emb,
                "raw_blob": str(sample_file),
                "ext_path": str(sample_file),
                "raw_bytes": bytes([i, i + 1, i + 2]),
            })

    # MDatReader round-trip
    with mdat_reader(ds_dir) as r:
        rows = list(r)
    assert len(rows) == 6
    assert np.allclose(rows[0]["audio_latents"], expected_latents[0])
    assert np.allclose(rows[3]["clip_emb"], expected_embs[3])
    assert rows[0]["raw_blob"] == b"FAKE_WAV_HEADER_123456"
    assert os.path.samefile(rows[0]["ext_path"], sample_file)
    assert rows[2]["raw_bytes"] == bytes([2, 3, 4])

    # Pretokenize continuous audio_latents with ContinuousTensorSplitter
    ds = MDat.open_standalone(ds_dir, readonly=False)
    audio_strat = {
        "strategy_name": "audio4",
        "tokenizer_type": "none",
        "tokenizer_name": "",
        "splitter_class": "chunk_continuous_tensors",
        "splitter_init": {"dtype": "float32", "modality_id": 1},
        "modality": "audio",
        "chunk_size": 4,
        "wants_from_db": ["audio_latents"],
        "wants_raw": True,
        "returns": ["features", "chunks", "token_modality_ids"],
        "supports_batch": True,
        "required_databases": ["features", "chunks", "token_modality_ids"],
    }
    ds.container.register_strategy("audio4", audio_strat)
    stats = ds.pretokenize("audio4", parallel=False, progress_bar=False)
    assert stats["processed_docs"] == 6
    ds.shuffle("default")
    ds.container.close()

    # Link into a container and verify ColumnSpec survives mirroring + MDATDataModule continuous collation
    cont_dir = str(tmp_path / "mm_cont")
    cont = MDatContainer.create_new(cont_dir, modalities=["text", "audio", "image"])
    cont.link_dataset(ds_dir, alias="mm")
    cont.shuffle("default")
    assert set(cont["mm"].column_specs.keys()) == {"audio_latents", "clip_emb", "raw_blob", "ext_path", "raw_bytes"}
    cont.close()

    for varlen in ("unpadding", "padding"):
        cfg = MDATDataModuleConfig(
            data_root=cont_dir,
            mdat_strategy="audio4",
            iteration_modality="chunked_features",
            max_seq_len=8,  # chunk_multiplier = 2!
            batch_size=3,
            extra_columns=["clip_emb"],
            modality_mask=True,
            varlen_strategy=varlen,
        )
        dm = MDATDataModule(cfg, num_devices=1)
        dm.setup()
        batch = next(iter(dm.train_dataloader()))
        assert batch.tensor.dtype == torch.float32
        assert batch.tensor.shape[-1] == 6
        assert batch.attributes["clip_emb"].shape == (batch.batch_size if varlen == "unpadding" else len(batch), 8)
        assert batch.attributes["modality_mask"].dtype == torch.bool
        assert batch.attributes["modality_mask"].shape[1] == 3
        assert "token_modality_ids" in batch.following_attributes
        if varlen == "unpadding":
            assert batch.following_attributes["token_modality_ids"].shape == (batch.tensor.shape[0],)
            padded = batch.pad()
            assert padded.tensor.shape[2] == 6
            assert padded.following_attributes["token_modality_ids"].shape == padded.tensor.shape[:2]
        else:
            assert batch.tensor.shape == (len(batch), 8, 6)
            unpadded = batch.unpad()
            assert unpadded.tensor.shape[1] == 6
            assert unpadded.following_attributes["token_modality_ids"].shape == (unpadded.tensor.shape[0],)
        dm.mdat.close()

    # MDatCommands audit: summary, check, info_dataset, peek --meta, prepare
    cmds = MDatCommands()
    cmds.open(cont_dir, readonly=True)
    summ_tbl = cmds.summary()
    assert isinstance(summ_tbl, Table)
    chk_tbl = cmds.check()
    assert isinstance(chk_tbl, Table) and chk_tbl.rows[0][2] == "OK"
    info_dict = cmds.info_dataset("mm")
    assert isinstance(info_dict, dict) and info_dict["name"] == "mm"
    assert any(c["name"] == "audio_latents" and c["kind"] == "tensor" and c["dtype"] == "float32"
               for c in info_dict["columns"])
    peek_tbl = cmds.peek("mm", key=0, meta=True)
    assert isinstance(peek_tbl, Table) and "meta" in peek_tbl.columns
    cmds.close()

    # Tensor-only dataset (no 'data' DB at all) + peek
    t_only = str(tmp_path / "tensor_only")
    with mdat_writer(t_only, data_column=None, keys_only=True, modality="audio",
                     columns=[ColumnSpec(name="latents", kind="tensor", dtype="float32", shape=[4, 3])]) as w:
        w.write({"latents": np.zeros((4, 3), dtype=np.float32), "tag": "ok"})
    cmds.open(t_only, readonly=True)
    pt = cmds.peek(key=0, meta=True)
    assert "latents:tensor(float32,[4, 3])" in pt.rows[0][1]
    cmds.close()
