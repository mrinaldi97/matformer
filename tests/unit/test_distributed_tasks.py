"""CPU unit & multi-process (gloo, devices=2) tests for multi-GPU task execution, Runtime,
RuntimeConfig inheritance, reductions, sharded/gathered loggers, rank-aware ActivationStore,
and MatformerTrainer validation."""
from __future__ import annotations

import json
import os
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from matformer.dataclasses.matformer_config import RuntimeConfig
from matformer.dataclasses.training_dataclasses import TrainingConfig
from matformer.interface.server import jobs
from matformer.logging import JsonlLogger, MatformerLogger, MdatLogger, MemoryLogger, SQLiteLogger
from matformer.matformer_configs import MatformerConfigs
from matformer.matformer_wrapper import load_model
from matformer.tasks.launch import resolve_runtime_settings
from matformer.tasks.session import TaskSession
from matformer.tasks.task import TaskConfig
from matformer.utils import slurm
from matformer.utils.distributed import Runtime


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _tiny_tokenizer_dict() -> dict:
    return {
        "pad_token_id": 0,
        "eos_token_id": 1,
        "bos_token_id": 2,
        "mask_token_id": 3,
        "vocab_size": 32,
    }


def _tiny_model_dict() -> dict:
    return {
        "type": "language_model",
        "vocab_size": 32,
        "hidden_size": 16,
        "ffn_factor": 2,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "max_position_embeddings": 32,
        "is_causal": True,
        "positional_encoding": "rope",
        "default_layer": {
            "attention": {"type": "normal", "num_attention_heads": 2},
            "mlp": {"type": "swiglu", "ffn_factor": 2},
            "norm": {"type": "rmsnorm"},
        },
    }


class _DummyTokenizer:
    def __init__(self, vocab_size: int = 32):
        from types import SimpleNamespace
        self.config = SimpleNamespace(
            pad_token_id=0, eos_token_id=1, bos_token_id=2, mask_token_id=3, pretrained_name="dummy"
        )
        self.vocab_size = vocab_size
        self.supports_word_mapping = True

    def encode(self, text, **kwargs):
        texts = [text] if isinstance(text, str) else list(text)
        ids = []
        for t in texts:
            seq = [((ord(ch) % (self.vocab_size - 4)) + 4) for ch in str(t)[:12]] or [4, 5]
            ids.append(seq)
        return {"input_ids": ids}

    def decode(self, ids):
        return "".join(chr(65 + (int(i) % 26)) for i in ids)

    def tokens(self, ids):
        return [f"t{int(i)}" for i in ids]


def _write_jsonl(path: Path, n_rows: int) -> Path:
    with path.open("w", encoding="utf-8") as fh:
        for i in range(n_rows):
            fh.write(json.dumps({"text": f"sample_{i}_hello_{'x' * (i + 1)}", "label": i % 3}) + "\n")
    return path


def _build_tiny_model(seed: int = 0, configs: MatformerConfigs | None = None,
                      inference: bool = True, weights_path: str | None = None):
    os.environ["MATFORMER_ATTENTION_NORMAL"] = "sdpa"
    os.environ["MATFORMER_MLP_SWIGLU"] = "torch"
    os.environ["MATFORMER_NORM_RMSNORM"] = "torch"
    torch.manual_seed(seed)
    cfg = configs if configs is not None else MatformerConfigs.create_configs(
        stdin={"model": _tiny_model_dict(), "tokenizer": _tiny_tokenizer_dict()}
    )
    if not hasattr(cfg, "tokenizer"):
        cfg.import_config({"tokenizer": _tiny_tokenizer_dict()})
        cfg.resolve_references()
    loaded = load_model(configs=cfg, map_location=torch.device("cpu"), dtype=torch.float32, inference=inference)
    if weights_path is not None:
        loaded["model"].load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    loaded["model"].attach_tokenizer(_DummyTokenizer())
    return loaded["model"], loaded["configs"]


# ── Pure unit tests (no subprocesses) ──────────────────────────────────────────────────────────

def test_runtime_config_mixin_inheritance_and_explicit_override():
    assert issubclass(TrainingConfig, RuntimeConfig)
    assert issubclass(TaskConfig, RuntimeConfig)

    # Task inherits unspecified RuntimeConfig fields from configs.training without marking them explicit
    cfg = MatformerConfigs.create_configs(stdin={
        "training": {
            "device_count": 4,
            "num_nodes": 2,
            "precision": "bf16-true",
            "parallel_strategy": "ddp",
            "seed": 99,
        },
        "task": [
            {"name": "eval_inherit", "type": "evaluation"},
            {"name": "eval_override", "type": "evaluation", "device_count": 2, "precision": "32"},
        ],
    })
    assert cfg.task.eval_inherit.device_count == 4
    assert cfg.task.eval_inherit.num_nodes == 2
    assert cfg.task.eval_inherit.precision == "bf16-true"
    assert cfg.task.eval_inherit.seed == 99
    # Inherited fields stay out of include_defaults=False serialization
    dumped = cfg.task.eval_inherit.asdict(include_defaults=False)
    assert "device_count" not in dumped and "precision" not in dumped

    assert cfg.task.eval_override.device_count == 2
    assert cfg.task.eval_override.precision == "32"
    assert cfg.task.eval_override.num_nodes == 2  # still inherited
    assert cfg.task.eval_override.seed == 99

    # Priority order in resolve_runtime_settings: spec > task_cfg > training_cfg > defaults
    rt = resolve_runtime_settings({"device_count": 8}, cfg, task_name="eval_override")
    assert rt["device_count"] == 8
    assert rt["precision"] == "32"
    assert rt["num_nodes"] == 2

    # Without training section, TaskConfig uses RuntimeConfig defaults
    cfg_no_train = MatformerConfigs.create_configs(stdin={"task": [{"name": "t", "type": "evaluation"}]})
    assert cfg_no_train.task.t.device_count == 1
    assert cfg_no_train.task.t.num_nodes == 1
    assert cfg_no_train.task.t.precision == "bf16-mixed"


def test_single_device_runtime_skips_fabric():
    rt = Runtime.launch(accelerator="cpu", devices=1, num_nodes=1, precision="32", inference=True)
    assert rt.fabric is None
    assert not rt.is_distributed
    assert rt.rank == 0 and rt.world_size == 1 and rt.is_global_zero
    assert not (dist.is_available() and dist.is_initialized())


def test_jobs_resources_and_slurm_task_dispatch(tmp_path, monkeypatch):
    r = jobs.Resources.from_spec({"num_devices": 4, "num_nodes": 2})
    assert r.gpus == 4 and r.nodes == 2 and not r.flexible

    monkeypatch.setattr(slurm, "job_root", lambda: tmp_path)
    monkeypatch.setattr(slurm, "venv_for", lambda part, v: {"name": "test", "path": "/tmp/venv"})
    monkeypatch.setattr(slurm, "preflight", lambda alloc, spec: [])
    alloc = slurm.Allocation(partition="gpu", nodes_count=2, gpus_per_node=4)
    res = slurm.submit(alloc, {"mode": "run", "task": "evaluation"}, name="eval-test", dry_run=True, entry=jobs.TASK)
    spec_on_disk = json.loads((tmp_path / "jobs" / res["matformer_id"] / "spec.json").read_text())
    assert spec_on_disk["_entry"] == jobs.TASK
    assert spec_on_disk["device_count"] == 4
    assert spec_on_disk["num_nodes"] == 2


# ── Multi-process CPU (gloo, world_size=2) worker functions ────────────────────────────────────

def _mp_init(rank: int, world_size: int, port: int):
    os.environ["MATFORMER_SERVER"] = "0"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)


def _worker_eval_and_analysis(rank: int, world_size: int, port: int, data_path: str,
                              weights_path: str, out_json: str, n_rows: int):
    _mp_init(rank, world_size, port)
    try:
        rt = Runtime.current(device="cpu", precision="32")
        assert rt.is_distributed and rt.world_size == world_size and rt.rank == rank

        cfg = MatformerConfigs.create_configs(stdin={
            "model": _tiny_model_dict(),
            "data": [{
                "name": "test", "type": "lazy", "file_format": "jsonl",
                "data_root": data_path, "text_column": "text",
                "task": "lm", "tokenize": True, "max_seq_len": 16,
                "varlen_strategy": "padding", "batch_size": 1, "precompute_len": True,
            }],
            "task": [
                {
                    "name": "eval_ar", "type": "evaluation", "ref_data": "test",
                    "learning_signal": "autoregressive", "num_classes": 32,
                    "compute_confusion_matrix": True, "compute_perplexity_by_token": True,
                    "topk": [1, 2], "save_batch": True,
                },
                {
                    "name": "act_an", "type": "activation_analysis", "ref_data": "test",
                    "learning_signal": "autoregressive", "gradients": True,
                    "spectral": "never", "module_logs": False,
                },
                {"name": "static_an", "type": "static_model_analysis", "spectral": "never"},
            ],
        })
        model, cfg = _build_tiny_model(seed=7, configs=cfg, inference=True, weights_path=weights_path)

        # 1. EvaluationTask with MemoryLogger + SQLiteLogger (Option 2A gather drain on uneven shards!)
        mem = MemoryLogger(runtime=rt, key="eval_mp")
        db_cfg = MatformerConfigs.create_configs(stdin={
            "training": {"project_name": "p", "run_name": f"r_{n_rows}", "log_db": str(Path(out_json).parent / f"run_{n_rows}.db")}
        })
        sql = SQLiteLogger(runtime=rt, configs=db_cfg)
        logger = MatformerLogger(mem, sql)
        ev_task = cfg.task.eval_ar.instantiate(model=model, logger=logger, runtime=rt, use_cache=False)
        ev_summary = ev_task.run()
        logger.close()

        # 2. ActivationAnalysis
        an_task = cfg.task.act_an.instantiate(model=model, runtime=rt, use_cache=False)
        an_summary = an_task.run()

        # 3. StaticModelAnalysis
        st_task = cfg.task.static_an.instantiate(model=model, runtime=rt, use_cache=False)
        st_summary = st_task.run()

        # 4. Option 2B sharded annotation (JsonlLogger & MdatLogger) via TaskSession
        sess = TaskSession(model, cfg, task="eval_ar", runtime=rt)
        jsonl_out = str(Path(out_json).parent / f"ann_{n_rows}.jsonl")
        ann_jsonl = sess.annotate(data_path, output_path=jsonl_out, column="text", batch_size=2, output_format="jsonl")
        mdat_out = str(Path(out_json).parent / f"ann_{n_rows}.mdat")
        ann_mdat = sess.annotate(data_path, output_path=mdat_out, column="text", batch_size=2, output_format="mdat")

        if rank == 0:
            payload = {
                "eval": {k: (v.tolist() if torch.is_tensor(v) else v) for k, v in ev_summary.items()},
                "mem_records": len(mem.records),
                "mem_ids": sorted(r["id"] for r in mem.records),
                "analysis": an_summary,
                "static_params": st_summary["model/parameters"],
                "ann_jsonl_rows": ann_jsonl["rows"],
                "ann_mdat_rows": ann_mdat["rows"],
            }
            Path(out_json).write_text(json.dumps(payload, default=str))
    finally:
        dist.destroy_process_group()


def _run_single_eval_and_analysis(data_path: str, weights_path: str) -> dict:
    cfg = MatformerConfigs.create_configs(stdin={
        "model": _tiny_model_dict(),
        "data": [{
            "name": "test", "type": "lazy", "file_format": "jsonl",
            "data_root": data_path, "text_column": "text",
            "task": "lm", "tokenize": True, "max_seq_len": 16,
            "varlen_strategy": "padding", "batch_size": 1, "precompute_len": True,
        }],
        "task": [
            {
                "name": "eval_ar", "type": "evaluation", "ref_data": "test",
                "learning_signal": "autoregressive", "num_classes": 32,
                "compute_confusion_matrix": True, "compute_perplexity_by_token": True,
                "topk": [1, 2], "save_batch": False,
            },
            {
                "name": "act_an", "type": "activation_analysis", "ref_data": "test",
                "learning_signal": "autoregressive", "gradients": True,
                "spectral": "never", "module_logs": False,
            },
            {"name": "static_an", "type": "static_model_analysis", "spectral": "never"},
        ],
    })
    model, cfg = _build_tiny_model(seed=7, configs=cfg, inference=True)
    torch.save(model.state_dict(), weights_path)
    ev = cfg.task.eval_ar.instantiate(model=model, use_cache=False).run()
    an = cfg.task.act_an.instantiate(model=model, use_cache=False).run()
    st = cfg.task.static_an.instantiate(model=model, use_cache=False).run()
    return {
        "eval": {k: (v.tolist() if torch.is_tensor(v) else v) for k, v in ev.items()},
        "analysis": an,
        "static_params": st["model/parameters"],
    }


@pytest.mark.parametrize("n_rows", [5, 1])  # 5 = uneven batches (2 vs 1); 1 = 0-batch rank!
def test_multiprocess_tasks_parity_and_loggers(tmp_path, n_rows):
    data_path = str(_write_jsonl(tmp_path / f"data_{n_rows}.jsonl", n_rows))
    weights_path = str(tmp_path / f"weights_{n_rows}.pt")
    ref = _run_single_eval_and_analysis(data_path, weights_path)

    out_json = str(tmp_path / f"mp_{n_rows}.json")
    port = _free_port()
    mp.spawn(_worker_eval_and_analysis, args=(2, port, data_path, weights_path, out_json, n_rows), nprocs=2, join=True)
    got = json.loads(Path(out_json).read_text())

    # Exact parity on EvaluationTask metrics (including confusion & per-token ppl)
    for k in ("nll", "perplexity", "accuracy", "brier_score", "mean_confidence", "mean_entropy", "num_tokens", "acc@1", "acc@2", "macro_f1"):
        assert got["eval"][k] == pytest.approx(ref["eval"][k], rel=1e-4, abs=1e-5), f"mismatch on {k}"
    assert got["eval"]["token_ids_for_perplexity_by_token"] == ref["eval"]["token_ids_for_perplexity_by_token"]
    assert got["eval"]["perplexity_by_token"] == pytest.approx(ref["eval"]["perplexity_by_token"], rel=1e-4, abs=1e-4)

    # Exact parity on ActivationAnalysis (tokens, loss, mean/min/max)
    assert got["analysis"]["tokens"] == ref["analysis"]["tokens"]
    assert got["analysis"]["loss"] == pytest.approx(ref["analysis"]["loss"], rel=1e-4, abs=1e-5)
    assert got["static_params"] == ref["static_params"]

    # Option 2A MemoryLogger: all n_rows gathered, globally unique IDs
    assert got["mem_records"] == n_rows
    assert len(set(got["mem_ids"])) == n_rows

    # Option 2B JsonlLogger sharded output: merged cleanly, no leftover .part files
    jsonl_file = tmp_path / f"ann_{n_rows}.jsonl"
    lines = [json.loads(ln) for ln in jsonl_file.read_text().splitlines() if ln.strip()]
    assert len(lines) == n_rows
    assert got["ann_jsonl_rows"] == n_rows
    assert not list(tmp_path.glob("*.part"))

    # Option 2B MdatLogger sharded output: merged cleanly, all n_rows readable
    from matformer.data.mdat.mdat import mdat_reader
    mdat_dir = tmp_path / f"ann_{n_rows}.mdat"
    with mdat_reader(str(mdat_dir), data_column="text") as reader:
        mdat_rows = list(reader)
    assert len(mdat_rows) == n_rows
    assert got["ann_mdat_rows"] == n_rows


def _worker_activation_stores(rank: int, world_size: int, port: int, data_path: str, tmp_dir: str, backend: str):
    _mp_init(rank, world_size, port)
    try:
        rt = Runtime.current(device="cpu", precision="32")
        ext = "duckdb" if backend == "duckdb" else "lmdb"
        store_path = str(Path(tmp_dir) / f"acts_{backend}.{ext}")
        vec_path = str(Path(tmp_dir) / f"vecs_{backend}.{ext}")
        cfg = MatformerConfigs.create_configs(stdin={
            "model": _tiny_model_dict(),
            "data": [{
                "name": "test", "type": "lazy", "file_format": "jsonl",
                "data_root": data_path, "text_column": "text", "label_column": "label",
                "task": "sentence-level", "tokenize": True, "max_seq_len": 16,
                "varlen_strategy": "padding", "batch_size": 2, "keep_metadata": True,
            }],
            "task": [{"name": "fwd", "type": "forward", "ref_data": "test"}],
        })
        model, cfg = _build_tiny_model(seed=3, configs=cfg, inference=True)
        from matformer.matformer_registry import registry
        sockets = list(model.sockets)
        target_sock = sockets[0]
        last_sock = sockets[-1]
        model.attach(target_sock, registry.get_definition("plugin", "activation_cache").from_dict({}), name="acache")
        store_cfg = registry.get_definition("plugin", f"activation_store_{backend}").from_dict({
            "filename": store_path, "databank": "activations", "readonly": False, "flush_every": 1, "preload": False,
        })
        mounted = model.attach(last_sock, store_cfg, name="astore")
        store_plugin = mounted[0]

        from matformer.vectors.pooling import BatchVectorCollector
        collector = BatchVectorCollector(model, {"filename": vec_path, "backend": backend, "pool": "mean"})
        task = cfg.task.fwd.instantiate(model=model, runtime=rt, use_cache=False)
        task.config.batch_postprocessors.append(collector)
        task.run()
        store_plugin.close()
        collector.close()
        if rank == 0:
            Path(tmp_dir, f"saved_{backend}.txt").write_text(str(collector.saved))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("backend", ["lmdb", "duckdb"])
def test_multiprocess_activation_store_and_vector_collector(tmp_path, backend):
    if backend == "duckdb":
        pytest.importorskip("duckdb")
    data_path = str(_write_jsonl(tmp_path / f"store_{backend}.jsonl", 5))
    port = _free_port()
    mp.spawn(_worker_activation_stores, args=(2, port, data_path, str(tmp_path), backend), nprocs=2, join=True)

    ext = "duckdb" if backend == "duckdb" else "lmdb"
    assert not list(tmp_path.glob("*.part*"))
    from matformer import vectors as V
    act_store = V.store({"filename": str(tmp_path / f"acts_{backend}.{ext}"), "backend": backend,
                         "databank": "activations", "readonly": True})
    try:
        assert len(act_store) == 5
        addrs = act_store.available_addresses()
        assert len(addrs) == 1
        batch, n = act_store.fetch_all([0, 1, 2, 3, 4], addrs[0])
        assert n == 5
    finally:
        act_store.close()

    vec_store = V.store({"filename": str(tmp_path / f"vecs_{backend}.{ext}"), "backend": backend,
                         "databank": "vectors", "readonly": True})
    try:
        assert len(vec_store) == 5
        assert int((tmp_path / f"saved_{backend}.txt").read_text()) == 5
    finally:
        vec_store.close()


def _worker_trainer_validation(fabric, train_path: str, val_path: str, tmp_dir: str):
    os.environ["MATFORMER_SERVER"] = "0"
    os.environ["MATFORMER_ATTENTION_NORMAL"] = "sdpa"
    os.environ["MATFORMER_MLP_SWIGLU"] = "torch"
    os.environ["MATFORMER_NORM_RMSNORM"] = "torch"
    from matformer.training.matformer_trainer import MatformerTrainer

    cfg = MatformerConfigs.create_configs(stdin={
        "model": _tiny_model_dict(),
        "tokenizer": _tiny_tokenizer_dict(),
        "data": [
            {
                "name": "train", "type": "lazy", "file_format": "jsonl",
                "data_root": train_path, "text_column": "input_ids",
                "task": "lm", "tokenize": False, "max_seq_len": 16,
                "varlen_strategy": "padding", "batch_size": 2, "precompute_len": True,
            },
            {
                "name": "val", "type": "lazy", "file_format": "jsonl",
                "data_root": val_path, "text_column": "input_ids",
                "task": "lm", "tokenize": False, "max_seq_len": 16,
                "varlen_strategy": "padding", "batch_size": 2, "precompute_len": True,
            },
        ],
        "task": [{
            "name": "val_eval", "type": "evaluation", "ref_data": "val",
            "learning_signal": "autoregressive", "save_batch": False,
        }],
        "validation": [{"name": "v1", "ref_task": "val_eval", "every_n_epochs": 1}],
        "training": {
            "ref_data": "train", "learning_signals": ["autoregressive"],
            "optimizer": "adamw", "lr": 1e-3, "max_epochs": 1, "batch_size": 2,
            "varlen_strategy": "padding", "precision": "32", "device_count": 2,
            "save_dir": tmp_dir, "run_name": "ddp_val_test", "logger": ["memory"],
            "save_every_n_steps": 0, "log_speed_every_n_steps": 0,
        },
    })
    trainer = MatformerTrainer(cfg, device="cpu", fabric=fabric)
    trainer.run(save_at_end=False)
    if fabric.is_global_zero:
        from matformer.logging.base import pop_summaries
        sums = pop_summaries("ddp_val_test")
        Path(tmp_dir, "val_summary.json").write_text(json.dumps(sums, default=str))


def test_trainer_multiprocess_ddp_validation_uneven_shards(tmp_path):
    from lightning.fabric import Fabric
    from lightning.fabric.strategies import DDPStrategy

    train_path = tmp_path / "train_tok.jsonl"
    val_path = tmp_path / "val_tok.jsonl"
    with train_path.open("w") as fh:
        for i in range(4):
            fh.write(json.dumps({"input_ids": [4, 5, 6, 7, 8 + i]}) + "\n")
    with val_path.open("w") as fh:
        # 5 samples with batch_size=2 across 2 ranks -> rank 0 gets 2 batches, rank 1 gets 1 batch!
        for i in range(5):
            fh.write(json.dumps({"input_ids": [4, 5, 6, 7, 8, 9 + i]}) + "\n")

    fabric = Fabric(accelerator="cpu", devices=2, strategy=DDPStrategy(start_method="spawn"), precision="32")
    fabric.launch(_worker_trainer_validation, str(train_path), str(val_path), str(tmp_path))

    sums = json.loads((tmp_path / "val_summary.json").read_text())
    assert len(sums) == 1
    # 5 sequences of length 6 in padded batch_size=2: rank 0 processes (2+1) seqs -> 11+5=16 targets,
    # rank 1 processes 2 seqs -> 11 targets; reduced global total = 27 (identical to 1-device 11+11+5).
    assert sums[0]["num_tokens"] == 27.0


def test_generative_datamodule_forbids_multigpu():
    from matformer.data.matformer_data_module import GenerativeDataModule
    from matformer.dataclasses.data_dataclasses import GenerativeDataModuleConfig

    cfg = GenerativeDataModuleConfig(
        engine="python",
        program="def generate(index): return f'row {index}'",
        num_samples=8,
        tokenize=False,
    )
    rt_multi = Runtime(device="cpu", dp_rank=0, dp_world_size=2)
    dm = GenerativeDataModule(cfg, runtime=rt_multi)
    with pytest.raises(ValueError, match="MDAT"):
        dm.setup()


@pytest.mark.parametrize("w_old,w_new,steps_old", [
    (1, 2, [3]),
    (2, 4, [2, 3]),
    (4, 2, [2, 1, 3, 1]),
    (4, 1, [1, 2, 1, 2]),
    (3, 2, [2, 1, 3]),
])
def test_lazy_dataset_world_size_change_lossless_resume(tmp_path, w_old, w_new, steps_old):
    from collections import Counter
    from matformer.data.lazy_dataset import LazyIterableDataset
    from matformer.dataclasses.data_dataclasses import LazyDataModuleConfig

    p = tmp_path / f"lazy_{w_old}_{w_new}.jsonl"
    n_rows = 19
    with p.open("w", encoding="utf-8") as fh:
        for i in range(n_rows):
            fh.write(json.dumps({"input_ids": [4 + i, 5 + i, 6 + i]}) + "\n")

    cfg = LazyDataModuleConfig(
        data_root=str(p), file_format="jsonl", tokenize=False, max_seq_len=16, precompute_len=True
    )
    ref = Counter(tuple(x["object"]) for x in LazyIterableDataset(cfg, rank=0, world_size=1))
    assert len(ref) == n_rows

    seen = []
    states = []
    for r in range(w_old):
        ds = LazyIterableDataset(cfg, rank=r, world_size=w_old)
        it = iter(ds)
        for _ in range(steps_old[r]):
            seen.append(tuple(next(it)["object"]))
        states.append(ds.get_state_dict())

    for r in range(w_new):
        ds = LazyIterableDataset(cfg, rank=r, world_size=w_new)
        ds.restore_state_dict({"per_rank": states})
        for item in ds:
            assert not item.get("worker_has_finished")
            seen.append(tuple(item["object"]))

    assert Counter(seen) == ref


def test_collate_fn_mixed_real_and_finished_sentinels():
    from matformer.data.matformer_data_module import MatformerDataModule
    from matformer.dataclasses.data_dataclasses import DataConfig

    dm = MatformerDataModule(DataConfig(max_seq_len=8, varlen_strategy="unpadding", task="sentence-level"))
    mixed = dm.collate_fn([
        {"object": [4, 5, 6], "labels": 1, "worker_has_finished": None},
        {"object": [0], "worker_has_finished": True},
    ])
    assert len(mixed) == 1
    assert not mixed.attributes.get("worker_has_finished", False)
    assert mixed.attributes["labels"].tolist() == [1]

    all_dummy = dm.collate_fn([
        {"object": [0], "worker_has_finished": True},
        {"object": [0], "worker_has_finished": True},
    ])
    assert all_dummy.attributes.get("worker_has_finished") is True
