"""Multi-GPU DDP (CUDA/NCCL) test suite covering control, dataloader sharding,
exact interrupt/resume, distributed edge cases, and world-size-change resumption.

Requires >= 2 CUDA GPUs (skipped automatically on CPU/single-GPU machines).
4-GPU hosts additionally exercise 2 -> 4 -> 2 chained world-size scaling.
Recycles tiny model/dataset builders from tests/unit/test_distributed_tasks.py
and tests/unit/test_mdat_deep.py.
"""
from __future__ import annotations

from collections import Counter
import json
import os
import threading
import time
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from lightning.fabric import Fabric
from lightning.fabric.strategies import DDPStrategy

from matformer.data.matformer_data_module import GenerativeDataModule
from matformer.dataclasses.data_dataclasses import GenerativeDataModuleConfig
from matformer.logging import run_dir_for
from matformer.logging.base import pop_summaries
from matformer.matformer_configs import MatformerConfigs
from matformer.training.control import RESULT_FILE, SAVED_FILE, STATUS_FILE, read_json, send_command
from matformer.training.matformer_trainer import MatformerTrainer
from tests.unit.test_distributed_tasks import _tiny_model_dict, _tiny_tokenizer_dict
from tests.unit.test_mdat_deep import _build_multi_chunk_dataset


_N_GPUS = torch.cuda.device_count() if torch.cuda.is_available() else 0

pytestmark = [
    pytest.mark.gpu_medium,
    pytest.mark.gpu_multi,
    pytest.mark.skipif(_N_GPUS < 2, reason="Multi-GPU DDP tests require >= 2 CUDA GPUs"),
]


# ── Shared compact helpers (recycled from unit tests) ───────────────────────────────────────────

def _ddp_model_dict(vocab_size: int = 256, is_causal: bool = True, training_objective: str = "autoregressive") -> dict:
    d = _tiny_model_dict()
    d.update({
        "vocab_size": vocab_size,
        "hidden_size": 32,
        "num_attention_heads": 2,
        "max_position_embeddings": 32,
        "is_causal": is_causal,
        "training_objective": training_objective,
    })
    d["default_layer"]["attention"]["num_attention_heads"] = 2
    return d


def _ddp_tokenizer_dict(vocab_size: int = 256) -> dict:
    d = _tiny_tokenizer_dict()
    d["vocab_size"] = vocab_size
    return d


def _set_fast_sdpa_env() -> None:
    os.environ["MATFORMER_SERVER"] = "0"
    os.environ["MATFORMER_ATTENTION_NORMAL"] = "sdpa"
    os.environ["MATFORMER_MLP_SWIGLU"] = "torch"
    os.environ["MATFORMER_NORM_RMSNORM"] = "torch"


def _launch_ddp(n_gpus: int, fn, *args, precision: str = "bf16-mixed"):
    fabric = Fabric(
        accelerator="cuda",
        devices=n_gpus,
        strategy=DDPStrategy(start_method="spawn", find_unused_parameters=True),
        precision=precision,
    )
    fabric.launch(fn, *args)


def _write_tok_jsonl(path: Path, n_rows: int, seq_len: int = 10) -> Path:
    with path.open("w", encoding="utf-8") as fh:
        for i in range(n_rows):
            ids = [4 + ((i * 7 + j) % 240) for j in range(seq_len)]
            fh.write(json.dumps({"input_ids": ids, "row_id": i}) + "\n")
    return path


def _extract_batch_seqs(batch) -> list[tuple[int, ...]]:
    if isinstance(getattr(batch, "attributes", None), dict) and batch.attributes.get("worker_has_finished", False):
        return []
    out = []
    if getattr(batch, "isUnpadded", False):
        cu = batch.cu_seqlens.detach().cpu().tolist()
        flat = batch.tensor.detach().cpu().tolist()
        for a, b in zip(cu[:-1], cu[1:]):
            out.append(tuple(flat[a:b]))
    else:
        padded = batch.tensor.detach().cpu().tolist()
        mask = batch.padding_mask.detach().cpu().tolist()
        for row, m in zip(padded, mask):
            out.append(tuple(tok for tok, is_pad in zip(row, m) if not is_pad))
    return out


def _weights_identical_across_ranks(fabric: Fabric, model) -> bool:
    wrapper = getattr(model, "_original_module", getattr(model, "module", model))
    if hasattr(wrapper, "module"):
        wrapper = wrapper.module
    flat = torch.cat([p.detach().float().reshape(-1) for p in wrapper.parameters()])
    checksum = torch.tensor([flat.sum().item(), flat.abs().sum().item()], device=fabric.device, dtype=torch.float64)
    gathered = [torch.zeros_like(checksum) for _ in range(fabric.world_size)]
    dist.all_gather(gathered, checksum)
    return all(torch.allclose(gathered[0], g, rtol=0.0, atol=1e-6) for g in gathered[1:])


# ── A. Control System under DDP (pause, set, save, task, resume, save_and_stop) ─────────────────

def _worker_control_ddp(fabric: Fabric, train_path: str, val_path: str, tmp_dir: str):
    _set_fast_sdpa_env()
    cfg = MatformerConfigs.create_configs(stdin={
        "model": _ddp_model_dict(),
        "tokenizer": _ddp_tokenizer_dict(),
        "plugin": [{"name": "cache0", "type": "activation_cache", "targets": "*layers.0*"}],
        "parametrization": [{"name": "lora0", "type": "lora", "targets": ["*.qkv_proj"], "rank": 2}],
        "data": [
            {
                "name": "train", "type": "lazy", "file_format": "jsonl",
                "data_root": train_path, "text_column": "input_ids",
                "task": "lm", "tokenize": False, "max_seq_len": 16,
                "varlen_strategy": "unpadding", "batch_size": 2, "precompute_len": True,
            },
            {
                "name": "val", "type": "lazy", "file_format": "jsonl",
                "data_root": val_path, "text_column": "input_ids",
                "task": "lm", "tokenize": False, "max_seq_len": 16,
                "varlen_strategy": "padding", "batch_size": 2, "precompute_len": True,
            },
        ],
        "task": [
            {"name": "eval_adhoc", "type": "evaluation", "ref_data": "val", "learning_signal": "autoregressive"},
            {"name": "static_adhoc", "type": "static_model_analysis", "per_parameter": False},
        ],
        "training": {
            "ref_data": "train", "learning_signals": ["autoregressive"],
            "optimizer": "muon", "lr": 1e-3, "final_lr": 1e-4, "weight_decay": 0.05,
            "lr_scheduling": True, "max_epochs": 5, "batch_size": 2,
            "varlen_strategy": "unpadding", "precision": "bf16-mixed", "device_count": fabric.world_size,
            "save_dir": tmp_dir, "run_name": "ctrl_ddp", "logger": ["memory"],
            "save_every_n_steps": 0, "save_every_n_epochs": 1, "save_what": "both",
            "log_speed_every_n_steps": 0, "seed": 11,
        },
    })
    trainer = MatformerTrainer(cfg, device="cuda", fabric=fabric)
    run_dir = run_dir_for(trainer.configs.training)

    # Slow down slightly so the rank-0 controller thread cleanly hits mid-epoch boundaries
    wrapper = trainer.runtime.unwrap_for_inference(trainer.model)
    orig_ts = wrapper.training_step

    def _paced_ts(batch, batch_idx=None):
        time.sleep(0.08)
        trainer.control._beat = 0.0
        return orig_ts(batch, batch_idx)

    wrapper.training_step = _paced_ts

    ctrl_log: dict = {"events": [], "error": None}

    def _wait_for(pred, timeout=30.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            val = pred()
            if val:
                return val
            time.sleep(0.05)
        raise TimeoutError("Controller timed out waiting for condition")

    def _controller():
        try:
            _wait_for(lambda: (read_json(run_dir / STATUS_FILE) or {}).get("step", 0) >= 1)
            send_command(run_dir, "pause")
            st_paused = _wait_for(lambda: (s := read_json(run_dir / STATUS_FILE)) and s.get("paused") and s)
            ctrl_log["events"].append(("paused", st_paused["step"]))

            # While paused: change lr + weight_decay, run save, run ad-hoc DDP evaluation + static analysis
            send_command(run_dir, "set", field="lr", value=3.5e-4)
            _wait_for(lambda: (r := read_json(run_dir / RESULT_FILE)) and r["result"].get("field") == "lr" and r["result"].get("applied"))
            send_command(run_dir, "set", field="weight_decay", value=0.02)
            _wait_for(lambda: (r := read_json(run_dir / RESULT_FILE)) and r["result"].get("field") == "weight_decay" and r["result"].get("applied"))
            send_command(run_dir, "save", reason="manual_ddp")
            saved_res = _wait_for(lambda: (r := read_json(run_dir / RESULT_FILE)) and r["result"].get("cmd") == "save" and r)
            ctrl_log["events"].append(("saved", saved_res["result"]["path"]))

            send_command(run_dir, "task", name="eval_adhoc")
            eval_res = _wait_for(lambda: (r := read_json(run_dir / RESULT_FILE)) and r["result"].get("task") == "eval_adhoc" and r)
            ctrl_log["events"].append(("eval_adhoc", eval_res["result"].get("summary")))

            send_command(run_dir, "task", name="static_adhoc")
            st_res = _wait_for(lambda: (r := read_json(run_dir / RESULT_FILE)) and r["result"].get("task") == "static_adhoc" and r)
            ctrl_log["events"].append(("static_adhoc", st_res["result"].get("summary")))

            paused_step = st_paused["step"]
            send_command(run_dir, "resume")
            _wait_for(lambda: (s := read_json(run_dir / STATUS_FILE)) and not s.get("paused") and s.get("step", 0) >= paused_step + 2)
            send_command(run_dir, "save_and_stop", reason="done_test")
        except BaseException as exc:
            ctrl_log["error"] = f"{type(exc).__name__}: {exc}"
            send_command(run_dir, "stop", reason="controller_error")

    t = None
    if fabric.is_global_zero:
        t = threading.Thread(target=_controller, daemon=True)
        t.start()

    trainer.run(save_at_end=True)
    if t is not None:
        t.join(timeout=10.0)

    # Check optimizer state synced across ALL ranks (including Muon 'wd'!)
    opt = getattr(trainer.optimizers[0], "_optimizer", trainer.optimizers[0])
    wds = [g.get("wd", g.get("weight_decay")) for g in opt.param_groups]
    lrs = [g["lr"] for g in opt.param_groups]
    in_train_mode = bool(wrapper.training)
    synced_weights = _weights_identical_across_ranks(fabric, trainer.model)
    rank_report = {
        "rank": fabric.global_rank,
        "step": trainer.step,
        "epoch": trainer.epoch,
        "wds": wds,
        "lrs": lrs,
        "in_train_mode": in_train_mode,
        "synced_weights": synced_weights,
        "stopped": trainer.control.stop,
        "reason": trainer.control.reason,
    }
    all_reports = [None] * fabric.world_size
    dist.gather_object(rank_report, all_reports if fabric.is_global_zero else None, dst=0)

    if fabric.is_global_zero:
        saved_meta = read_json(run_dir / SAVED_FILE)
        payload = {
            "ctrl_log": ctrl_log,
            "reports": all_reports,
            "saved_meta": saved_meta,
            "summaries": pop_summaries("ctrl_ddp"),
        }
        Path(tmp_dir, "control_out.json").write_text(json.dumps(payload, default=str))


def test_ddp_control_system_sync(tmp_path):
    """[A] Live pause, set(lr/wd on Muon), save(+plugins/lora), ad-hoc DDP tasks, resume, save_and_stop."""
    train_path = _write_tok_jsonl(tmp_path / "ctrl_train.jsonl", n_rows=64, seq_len=10)
    val_path = _write_tok_jsonl(tmp_path / "ctrl_val.jsonl", n_rows=5, seq_len=8)
    _launch_ddp(2, _worker_control_ddp, str(train_path), str(val_path), str(tmp_path))

    out = json.loads((tmp_path / "control_out.json").read_text())
    assert out["ctrl_log"]["error"] is None, f"Controller failed: {out['ctrl_log']['error']}"
    r0, r1 = out["reports"]
    # Both ranks stopped at exact same step and epoch (epoch NOT incremented on mid-epoch stop!)
    assert r0["step"] == r1["step"] >= 3
    assert r0["epoch"] == r1["epoch"] < 5
    assert r0["stopped"] and r1["stopped"] and r0["reason"] == "done_test"
    assert r0["synced_weights"] and r1["synced_weights"]
    assert r0["in_train_mode"] and r1["in_train_mode"]
    # Muon wd and lr updated identically across ranks
    assert r0["wds"] == pytest.approx([0.02]) and r1["wds"] == pytest.approx([0.02])
    assert r0["lrs"] == pytest.approx(r1["lrs"], rel=1e-6)
    # Manual save and save_and_stop produced valid files on disk without rank write races
    saved_ckpt = Path(out["saved_meta"]["path"])
    assert saved_ckpt.is_file()
    blob = torch.load(saved_ckpt, map_location="cpu", weights_only=False)
    assert blob["step"] == r0["step"] and blob["epoch"] == r0["epoch"]
    assert blob["training_meta"]["world_size"] == 2
    assert blob["training_meta"]["epoch_finished"] is False
    # Companion plugins/parametrizations folder written cleanly on rank 0 without race
    pdir = saved_ckpt.with_name(f"{saved_ckpt.stem}_plugins")
    assert pdir.is_dir() and any(pdir.glob("lora0_*.pt"))
    # Ad-hoc DDP evaluation task ran across uneven 5-row val set (padded bs=2, len=8: (15+7) + 15 = 37 targets)
    ev = dict(out["ctrl_log"]["events"])["eval_adhoc"]
    assert ev["num_tokens"] == 37.0
    assert dict(out["ctrl_log"]["events"])["static_adhoc"]["model/parameters"] > 0


# ── B. DataLoader Disjointness (MDAT chunked + MDAT doc + Lazy uneven + Generative block) ───────

def _worker_sharding_ddp(fabric: Fabric, mdat_dir: str, lazy_path: str, tmp_dir: str):
    _set_fast_sdpa_env()
    results: dict = {}

    # 1. MDAT chunked_tokens & document modalities
    for modality in ("chunked_tokens", "document"):
        data_entry = {
            "name": "train", "type": "mdat", "data_root": mdat_dir,
            "mdat_view": "default", "iteration_modality": modality,
            "max_seq_len": 16, "batch_size": 3, "keep_metadata": True,
        }
        if modality == "chunked_tokens":
            data_entry["mdat_strategy"] = "char16"
        cfg = MatformerConfigs.create_configs(stdin={
            "model": _ddp_model_dict(),
            "tokenizer": _ddp_tokenizer_dict(),
            "data": [data_entry],
            "training": {
                "ref_data": "train", "learning_signals": ["autoregressive"],
                "optimizer": "adamw", "lr": 1e-3, "max_epochs": 1, "batch_size": 3,
                "varlen_strategy": "unpadding", "precision": "bf16-mixed", "device_count": fabric.world_size,
                "save_dir": tmp_dir, "run_name": f"shard_{modality}", "logger": ["memory"],
                "save_every_n_steps": 0, "log_speed_every_n_steps": 0,
            },
        })
        if modality == "chunked_tokens":
            trainer = MatformerTrainer(cfg, device="cuda", fabric=fabric)
            seen = []
            seen_docs = set()
            wrapper = trainer.runtime.unwrap_for_inference(trainer.model)
            orig_ts = wrapper.training_step

            def _spy(batch, batch_idx=None, _seen=seen, _docs=seen_docs, _orig=orig_ts):
                _seen.extend(_extract_batch_seqs(batch))
                for m in (batch.attributes.get("metadata") or []):
                    if isinstance(m, dict) and "doc_id" in m:
                        _docs.add(m["doc_id"])
                return _orig(batch, batch_idx)

            wrapper.training_step = _spy
            trainer.run(save_at_end=False)
            results[f"mdat_{modality}"] = [list(s) for s in seen]
            results[f"mdat_{modality}_docs"] = sorted(seen_docs)
            results[f"mdat_{modality}_steps"] = trainer.step
        else:
            dm = cfg.training.data.instantiate(runtime=None)
            dm.setup()
            docs = [item["object"]["data"] for item in dm.mdat if not item.get("worker_has_finished")]
            results["mdat_document"] = docs
            results["mdat_document_len"] = len(dm)

    # 2. Lazy uneven rows (5 rows, batch_size=2 -> rank 0 gets 2 batches, rank 1 gets 1 batch)
    cfg_lazy = MatformerConfigs.create_configs(stdin={
        "model": _ddp_model_dict(),
        "tokenizer": _ddp_tokenizer_dict(),
        "data": [{
            "name": "train", "type": "lazy", "file_format": "jsonl",
            "data_root": lazy_path, "text_column": "input_ids",
            "task": "lm", "tokenize": False, "max_seq_len": 16,
            "varlen_strategy": "unpadding", "batch_size": 2, "precompute_len": True,
        }],
        "training": {
            "ref_data": "train", "learning_signals": ["autoregressive"],
            "optimizer": "adamw", "lr": 1e-3, "max_epochs": 1, "batch_size": 2,
            "varlen_strategy": "unpadding", "precision": "bf16-mixed", "device_count": fabric.world_size,
            "save_dir": tmp_dir, "run_name": "shard_lazy", "logger": ["memory"],
            "save_every_n_steps": 0, "log_speed_every_n_steps": 0,
        },
    })
    trainer_l = MatformerTrainer(cfg_lazy, device="cuda", fabric=fabric)
    seen_lazy = []
    w_l = trainer_l.runtime.unwrap_for_inference(trainer_l.model)
    orig_l = w_l.training_step

    def _spy_l(batch, batch_idx=None):
        seen_lazy.extend(_extract_batch_seqs(batch))
        return orig_l(batch, batch_idx)

    w_l.training_step = _spy_l
    trainer_l.run(save_at_end=False)
    results["lazy"] = [list(s) for s in seen_lazy]
    results["lazy_steps"] = trainer_l.step

    # 3. GenerativeDataModule MUST fail loudly under multi-GPU
    gen_err = None
    try:
        gcfg = GenerativeDataModuleConfig(
            engine="python",
            program="def generate(index): return f'sample {index}'",
            num_samples=8,
            tokenize=False,
        )
        GenerativeDataModule(gcfg).setup()
    except ValueError as exc:
        gen_err = str(exc)
    results["generative_error"] = gen_err

    gathered = [None] * fabric.world_size
    dist.gather_object(results, gathered if fabric.is_global_zero else None, dst=0)
    if fabric.is_global_zero:
        Path(tmp_dir, "sharding_out.json").write_text(json.dumps(gathered))


def test_ddp_dataloader_sharding_and_generative_guard(tmp_path, monkeypatch):
    """[B] Verify disjoint per-rank data and 100% coverage for MDAT & Lazy, and multi-GPU rejection for Generative."""
    mdat_dir = _build_multi_chunk_dataset(tmp_path, monkeypatch, n_docs=10, chunk_size=16, name="shard_mdat")
    # Single-rank MDAT references
    from matformer.data.mdat import MDatContainer
    ref_c = MDatContainer.load_dataset(mdat_dir, readonly=True, prefetch_buffer=0)
    ref_c.set_view("default")
    ref_c.set_strategy("char16", max_seq_len=16)
    ref_c.set_iteration_modality("chunked_tokens")
    ref_chunks = Counter(tuple(x["object"]) for x in ref_c)
    ref_c.set_iteration_modality("document")
    ref_docs = Counter(x["object"]["data"] for x in ref_c)
    ref_c.close()

    lazy_path = _write_tok_jsonl(tmp_path / "uneven_5.jsonl", n_rows=5, seq_len=8)
    ref_lazy = Counter(tuple(json.loads(ln)["input_ids"]) for ln in lazy_path.read_text().splitlines())

    _launch_ddp(2, _worker_sharding_ddp, mdat_dir, str(lazy_path), str(tmp_path))
    r0, r1 = json.loads((tmp_path / "sharding_out.json").read_text())

    # MDAT chunked_tokens: disjoint documents per rank + exact 100% chunk union (even with mixed real+dummy tail batch!)
    s0, s1 = [tuple(x) for x in r0["mdat_chunked_tokens"]], [tuple(x) for x in r1["mdat_chunked_tokens"]]
    assert s0 and s1
    assert set(r0["mdat_chunked_tokens_docs"]).isdisjoint(set(r1["mdat_chunked_tokens_docs"]))
    assert len(set(r0["mdat_chunked_tokens_docs"]) | set(r1["mdat_chunked_tokens_docs"])) == 10
    assert Counter(s0 + s1) == ref_chunks
    assert r0["mdat_chunked_tokens_steps"] == r1["mdat_chunked_tokens_steps"]

    # MDAT document modality: disjoint + exact union + per-rank __len__ == ceil(10/2) == 5
    assert set(r0["mdat_document"]).isdisjoint(set(r1["mdat_document"]))
    assert Counter(r0["mdat_document"] + r1["mdat_document"]) == ref_docs
    assert r0["mdat_document_len"] == 5 and r1["mdat_document_len"] == 5

    # Lazy uneven (5 rows, bs=2 -> 2 vs 1 batches): disjoint + 100% coverage (last batch NOT dropped!) + no deadlock
    l0, l1 = [tuple(x) for x in r0["lazy"]], [tuple(x) for x in r1["lazy"]]
    assert len(l0) == 3 and len(l1) == 2
    assert set(l0).isdisjoint(set(l1))
    assert Counter(l0 + l1) == ref_lazy
    assert r0["lazy_steps"] == r1["lazy_steps"] == 2

    # Generative forbidden on multi-GPU with clear guidance to convert to MDAT
    assert r0["generative_error"] and "MDAT" in r0["generative_error"]
    assert r1["generative_error"] and "MDAT" in r1["generative_error"]


# ── C. Exact Interrupt & Resume under DDP (MDAT mid-epoch + epoch boundary + opt/LR/tqdm) ──────

def _worker_resume_ddp(fabric: Fabric, mdat_dir: str, tmp_dir: str, phase: str, max_steps: int | None,
                       max_epochs: int, ckpt_path: str | None, out_name: str):
    _set_fast_sdpa_env()
    cfg = MatformerConfigs.create_configs(stdin={
        "model": _ddp_model_dict(),
        "tokenizer": _ddp_tokenizer_dict(),
        "data": [{
            "name": "train", "type": "mdat", "data_root": mdat_dir,
            "mdat_view": "default", "mdat_strategy": "char16",
            "iteration_modality": "chunked_tokens", "max_seq_len": 16, "batch_size": 2,
        }],
        "training": {
            "ref_data": "train", "learning_signals": ["autoregressive"],
            "optimizer": "adamw", "lr": 1e-3, "final_lr": 1e-4, "lr_scheduling": True,
            "warmup_steps_fraction": 0.2, "hold_steps_fraction": 0.2,
            "accumulate_grad_batches": 2, "max_epochs": max_epochs, "max_steps": max_steps,
            "batch_size": 2, "varlen_strategy": "unpadding", "precision": "bf16-mixed",
            "device_count": fabric.world_size, "save_dir": tmp_dir, "run_name": f"resume_{phase}",
            "checkpoint": ckpt_path, "logger": ["tqdm", "memory"],
            "save_every_n_steps": 0, "save_every_n_epochs": 1, "save_what": "model",
            "log_speed_every_n_steps": 0, "seed": 27,
        },
    })
    trainer = MatformerTrainer(cfg, device="cuda", fabric=fabric)
    initial_step = trainer.step
    initial_epoch = trainer.epoch
    initial_lr = float(trainer.optimizers[0].param_groups[0]["lr"])
    sched_last_epoch = int(trainer.schedulers[0].last_epoch) if trainer.schedulers else -1
    opt_raw = getattr(trainer.optimizers[0], "_optimizer", trainer.optimizers[0])
    opt_steps = [int(st["step"].item()) if torch.is_tensor(st.get("step")) else int(st.get("step", 0))
                 for st in opt_raw.state.values()]
    tqdm_bars = [b for b in trainer.logger._bars if hasattr(b, "_bar")]
    bar_initial = int(getattr(tqdm_bars[0]._bar, "initial", -1)) if tqdm_bars else -1
    bar_total = int(tqdm_bars[0]._bar.total) if (tqdm_bars and getattr(tqdm_bars[0]._bar, "total", None) is not None) else -1

    seen_by_epoch: dict[int, list] = {}
    lrs_logged: list[tuple[int, float]] = []
    wrapper = trainer.runtime.unwrap_for_inference(trainer.model)
    orig_ts = wrapper.training_step

    def _spy(batch, batch_idx=None):
        seen_by_epoch.setdefault(trainer.epoch, []).extend([list(s) for s in _extract_batch_seqs(batch)])
        if batch_idx % 2 == 0:
            lrs_logged.append((trainer.step, float(trainer.optimizers[0].param_groups[0]["lr"])))
        return orig_ts(batch, batch_idx)

    wrapper.training_step = _spy
    save_target = str(Path(tmp_dir) / f"{out_name}.ckpt")
    trainer.run(save_at_end=True, force_model_save_dir=save_target)

    rec = {
        "rank": fabric.global_rank,
        "initial_step": initial_step,
        "initial_epoch": initial_epoch,
        "initial_lr": initial_lr,
        "sched_last_epoch": sched_last_epoch,
        "opt_steps": opt_steps,
        "bar_initial": bar_initial,
        "bar_total": bar_total,
        "final_step": trainer.step,
        "final_epoch": trainer.epoch,
        "final_lr": float(trainer.optimizers[0].param_groups[0]["lr"]),
        "seen_by_epoch": seen_by_epoch,
        "lrs_logged": lrs_logged,
        "synced_weights": _weights_identical_across_ranks(fabric, trainer.model),
        "ckpt_path": save_target,
    }
    gathered = [None] * fabric.world_size
    dist.gather_object(rec, gathered if fabric.is_global_zero else None, dst=0)
    if fabric.is_global_zero:
        Path(tmp_dir, f"{out_name}.json").write_text(json.dumps(gathered))


def test_ddp_mdat_exact_interrupt_and_resume(tmp_path, monkeypatch):
    """[C] Mid-epoch + end-of-epoch DDP interrupt/resume: zero MDAT data loss, exact optimizer/LR/tqdm state."""
    mdat_dir = _build_multi_chunk_dataset(tmp_path, monkeypatch, n_docs=12, chunk_size=16, name="resume_mdat")
    from matformer.data.mdat import MDatContainer
    ref_c = MDatContainer.load_dataset(mdat_dir, readonly=True, prefetch_buffer=0)
    ref_c.set_view("default")
    ref_c.set_strategy("char16", max_seq_len=16)
    ref_c.set_iteration_modality("chunked_tokens")
    ref_chunks = Counter(tuple(x["object"]) for x in ref_c)
    ref_c.close()

    # Phase 1: interrupt mid-epoch at max_steps=2 (with accum=2, bs=2 -> 4 chunks/rank consumed mid-doc!)
    _launch_ddp(2, _worker_resume_ddp, mdat_dir, str(tmp_path), "p1", 2, 2, None, "p1")
    p1 = json.loads((tmp_path / "p1.json").read_text())
    assert p1[0]["final_step"] == p1[1]["final_step"] == 2
    assert p1[0]["final_epoch"] == p1[1]["final_epoch"] == 0
    p1_ckpt = p1[0]["ckpt_path"]
    blob1 = torch.load(p1_ckpt, map_location="cpu", weights_only=False)
    assert blob1["training_meta"]["world_size"] == 2
    assert blob1["training_meta"]["epoch_finished"] is False
    assert len(blob1["datamodule"]["per_rank"]) == 2
    assert len(blob1["training_meta"]["rng_state"]) == 2

    # Phase 2: resume mid-epoch from p1_ckpt and finish epoch 0 + epoch 1 (max_epochs=2)
    _launch_ddp(2, _worker_resume_ddp, mdat_dir, str(tmp_path), "p2", None, 2, p1_ckpt, "p2")
    p2 = json.loads((tmp_path / "p2.json").read_text())
    for r in p2:
        assert r["initial_step"] == 2
        assert r["initial_epoch"] == 0
        assert r["sched_last_epoch"] == 2
        assert r["initial_lr"] == pytest.approx(p1[0]["final_lr"], rel=1e-6)
        assert r["opt_steps"] and all(s == 2 for s in r["opt_steps"])
        assert r["final_epoch"] == 2
        assert r["synced_weights"]
    # Rank 0 tqdm resumed from step=2 with total_steps > 2
    assert p2[0]["bar_initial"] == 2 and p2[0]["bar_total"] > 2

    # Epoch 0: p1 + p2 == 100% exact single-rank multiset (zero loss, zero duplication!)
    ep0_p1 = [tuple(x) for r in p1 for x in r["seen_by_epoch"].get("0", [])]
    ep0_p2 = [tuple(x) for r in p2 for x in r["seen_by_epoch"].get("0", [])]
    assert Counter(ep0_p1 + ep0_p2) == ref_chunks

    # Epoch 1: restarted cleanly from doc 0 and saw 100% of dataset!
    ep1_p2 = [tuple(x) for r in p2 for x in r["seen_by_epoch"].get("1", [])]
    assert Counter(ep1_p2) == ref_chunks

    # Phase 3: verify end-of-epoch checkpoint (epoch_finished=True) resumes cleanly into next epoch without skipping it!
    _launch_ddp(2, _worker_resume_ddp, mdat_dir, str(tmp_path), "ep1_end", None, 1, None, "ep1_end")
    ep1_end = json.loads((tmp_path / "ep1_end.json").read_text())
    ep1_ckpt = ep1_end[0]["ckpt_path"]
    blob_end = torch.load(ep1_ckpt, map_location="cpu", weights_only=False)
    assert blob_end["training_meta"]["epoch_finished"] is True
    assert blob_end["datamodule"] is None and blob_end["epoch"] == 1

    _launch_ddp(2, _worker_resume_ddp, mdat_dir, str(tmp_path), "ep2_cont", None, 2, ep1_ckpt, "ep2_cont")
    ep2_cont = json.loads((tmp_path / "ep2_cont.json").read_text())
    assert ep2_cont[0]["initial_epoch"] == 1 and ep2_cont[0]["final_epoch"] == 2
    ep2_seen = [tuple(x) for r in ep2_cont for x in r["seen_by_epoch"].get("1", [])]
    assert Counter(ep2_seen) == ref_chunks


# ── D. Hard Distributed Edge Cases (0-batch rank, 0-target mask, NaN/OOM on 1 rank, Stochastic, Freeze, Partition) ──

def _worker_edge_cases_ddp(fabric: Fabric, mdat_dir: str, one_row_path: str, edge_path: str, tmp_dir: str):
    _set_fast_sdpa_env()
    out: dict = {}

    # 1. 1-sample dataset across 2 ranks -> rank 1 gets 0 real batches (no deadlock!)
    cfg1 = MatformerConfigs.create_configs(stdin={
        "model": _ddp_model_dict(),
        "tokenizer": _ddp_tokenizer_dict(),
        "data": [{
            "name": "train", "type": "lazy", "file_format": "jsonl",
            "data_root": one_row_path, "text_column": "input_ids",
            "task": "lm", "tokenize": False, "max_seq_len": 16,
            "varlen_strategy": "unpadding", "batch_size": 2, "precompute_len": True,
        }],
        "training": {
            "ref_data": "train", "learning_signals": ["autoregressive"],
            "optimizer": "adamw", "lr": 1e-3, "max_epochs": 1, "batch_size": 2,
            "varlen_strategy": "unpadding", "precision": "bf16-mixed", "device_count": fabric.world_size,
            "save_dir": tmp_dir, "run_name": "edge_one_row", "logger": ["memory"],
            "save_every_n_steps": 0, "log_speed_every_n_steps": 0,
        },
    })
    t1 = MatformerTrainer(cfg1, device="cuda", fabric=fabric)
    t1.run(save_at_end=False)
    out["one_row_step"] = t1.step
    out["one_row_synced"] = _weights_identical_across_ranks(fabric, t1.model)

    # 2. StochasticSelector sync + 0-masked-target on rank 1 + single-rank NaN/exception guard + FreezeConfig
    cfg2 = MatformerConfigs.create_configs(stdin={
        "model": _ddp_model_dict(is_causal=False, training_objective="hybrid"),
        "tokenizer": _ddp_tokenizer_dict(),
        "masking": {
            "masked_substitution_rate": 0.0 if fabric.global_rank == 1 else 0.3,
            "cloze_probability": 0.8, "random_probability": 0.1, "same_probability": 0.1,
        },
        "data": [{
            "name": "train", "type": "lazy", "file_format": "jsonl",
            "data_root": edge_path, "text_column": "input_ids",
            "task": "lm", "tokenize": False, "max_seq_len": 16,
            "varlen_strategy": "unpadding", "batch_size": 2, "precompute_len": True,
        }],
        "training": {
            "ref_data": "train",
            "learning_signal_selector": "stochastic",
            "learning_signals": ["masked", "autoregressive"],
            "selector_config": {"weights": [0.5, 0.5]},
            "freeze_config": {"freeze": ["param:*embed*"], "unfreeze": []},
            "optimizer": "adamw", "lr": 1e-3, "max_epochs": 1, "batch_size": 2,
            "varlen_strategy": "unpadding", "precision": "bf16-mixed", "device_count": fabric.world_size,
            "save_dir": tmp_dir, "run_name": "edge_guards", "logger": ["memory"],
            "save_every_n_steps": 0, "log_speed_every_n_steps": 0, "seed": 42,
        },
    })
    t2 = MatformerTrainer(cfg2, device="cuda", fabric=fabric)
    w2 = t2.runtime.unwrap_for_inference(t2.model)
    # Intentionally diverge local CPU RNGs between ranks to prove StochasticSelector broadcasts signal choice!
    torch.manual_seed(1000 + fabric.global_rank * 777)

    picked_signals: dict[str, str] = {}
    orig_pick = w2.learning_signal_selector.pick

    def _spy_pick(batch, batch_idx=None):
        chosen = orig_pick(batch, batch_idx)
        picked_signals[str(batch_idx)] = type(chosen[0]).__name__
        return chosen

    w2.learning_signal_selector.pick = _spy_pick

    # Inject a NaN loss on rank 1 at batch_idx=1 and a caught RuntimeError on rank 1 at batch_idx=2
    orig_ts2 = w2.training_step
    embed_before = next(p for n, p in w2.named_parameters() if not p.requires_grad).detach().clone()

    def _faulty_ts(batch, batch_idx=None):
        if fabric.global_rank == 1 and batch_idx == 1:
            return w2._zero_loss() + float("nan")
        if fabric.global_rank == 1 and batch_idx == 2:
            return w2._handle_exception(RuntimeError("simulated rank-1 transient failure"))
        return orig_ts2(batch, batch_idx)

    w2.training_step = _faulty_ts
    t2.run(save_at_end=False)

    all_finite = all(torch.isfinite(p).all().item() for p in w2.parameters())
    embed_unchanged = torch.equal(embed_before, next(p for n, p in w2.named_parameters() if not p.requires_grad).detach())
    out["picked_signals"] = picked_signals
    out["edge_steps"] = t2.step
    out["all_finite"] = all_finite
    out["embed_unchanged"] = embed_unchanged
    out["edge_synced"] = _weights_identical_across_ranks(fabric, t2.model)

    # 3. All-frozen model must fail loudly with ValueError
    all_frozen_err = None
    try:
        cfg_frozen = MatformerConfigs.create_configs(stdin={
            "model": _ddp_model_dict(),
            "tokenizer": _ddp_tokenizer_dict(),
            "data": [{
                "name": "train", "type": "lazy", "file_format": "jsonl",
                "data_root": one_row_path, "text_column": "input_ids",
                "task": "lm", "tokenize": False, "max_seq_len": 16,
                "varlen_strategy": "unpadding", "batch_size": 2,
            }],
            "training": {
                "ref_data": "train", "learning_signals": ["autoregressive"],
                "freeze_config": {"freeze": ["all"], "unfreeze": []},
                "optimizer": "adamw", "lr": 1e-3, "max_epochs": 1, "batch_size": 2,
                "precision": "bf16-mixed", "device_count": fabric.world_size,
                "save_dir": tmp_dir, "run_name": "edge_frozen", "logger": ["memory"],
            },
        })
        MatformerTrainer(cfg_frozen, device="cuda", fabric=fabric)
    except ValueError as exc:
        all_frozen_err = str(exc)
    out["all_frozen_err"] = all_frozen_err

    # 4. Concurrent MDAT partition view creation across ranks (no SQLite/shuffle race!)
    cfg_part = MatformerConfigs.create_configs(stdin={
        "model": _ddp_model_dict(),
        "tokenizer": _ddp_tokenizer_dict(),
        "data": [{
            "name": "train", "type": "mdat", "data_root": mdat_dir,
            "mdat_view": "default", "mdat_strategy": "char16",
            "iteration_modality": "chunked_tokens", "max_seq_len": 16, "batch_size": 2,
            "partition_start": 0, "partition_end": 6,
        }],
        "training": {
            "ref_data": "train", "learning_signals": ["autoregressive"],
            "optimizer": "adamw", "lr": 1e-3, "max_epochs": 1, "batch_size": 2,
            "varlen_strategy": "unpadding", "precision": "bf16-mixed", "device_count": fabric.world_size,
            "save_dir": tmp_dir, "run_name": "edge_part", "logger": ["memory"],
            "save_every_n_steps": 0, "log_speed_every_n_steps": 0,
        },
    })
    t_part = MatformerTrainer(cfg_part, device="cuda", fabric=fabric)
    t_part.run(save_at_end=False)
    out["part_steps"] = t_part.step

    gathered = [None] * fabric.world_size
    dist.gather_object(out, gathered if fabric.is_global_zero else None, dst=0)
    if fabric.is_global_zero:
        Path(tmp_dir, "edge_out.json").write_text(json.dumps(gathered))


def test_ddp_hard_edge_cases(tmp_path, monkeypatch):
    """[D] 0-batch rank, 0-masked-target, single-rank NaN & transient exception guard, StochasticSelector sync, freeze, partition race."""
    mdat_dir = _build_multi_chunk_dataset(tmp_path, monkeypatch, n_docs=8, chunk_size=16, name="edge_mdat")
    one_row = _write_tok_jsonl(tmp_path / "one_row.jsonl", n_rows=1, seq_len=8)
    # 20 rows -> 10/rank -> 5 batches/rank (batches 1 & 2 fault on rank 1 -> 3 clean steps executed)
    edge_rows = _write_tok_jsonl(tmp_path / "edge_rows.jsonl", n_rows=20, seq_len=8)

    _launch_ddp(2, _worker_edge_cases_ddp, mdat_dir, str(one_row), str(edge_rows), str(tmp_path))
    r0, r1 = json.loads((tmp_path / "edge_out.json").read_text())

    # 1. 0-batch rank completed without deadlock & identical weights
    assert r0["one_row_step"] == r1["one_row_step"] == 1
    assert r0["one_row_synced"] and r1["one_row_synced"]

    # 2. StochasticSelector picked IDENTICAL signals on every shared step despite diverged local RNGs
    common_batches = set(r0["picked_signals"]) & set(r1["picked_signals"])
    assert len(common_batches) >= 3
    for b in common_batches:
        assert r0["picked_signals"][b] == r1["picked_signals"][b]
    # 5 batches minus 2 guarded faulty batches (NaN + RuntimeError on rank 1) = 3 valid optimizer steps
    assert r0["edge_steps"] == r1["edge_steps"] == 3
    assert r0["all_finite"] and r1["all_finite"]
    assert r0["embed_unchanged"] and r1["embed_unchanged"]
    assert r0["edge_synced"] and r1["edge_synced"]

    # 3. All-frozen model blocked cleanly
    assert r0["all_frozen_err"] and "no trainable parameters" in r0["all_frozen_err"]
    assert r1["all_frozen_err"] and "no trainable parameters" in r1["all_frozen_err"]

    # 4. Partition view created concurrently without race
    assert r0["part_steps"] == r1["part_steps"] >= 1


# ── E. Changing World Size on Resume (Expansion & Contraction: 2->4->2 on 4 GPUs, 1->2->1 on 2 GPUs) ──

def _worker_world_change_ddp(fabric: Fabric, data_kind: str, data_path: str, tmp_dir: str,
                             phase: str, max_steps: int | None, ckpt_path: str | None, out_name: str):
    _set_fast_sdpa_env()
    if data_kind == "mdat":
        data_entry = {
            "name": "train", "type": "mdat", "data_root": data_path,
            "mdat_view": "default", "mdat_strategy": "char16",
            "iteration_modality": "chunked_tokens", "max_seq_len": 16, "batch_size": 2,
        }
    else:
        data_entry = {
            "name": "train", "type": "lazy", "file_format": "jsonl",
            "data_root": data_path, "text_column": "input_ids",
            "task": "lm", "tokenize": False, "max_seq_len": 16,
            "varlen_strategy": "unpadding", "batch_size": 2, "precompute_len": True,
        }
    cfg = MatformerConfigs.create_configs(stdin={
        "model": _ddp_model_dict(),
        "tokenizer": _ddp_tokenizer_dict(),
        "data": [data_entry],
        "training": {
            "ref_data": "train", "learning_signals": ["autoregressive"],
            "optimizer": "adamw", "lr": 1e-3, "final_lr": 1e-4, "lr_scheduling": True,
            "max_epochs": 1, "max_steps": max_steps, "batch_size": 2,
            "varlen_strategy": "unpadding", "precision": "bf16-mixed",
            "device_count": fabric.world_size, "save_dir": tmp_dir,
            "run_name": f"wc_{data_kind}_{phase}", "checkpoint": ckpt_path,
            "logger": ["memory"], "save_every_n_steps": 0, "save_what": "model",
            "log_speed_every_n_steps": 0, "seed": 27,
        },
    })
    trainer = MatformerTrainer(cfg, device="cuda", fabric=fabric)
    seen = []
    w = trainer.runtime.unwrap_for_inference(trainer.model)
    orig_ts = w.training_step

    def _spy(batch, batch_idx=None):
        seen.extend([list(s) for s in _extract_batch_seqs(batch)])
        return orig_ts(batch, batch_idx)

    w.training_step = _spy
    save_target = str(Path(tmp_dir) / f"{out_name}.ckpt")
    trainer.run(save_at_end=True, force_model_save_dir=save_target)

    rec = {
        "rank": fabric.global_rank,
        "world_size": fabric.world_size,
        "total_steps": trainer.total_steps,
        "final_step": trainer.step,
        "final_epoch": trainer.epoch,
        "seen": seen,
        "all_finite": all(torch.isfinite(p).all().item() for p in w.parameters()),
        "synced_weights": _weights_identical_across_ranks(fabric, trainer.model) if fabric.world_size > 1 else True,
        "ckpt_path": save_target,
    }
    if fabric.world_size > 1:
        gathered = [None] * fabric.world_size
        dist.gather_object(rec, gathered if fabric.is_global_zero else None, dst=0)
    else:
        gathered = [rec]
    if fabric.is_global_zero:
        Path(tmp_dir, f"{out_name}.json").write_text(json.dumps(gathered))


@pytest.mark.parametrize("data_kind", ["mdat", "lazy"])
def test_ddp_world_size_change_expansion_and_contraction(tmp_path, monkeypatch, data_kind):
    """[E] Chained world-size change on real CUDA DDP: 2 -> 4 -> 2 (on >=4 GPUs) or 1 -> 2 -> 1 (on 2-3 GPUs)
    with zero data loss, zero duplication, reconciled total_steps/LR, and synchronized weights."""
    if data_kind == "mdat":
        data_path = _build_multi_chunk_dataset(tmp_path, monkeypatch, n_docs=18, chunk_size=16, name="wc_mdat")
        from matformer.data.mdat import MDatContainer
        ref_c = MDatContainer.load_dataset(data_path, readonly=True, prefetch_buffer=0)
        ref_c.set_view("default")
        ref_c.set_strategy("char16", max_seq_len=16)
        ref_c.set_iteration_modality("chunked_tokens")
        ref = Counter(tuple(x["object"]) for x in ref_c)
        ref_c.close()
    else:
        p = _write_tok_jsonl(tmp_path / "wc_lazy.jsonl", n_rows=37, seq_len=10)
        data_path = str(p)
        ref = Counter(tuple(json.loads(ln)["input_ids"]) for ln in p.read_text().splitlines())

    w1, w2, w3 = (2, 4, 2) if _N_GPUS >= 4 else (1, 2, 1)

    # Phase 1 (w1 GPUs): 2 steps mid-epoch
    _launch_ddp(w1, _worker_world_change_ddp, data_kind, data_path, str(tmp_path), "p1", 2, None, f"{data_kind}_p1")
    r_p1 = json.loads((tmp_path / f"{data_kind}_p1.json").read_text())
    ckpt1 = r_p1[0]["ckpt_path"]
    assert r_p1[0]["final_step"] == 2 and r_p1[0]["final_epoch"] == 0

    # Phase 2 (expansion -> w2 GPUs): 1 step (total step -> 3)
    _launch_ddp(w2, _worker_world_change_ddp, data_kind, data_path, str(tmp_path), "p2", 3, ckpt1, f"{data_kind}_p2")
    r_p2 = json.loads((tmp_path / f"{data_kind}_p2.json").read_text())
    ckpt2 = r_p2[0]["ckpt_path"]
    assert r_p2[0]["final_step"] == 3 and r_p2[0]["final_epoch"] == 0
    assert all(r["all_finite"] and r["synced_weights"] for r in r_p2)

    # Phase 3 (contraction -> w3 GPUs): drain remaining epoch cleanly (no max_steps -> tests reconciled total_steps!)
    _launch_ddp(w3, _worker_world_change_ddp, data_kind, data_path, str(tmp_path), "p3", None, ckpt2, f"{data_kind}_p3")
    r_p3 = json.loads((tmp_path / f"{data_kind}_p3.json").read_text())
    assert r_p3[0]["final_epoch"] == 1
    assert r_p3[0]["final_step"] > 3
    assert all(r["all_finite"] and r["synced_weights"] for r in r_p3)

    all_seen = [
        tuple(seq)
        for phase_res in (r_p1, r_p2, r_p3)
        for r in phase_res
        for seq in r["seen"]
    ]
    assert Counter(all_seen) == ref, (
        f"{data_kind} {w1}->{w2}->{w3}: missing={ref - Counter(all_seen)}, extra={Counter(all_seen) - ref}"
    )


# ── F. Dynamic accumulate_grad + batch_size: auto + Muon world-size resume + RunDB resume log ──

def _worker_dynamic_accum_rundb(
    fabric: Fabric,
    mdat_dir: str,
    save_dir: str,
    db_path: str,
    phase: str,
    batch_size,
    accum,
    target_tok: int | None,
    max_steps: int | None,
    start_from_scratch: bool,
    out_json: str,
):
    _set_fast_sdpa_env()
    m_dict = _ddp_model_dict()
    m_dict.update({"hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4})
    m_dict["default_layer"]["attention"]["num_attention_heads"] = 4

    t_cfg = {
        "ref_data": "train",
        "learning_signals": ["autoregressive"],
        "optimizer": "muon",
        "lr": 1e-3,
        "final_lr": 1e-4,
        "lr_scheduling": True,
        "max_epochs": 1,
        "max_steps": max_steps,
        "batch_size": batch_size,
        "accumulate_grad_batches": accum,
        "auto_resize_accum": True,
        "varlen_strategy": "unpadding",
        "precision": "bf16-mixed",
        "device_count": fabric.world_size,
        "save_dir": save_dir,
        "project_name": "ddp_dyn_proj",
        "run_name": "ddp_dyn_run",
        "log_db": db_path,
        "start_from_scratch": start_from_scratch,
        "logger": ["sqlite", "jsonl", "tqdm"],
        "save_every_n_steps": 0,
        "save_what": "model",
        "log_speed_every_n_steps": 0,
        "seed": 27,
    }
    if target_tok is not None:
        t_cfg["target_tok_per_batch"] = target_tok

    cfg = MatformerConfigs.create_configs(stdin={
        "model": m_dict,
        "tokenizer": _ddp_tokenizer_dict(),
        "data": [{
            "name": "train", "type": "mdat", "data_root": mdat_dir,
            "mdat_view": "default", "mdat_strategy": "char16",
            "iteration_modality": "chunked_tokens", "max_seq_len": 16, "batch_size": 2,
        }],
        "training": t_cfg,
    })

    # Capture stdout on rank 0 to verify startup dynamic-accum notice and missing-RunDB warning
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf) if fabric.is_global_zero else contextlib.nullcontext():
        trainer = MatformerTrainer(cfg, device="cuda", fabric=fabric)

    init_step = trainer.step
    resolved_bs = int(trainer.configs.training.batch_size)
    resolved_acc = int(trainer.configs.training.accumulate_grad_batches)
    global_tok = trainer._global_tok_per_batch()
    run_uid = trainer.run_uid
    resuming_log = trainer._resuming_log
    tqdm_bars = [b for b in trainer.logger._bars if hasattr(b, "_bar")]
    bar_initial = int(getattr(tqdm_bars[0]._bar, "initial", -1)) if tqdm_bars else -1
    opt_raw = getattr(trainer.optimizers[0], "_optimizer", trainer.optimizers[0])
    muon_has_bufs = any("momentum_buffer" in st or "moment1" in st for st in opt_raw.state.values())
    muon_devs = sorted({
        str(v.device.type)
        for st in opt_raw.state.values()
        for v in st.values()
        if torch.is_tensor(v)
    })

    seen = []
    w = trainer.runtime.unwrap_for_inference(trainer.model)
    orig_ts = w.training_step

    def _spy(batch, batch_idx=None):
        seen.extend([list(s) for s in _extract_batch_seqs(batch)])
        return orig_ts(batch, batch_idx)

    w.training_step = _spy
    trainer.run(save_at_end=True)

    rec = {
        "rank": fabric.global_rank,
        "world_size": fabric.world_size,
        "init_step": init_step,
        "final_step": trainer.step,
        "final_epoch": trainer.epoch,
        "resolved_bs": resolved_bs,
        "resolved_acc": resolved_acc,
        "global_tok": global_tok,
        "run_uid": run_uid,
        "resuming_log": resuming_log,
        "version": int(trainer.configs.training.version),
        "bar_initial": bar_initial,
        "muon_has_bufs": muon_has_bufs,
        "muon_devs": muon_devs,
        "seen": seen,
        "all_finite": all(torch.isfinite(p).all().item() for p in w.parameters()),
        "synced_weights": _weights_identical_across_ranks(fabric, trainer.model) if fabric.world_size > 1 else True,
        "stdout": buf.getvalue() if fabric.is_global_zero else "",
    }
    gathered = [None] * fabric.world_size
    dist.gather_object(rec, gathered if fabric.is_global_zero else None, dst=0)
    if fabric.is_global_zero:
        Path(out_json).write_text(json.dumps(gathered))


def test_ddp_dynamic_accum_auto_batch_rundb_resume_and_muon_scaling(tmp_path, monkeypatch):
    """[E+] Dynamic accumulate_grad_batches + batch_size: auto + auto_resize_accum across world-size
    changes (2->4->2 on >=4 GPUs, 1->2->1 on 2-3 GPUs) with Muon optimizer, TQDMBar, and RunDB UUID resume."""
    from matformer.data.mdat import MDatContainer
    from matformer.logging.run_db import RunDB

    mdat_dir = _build_multi_chunk_dataset(tmp_path, monkeypatch, n_docs=24, chunk_size=16, name="dyn_mdat")
    ref_c = MDatContainer.load_dataset(mdat_dir, readonly=True, prefetch_buffer=0)
    ref_c.set_view("default")
    ref_c.set_strategy("char16", max_seq_len=16)
    ref_c.set_iteration_modality("chunked_tokens")
    ref = Counter(tuple(x["object"]) for x in ref_c)
    ref_c.close()

    save_dir = str(tmp_path / "ckpts")
    db_main = str(tmp_path / "main.db")
    db_other = str(tmp_path / "other_server.db")
    w1, w2, w3 = (2, 4, 2) if _N_GPUS >= 4 else (1, 2, 1)

    # Phase 1 (w1 GPUs): dynamic accum targeting 256 tokens/batch -> bs=2, seq=16, w1=2 -> accum=4 (or w1=1 -> accum=8)
    p1_json = str(tmp_path / "dyn_p1.json")
    _launch_ddp(
        w1, _worker_dynamic_accum_rundb,
        mdat_dir, save_dir, db_main, "p1", 2, "dynamic", 256, 2, False, p1_json,
    )
    r_p1 = json.loads(Path(p1_json).read_text())
    uid1 = r_p1[0]["run_uid"]
    assert uid1 and r_p1[0]["resuming_log"] is False
    assert r_p1[0]["resolved_acc"] == (4 if w1 == 2 else 8)
    assert r_p1[0]["global_tok"] == 256
    assert "setting accumulate_grad_batches=" in r_p1[0]["stdout"]

    # Phase 2 (w2 GPUs): auto-resume with batch_size='auto' + auto_resize_accum=True (no explicit 'dynamic'!)
    p2_json = str(tmp_path / "dyn_p2.json")
    _launch_ddp(
        w2, _worker_dynamic_accum_rundb,
        mdat_dir, save_dir, db_main, "p2", "auto", 4, None, 3, False, p2_json,
    )
    r_p2 = json.loads(Path(p2_json).read_text())
    assert r_p2[0]["run_uid"] == uid1 and r_p2[0]["resuming_log"] is True
    assert r_p2[0]["init_step"] == 2 and r_p2[0]["bar_initial"] == 2
    assert r_p2[0]["resolved_bs"] >= 1
    assert all(r["muon_has_bufs"] and r["muon_devs"] == ["cuda"] for r in r_p2)
    assert all(r["all_finite"] and r["synced_weights"] for r in r_p2)
    # RunDB re-attached to the exact same run_uid (still 1 run!) and logged the resume event + annotation
    with RunDB(db_main) as db:
        assert len(db.runs()) == 1
        resumes = db.resumes(uid1)
        assert len(resumes) == 1
        assert resumes[0]["step"] == 2 and resumes[0]["prev_world_size"] == w1 and resumes[0]["world_size"] == w2
        assert resumes[0]["attached_existing"] is True
        assert len(db.annotations(uid1, kind="resume")) == 1

    # Phase 3 (w3 GPUs, bs=2, NEW empty RunDB simulating server switch): auto-resizes accum back to match 256 tok/batch
    p3_json = str(tmp_path / "dyn_p3.json")
    _launch_ddp(
        w3, _worker_dynamic_accum_rundb,
        mdat_dir, save_dir, db_other, "p3", 2, 1, None, None, False, p3_json,
    )
    r_p3 = json.loads(Path(p3_json).read_text())
    assert r_p3[0]["run_uid"] == uid1 and r_p3[0]["resuming_log"] is True
    assert r_p3[0]["resolved_acc"] == (4 if w3 == 2 else 8)
    assert r_p3[0]["global_tok"] == 256
    assert r_p3[0]["final_epoch"] == 1
    assert "WARNING: resumed run_uid" in r_p3[0]["stdout"]
    with RunDB(db_other) as db:
        res_other = db.resumes(uid1)
        assert len(res_other) == 1 and res_other[0]["attached_existing"] is False

    # Zero MDAT data loss and zero duplication across the entire 2 -> 4 -> 2 chained run (with batch_size='auto' in Phase 2!)
    all_seen = [tuple(seq) for ph in (r_p1, r_p2, r_p3) for r in ph for seq in r["seen"]]
    assert Counter(all_seen) == ref, f"missing={ref - Counter(all_seen)}, extra={Counter(all_seen) - ref}"

    # Phase 4 (start_from_scratch=True against db_main): MUST generate a brand-new run_uid & new RunDB row
    p4_json = str(tmp_path / "dyn_p4.json")
    _launch_ddp(
        w1, _worker_dynamic_accum_rundb,
        mdat_dir, save_dir, db_main, "p4", 2, "dynamic", 256, 1, True, p4_json,
    )
    r_p4 = json.loads(Path(p4_json).read_text())
    assert r_p4[0]["run_uid"] != uid1 and r_p4[0]["resuming_log"] is False and r_p4[0]["version"] >= 2
    with RunDB(db_main) as db:
        assert len(db.runs()) == 2
        assert db.resolve(uid1) is not None and db.resolve(r_p4[0]["run_uid"]) is not None


# ── G. Multi-GPU CUDA/NCCL Inference Tasks Parity & Sharded Outputs/Stores ──────────────────────

def _worker_inference_tasks_cuda(fabric: Fabric, data_path: str, weights_path: str, tmp_dir: str, n_rows: int):
    _set_fast_sdpa_env()
    from matformer.logging import MatformerLogger, MemoryLogger, SQLiteLogger
    from matformer.matformer_registry import registry
    from matformer.matformer_wrapper import load_model
    from matformer.tasks.session import TaskSession
    from matformer.utils.distributed import Runtime
    from matformer.vectors.pooling import BatchVectorCollector
    from tests.unit.test_distributed_tasks import _DummyTokenizer

    rt = Runtime.from_fabric(fabric, precision="32")
    cfg = MatformerConfigs.create_configs(stdin={
        "model": _ddp_model_dict(vocab_size=32, is_causal=False, training_objective="hybrid"),
        "tokenizer": _ddp_tokenizer_dict(vocab_size=32),
        "masking": {"masked_substitution_rate": 0.2, "cloze_probability": 0.8, "random_probability": 0.1, "same_probability": 0.1},
        "data": [{
            "name": "test", "type": "lazy", "file_format": "jsonl",
            "data_root": data_path, "text_column": "text", "label_column": "label",
            "task": "lm", "tokenize": True, "max_seq_len": 16,
            "varlen_strategy": "padding", "batch_size": 1, "precompute_len": True, "keep_metadata": True,
        }],
        "task": [
            {
                "name": "eval_ar", "type": "evaluation", "ref_data": "test",
                "learning_signal": "autoregressive", "num_classes": 32,
                "compute_confusion_matrix": True, "compute_perplexity_by_token": True,
                "topk": [1, 2], "save_batch": True,
            },
            {"name": "mask_t", "type": "masking", "ref_data": "test", "save_batch": True},
            {"name": "act_an", "type": "activation_analysis", "ref_data": "test", "learning_signal": "autoregressive", "gradients": True, "spectral": "never", "module_logs": False},
            {"name": "static_an", "type": "static_model_analysis", "spectral": "never"},
            {"name": "fwd_t", "type": "forward", "ref_data": "test"},
            {"name": "gen_t", "type": "generation", "ref_data": "test", "max_new_tokens": 3, "do_sample": False, "stream": False},
        ],
    })
    loaded = load_model(configs=cfg, map_location=rt.device, dtype=torch.float32, inference=True)
    model = loaded["model"]
    model.load_state_dict(torch.load(weights_path, map_location=rt.device, weights_only=True))
    model.attach_tokenizer(_DummyTokenizer(vocab_size=32))
    cfg = loaded["configs"]

    # 1. EvaluationTask (gathered Memory + SQLite records with uneven shards / 0-batch rank)
    mem = MemoryLogger(runtime=rt, key=f"ev_cuda_{n_rows}")
    db_cfg = MatformerConfigs.create_configs(stdin={
        "training": {"project_name": "p", "run_name": f"ev_cuda_{n_rows}", "log_db": str(Path(tmp_dir) / f"ev_{n_rows}.db")}
    })
    sql = SQLiteLogger(runtime=rt, configs=db_cfg)
    logger = MatformerLogger(mem, sql)
    ev_sum = cfg.task.eval_ar.instantiate(model=model, logger=logger, runtime=rt, use_cache=False).run()
    logger.close()

    # 2. MaskingTask, ActivationAnalysis, StaticModelAnalysis
    mask_mem = MemoryLogger(runtime=rt, key=f"mask_cuda_{n_rows}")
    mask_logger = MatformerLogger(mask_mem)
    cfg.task.mask_t.instantiate(model=model, logger=mask_logger, runtime=rt, use_cache=False).run()
    mask_logger.close()
    an_sum = cfg.task.act_an.instantiate(model=model, runtime=rt, use_cache=False).run()
    st_sum = cfg.task.static_an.instantiate(model=model, runtime=rt, use_cache=False).run()

    # 3. GenerationTask: interactive MUST fail under multi-GPU; dataset/annotate mode succeeds with sharded JSONL & MDAT
    gen_interactive_err = None
    try:
        gen_task = cfg.task.gen_t.instantiate(model=model, runtime=rt, use_cache=False)
        gen_task("hello")
    except RuntimeError as exc:
        gen_interactive_err = str(exc)

    sess = TaskSession(model, cfg, task="gen_t", runtime=rt)
    ann_jsonl = sess.annotate(data_path, output_path=str(Path(tmp_dir) / f"gen_{n_rows}.jsonl"), column="text", batch_size=2, output_format="jsonl")
    ann_mdat = sess.annotate(data_path, output_path=str(Path(tmp_dir) / f"gen_{n_rows}.mdat"), column="text", batch_size=2, output_format="mdat")

    # 4. ForwardTask + ActivationStore (LMDB) + BatchVectorCollector on CUDA multi-GPU
    store_path = str(Path(tmp_dir) / f"acts_{n_rows}.lmdb")
    vec_path = str(Path(tmp_dir) / f"vecs_{n_rows}.lmdb")
    sockets = list(model.sockets)
    model.attach(sockets[0], registry.get_definition("plugin", "activation_cache").from_dict({}), name="acache")
    store_cfg = registry.get_definition("plugin", "activation_store_lmdb").from_dict({
        "filename": store_path, "databank": "activations", "readonly": False, "flush_every": 1, "preload": False,
    })
    store_plug = model.attach(sockets[-1], store_cfg, name="astore")[0]
    collector = BatchVectorCollector(model, {"filename": vec_path, "backend": "lmdb", "pool": "mean"})
    fwd = cfg.task.fwd_t.instantiate(model=model, runtime=rt, use_cache=False)
    fwd.config.batch_postprocessors.append(collector)
    fwd.run()
    store_plug.close()
    collector.close()

    if fabric.is_global_zero:
        payload = {
            "eval": {k: (v.tolist() if torch.is_tensor(v) else v) for k, v in ev_sum.items()},
            "mem_records": len(mem.records),
            "mem_ids": sorted(r["id"] for r in mem.records),
            "mask_records": len(mask_mem.records),
            "analysis": an_sum,
            "static_params": st_sum["model/parameters"],
            "gen_interactive_err": gen_interactive_err,
            "ann_jsonl_rows": ann_jsonl["rows"],
            "ann_mdat_rows": ann_mdat["rows"],
            "vec_saved": collector.saved,
        }
        Path(tmp_dir, f"tasks_out_{n_rows}.json").write_text(json.dumps(payload, default=str))


@pytest.mark.parametrize("n_rows", [7, 1])  # 7 = uneven shards across 2/4 GPUs; 1 = 0-batch ranks!
def test_ddp_inference_tasks_cuda_parity_and_stores(tmp_path, n_rows):
    """[Tasks] Real CUDA/NCCL multi-GPU verification for Evaluation, Masking, ActivationAnalysis,
    StaticModelAnalysis, Generation (annotate + interactive guard), Forward + ActivationStore/Vectors."""
    from matformer.matformer_wrapper import load_model
    from tests.unit.test_distributed_tasks import _DummyTokenizer, _write_jsonl
    from matformer import vectors as V

    _set_fast_sdpa_env()
    data_path = str(_write_jsonl(tmp_path / f"tasks_{n_rows}.jsonl", n_rows))
    weights_path = str(tmp_path / f"tasks_w_{n_rows}.pt")

    # Single-GPU CUDA reference
    torch.manual_seed(7)
    ref_cfg = MatformerConfigs.create_configs(stdin={
        "model": _ddp_model_dict(vocab_size=32, is_causal=False, training_objective="hybrid"),
        "tokenizer": _ddp_tokenizer_dict(vocab_size=32),
        "data": [{
            "name": "test", "type": "lazy", "file_format": "jsonl",
            "data_root": data_path, "text_column": "text", "label_column": "label",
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
            {"name": "act_an", "type": "activation_analysis", "ref_data": "test", "learning_signal": "autoregressive", "gradients": True, "spectral": "never", "module_logs": False},
            {"name": "static_an", "type": "static_model_analysis", "spectral": "never"},
        ],
    })
    loaded = load_model(configs=ref_cfg, map_location=torch.device("cuda:0"), dtype=torch.float32, inference=True)
    ref_model = loaded["model"]
    ref_model.attach_tokenizer(_DummyTokenizer(vocab_size=32))
    torch.save(ref_model.state_dict(), weights_path)
    ref_ev = loaded["configs"].task.eval_ar.instantiate(model=ref_model, use_cache=False).run()
    ref_an = loaded["configs"].task.act_an.instantiate(model=ref_model, use_cache=False).run()
    ref_st = loaded["configs"].task.static_an.instantiate(model=ref_model, use_cache=False).run()
    del ref_model
    torch.cuda.empty_cache()

    n_gpus = 4 if (_N_GPUS >= 4 and n_rows == 7) else 2
    _launch_ddp(n_gpus, _worker_inference_tasks_cuda, data_path, weights_path, str(tmp_path), n_rows, precision="32")
    got = json.loads((tmp_path / f"tasks_out_{n_rows}.json").read_text())

    # Exact parity against single-GPU CUDA reference
    for k in ("nll", "perplexity", "accuracy", "brier_score", "mean_confidence", "mean_entropy", "num_tokens", "acc@1", "acc@2", "macro_f1"):
        assert got["eval"][k] == pytest.approx(float(ref_ev[k]), rel=1e-4, abs=1e-5), f"mismatch on {k}"
    assert got["analysis"]["tokens"] == ref_an["tokens"]
    assert got["analysis"]["loss"] == pytest.approx(ref_an["loss"], rel=1e-4, abs=1e-5)
    assert got["static_params"] == ref_st["model/parameters"]

    # Gathered records, Masking, Generation annotate & interactive guard, and merged LMDB stores
    assert got["mem_records"] == n_rows and len(set(got["mem_ids"])) == n_rows
    assert got["mask_records"] == n_rows
    assert got["gen_interactive_err"] and "Interactive generation is not supported" in got["gen_interactive_err"]
    assert got["ann_jsonl_rows"] == n_rows and got["ann_mdat_rows"] == n_rows
    assert not list(tmp_path.glob("*.part*"))
    assert got["vec_saved"] == n_rows

    act_store = V.store({"filename": str(tmp_path / f"acts_{n_rows}.lmdb"), "backend": "lmdb", "databank": "activations", "readonly": True})
    try:
        assert len(act_store) == n_rows
    finally:
        act_store.close()
    vec_store = V.store({"filename": str(tmp_path / f"vecs_{n_rows}.lmdb"), "backend": "lmdb", "databank": "vectors", "readonly": True})
    try:
        assert len(vec_store) == n_rows
    finally:
        vec_store.close()

