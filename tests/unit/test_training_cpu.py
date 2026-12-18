"""CPU unit tests for optimizer backends, memory probe helpers, trainer accounting, Control, and launch entry points."""
import inspect
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from matformer.dataclasses.tensors_dataclasses import NormalTensor, PaddedTensor
from matformer.dataclasses.training_dataclasses import TrainingConfig
from matformer.matformer_registry import registry
from matformer.training import memory_probe, utils as train_utils
from matformer.training.control import Control
from matformer.training.lr_scheduler import configure_lr_schedulers
from matformer.training.matformer_trainer import MatformerTrainer


class _TinyNet(nn.Module):
    def __init__(self, vocab=16, hidden=8):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.conv = nn.Conv1d(hidden, hidden, kernel_size=1)
        self.proj = nn.Linear(hidden, hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.frozen = nn.Parameter(torch.zeros(hidden, hidden), requires_grad=False)

    def forward(self, x):
        h = self.embed_tokens(x)
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        return self.lm_head(torch.relu(self.proj(h)))


def _opt_cfg(optimizer: str, no_decay_for_embedding: bool = False):
    return TrainingConfig(
        optimizer=optimizer, lr=1e-2, weight_decay=0.1, betas=(0.9, 0.95), eps=1e-8,
        no_decay_for_embedding=no_decay_for_embedding, warmup_steps_fraction=0.0, total_steps=10,
    )


def test_registry_discovers_all_optimizers():
    variants = set(registry.registry["optimizer"].variants.keys())
    assert {"adamw", "adam", "sgd", "rmsprop", "muon"} <= variants
    for name in ("adamw", "adam", "sgd", "rmsprop", "muon"):
        assert list(registry.registry["optimizer"].variants[name].implementations.keys()) == ["default"]


@pytest.mark.parametrize("opt_name", ["adamw", "adam", "sgd", "rmsprop", "muon"])
@pytest.mark.parametrize("no_decay", [False, True])
def test_optimizer_construction_and_cpu_step(opt_name, no_decay, capsys):
    torch.manual_seed(0)
    model = _TinyNet()
    cfg = _opt_cfg(opt_name, no_decay_for_embedding=no_decay)

    opt = registry.create("optimizer", opt_name, model=model, config=cfg)
    assert isinstance(opt, torch.optim.Optimizer)

    opt_param_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    assert id(model.frozen) not in opt_param_ids
    assert {id(model.proj.weight), id(model.embed_tokens.weight), id(model.lm_head.weight)} <= opt_param_ids

    if opt_name == "muon":
        assert "[optimizer:muon]" in capsys.readouterr().out
        assert opt.state[model.proj.weight]["use_muon"] is True
        assert opt.state[model.proj.bias]["use_muon"] is False
        assert opt.state[model.conv.weight]["use_muon"] is False
        assert opt.state[model.embed_tokens.weight]["use_muon"] is False
        assert bool(opt.state[model.embed_tokens.weight].get("no_decay", False)) is no_decay
    else:
        embed_wds = [g["weight_decay"] for g in opt.param_groups if any(p is model.embed_tokens.weight for p in g["params"])]
        proj_wds = [g["weight_decay"] for g in opt.param_groups if any(p is model.proj.weight for p in g["params"])]
        assert proj_wds == [cfg.weight_decay]
        assert embed_wds == ([0.0] if no_decay else [cfg.weight_decay])

    schedulers = configure_lr_schedulers(cfg, [opt])
    before = model.proj.weight.detach().clone()
    model(torch.randint(0, 16, (2, 4))).square().mean().backward()
    opt.step()
    schedulers[0].step()
    opt.zero_grad()
    assert not torch.allclose(before, model.proj.weight)
    assert torch.equal(model.frozen, torch.zeros_like(model.frozen))


def test_muon_no_decay_for_embedding_effect():
    torch.manual_seed(0)
    m_decay, m_nodecay = _TinyNet(), _TinyNet()
    m_nodecay.load_state_dict(m_decay.state_dict())
    o_d = registry.create("optimizer", "muon", model=m_decay, config=_opt_cfg("muon", False))
    o_n = registry.create("optimizer", "muon", model=m_nodecay, config=_opt_cfg("muon", True))
    for m, o in ((m_decay, o_d), (m_nodecay, o_n)):
        m.embed_tokens.weight.grad = torch.zeros_like(m.embed_tokens.weight)
        o.step()
    assert not torch.allclose(m_decay.embed_tokens.weight, m_nodecay.embed_tokens.weight)


def test_trainer_utils_step_counts_speed_and_memory_probe_helpers(monkeypatch, tmp_path):
    assert not hasattr(train_utils, "PEAK_TFLOPS") and not hasattr(train_utils, "step_flops")
    assert train_utils.precision_dtype("bf16-mixed") == torch.bfloat16
    assert train_utils.precision_dtype("16-true") == torch.float16
    assert train_utils.precision_dtype("32") == torch.float32
    assert train_utils.detect_device() in ("cpu", "cuda", "mps")

    sig = inspect.signature(MatformerTrainer.probe_memory)
    assert list(sig.parameters) == ["self", "fill", "max_rows", "steps", "seq_len", "apply", "keep_weights", "report_path"]

    overrides, totals, logged = [], [], {}
    trainer = object.__new__(MatformerTrainer)
    trainer.configs = SimpleNamespace(
        training=SimpleNamespace(batch_size=4, accumulate_grad_batches=2, num_nodes=1, max_steps=None),
        set_override=overrides.append,
    )
    trainer.datamodule = type("DM", (), {"config": SimpleNamespace(max_seq_len=16, batch_size=4), "__len__": lambda self: 40})()
    trainer.fabric = SimpleNamespace(world_size=2, device=torch.device("cpu"))
    trainer.logger = SimpleNamespace(set_total=totals.append, log=lambda k, v, **kw: logged.__setitem__(k, v))

    trainer._update_step_counts()
    assert trainer.total_batches == 10 and trainer.total_steps == 5 and totals == [5]
    assert {"training.total_steps=5", "training.total_batches=10", "training.token_per_batch=128"} <= set(overrides)

    speed = trainer._report_speed(seconds=2.0, tokens=1000, sequences=20, steps=4)
    assert speed["tokens_per_second"] == pytest.approx(500.0)
    assert speed["tokens_per_second_cluster"] == pytest.approx(1000.0)
    assert "mfu_percent" not in speed and logged["speed/tokens_per_second"] == pytest.approx(500.0)

    monkeypatch.setenv("MATFORMER_MEMORY_REPORT", str(tmp_path / "mem"))
    memory_probe.write_memory_report(SimpleNamespace(fabric=SimpleNamespace(global_rank=0, device=torch.device("cpu"))))

    # Shared search_batch_size & task probe_memory / auto-batch
    from matformer.tasks.task import MatformerTask, TaskConfig

    class _DummyTask(MatformerTask):
        def __init__(self, cfg, model):
            self.seen = []
            super().__init__(cfg, model=model)

        def process_batch(self, batch):
            self.seen.append(batch.tensor.shape[0])
            return batch, None

        def reset(self):
            self.seen.clear()

    class _DummyDM:
        def __init__(self, cfg):
            self.config = cfg
            self.rebuilt = 0

        def setup(self):
            pass

        def collate_fn(self, items):
            from matformer.dataclasses.tensors_dataclasses import NormalTensor
            return NormalTensor(tensor=torch.tensor([i["object"] for i in items], dtype=torch.long))

        def train_dataloader(self):
            self.rebuilt += 1
            return [self.collate_fn([{"object": [1, 2, 3, 4]}])]

    data_cfg = SimpleNamespace(name="test", batch_size="auto", max_seq_len=8, task="lm")
    data_cfg.instantiate = lambda **kw: _DummyDM(data_cfg)
    tcfg = TaskConfig(name="dummy")
    tcfg.data = data_cfg
    dummy_model = SimpleNamespace(
        device=torch.device("cpu"),
        runtime_mode="live",
        configs=SimpleNamespace(model=SimpleNamespace(vocab_size=32), tokenizer=SimpleNamespace(pad_token_id=0)),
        cache=None,
    )
    task = _DummyTask(tcfg, dummy_model)
    assert task._auto_batch and data_cfg.batch_size == 1
    rep = task.probe_memory(seq_len=8, steps=1, apply=True, report_path=tmp_path / "task_probe")
    assert rep["fits"] and rep["rows_per_rank"] >= 1 and (tmp_path / "task_probe" / "memory_probe.json").is_file()
    assert task.datamodule.rebuilt >= 2 and task.seen == []


def test_control_mailbox_pause_resume_task_and_live_settings(tmp_path):
    class FakeTrainer:
        def __init__(self):
            self.step, self.epoch, self.total_steps = 7, 1, 100
            self.optimizers = [SimpleNamespace(param_groups=[{"lr": 1e-3, "weight_decay": 0.01}])]
            self.logger = SimpleNamespace(flushes=0, flush=lambda: setattr(self.logger, "flushes", self.logger.flushes + 1))
            self.configs = SimpleNamespace(
                training=SimpleNamespace(save_what="model", save_every_n_steps=10, accumulate_grad_batches=1,
                                         validate_every_n_steps=-1, log_speed_every_n_steps=50, gradient_clip_val=1.0),
                set_override=lambda text: None,
            )
            self.tasks = []

        def save(self, step, epoch, what):
            return f"/tmp/{step}.ckpt"

        def run_task(self, spec):
            self.tasks.append(spec)
            return {"accuracy": 0.9}

    mailbox, heartbeat = tmp_path / "control", tmp_path / "heartbeat.json"
    control = Control(mailbox=str(mailbox), heartbeat=str(heartbeat))
    trainer = FakeTrainer()

    mailbox.write_text(json.dumps({"cmd": "pause", "at": "1"}))
    control.poll(trainer)
    assert control.paused
    mailbox.write_text(json.dumps({"cmd": "resume", "at": "2"}))
    control.poll(trainer)
    assert not control.paused and heartbeat.exists()

    mailbox.write_text(json.dumps({"cmd": "task", "type": "activation_analysis", "name": "extra", "at": "3"}))
    control.poll(trainer)
    assert trainer.tasks[0]["type"] == "activation_analysis"
    assert json.loads((tmp_path / "control_result.json").read_text())["result"]["summary"] == {"accuracy": 0.9}

    assert control.execute(trainer, {"cmd": "set", "field": "lr", "value": 2e-4})["applied"]
    assert trainer.optimizers[0].param_groups[0]["lr"] == 2e-4
    assert control.execute(trainer, {"cmd": "save"})["path"].endswith("7.ckpt")
    assert control.execute(trainer, {"cmd": "flush"})["flushed"] and trainer.logger.flushes == 1


def test_entry_points_spec_fields_torch_free_and_launch_helpers(tmp_path, monkeypatch):
    code = (
        "import sys; "
        "from matformer.training.spec_fields import spec_fields, probe_fields, probe_settings; "
        "import train_model; "
        "assert 'torch' not in sys.modules; "
        "assert spec_fields() and probe_fields(); "
        "assert probe_settings(['fill=0.8', 'steps=2', 'apply=true']) == {'fill': 0.8, 'steps': 2, 'apply': True}; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "MATFORMER_SERVER": "0"}, check=True)
    assert proc.stdout.strip() == "OK"

    from matformer.training import LearningSignal, LearningSignalSelector, launch as train_launch
    from matformer.training.spec_fields import probe_settings
    from matformer.tasks.launch import _overrides
    import matformer.interface.server.client as remote_cli

    assert LearningSignal is not None and LearningSignalSelector is not None
    with pytest.raises(SystemExit):
        probe_settings(["unknown_knob=1"])

    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps({"config": ["a.yaml"]}))
    monkeypatch.setenv("MATFORMER_JOB_SPEC_FILE", str(spec_path))
    monkeypatch.delenv("MATFORMER_JOB_SPEC", raising=False)
    assert train_launch._load_job_spec() == {"config": ["a.yaml"]}

    assert _overrides({"mode": "annotate", "use_chat_template": True}, "evaluation") == []
    assert _overrides({"mode": "annotate", "use_chat_template": True}, "generation") == ["task.generation.stream=false"]
    assert _overrides({"mode": "text", "use_chat_template": True, "add_generation_prompt": False}, "generation") == [
        "task.generation.use_chat_template=true", "task.generation.add_generation_prompt=false",
    ]

    monkeypatch.setattr(remote_cli, "request", lambda m, p=None, **kw: {"ok": True} if m == "task.ping" else (
        {"text": "TB"} if m == "rpc.failures" else (_ for _ in ()).throw(RuntimeError("boom"))
    ))
    cmds = remote_cli.remote_commands("task", "127.0.0.1:8765", key="k")
    assert cmds.call("ping") == {"ok": True}
    with pytest.raises(RuntimeError, match="boom\nTB"):
        cmds.call("fail")


def test_dynamic_accumulate_grad_config_and_math():
    # Validation: dynamic requires positive target_tok_per_batch
    with pytest.raises(ValueError, match="target_tok_per_batch"):
        TrainingConfig(accumulate_grad_batches="dynamic")
    with pytest.raises(ValueError, match="positive integer"):
        TrainingConfig(accumulate_grad_batches="dynamic", target_tok_per_batch=0)
    with pytest.raises(ValueError, match="positive integer or 'dynamic'"):
        TrainingConfig(accumulate_grad_batches="weird")

    cfg = TrainingConfig(accumulate_grad_batches="dynamic", target_tok_per_batch=256)
    assert cfg.accumulate_grad_batches == "dynamic" and cfg.target_tok_per_batch == 256 and cfg.auto_resize_accum is True

    # Test closest-integer accumulation across world sizes (exact, rounding up, clamping to 1)
    for world_size, batch_size, target, expected_k in [
        (1, 2, 256, 8),   # 16*2*1*8 = 256 (delta 0)
        (2, 2, 256, 4),   # 16*2*2*4 = 256 (delta 0)
        (4, 2, 256, 2),   # 16*2*4*2 = 256 (delta 0)
        (3, 2, 256, 3),   # 96*2=192 (diff 64) vs 96*3=288 (diff 32) -> picks 3
        (3, 2, 220, 2),   # 96*2=192 (diff 28) vs 96*3=288 (diff 68) -> picks 2
        (16, 2, 256, 1),  # micro=512 > 256 -> clamped to 1
    ]:
        trainer = object.__new__(MatformerTrainer)
        overrides = []
        trainer.configs = SimpleNamespace(
            training=SimpleNamespace(batch_size=batch_size, accumulate_grad_batches=1, target_tok_per_batch=target, device_count=world_size, num_nodes=1),
            model=SimpleNamespace(max_position_embeddings=16),
            set_override=overrides.append,
        )
        trainer.datamodule = SimpleNamespace(config=SimpleNamespace(max_seq_len=16))
        trainer.runtime = SimpleNamespace(world_size=world_size)
        trainer.fabric = SimpleNamespace(print=lambda *a, **kw: None)
        trainer._target_tok_per_batch = target
        k = trainer._resolve_dynamic_accumulate()
        assert k == expected_k
        assert trainer.configs.training.accumulate_grad_batches == expected_k


def test_rundb_portable_uid_resume_annotations_and_missing_warning(tmp_path, monkeypatch, capsys):
    from matformer.logging.run_db import RunDB
    from matformer.logging.sqlite import SQLiteLogger
    from matformer.matformer_configs import MatformerConfigs

    assets = tmp_path / "assets"
    (assets / "logs").mkdir(parents=True)
    monkeypatch.setenv("MATFORMER_ASSETS", str(assets))

    db_path = assets / "logs" / "proj.db"
    cfg1 = MatformerConfigs.create_configs(stdin={
        "training": {"project_name": "proj", "run_name": "r1", "version": 1, "log_db": str(db_path)}
    })
    uid = "abcd1234ef567890"
    lg1 = SQLiteLogger(configs=cfg1, run_uid=uid, resume_run=False)
    lg1.log({"train/loss": 2.0}, step=1)
    lg1.close()

    # Same run_uid resumes into the exact same run_id, even on a different host/version/save_dir, and annotates it
    cfg2 = MatformerConfigs.create_configs(stdin={
        "training": {"project_name": "proj", "run_name": "r1", "version": 1, "log_db": str(db_path)}
    })
    lg2 = SQLiteLogger(configs=cfg2, run_uid=uid, resume_run=True)
    lg2.log_resume({
        "step": 1, "epoch": 0, "host": "server_b", "prev_host": "server_a",
        "world_size": 4, "prev_world_size": 2, "batch_size": 2, "accumulate_grad_batches": 2,
        "global_tok_per_batch": 256, "precision": "bf16-mixed", "checkpoint": "ckpt_s_1.ckpt",
    })
    lg2.log({"train/loss": 1.5}, step=2)
    lg2.close()

    # Fresh run (start_from_scratch -> resume_run=False, new uid) gets a distinct row and never overwrites
    lg3 = SQLiteLogger(configs=cfg1, run_uid="newuid9999", resume_run=False)
    lg3.log({"train/loss": 3.0}, step=1)
    lg3.close()

    with RunDB(db_path) as db:
        runs = db.runs()
        assert len(runs) == 2
        row = db.resolve(uid)
        assert row is not None and row["run_uid"] == uid
        resumes = db.resumes(uid)
        assert len(resumes) == 1
        assert resumes[0]["host"] == "server_b" and resumes[0]["prev_host"] == "server_a"
        assert resumes[0]["world_size"] == 4 and resumes[0]["prev_world_size"] == 2
        assert resumes[0]["attached_existing"] is True
        anns = db.annotations(uid, kind="resume")
        assert len(anns) == 1 and "server_b" in anns[0]["text"]
        assert len(db.metrics(uid, ["train/loss"])["train/loss"]) == 2

    # Resuming onto a new server with an empty RunDB emits a warning and stamps the same run_uid
    other_db = tmp_path / "other_server.db"
    cfg_other = MatformerConfigs.create_configs(stdin={
        "training": {"project_name": "proj", "run_name": "r1", "version": 1, "log_db": str(other_db)}
    })
    capsys.readouterr()
    lg_other = SQLiteLogger(configs=cfg_other, run_uid="unknown_uid_000", resume_run=True)
    lg_other.log_resume({"step": 5, "epoch": 0, "host": "server_c", "world_size": 2})
    lg_other.close()
    assert "WARNING: resumed run_uid 'unknown_uid_000' was not found" in capsys.readouterr().out
    with RunDB(other_db) as db:
        r = db.resumes("unknown_uid_000")
        assert len(r) == 1 and r[0]["attached_existing"] is False


def test_gpu_accelerator_abstraction_and_custom_backend(monkeypatch):
    from matformer.matformer_registry import accelerator
    from matformer.utils.gpu import AcceleratorBackend, AcceleratorManager, CpuBackend, CudaBackend, register_accelerator

    assert isinstance(accelerator, AcceleratorManager)
    mgr = AcceleratorManager()

    # Explicit CPU selection: graceful no-ops everywhere
    cpu = mgr.select("cpu")
    assert isinstance(cpu, CpuBackend) and not cpu.is_accelerator and cpu.is_available()
    assert mgr.memory_stats() == {} and mgr.memory_stats_mib() == {}
    assert mgr.device_name() == "" and mgr.total_memory() == 0
    mgr.empty_cache()
    mgr.synchronize()
    assert mgr.create_timer().start().elapsed_seconds() >= 0.0

    # Custom/unknown accelerator (e.g. recompiled torch device) never crashes; fails gracefully
    custom = mgr.select("privateuse1")
    assert custom.device_type == "privateuse1" and custom.is_accelerator
    assert custom.is_available() is False
    assert custom.device_count() == 0
    assert custom.memory_allocated() == 0 and custom.memory_stats() == {}
    custom.empty_cache()
    custom.synchronize()
    custom.reset_peak_memory_stats()
    assert custom.get_rng_state() is None
    custom.set_rng_state(None)
    custom.manual_seed(7)
    assert custom.system_gpus() == []
    assert custom.create_timer().start().elapsed_seconds() >= 0.0

    # Custom registered backend with visible-devices env var
    class _FakeAcc(AcceleratorBackend):
        device_type = "fakegpu"
        visible_devices_env = "FAKEGPU_VISIBLE_DEVICES"
        distributed_backend = "gloo"

        def is_available(self, *, loaded_only=False):
            return True

        def system_gpus(self):
            return [{"index": 0, "name": "FakeGPU-0"}]

    register_accelerator("fakegpu", _FakeAcc)
    mgr.select("fakegpu")
    assert mgr.device_type == "fakegpu" and mgr.system_gpus() == [{"index": 0, "name": "FakeGPU-0"}]
    monkeypatch.delenv("FAKEGPU_VISIBLE_DEVICES", raising=False)
    mgr.set_visible_devices([1, 2])
    assert os.environ["FAKEGPU_VISIBLE_DEVICES"] == "1,2"
    # Does not overwrite unless overwrite=True
    mgr.set_visible_devices("3", overwrite=False)
    assert os.environ["FAKEGPU_VISIBLE_DEVICES"] == "1,2"
    mgr.set_visible_devices("3", overwrite=True)
    assert os.environ["FAKEGPU_VISIBLE_DEVICES"] == "3"

    # CUDA backend keeps exact nvidia-smi & env semantics
    cuda_b = CudaBackend()
    assert cuda_b.visible_devices_env == "CUDA_VISIBLE_DEVICES" and cuda_b.distributed_backend == "nccl"
    assert isinstance(mgr.for_device("cpu"), CpuBackend)
