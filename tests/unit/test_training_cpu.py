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
