"""Focused CPU unit tests for pre-GUI fixes:
1. train_model.py / server situation / distributed worker guard / orphan process cleanup / jobs.toml
2. VectorCommands.ctx setter / steering_contrastive dataset mode / collect text-only & vectors-only
3. Gigatoken has_word_mapping constraint / TaskSession & EvaluationTask token classification
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from matformer import vectors as V, wizards
from matformer.dataclasses.model_dataclasses import TokenizerConfig
from matformer.dataclasses.tensors_dataclasses import PaddedTensor
from matformer.matformer_configs import MatformerConfigs
from matformer.matformer_registry import registry
from matformer.matformer_tokenizers import (
    GigatokenTokenizer,
    MatformerTokenizer,
    ensure_word_mapping_tokenizer,
)
from matformer.interface.server.jobs import CANCELLED, DONE, Job
from matformer.interface.server.machine import StandaloneMachine, kill_session
from matformer.interface.server.jobs import Resources, Slots
from matformer.tasks.evaluation import EvaluationTask, EvaluationTaskConfig
from matformer.tasks.session import TaskSession
from matformer.interface.commands.base import CommandContext
from matformer.interface.commands.vectors import VectorCommands
from matformer.interface.commands.wizard import WizardCommands


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_pid_dead(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.05)
    return not _pid_alive(pid)


# ── Helpers for subprocess orphan tests (must be importable by spawn workers) ───────────────────

def _job_spawn_grandchild(spec: dict):
    """Job entry that spawns a SIGTERM-ignoring grandchild and writes both PIDs to a file."""
    pid_file = Path(spec["pid_file"])
    grand = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)",
        ]
    )
    pid_file.write_text(json.dumps({"child": os.getpid(), "grand": grand.pid}), encoding="utf-8")
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    time.sleep(60)


def _job_sleep_only(spec: dict):
    Path(spec["pid_file"]).write_text(json.dumps({"child": os.getpid()}), encoding="utf-8")
    time.sleep(60)


# ── Bug 1: Server situation, distributed worker guard, orphan cleanup, jobs.toml ────────────────

def test_server_situation_starts_server_and_blocks_distributed_workers():
    port = _free_port()
    base_env = {**os.environ, "MATFORMER_SERVER_PORT": str(port), "CUDA_VISIBLE_DEVICES": ""}
    base_env.pop("MATFORMER_SERVER", None)
    for k in ("LOCAL_RANK", "GLOBAL_RANK", "RANK"):
        base_env.pop(k, None)

    # 1. Standalone with MATFORMER_SERVER=0 never starts a server
    out_off = subprocess.check_output(
        [
            sys.executable, "-c",
            "from matformer.interface.server import situation, _listening; "
            "print(situation(), _listening())",
        ],
        env={**base_env, "MATFORMER_SERVER": "0"},
        text=True,
    )
    assert "('standalone', None) False" in out_off

    # 2. Default process calling situation() starts the server, and a sibling with LOCAL_RANK=1
    #    refuses to connect or host even while that server is listening on the same port.
    script = (
        "import os, subprocess, sys\n"
        "from matformer.interface.server import situation, hosting\n"
        "from matformer.interface.server import announce\n"
        "addr = announce('training')\n"
        "assert addr and hosting(), (addr, hosting())\n"
        "child_env = {**os.environ, 'LOCAL_RANK': '1'}\n"
        "child_out = subprocess.check_output([\n"
        "    sys.executable, '-c',\n"
        "    'from matformer.interface.server import enabled, situation; print(enabled(), situation())'\n"
        "], env=child_env, text=True).strip()\n"
        "print('CHILD:', child_out)\n"
    )
    out = subprocess.check_output([sys.executable, "-c", script], env=base_env, text=True)
    assert f"matformer: training server started on 127.0.0.1:{port}" in out
    assert "this process does the work" not in out
    assert "CHILD: False ('standalone', None)" in out


def test_standalone_machine_cancel_kills_sigterm_ignoring_grandchild(tmp_path):
    pid_file = tmp_path / "pids.json"
    machine = StandaloneMachine(slots=Slots([], max_cpu_jobs=2), run_loop=False)
    job = Job(
        "task",
        "orphan-cancel",
        spec={"pid_file": str(pid_file)},
        entry=f"{__name__}:_job_spawn_grandchild",
        resources=Resources(gpus=0),
    )
    job.log = str(tmp_path / "job.log")
    job.runtime = str(tmp_path / "rt")
    machine.submit(job)
    machine.dispatch()

    deadline = time.monotonic() + 20.0
    while not pid_file.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert pid_file.exists(), "job did not spawn grandchild in time"
    pids = json.loads(pid_file.read_text("utf-8"))
    assert _pid_alive(pids["child"]) and _pid_alive(pids["grand"])

    kill_session(job.proc, pgid=getattr(job, "_pgid", None), grace=0.3, blocking=True)
    assert _wait_pid_dead(pids["child"], timeout=3.0), "child survived cancel"
    assert _wait_pid_dead(pids["grand"], timeout=3.0), "grandchild survived cancel"


@pytest.mark.skipif(sys.platform != "linux", reason="Linux PR_SET_PDEATHSIG test")
@pytest.mark.parametrize("parent_sig", [signal.SIGTERM, signal.SIGKILL])
def test_parent_termination_leaves_zero_orphans(tmp_path, parent_sig):
    pid_file = tmp_path / f"pids_{parent_sig.name}.json"
    entry = f"{__name__}:_job_spawn_grandchild" if parent_sig == signal.SIGTERM else f"{__name__}:_job_sleep_only"
    driver = (
        "import signal, sys, time\n"
        "from matformer.interface.server import jobs\n"
        "from matformer.interface.server.jobs import Job\n"
        "from matformer.interface.server.machine import StandaloneMachine\n"
        "from matformer.interface.server.jobs import Resources, Slots\n"
        f"m = StandaloneMachine(slots=Slots([], max_cpu_jobs=2), run_loop=False)\n"
        "jobs.MACHINES['local'] = m\n"
        "def _on_term(sig, _):\n"
        "    jobs.shutdown_all(grace=0.3)\n"
        "    raise SystemExit(128 + sig)\n"
        "signal.signal(signal.SIGTERM, _on_term)\n"
        f"job = Job('task', 'parent-kill', spec={{'pid_file': {str(pid_file)!r}}}, "
        f"entry={entry!r}, resources=Resources(gpus=0))\n"
        f"job.log = {str(tmp_path / 'j.log')!r}\n"
        f"job.runtime = {str(tmp_path / 'rt')!r}\n"
        "m.submit(job); m.dispatch()\n"
        "time.sleep(60)\n"
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", driver],
        env={
            **os.environ,
            "MATFORMER_SERVER": "0",
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONPATH": f"{Path(__file__).resolve().parent}:{os.getcwd()}",
        },
    )
    try:
        deadline = time.monotonic() + 20.0
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert pid_file.exists(), "child job did not start"
        pids = json.loads(pid_file.read_text("utf-8"))
        os.kill(parent.pid, parent_sig)
        parent.wait(timeout=5.0)
        assert _wait_pid_dead(pids["child"], timeout=3.0), f"child survived parent {parent_sig.name}"
        if "grand" in pids:
            assert _wait_pid_dead(pids["grand"], timeout=3.0), f"grandchild survived parent {parent_sig.name}"
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait()


def test_jobs_toml_toolbar_buttons_bind_to_jobs_table():
    path = Path("matformer/interface/gui/toml/pages/jobs.toml")
    spec = tomllib.loads(path.read_text("utf-8"))
    by_text = {a["text"]: a for a in spec["page"]["actions"]}
    for label in ("Queue", "Control", "Export log…", "Abort"):
        assert by_text[label].get("from_table") == "jobs_table", f"{label} missing from_table"
    for label in ("Control", "Export log…", "Abort"):
        assert by_text[label].get("enable_if") == "{row.id}"


# ── Bug 2: VectorCommands.ctx, contrastive dataset mode, collect text-only & vectors-only ──────

class _FakeTokenizer:
    def __init__(self, vocab_size: int = 32):
        self.config = TokenizerConfig(
            pretrained_name="fake",
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
            mask_token_id=3,
        )
        self.vocab_size = vocab_size
        self.max_seq_len = 32
        self.return_tensors = None
        self.supports_word_mapping = True

    def encode(self, text, add_bos=False, add_eos=False, is_split_into_words=False,
               return_word_ids=False, max_length=None, **_kwargs):
        if isinstance(text, str):
            text = [text]
        elif is_split_into_words and text and isinstance(text[0], str):
            text = [text]
        out_ids, out_wids = [], []
        for item in text:
            words = item if is_split_into_words else str(item).split()
            ids, wids = [], []
            if add_bos:
                ids.append(self.config.bos_token_id)
                wids.append(None)
            for wi, w in enumerate(words or ["<empty>"]):
                tok = 4 + (sum(ord(c) for c in w) % (self.vocab_size - 4))
                ids.append(tok)
                wids.append(wi)
            if add_eos:
                ids.append(self.config.eos_token_id)
                wids.append(None)
            if max_length:
                ids = ids[:max_length]
                wids = wids[:max_length]
            out_ids.append(ids)
            out_wids.append(wids)
        return {
            "input_ids": out_ids,
            "word_ids": out_wids if return_word_ids else None,
            "attention_mask": None,
            "offset_mapping": None,
            "was_truncated": False,
        }

    def tokens(self, ids):
        return [f"t{i}" for i in ids]

    def decode(self, ids):
        return " ".join(f"t{i}" for i in ids)


class _DummyEmbeddingSession:
    source = "dummy-model"

    def __init__(self):
        from matformer.utils.matformer_cache import CachedStuff
        self.cache = CachedStuff()
        self.model = self
        self.plugins = {}
        self._attached = {}

    def attach(self, address, cfg, name="embed_cache"):
        plug = SimpleNamespace(kind="activation_cache", name=name, socket=SimpleNamespace(address=address))
        self._attached[address] = plug
        return [plug]

    def detach(self, address, name):
        self._attached.pop(address, None)

    def batch(self, texts):
        return list(texts)

    def __call__(self, texts):
        vecs = []
        for t in texts:
            sign = 1.0 if "good" in t.lower() or "honest" in t.lower() else -1.0
            vecs.append(torch.tensor([[sign, 0.5, 0.25, -sign], [sign, 0.5, 0.25, -sign]]))
        t = torch.stack(vecs)
        for addr in self._attached:
            self.cache.storage.setdefault("activation_cache", {})[addr] = PaddedTensor(
                tensor=t, padding_mask=torch.zeros(t.shape[:2], dtype=torch.bool)
            )
        return t


def test_vector_commands_ctx_setter_and_contrastive_wizard_modes(tmp_path, monkeypatch):
    vc = VectorCommands()
    ctx = CommandContext(server_mode=False)
    vc.ctx = ctx
    assert vc.ctx is ctx

    session = _DummyEmbeddingSession()
    monkeypatch.setattr("matformer.interface.commands.tasks.active_session", lambda: session)
    store_path = str(tmp_path / "steering.lmdb")

    wc = WizardCommands()
    # 1. Manual prompts via wizard.submit (previously crashed with AttributeError: property 'ctx' has no setter)
    res_prompts = wc.submit("steering_contrastive", {
        "mode": "prompts",
        "address": "blocks.layer_0.layer_output",
        "pool": "mean",
        "positive_texts": "honest answer\ngood reply",
        "negative_texts": "lying answer\nbad reply",
        "name": "honesty-manual",
        "store_file": store_path,
        "store_backend": "lmdb",
        "store_databank": "vectors",
    })
    assert res_prompts["kind"] == "contrastive"
    assert res_prompts["n_positive"] == 2 and res_prompts["n_negative"] == 2
    assert res_prompts["separation_norm"] > 0

    # 2. Contrastive dataset (paired JSONL columns)
    paired_jsonl = tmp_path / "paired.jsonl"
    paired_jsonl.write_text(
        "\n".join([
            json.dumps({"chosen": "good response one", "rejected": "bad response one"}),
            json.dumps({"chosen": "honest response two", "rejected": "dishonest response two"}),
        ]),
        encoding="utf-8",
    )
    res_paired = wc.submit("steering_contrastive", {
        "mode": "dataset",
        "dataset_path": str(paired_jsonl),
        "dataset_layout": "paired",
        "positive_column": "chosen",
        "negative_column": "rejected",
        "address": "blocks.layer_0.layer_output",
        "pool": "last",
        "name": "honesty-paired",
        "store_file": store_path,
        "store_backend": "lmdb",
        "store_databank": "vectors",
    })
    assert res_paired["n_positive"] == 2 and res_paired["n_negative"] == 2

    # 3. Contrastive dataset (labelled CSV rows)
    labelled_csv = tmp_path / "labelled.csv"
    labelled_csv.write_text(
        "prompt,tag\ngood one,pos\nhonest two,pos\nbad one,neg\nlying two,neg\n",
        encoding="utf-8",
    )
    res_labelled = wc.submit("steering_contrastive", {
        "mode": "dataset",
        "dataset_path": str(labelled_csv),
        "dataset_layout": "labelled",
        "text_column": "prompt",
        "label_column": "tag",
        "dataset_positive_label": "pos",
        "dataset_negative_label": "neg",
        "address": "blocks.layer_0.layer_output",
        "pool": "first",
        "name": "honesty-csv",
        "store_file": store_path,
        "store_backend": "lmdb",
        "store_databank": "vectors",
    })
    assert res_labelled["n_positive"] == 2 and res_labelled["n_negative"] == 2

    listed = vc.list(store={"filename": store_path, "backend": "lmdb", "databank": "vectors"})
    assert {r["name"] for r in listed["vectors"]} == {"honesty-manual", "honesty-paired", "honesty-csv"}


def test_collect_text_only_dataset_both_and_vectors_only(tmp_path, monkeypatch, capsys):
    from matformer.matformer_wrapper import MatformerModelWrapper
    from matformer.tasks import launch as task_launch

    # Text-only JSONL (NO label column at all!)
    data_file = tmp_path / "texts.jsonl"
    data_file.write_text(
        "\n".join(json.dumps({"text": f"hello world sample {i}"}) for i in range(4)),
        encoding="utf-8",
    )

    model_cfg = {
        "tokenizer": {
            "pretrained_name": None,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
            "mask_token_id": 3,
        },
        "model": {
            "vocab_size": 32,
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "ffn_factor": 2,
            "max_position_embeddings": 32,
            "is_causal": True,
            "default_layer": {"attn_impl": "sdpa", "mlp_impl": "default", "positional_encoding": "rope"},
        },
    }
    model_yaml = tmp_path / "model.yaml"
    import yaml
    model_yaml.write_text(yaml.safe_dump(model_cfg), encoding="utf-8")

    fake_tok = _FakeTokenizer(vocab_size=32)

    def _fake_load_model(path=None, map_location=None, dtype=None, inference=True, configs=None):
        wrapper = MatformerModelWrapper(configs, device=torch.device("cpu"), inference=True)
        wrapper.attach_tokenizer(fake_tok)
        return {"model": wrapper, "configs": configs}

    monkeypatch.setattr("matformer.matformer_wrapper.load_model", _fake_load_model)

    submitted_specs = []
    monkeypatch.setattr(
        "matformer.interface.server.jobs.submit_task",
        lambda spec, name=None, project=None, **kw: (submitted_specs.append(spec), SimpleNamespace(id="collect-1"))[1],
    )

    wc = WizardCommands()

    # Mode A: activations AND vectors on text-only dataset
    act_store = str(tmp_path / "acts.lmdb")
    vec_store = str(tmp_path / "vecs.lmdb")
    wc.submit("collect", {
        "cfg": [str(model_yaml)],
        "device": "cpu",
        "data_kind": "files",
        "data.data_root": str(data_file),
        "data.file_format": "jsonl",
        "data.text_column": "text",
        "data.batch_size": 2,
        "data.num_workers": 0,
        "data.keep_metadata": True,
        "output_mode": "both",
        "addresses": "*layer_output",
        "store_file": act_store,
        "store_backend": "lmdb",
        "store_databank": "activations",
        "vector_file": vec_store,
        "vector_backend": "lmdb",
        "vector_databank": "vectors",
        "vector_kind": "embedding",
        "pool": "mean",
    })
    task_launch.execute(submitted_specs[-1])
    captured = capsys.readouterr().out
    assert "FULL SCAN" not in captured

    # Verify BOTH layer 0 AND layer 1 activations were stored (not just layer 0!) for all 4 sequences
    acts = V.store({"filename": act_store, "backend": "lmdb", "databank": "activations", "readonly": True})
    assert len(acts) == 4
    addrs = sorted(acts.available_addresses())
    assert len(addrs) == 2, f"expected both layers stored, got {addrs}"
    acts.close()

    # Verify 4 sequences * 2 layers = 8 vectors stored
    vecs = V.store({"filename": vec_store, "backend": "lmdb", "databank": "vectors", "readonly": True})
    assert len(V.list_records(vecs)) == 8
    vecs.close()

    # Mode B: vectors ONLY (no activation store written at all)
    vec_only_store = str(tmp_path / "vecs_only.lmdb")
    wc.submit("collect", {
        "cfg": [str(model_yaml)],
        "device": "cpu",
        "data_kind": "files",
        "data.data_root": str(data_file),
        "data.file_format": "jsonl",
        "data.text_column": "text",
        "data.batch_size": 2,
        "data.num_workers": 0,
        "data.keep_metadata": True,
        "output_mode": "vectors",
        "addresses": "*layer_output",
        "vector_file": vec_only_store,
        "vector_backend": "lmdb",
        "vector_databank": "vectors",
        "vector_kind": "embedding",
        "pool": "mean",
    })
    task_launch.execute(submitted_specs[-1])
    vecs_only = V.store({"filename": vec_only_store, "backend": "lmdb", "databank": "vectors", "readonly": True})
    assert len(V.list_records(vecs_only)) == 8
    vecs_only.close()


# ── Bug 3: Gigatoken has_word_mapping constraint & Token Classification ─────────────────────────

def test_gigatoken_has_word_mapping_constraint_and_token_classification(monkeypatch):
    info = registry.get_registry_info(category="tokenizer")["tokenizer"]["variants"]["huggingface"]["implementations"]
    assert info["gigatoken"]["constraints"].get("has_word_mapping") is False
    assert info["gigatoken"]["constraints"].get("has_offset_mappings") is False

    # Passing constraints=['has_word_mapping'] excludes gigatoken and selects default MatformerTokenizer
    cfg = TokenizerConfig(pretrained_name=None)
    tok = registry.create("tokenizer", "huggingface", constraints=["has_word_mapping"], config=cfg)
    assert type(tok) is MatformerTokenizer
    assert tok.supports_word_mapping is True

    # Simulate a GigatokenTokenizer instance attached to a token-classification model
    giga_tok = GigatokenTokenizer(config=TokenizerConfig(pretrained_name=None))
    assert giga_tok.supports_word_mapping is False
    with pytest.raises(NotImplementedError, match="has_word_mapping"):
        giga_tok.encode(["hello", "world"], is_split_into_words=True, return_word_ids=True)

    fake_hf = _FakeTokenizer()
    calls = []

    orig_create = registry.create

    def _fake_create(category, variant, *args, constraints=None, **kwargs):
        if category != "tokenizer":
            return orig_create(category, variant, *args, constraints=constraints, **kwargs)
        calls.append((category, variant, list(constraints or [])))
        assert "has_word_mapping" in (constraints or [])
        return fake_hf

    monkeypatch.setattr(registry, "create", _fake_create)

    upgraded = ensure_word_mapping_tokenizer(giga_tok)
    assert upgraded is fake_hf
    assert calls[-1] == ("tokenizer", "huggingface", ["has_word_mapping"])

    # TaskSession.batch() for a token-level task automatically upgrades GigatokenTokenizer
    fake_model = SimpleNamespace(
        device=torch.device("cpu"),
        tokenizer=giga_tok,
        config=SimpleNamespace(scope="token", max_position_embeddings=32, _matformer_variant="classification"),
    )
    configs = MatformerConfigs.create_configs([])
    configs.model = fake_model.config
    configs.objects.append("model")
    session = TaskSession(fake_model, configs, task="evaluation")
    # EvaluationTask.__init__ upgrades model.tokenizer when token-level!
    task = session.task
    assert isinstance(task, EvaluationTask)
    assert task.word_level is True
    assert fake_model.tokenizer is fake_hf

    # Even if model.tokenizer were replaced back with GigatokenTokenizer before batch(),
    # TaskSession.batch() still uses ensure_word_mapping_tokenizer and succeeds!
    fake_model.tokenizer = giga_tok
    session._word_level_tokenizer = None
    batch = session.batch(["hello world"])
    assert batch.attributes["words"] == [["hello", "world"]]
    assert batch.attributes["word_ids"] is not None
