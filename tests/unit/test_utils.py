"""CPU unit tests for chat_template, tokenizer chat/gigatoken fallback, tensor_stats, vectors, wizards, analysis, and exports."""
import contextlib
import json
import sys
import types
from dataclasses import replace

import pytest
import torch
import torch.nn as nn

from matformer import vectors, wizards
from matformer.dataclasses.model_dataclasses import TokenizerConfig
from matformer.dataclasses.tensors_dataclasses import NormalTensor, PaddedTensor, UnpaddedTensor
from matformer.dataclasses.training_dataclasses import TrainingConfig
from matformer.interface.gui.core import exports
from matformer.interface.gui.core.analysis import parse_flat
from matformer.matformer_configs import MatformerConfigs
from matformer.matformer_module import ParameterEditor
from matformer.matformer_registry import registry
from matformer.matformer_tokenizers import GigatokenTokenizer, MatformerTokenizer
from matformer.tasks.analysis import (
    ActivationAnalysis, ActivationAnalysisConfig, StaticModelAnalysis, StaticModelAnalysisConfig,
)
from matformer.generation.chat_template import ChatTemplate
from matformer.training.profiling import ComponentProfiler
from matformer.utils.tensor_stats import RunningStats, compute_tensor_stats
from matformer.vectors.pooling import pool_tensor


class _CharBackend:
    name_or_path = "stub-char"
    bos_token, eos_token, pad_token, mask_token = "<bos>", "<eos>", "<pad>", "<mask>"
    bos_token_id, eos_token_id, pad_token_id, mask_token_id = 1, 2, 0, 3
    vocab_size = 65536
    _SPECIALS = {"<bos>": 1, "<eos>": 2, "<pad>": 0, "<mask>": 3}

    def convert_tokens_to_ids(self, token): return self._SPECIALS.get(token)

    def __call__(self, texts, add_special_tokens=False, return_tensors=None,
                 padding=False, max_length=None, truncation=False, **kwargs):
        seqs = [[ord(c) for c in t] for t in texts]
        if return_tensors == "pt":
            width = max_length if padding == "max_length" else max((len(s) for s in seqs), default=0)
            ids, masks = [], []
            for s in seqs:
                s = s[:width] if truncation and width is not None else s
                pad = max(0, width - len(s))
                ids.append(s + [0] * pad)
                masks.append([1] * len(s) + [0] * pad)
            return {"input_ids": torch.tensor(ids, dtype=torch.long), "attention_mask": torch.tensor(masks, dtype=torch.long)}
        return {"input_ids": seqs, "attention_mask": [[1] * len(s) for s in seqs]}

    def decode(self, ids): return "".join(chr(i) for i in ids if i > 3)
    def batch_decode(self, batch): return [self.decode(ids) for ids in batch]


# ── 1. ChatTemplate & Tokenizer ─────────────────────────────────────────────────────────────────

def test_chat_template_render_encode_continue_and_features():
    tpl = (
        "<s>{% for message in messages %}{{ message['role'] }}\n{{ message['content'] }}\n</s>\n{% endfor %}"
        "{% if add_generation_prompt %}<s>assistant\n{% endif %}"
    )
    ct = ChatTemplate(tpl)
    msgs = [{"role": "system", "content": "Be nice."}, {"role": "user", "content": "Hi there"}]
    rendered = ct.render(msgs, add_generation_prompt=True)
    assert "Be nice." in rendered and rendered.endswith("assistant\n") and ct.features == []

    chars = lambda s: [ord(c) for c in s]
    assert ct.encode(msgs, chars, add_generation_prompt=True) == ct.encode_whole(msgs, chars, add_generation_prompt=True)
    assert [k for k, _ in ct.segments(msgs, add_generation_prompt=True)] == ["lit", "content", "lit", "content", "lit"]
    assert ct.render(msgs + [{"role": "assistant", "content": '{"a": '}], continue_final_message=True).rstrip().endswith('{"a":')

    think = ChatTemplate("{% for m in messages %}{{ m['content'] }}{% endfor %}{% if enable_thinking %}think{% endif %}")
    assert think.features == ["enable_thinking"]
    with pytest.raises(ValueError):
        ChatTemplate("   ")


def test_tokenizer_chat_template_and_gigatoken_fallback(monkeypatch):
    tok = MatformerTokenizer(tokenizer=_CharBackend())
    with pytest.raises(ValueError, match="chat_template"):
        tok.encode("hello", apply_chat_template=True)

    tok.chat_template = ChatTemplate(
        "{% for message in messages %}<{{ message['role'] }}>{{ message['content'] }}</{{ message['role'] }}>{% endfor %}"
        "{% if add_generation_prompt %}<assistant>{% endif %}"
        "{% if enable_thinking is defined and not enable_thinking %}<no_think>{% endif %}"
    )
    out = tok.encode("Hi", add_bos=True, add_eos=True, apply_chat_template=True,
                     system_prompt="Sys", add_generation_prompt=True, chat_options={"enable_thinking": False})
    assert tok.decode(out["input_ids"][0]) == "<system>Sys</system><user>Hi</user><assistant><no_think>"
    assert tok.decode(tok.encode(["a", "b"], apply_chat_template=True)["input_ids"]) == ["<user>a</user>", "<user>b</user>"]

    tok_u = MatformerTokenizer(tokenizer=_CharBackend(), max_seq_len=32, return_tensors="unpadded_tensor")
    tok_u.chat_template = tok.chat_template
    assert isinstance(tok_u.encode("Hi", apply_chat_template=True)["input_ids"], UnpaddedTensor)
    with pytest.raises(ValueError, match="is_split_into_words"):
        tok.encode(["a", "b"], is_split_into_words=True, apply_chat_template=True)

    # Gigatoken per-config fallback without global blacklisting
    calls = []

    class _FakeGiga:
        def __init__(self, src):
            calls.append(src)
            if src == "unsupported-tok":
                raise ValueError("unsupported")
        def as_hf(self): return _CharBackend()

    monkeypatch.setitem(sys.modules, "gigatoken", types.SimpleNamespace(Tokenizer=_FakeGiga))
    monkeypatch.setitem(registry.importable_packages, "gigatoken", True)
    monkeypatch.setattr(MatformerTokenizer, "_load_backend", lambda self, src: _CharBackend())
    registry.test_results.pop("GigatokenTokenizer", None)

    with pytest.warns(UserWarning, match="gigatoken cannot load"):
        bad = registry.create("tokenizer", "huggingface", config=TokenizerConfig(pretrained_name="unsupported-tok"))
    assert type(bad) is MatformerTokenizer and registry.test_results.get("GigatokenTokenizer") is None
    calls.clear()
    good = registry.create("tokenizer", "huggingface", config=TokenizerConfig(pretrained_name="supported-tok"))
    assert type(good) is GigatokenTokenizer and calls == ["supported-tok"]


# ── 2. Tensor stats & ParameterEditor ───────────────────────────────────────────────────────────

def test_tensor_stats_running_stats_and_parameter_editor():
    stats = compute_tensor_stats(torch.randn(8, 16), spectral=True)
    assert stats["shape"] == (8, 16) and stats["numel"] == 128 and stats["effective_rank"] > 0 and stats["nonfinite"] == 0
    assert compute_tensor_stats(torch.zeros(4, 4))["std"] == 0
    assert compute_tensor_stats(torch.empty(0)) is None

    pt = PaddedTensor(
        tensor=torch.tensor([[[1.0, 1.0], [1.0, 1.0], [100.0, 100.0]], [[3.0, 3.0], [0.0, 0.0], [0.0, 0.0]]]),
        padding_mask=torch.tensor([[False, False, True], [False, True, True]]),
    )
    assert pt.stats(spectral=False)["max"] == 3.0 and pt.stats(spectral=False)["numel"] == 6
    assert NormalTensor(tensor=torch.ones(2, 3)).stats(spectral=False)["mean"] == 1.0

    class Holder(nn.Module, ParameterEditor):
        def __init__(self):
            super().__init__()
            self.inner = nn.Linear(4, 3, bias=False)
            self._mappings = {"weight": "inner.weight"}

    assert Holder().stats("weight", spectral=True)["shape"] == (3, 4)

    rs = RunningStats()
    rs.update({"mean": 1.0, "max": 1.0}, weight=1)
    rs.update({"mean": 3.0, "max": 5.0}, weight=3)
    assert rs.summary()["mean"] == 2.5 and rs.summary()["max_max"] == 5.0


# ── 3. Vectors & Pooling ────────────────────────────────────────────────────────────────────────

def test_vectors_store_classify_export_and_pooling(tmp_path):
    store = vectors.store({"filename": str(tmp_path / "v.lmdb"), "backend": "lmdb", "databank": "vectors", "readonly": False})
    vectors.save(store, vectors.VectorRecord(name="p1", vector=[1.0, 0.0], kind="prototype", label="one", tags=["t"]))
    vectors.save(store, vectors.VectorRecord(name="p2", vector=[0.9, 0.1], kind="prototype", label="one"))
    vectors.save(store, vectors.VectorRecord(name="q1", vector=[0.0, 1.0], kind="prototype", label="two"))
    assert {r["name"] for r in vectors.list_records(store)} == {"p1", "p2", "q1"}
    assert vectors.classify(store, [1.0, 0.05], k=3, kind="prototype")["labels"][0]["label"] == "one"
    assert vectors.delete(store, "q1") is True and vectors.find(store, "q1") is None

    payload = vectors.export_json(store)
    other = vectors.store({"filename": str(tmp_path / "v2.lmdb"), "backend": "lmdb", "databank": "vectors", "readonly": False})
    assert len(vectors.import_json(other, payload)) == 2

    # StoreCommands._values works (torch imported cleanly)
    from matformer.interface.commands.vectors import StoreCommands
    vals = StoreCommands._values(torch.tensor([1.0, float("nan"), 2.0]), None)
    assert torch.equal(vals, torch.tensor([1.0, 2.0]))

    t = torch.tensor([[[1.0, 0.0], [3.0, 2.0], [5.0, 4.0]]])
    assert torch.allclose(pool_tensor(t, pool="mean"), torch.tensor([[3.0, 2.0]]))
    assert torch.allclose(pool_tensor(t, pool="last"), torch.tensor([[5.0, 4.0]]))
    assert torch.allclose(pool_tensor(t, pool="mean", positions=[0, 2]), torch.tensor([[3.0, 2.0]]))
    mask = torch.tensor([[False, False, True], [False, True, True]])
    assert torch.allclose(pool_tensor(torch.tensor([[[1.0], [3.0], [9.0]], [[2.0], [9.0], [9.0]]]), mask=mask, pool="mean"),
                          torch.tensor([[2.0], [2.0]]))


# ── 4. Wizards ──────────────────────────────────────────────────────────────────────────────────

def test_wizards_catalog_schemas_plans_and_actions():
    ids = {row["id"] for row in wizards.catalog()}
    assert {"train", "annotate", "mdat_create", "mdat_ingest", "mdat_pretokenize", "mdat_view", "mdat_prepare"} <= ids

    train_w = wizards.load("train")
    schema = wizards.schema(train_w, {"mode": "scratch", "model_kind": "autoregressive"})
    steps = {s["id"]: s for s in schema["steps"]}
    model_fields = {f["name"]: f for f in steps["model"]["fields"]}
    assert model_fields["model.hidden_size"]["advanced"] is False
    assert model_fields["model.rms_norm_eps"]["advanced"] is True
    assert "masking" not in steps
    assert "masking" in {s["id"] for s in wizards.schema(train_w, {"mode": "scratch", "model_kind": "masked"})["steps"]}

    plan = wizards.plan(train_w, {
        "mode": "scratch", "model_kind": "autoregressive", "data_kind": "lazy",
        "tokenizer.pretrained_name": "tokenizer", "data.data_root": "/tmp/data.jsonl",
        "training.run_name": "run", "training.project_name": "project",
    })
    configs = MatformerConfigs.create_configs(stdin=plan["config"])
    configs.resolve_references()
    assert configs.model.hidden_size == 512
    assert configs.training.learning_signals == ["autoregressive"]
    assert configs.training.logger == ["sqlite", "tqdm"]
    assert TrainingConfig.from_dict({"logger": "sqlite"}).logger == ["sqlite"]
    assert TrainingConfig.from_dict({"logger": [["sqlite"]]}).logger == ["sqlite"]

    pretok_cmds = wizards.action(wizards.load("mdat_pretokenize"), {
        "container": "/tmp/c", "strategy_mode": "new", "strategy_name": "tokens",
        "tokenizer_name": "tok", "chunk_size": 512, "splitter_class": "split_and_tokenize_by_nltk_sentences",
        "target": "one", "dataset": "ds", "parallel": False, "processes": 0, "batch": 16, "resume": False,
    })["commands"]
    assert [c["cmd"] for c in pretok_cmds] == ["open", "strat_add", "pretok", "close"]

    view_cmds = wizards.action(wizards.load("mdat_view"), {
        "container": "/tmp/c", "mode": "head", "view_name": "small", "n": 10,
        "source_view": "default", "shuffle_source": True, "shuffle": True, "use": True,
    })["commands"]
    assert [c["cmd"] for c in view_cmds] == ["open", "shuffle", "head_view", "shuffle", "use", "close"]


# ── 5. Analysis tasks, ComponentProfiler, parse_flat & exports ──────────────────────────────────

def test_analysis_tasks_profiler_and_exports(tmp_path):
    class Sink:
        def __init__(self): self.summary = None
        def log(self, *a, **kw): pass
        def log_summary(self, task, values, **kw): self.summary = (task, values)
        def start_task(self, *a, **kw): return None
        def finish_task(self, *a, **kw): return None

    class TinyWrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = nn.Linear(4, 4)
            self.runtime_mode, self.scheduler, self.learning_signal_selector = "live", None, None

        def forward(self, batch): return replace(batch, tensor=self.block(batch.tensor))

        @contextlib.contextmanager
        def trace_activations(self, sink, include=None, exclude=None):
            h = self.block.register_forward_hook(lambda m, i, o: sink("block", o))
            try: yield {"block": self.block}
            finally: h.remove()

        def collect_module_diagnostics(self): return {"block": {"width": 4.0}}

    model, sink = TinyWrapper(), Sink()
    s_summary = StaticModelAnalysis(StaticModelAnalysisConfig(name="static"), model=model, logger=sink).run()
    assert s_summary["model/parameters"] == 20 and "weights/block/weight/effective_rank" in s_summary

    act_task = ActivationAnalysis(ActivationAnalysisConfig(name="act", gradients=False, module_logs=True), model=model, logger=sink)
    act_task.begin_task()
    act_task.process_batch(NormalTensor(tensor=torch.randn(5, 4)))
    a_summary = act_task.compute()
    assert a_summary["batches"] == 1 and a_summary["tokens"] == 5 and "activations/block/mean" in a_summary
    assert "diagnostics/block/width" in a_summary

    with ComponentProfiler(model) as prof:
        model(NormalTensor(tensor=torch.randn(5, 4)))
    assert prof.report()["profile/block/calls"] == 1

    rows = parse_flat({"weights/encoder/blocks/layers/3/attn/q_proj/weight/std": 0.5,
                       "model/parameters": 100, "weights/all/note": "text"})
    assert len(rows) == 2 and {r["metric"]: r for r in rows}["std"]["layer"] == 3

    exports.write_rows(tmp_path / "t.csv", [{"a": 1, "b": "x<y"}], ["a", "b"], "t")
    exports.write_rows(tmp_path / "t.json", [{"a": 1, "b": "x<y"}], ["a", "b"])
    exports.write_rows(tmp_path / "t.html", [{"a": 1, "b": "x<y"}], ["a", "b"])
    exports.write_text(tmp_path / "l.html", "a < b", "log")
    assert "a,b" in (tmp_path / "t.csv").read_text()
    assert json.loads((tmp_path / "t.json").read_text())[0]["b"] == "x<y"
    assert "x&lt;y" in (tmp_path / "t.html").read_text() and "&lt;" in (tmp_path / "l.html").read_text()


def test_presentations_preferences_catalog_schema_and_profiler_logger(tmp_path, monkeypatch):
    from dataclasses import dataclass
    from matformer.logging.base import MatformerLogger
    from matformer.logging.run_db import Catalog
    from matformer.utils import preferences, schema
    from matformer.utils.key_templates import classify_component
    from matformer.utils.presentations import Graph, Plot, Plot3D, PresentationObject, Table

    @dataclass
    class _DemoCard(PresentationObject):
        _payload_marker = "__demo_card__"
        title: str = ""
        values: list[float] = None

    try:
        card = _DemoCard(title="ok", values=[1.5, 2.5])
        assert PresentationObject.from_payload(card.asdict()) == card
        p3 = Plot3D(title="3d", z_label="Z")
        p3.add_series("s", [0.0], [1.0], z=(2.0,))
        wire = p3.asdict()
        assert wire["__plot__"] and wire["__plot3d__"]
        rt = PresentationObject.from_payload(wire)
        assert isinstance(rt, Plot3D) and rt.series[0].z == [2.0]
        assert isinstance(PresentationObject.from_payload(Graph(title="g").asdict()), Graph)
        assert isinstance(PresentationObject.from_payload(Table(["a"], [[1]]).asdict()), Table)
        assert isinstance(Plot.from_dict(wire), Plot3D)
    finally:
        PresentationObject._registry.pop("__demo_card__", None)

    monkeypatch.setattr(preferences, "directory", lambda: tmp_path)
    pf_ini = preferences.PreferenceFile("registry")
    pf_ini.set("attention.normal", "sdpa")
    assert pf_ini.get("attention.normal") == "sdpa" and pf_ini.unset("attention.normal")
    pf_toml = preferences.PreferenceFile("server")
    pf_toml.set("port", "9999")
    assert pf_toml.get("port") == 9999 and pf_toml.unset("port")

    cat = Catalog(tmp_path / "catalog.db")
    assert cat.replace_server("s1", [{"id": "p/r1", "project": "p", "run": "r1", "started": "2026-01-01"}]) == 1
    assert cat.upsert([{"server": "s2", "id": "p/r2", "project": "p", "run": "r2", "started": "2026-01-02"}]) == 1
    assert len(cat.all()) == 2 and "server" not in cat.as_rows()[0]
    cat.forget("s1", "p/r1")
    assert len(cat.all()) == 1

    assert schema.is_path_name("save_dir") and not schema.is_path_name("model_class")
    assert classify_component("layers.0.attn.q_proj")[1] == "attention"
    assert classify_component("layers.0.attn.rotary_embedding")[1] == "rope"
    assert classify_component("layers.0.attn.attn_kernel")[1] == "attention_kernel"

    logged = {}
    class _Sink:
        def log(self, row, step=None): logged.update(row)
        def flush(self): pass
        def close(self): pass

    mod = nn.Module()
    mod.attn = nn.Linear(4, 4)
    mod.rotary_embedding = nn.Identity()
    with ComponentProfiler(mod, logger=MatformerLogger(_Sink()), step=3) as prof:
        with prof.phase("forward"):
            mod.rotary_embedding(mod.attn(torch.randn(2, 4)))
    assert logged["profile/attention/calls"] == 1 and "profile/total_seconds" in logged
    assert "profile/attention/self_seconds" in logged and logged["profile/rope/calls"] == 1
    assert logged["profile/phase.forward/calls"] == 1 and "Phases:" in prof.format_summary()
    assert "weights_mib" in prof.memory_breakdown()
