import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from matformer.dataclasses.tensors_dataclasses import NormalTensor, PaddedTensor
from matformer.matformer_configs import MatformerConfigs
from matformer.matformer_module import MatformerModule
from matformer.interface.commands.plugins import ParamCommands, PluginCommands, SteerCommands
from matformer.plugins.plugin_manager import PluginManager
from matformer.plugins.plugin_modules.steering import Steering, SteeringConfig
from matformer.interface.commands.tasks import ACTIVE, TaskCommands
from matformer.tasks.generation import GenerationTask, GenerationTaskConfig
from matformer.tasks.session import TaskSession
from matformer.transformer_blocks.mixin.text_generation import GenerationMixin
from matformer.generation.chat_template import ChatTemplate
from matformer.vectors.pooling import (
    GenerationTrajectoryConfig,
    LIVE_TRAJECTORIES,
    get_live_trajectory,
    register_live_trajectory,
)


class _DummyTokenizer:
    def __init__(self, vocab_size=64):
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            pad_token_id=0,
            eos_token_id=2,
            bos_token_id=1,
            mask_token_id=3,
            pretrained_name="dummy",
        )
        self.vocab_size = vocab_size

    def encode_tokens(self, text: str) -> list[int]:
        return [4 + (ord(ch) % (self.vocab_size - 5)) for ch in str(text)] or [4]

    def encode(self, text, add_bos=False, add_eos=False, max_length=None, **kwargs):
        texts = [text] if isinstance(text, str) else list(text)
        rows = []
        for t in texts:
            ids = self.encode_tokens(t)
            if add_bos:
                ids = [1] + ids
            if add_eos:
                ids = ids + [2]
            if max_length:
                ids = ids[:max_length]
            rows.append(ids)
        return {"input_ids": rows}

    def decode(self, ids) -> str:
        return "".join(chr(97 + (int(i) % 26)) for i in ids if int(i) not in (0, 1, 2))

    def tokens(self, ids) -> list[str]:
        return [self.decode([i]) for i in ids]


class _TinyBackbone(GenerationMixin, MatformerModule):
    def __init__(self, vocab_size=64, hidden_size=8, n_layers=3):
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=n_layers,
            max_position_embeddings=None,
            is_causal=True,
        )
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            layer = MatformerModule()
            layer.sockets = {}
            layer.attn = nn.Linear(hidden_size, hidden_size, bias=False)
            layer.mlp = nn.Linear(hidden_size, hidden_size, bias=False)
            layer.norm = nn.LayerNorm(hidden_size)
            layer.add_socket("layer_output")
            layer.add_socket("mlp_out")
            self.layers.append(layer)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        # Tie lm_head.weight to embed.weight to test tied-parameter resolution
        self.lm_head.weight = self.embed.weight
        self.sockets = {}
        self.add_socket("encoder")

    def forward(self, x):
        ids = x.tensor if hasattr(x, "tensor") else x
        h = self.embed(ids)
        for layer in self.layers:
            h = h + layer.attn(h)
            m = layer.sockets["mlp_out"](layer.mlp(h))
            h = layer.norm(h + m)
            h = layer.sockets["layer_output"](h)
        h = self.sockets["encoder"](h)
        logits = self.lm_head(h)
        return NormalTensor(tensor=logits)


class _TinyWrapper(MatformerModule, PluginManager):
    def __init__(self, vocab_size=64, hidden_size=8, n_layers=3):
        super().__init__()
        torch.manual_seed(0)
        self.model = _TinyBackbone(vocab_size=vocab_size, hidden_size=hidden_size, n_layers=n_layers)
        self.config = self.model.config
        self.configs = SimpleNamespace()
        self.cache = SimpleNamespace(storage={})
        self.tokenizer = _DummyTokenizer(vocab_size=vocab_size)
        self.chat_template = None
        self.runtime_mode = "eager"
        self.init_plugins()

    def forward(self, x):
        return self.model(x)


@pytest.fixture
def live_env():
    wrapper = _TinyWrapper(vocab_size=64, hidden_size=8, n_layers=3)
    configs = MatformerConfigs.create_configs([])
    configs.import_config({"task": [{"type": "generation", "name": "generation",
                                     "max_new_tokens": 4, "do_sample": False,
                                     "keep_context": True, "use_cache": False}]})
    configs.resolve_references()
    session = TaskSession(wrapper, configs, task="generation")
    cmd = TaskCommands()
    cmd.attach(session, source="tiny")
    try:
        yield wrapper, session, cmd
    finally:
        if cmd in ACTIVE:
            ACTIVE.remove(cmd)


# ── 1. Generation Context & TaskSession Preservation ──────────────────────────

def test_generation_window_guards_none_max_pos(live_env):
    wrapper, session, _cmd = live_env
    task = session.task
    assert wrapper.config.max_position_embeddings is None
    assert task.window() == 0
    assert task.kv_budget() == task.config.max_new_tokens


def test_generation_plain_context_no_doubling(live_env):
    _wrapper, session, cmd = live_env
    p1_len = int(session.batch(["abc"]).pad().tensor.shape[-1])
    p2_len = int(session.batch(["de"]).pad().tensor.shape[-1])

    cmd.feed("abc", stream=False)
    ctx1 = session.task.context_tokens
    assert ctx1 == p1_len + 4
    assert f"{ctx1} tokens in context" in session.task.show_context()

    cmd.feed("de", stream=False)
    ctx2 = session.task.context_tokens
    # Must grow linearly (NOT doubled to ctx1 + ctx1 + p2_len + 4!)
    assert ctx2 == ctx1 + p2_len + 4
    assert f"{ctx2} tokens in context" in session.task.show_context()


def test_generation_chat_mode_context_tokens_and_show_context(live_env):
    wrapper, session, cmd = live_env
    wrapper.chat_template = ChatTemplate(
        "{% for m in messages %}<{{ m.role }}>{{ m.content }}</{{ m.role }}>{% endfor %}"
        "{% if add_generation_prompt %}<assistant>{% endif %}"
    )
    session.configure("use_chat_template", True)
    assert session.task.chat_mode is True
    assert session.task.context_tokens == 0

    cmd.feed("hello", stream=False)
    assert len(session.task.messages) == 2
    assert session.task.context_tokens > 0
    shown = session.task.show_context()
    assert "0 tokens" not in shown
    assert "2 messages" in shown
    assert "1 turn(s)" in shown


def test_session_use_and_configure_preserve_context(live_env):
    _wrapper, session, cmd = live_env
    cmd.feed("hello", stream=False)
    task_before = session._task
    ctx_before = session.task.context_tokens
    assert ctx_before > 0

    # Re-selecting same task must NOT wipe _task or context
    session.use("generation")
    assert session._task is task_before
    assert session.task.context_tokens == ctx_before

    # Live parameter updates (Auto-apply) must update config in-place and preserve context
    session.configure("temperature", 0.7)
    session.configure("top_p", 0.85)
    assert session._task is task_before
    assert session.task.config.temperature == pytest.approx(0.7)
    assert session.task.config.top_p == pytest.approx(0.85)
    assert session.task.context_tokens == ctx_before

    # Structural field still recreates _task
    session.configure("ref_data", "other_split")
    assert session._task is None


# ── 2. Step / Live Generation & Start Paused ──────────────────────────────────

def test_start_paused_step_resume_and_context(live_env):
    _wrapper, session, cmd = live_env
    p1_len = int(session.batch(["hi"]).pad().tensor.shape[-1])
    p2_len = int(session.batch(["xy"]).pad().tensor.shape[-1])

    # Start paused via task.feed(..., start_paused=True)
    res0 = cmd.feed("hi", start_paused=True)
    assert res0["reason"] == "paused"
    assert res0["paused"] is True
    assert res0["step"] == 0
    assert res0["new_text"] == ""
    assert res0["text"] == ""
    assert res0["generated"] == ""
    assert res0["generation_id"]

    # Step +1
    res1 = cmd.step(n_tokens=1)
    assert res1["step"] == 1
    assert res1["paused"] is True
    assert res1["finished"] is False
    assert len(res1["new_text"]) == 1
    assert res1["text"] == res1["new_text"]
    assert res1["generated"] == res1["text"]
    assert session.task.context_tokens == p1_len + 1

    # Step +2
    res2 = cmd.step(n_tokens=2)
    assert res2["step"] == 3
    assert len(res2["new_text"]) == 2
    assert res2["text"] == res1["text"] + res2["new_text"]
    assert session.task.context_tokens == p1_len + 3  # no doubling!

    # Resume remaining 1 token to reach max_new_tokens=4
    res3 = cmd.resume()
    assert res3["step"] == 4
    assert res3["finished"] is True
    assert len(res3["new_text"]) == 1
    assert res3["text"] == res2["text"] + res3["new_text"]
    assert session.task.context_tokens == p1_len + 4

    # Subsequent step with a new prompt starts cleanly and honors prior context
    res4 = cmd.step(prompt="xy", n_tokens=1)
    assert res4["step"] == 1
    assert res4["paused"] is True
    assert session.task.context_tokens == (p1_len + 4) + p2_len + 1


def test_live_trajectory_latest_and_pooling_alias():
    LIVE_TRAJECTORIES.clear()
    register_live_trajectory("gen-first", [{"step": 1}])
    register_live_trajectory("gen-second", [{"step": 1}, {"step": 2}])
    assert get_live_trajectory(None)[0] == "gen-second"
    assert get_live_trajectory("")[0] == "gen-second"
    assert get_live_trajectory("latest")[0] == "gen-second"
    assert get_live_trajectory("gen-first")[0] == "gen-first"

    cfg = GenerationTrajectoryConfig.from_dict({"pooling": "mean", "store_path": None})
    assert cfg.pool == "mean"


# ── 3. Inspector Filter, Tied Weights, Live Interventions & Model Map ─────────

def test_param_and_socket_filters(live_env):
    wrapper, _session, _cmd = live_env
    pcmd = ParamCommands()

    # Substring matching (case-insensitive)
    mlp_res = pcmd.list(pattern="mlp")
    mlp_names = [r["name"] for r in mlp_res["parameters"]]
    assert mlp_names and all("mlp" in n.lower() for n in mlp_names)

    layer2_res = pcmd.list(pattern="2")
    assert any("layers.2" in r["name"] for r in layer2_res["parameters"])

    # Case-insensitive glob matching
    glob_res = pcmd.list(pattern="*ATTN*")
    assert glob_res["parameters"] and all("attn" in r["name"].lower() for r in glob_res["parameters"])

    # PluginManager.find_socket: exact vs substring vs glob
    exact = wrapper.find_socket("encoder")
    assert list(exact.keys()) == ["encoder"]

    sub = wrapper.find_socket("2")
    assert sub and all("2" in k for k in sub)

    sub_mlp = wrapper.find_socket("MLP")
    assert sub_mlp and all("mlp" in k.lower() for k in sub_mlp)

    glob_sock = wrapper.find_socket("*layer_output")
    assert len(glob_sock) == 3


def test_tied_weight_and_live_zero_ablation_changes_output(live_env):
    wrapper, _session, _cmd = live_env
    pcmd = ParamCommands()
    inp = PaddedTensor.from_rows([torch.tensor([5, 6, 7], dtype=torch.long)], pad_value=0)

    # Tied parameter lookup works for lm_head.weight even though tied to embed.weight
    p_lm = wrapper._p("model.lm_head.weight")
    p_emb = wrapper._p("model.embed.weight")
    assert p_lm is p_emb

    with torch.no_grad():
        base_logits = wrapper(inp).tensor.clone()

    # Zero-ablate entire layer 0 mlp weight and confirm live forward output actually changes!
    target = next(r["name"] for r in pcmd.list(pattern="layers.0.mlp")["parameters"])
    res = pcmd.zero_all(target)
    assert res["total_channels"] == 8
    assert res["delta"] > 0.0
    assert torch.all(wrapper._p(target) == 0)

    with torch.no_grad():
        ablated_logits = wrapper(inp).tensor.clone()
    assert not torch.allclose(base_logits, ablated_logits)

    # values() reports total_channels, zeroed_count, edited_count
    vals = pcmd.values(target, offset=0, limit=1024)
    assert vals["total_channels"] == 8
    assert vals["zeroed_count"] == 8
    assert vals["edited_count"] == 8
    assert all(r["zeroed"] and r["edited"] for r in vals["rows"])

    # model_map() reflects zeroed/edited status and valid component keys
    mmap = pcmd.model_map(max_blocks_per_param=4)
    valid_comps = {"embed", "attn", "mlp", "norm", "head", "other"}
    found_target = None
    for g in mmap["groups"]:
        for pr in g["params"]:
            assert pr["component"] in valid_comps
            if pr["name"] == target:
                found_target = pr
    assert found_target is not None
    assert all(b["zeroed"] and b["edited"] for b in found_target["blocks"])

    # Restore brings exact original logits back
    pcmd.restore(target)
    with torch.no_grad():
        restored_logits = wrapper(inp).tensor.clone()
    assert torch.allclose(base_logits, restored_logits)

    # Range scaling & set_all
    pcmd.set_channels(target, start=0, end=4, scale=0.5)
    assert pcmd.values(target)["edited_count"] == 4
    pcmd.set_all(target, scale=2.0)
    pcmd.restore(target)


# ── 4. Multi-Vector Steering & Live Intensity Slider ─────────────────────────

def test_multi_vector_steering_and_live_set_alpha(live_env):
    wrapper, _session, _cmd = live_env
    scmd = SteerCommands()
    plcmd = PluginCommands()
    sock = "layers.0.layer_output"

    d1 = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    d2 = [0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    # Mount first from pasted JSON string, second from list, BOTH on same socket with custom names
    r1 = scmd.apply(direction=json.dumps(d1), socket=sock, alpha=1.5, name="concept_a")
    r2 = scmd.apply(direction=d2, socket=sock, alpha=-0.5, name="concept_b")
    id1 = r1["mounted"][0]["id"]
    id2 = r2["mounted"][0]["id"]
    assert id1 != id2

    # Both have kind == "steering" and expose alpha/name/positions/dim in plugin.list & steer.list
    s_rows = scmd.list()["steering"]
    assert len(s_rows) == 2
    assert {r["name"] for r in s_rows} == {"concept_a", "concept_b"}
    assert all(r["dim"] == 8 for r in s_rows)

    p_rows = [r for r in plcmd.list()["plugins"] if r["kind"] == "steering"]
    assert len(p_rows) == 2
    assert all("alpha" in r and "positions" in r and "dim" in r for r in p_rows)

    # Verify additive combination directly through the socket
    x = torch.zeros(1, 2, 8)
    out = wrapper.sockets[sock](x)
    expected = torch.tensor([1.5, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert torch.allclose(out[0, 0], expected)

    # Live steer.set_alpha immediately updates alpha & config.alpha without detach/reattach
    upd = scmd.set_alpha(id1, 3.0)
    assert upd["alpha"] == pytest.approx(3.0)
    assert wrapper.plugins[id1].config.alpha == pytest.approx(3.0)
    out2 = wrapper.sockets[sock](x)
    assert out2[0, 0, 0].item() == pytest.approx(3.0)
    assert out2[0, 0, 1].item() == pytest.approx(-1.0)

    # steer.clear removes both custom-named steering plugins
    cleared = scmd.clear()
    assert set(cleared["removed"]) == {id1, id2}
    assert scmd.list()["steering"] == []


# ── 5. TOML & GUI Core Handler Checks ────────────────────────────────────────

def test_toml_specs_and_gui_core_task_handlers():
    root = Path(__file__).resolve().parents[2]
    task_toml = tomllib.loads((root / "matformer/interface/gui/toml/pages/task.toml").read_text())
    internals_toml = tomllib.loads((root / "matformer/interface/gui/toml/pages/internals.toml").read_text())

    # task.toml: single on_open fetch (no [on] open double-fetch), pool fixed, start_paused present
    assert task_toml["page"]["on_open"] == ["state"]
    assert "open" not in (task_toml.get("on") or {})
    rec_do = task_toml["dialog"]["record_trajectory"]["do"][0]["params"]["config"]
    assert "pool" in rec_do and "pooling" not in rec_do
    assert "quick_steer" in task_toml["dialog"]
    raw_task = (root / "matformer/interface/gui/toml/pages/task.toml").read_text()
    assert 'id = "start_paused"' in raw_task

    # internals.toml: no cross-pane nav to steering, Whole Model Map + scale_param present
    raw_int = (root / "matformer/interface/gui/toml/pages/internals.toml").read_text()
    assert 'nav = "steering"' not in raw_int
    assert "whole_model_cluster_map" in raw_int
    assert "param.zero_all" in raw_int
    assert "scale_param" in internals_toml["dialog"]

    # gui/core/task.py: send honors start_paused, state_answer resets stream.switched
    from matformer.interface.gui.core import task as gui_task

    calls = []

    class _FakeServer:
        up = True

        def call(self, method, params, cb=None):
            calls.append((method, params))
            if cb and method == "task.step":
                cb({"new_text": "", "text": "already_printed", "step": 2, "finished": True, "generation_id": None})

    class _FakeRenderer:
        def __init__(self):
            self.puts = []

        def clear_value(self, _w):
            pass

        def console_put(self, _w, text, tag=None):
            self.puts.append((text, tag))

    class _FakeStream:
        busy = False
        switched = True

        def begin(self, _t):
            pass

        def answer(self, _p):
            pass

        def task_state(self, _s):
            self.seen_switched_during_state = self.switched

    stream = _FakeStream()
    renderer = _FakeRenderer()
    page = SimpleNamespace(
        spec={"page": {"task_type": "generation"}},
        refs={"stream": stream, "prompt": object(), "transcript": object()},
        getters={"prompt": lambda: "hello", "start_paused": lambda: True},
        renderer=renderer,
        fetch=lambda _s: None,
    )
    app = SimpleNamespace(
        server=_FakeServer(),
        renderer=renderer,
        pages={"task_gen": page},
        current="task_gen",
        status=lambda _m: None,
        toast=lambda _m, error=False: None,
    )

    gui_task.send(app, page, {})
    assert calls[-1] == ("task.feed", {"text": "hello", "start_paused": True})

    # state_answer resets stream.switched = False on active page
    stream.switched = True
    gui_task.state_answer(app, page, {"result": {"loaded": True, "task": "forward"}})
    assert stream.seen_switched_during_state is False

    # task_step with new_text="" does NOT duplicate 'already_printed'
    renderer.puts.clear()
    page.getters["prompt"] = lambda: ""
    gui_task.task_step(app, page, {"step": {"n_tokens": 1}})
    assert not any("already_printed" in txt for txt, _ in renderer.puts)
