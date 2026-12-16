from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from matformer.dataclasses.tensors_dataclasses import TensorDC
from matformer.interface.gui.core.plugin_panels import (
    collect_slot_panels,
    match_plugin_kind,
    visible_slot_panels,
)
from matformer.interface.commands.sae import SAECommands
from matformer.interpretability.sae.sparse_autoencoders import TopKAutoEncoder, TopKSAEConfig
from matformer.matformer_registry import registry
from matformer.interface.commands.plugins import PluginCommands, SteerCommands
from matformer.plugins.plugin_manager import PluginManager
from matformer.plugins.plugin_modules.steering import Steering, SteeringConfig
from matformer.plugins.socket_mixin import SocketMixin
from matformer.utils.matformer_cache import ensure_cache


class _TinyInner(SocketMixin, nn.Module):
    def __init__(self, hidden_size: int = 8):
        super().__init__()
        self.init_sockets()
        self.add_socket("layer_output")
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.eye_(self.proj.weight)

    def forward(self, x):
        self.stream.init(x)
        if isinstance(self.stream.x, torch.Tensor):
            self.stream.x = self.proj(self.stream.x)
        else:
            self.stream.x = self.stream.x.apply(self.proj)
        self.stream.apply("layer_output")
        return self.stream.x


class _TinyModel(PluginManager, nn.Module):
    def __init__(self, hidden_size: int = 8):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size, num_hidden_layers=1)
        self.cache = ensure_cache(None)
        self.model = _TinyInner(hidden_size)
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.plugins = {}
        self.index_sockets()

    def forward(self, x):
        return self.model(x)


def _bind_fake_session(monkeypatch, model):
    session = SimpleNamespace(model=model)
    monkeypatch.setattr("matformer.interface.commands.tasks.active_session", lambda: session)
    return session


def _unbind_session(monkeypatch):
    def _raise():
        raise RuntimeError("No model loaded: use task.load first.")
    monkeypatch.setattr("matformer.interface.commands.tasks.active_session", _raise)


def test_registry_discovers_builtin_steering_and_sae_panels():
    panels = registry.list_gui_panels(slot="task_inspector")
    ids = {p.panel_id: p for p in panels}
    assert "steering" in ids
    assert "sae" in ids
    assert ids["steering"].plugin_kind == "steering"
    assert ids["steering"].order == 10
    assert ids["steering"].toml_path is not None and ids["steering"].toml_path.is_file()
    assert ids["sae"].plugin_kind == "*sae*"
    assert ids["sae"].order == 20
    assert ids["sae"].toml_path is not None and ids["sae"].toml_path.is_file()
    assert "sae" in registry.list_commands()


def test_collect_and_visible_slot_panels_rules():
    temp_id = "_test_always_panel"
    inline_toml = """
[panel]
id = "_test_always_panel"
title = "Always Test"
on_open = ["ping"]

[source.ping]
rpc = "plugin.kinds"

[[view]]
type = "head"
text = "Test"
"""
    try:
        registry.add_gui_panel(
            temp_id,
            title="Always Test",
            slot="task_inspector",
            toml_str=inline_toml,
            plugin_kind="unused_kind",
            when="always",
            order=99,
        )
        assert match_plugin_kind("*sae*", ["topk_sae"]) is True
        assert match_plugin_kind("*sae*", ["steering"]) is False

        collected_none = collect_slot_panels(registry, slot="task_inspector", mounted_kinds=[])
        by_id = {p["id"]: p for p in collected_none}
        assert by_id["steering"]["mounted"] is False
        assert by_id["sae"]["mounted"] is False
        assert by_id["sae"]["refresh_on_feed"] is True
        assert by_id["steering"]["spec"]["page"]["embedded"] is True
        assert by_id[temp_id]["when"] == "always"

        shown_none = [p["id"] for p in visible_slot_panels(collected_none)]
        assert temp_id in shown_none
        assert "steering" not in shown_none
        assert "sae" not in shown_none

        shown_pinned = [p["id"] for p in visible_slot_panels(collected_none, pinned=["steering"])]
        assert "steering" in shown_pinned

        shown_hidden = [p["id"] for p in visible_slot_panels(collected_none, hidden=[temp_id])]
        assert temp_id not in shown_hidden

        shown_pinned_overrides_hidden = [
            p["id"] for p in visible_slot_panels(collected_none, pinned=[temp_id], hidden=[temp_id])
        ]
        assert temp_id in shown_pinned_overrides_hidden

        collected_sae = collect_slot_panels(registry, slot="task_inspector", mounted_kinds=["topk_sae"])
        shown_sae = [p["id"] for p in visible_slot_panels(collected_sae)]
        assert "sae" in shown_sae
        assert "steering" not in shown_sae
    finally:
        registry.gui_panels.pop(temp_id, None)


def test_plugin_commands_gui_panels_without_loaded_model(monkeypatch):
    _unbind_session(monkeypatch)
    res = PluginCommands().gui_panels("task_inspector")
    assert res["slot"] == "task_inspector"
    assert res["mounted_kinds"] == []
    panel_ids = {p["id"] for p in res["panels"]}
    assert {"steering", "sae"}.issubset(panel_ids)
    assert SteerCommands().list() == {"steering": []}
    assert SAECommands().list() == {"saes": []}
    assert SAECommands().features()["features"] == []


def test_live_steering_toggle_and_commands(monkeypatch):
    model = _TinyModel(hidden_size=8)
    _bind_fake_session(monkeypatch, model)
    direction = [1.0, 0.0, -1.0, 0.0, 0.5, 0.0, 0.0, 0.0]
    cfg = SteeringConfig(direction=direction, alpha=2.0, positions="all")
    mounted = model.attach("layer_output", cfg, name="steering")
    assert len(mounted) == 1
    plug = mounted[0]
    assert isinstance(plug, Steering)
    assert plug.enabled is True

    x = torch.zeros(1, 2, 8)
    out_on = model(x)
    expected = torch.tensor(direction, dtype=torch.float32) * 2.0
    assert torch.allclose(out_on[0, 0], expected)
    assert torch.allclose(out_on[0, 1], expected)

    cmds = SteerCommands()
    listed = cmds.list()["steering"]
    assert len(listed) == 1
    row = listed[0]
    assert row["id"] == plug.id
    assert row["socket"] == "layer_output"
    assert row["alpha"] == pytest.approx(2.0)
    assert row["enabled"] is True
    assert row["positions"] == "all"
    assert row["dim"] == 8

    # Bare update(id) toggles enabled off.
    toggled = cmds.update(id=plug.id)
    assert toggled["enabled"] is False
    assert "msg" in toggled
    out_off = model(x)
    assert torch.allclose(out_off, x)

    # Explicit update re-enables, changes alpha and positions.
    updated = cmds.update(id=plug.id, alpha=3.0, enabled=True, positions="last")
    assert updated["enabled"] is True
    assert updated["alpha"] == pytest.approx(3.0)
    assert updated["positions"] == "last"
    out_last = model(x)
    assert torch.allclose(out_last[0, 0], torch.zeros(8))
    assert torch.allclose(out_last[0, 1], torch.tensor(direction, dtype=torch.float32) * 3.0)

    # PluginCommands.gui_panels marks steering mounted.
    gp = PluginCommands().gui_panels("task_inspector")
    assert "steering" in gp["mounted_kinds"]
    assert {p["id"]: p["mounted"] for p in gp["panels"]}["steering"] is True


def test_live_sae_recording_clamping_scaling_and_commands(monkeypatch):
    torch.manual_seed(0)
    model = _TinyModel(hidden_size=8)
    _bind_fake_session(monkeypatch, model)
    sae_cfg = TopKSAEConfig(
        d_in=8,
        d_sae=16,
        k=4,
        sparse_activations=True,
        ignore_sae_output=True,
    )
    mounted = model.attach("layer_output", sae_cfg, name="topk_sae")
    assert len(mounted) == 1
    sae = mounted[0]
    assert isinstance(sae, TopKAutoEncoder)
    sae.eval()
    model.eval()

    x = TensorDC(tensor=torch.randn(1, 3, 8))
    # Default ignore_sae_output=True and intervene=False leaves output untouched, but records features.
    out_passthrough = model(x)
    assert torch.allclose(out_passthrough.tensor, x.tensor)
    assert len(sae.last_top_features) > 0
    top0 = sae.last_top_features[0]
    assert set(top0.keys()) == {"feature", "max", "mean", "active_tokens", "total_tokens", "clamped"}
    assert top0["total_tokens"] == 3
    assert top0["active_tokens"] >= 1
    assert top0["clamped"] == ""

    # Plain torch.Tensor compatibility in eval mode.
    sae.intervene = True
    plain_out = sae(torch.randn(2, 8))
    assert isinstance(plain_out, torch.Tensor) and plain_out.shape == (2, 8)
    sae.intervene = False

    cmds = SAECommands()
    listed = cmds.list()["saes"]
    assert len(listed) == 1
    assert listed[0]["id"] == sae.id
    assert listed[0]["d_in"] == 8
    assert listed[0]["d_sae"] == 16
    assert listed[0]["clamps"] == 0
    assert listed[0]["intervene"] is False

    # Re-run model so last_top_features corresponds to x.
    model(x)
    feats_before = cmds.features(topk=10)
    assert feats_before["id"] == sae.id
    target_feat = feats_before["features"][0]["feature"]

    # Enable intervene without clamps to get baseline SAE reconstruction.
    res_int = cmds.set_intervene(enabled=True)
    assert res_int["intervene"] is True
    out_recon = model(x).tensor.clone()
    assert not torch.allclose(out_recon, x.tensor)

    # Clamp target feature to a strong value and verify output tensor changes.
    res_clamp = cmds.clamp(feature=target_feat, value=10.0)
    assert str(target_feat) in res_clamp["clamps"]
    assert res_clamp["intervene"] is True
    assert "msg" in res_clamp
    out_clamped = model(x).tensor.clone()
    assert not torch.allclose(out_clamped, out_recon)
    clamped_rows = {r["feature"]: r for r in cmds.features(topk=25)["features"]}
    assert clamped_rows[target_feat]["clamped"] == "=10"
    assert clamped_rows[target_feat]["max"] == pytest.approx(10.0, abs=1e-4)

    # Scale another feature and verify output changes again.
    res_scale = cmds.clamp(feature=target_feat, scale=2.5)
    assert str(target_feat) in res_scale["scales"]
    assert str(target_feat) not in res_scale["clamps"]
    out_scaled = model(x).tensor.clone()
    assert not torch.allclose(out_scaled, out_clamped)
    assert not torch.allclose(out_scaled, out_recon)

    # Clear single feature clamp resets intervene when no clamps remain.
    res_clear = cmds.clear_clamps(feature=target_feat)
    assert res_clear["clamps"] == {}
    assert res_clear["scales"] == {}
    assert res_clear["intervene"] is False
    out_restored = model(x)
    assert torch.allclose(out_restored.tensor, x.tensor)

    # PluginCommands.gui_panels marks sae mounted via glob "*sae*".
    gp = PluginCommands().gui_panels("task_inspector")
    assert "topk_sae" in gp["mounted_kinds"]
    assert {p["id"]: p["mounted"] for p in gp["panels"]}["sae"] is True


def test_speccheck_passes_on_all_pages_and_plugin_panels():
    root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [sys.executable, str(root / "tools" / "speccheck.py")],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"speccheck failed:\n{proc.stdout}\n{proc.stderr}"
    assert "clean" in proc.stdout
    assert "2 plugin panels" in proc.stdout or "plugin panels" in proc.stdout
