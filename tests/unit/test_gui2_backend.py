"""Unit tests for GUI_2 backend upgrades: logger list parsing, per-project DB,
schema metadata, steering safety, activation store export/PCA, and MDAT reader."""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Union

import pytest
import torch

from matformer.dataclasses.training_dataclasses import TrainingConfig
from matformer.plugins.plugin_modules.steering import Steering, SteeringConfig
from matformer.utils import schema
from matformer.logging.run_db import database_path


def test_training_logger_parses_stringified_lists_and_csv():
    t1 = TrainingConfig(logger="['sqlite', 'tqdm']")
    assert t1.logger == ["sqlite", "tqdm"]
    t2 = TrainingConfig(logger='["sqlite", "jsonl"]')
    assert t2.logger == ["sqlite", "jsonl"]
    t3 = TrainingConfig(logger="sqlite, tqdm")
    assert t3.logger == ["sqlite", "tqdm"]
    t4 = TrainingConfig(logger=["['sqlite', 'tqdm']"])
    assert t4.logger == ["sqlite", "tqdm"]


def test_per_project_sqlite_database_path(tmp_path, monkeypatch):
    monkeypatch.setattr("matformer.utils.matformer_assets.assets_root", lambda create=False: tmp_path)
    t_proj = TrainingConfig(project_name="sae_study_01", save_dir=str(tmp_path))
    p = database_path(t_proj)
    assert p == tmp_path / "logs" / "sae_study_01.db"

    t_explicit = TrainingConfig(project_name="x", log_db=str(tmp_path / "custom.db"))
    assert database_path(t_explicit) == tmp_path / "custom.db"


def test_schema_union_list_kind_and_live_level_metadata():
    @dataclass
    class _DummyCfg:
        _basic_fields = ("alpha", "tags")
        _non_live_fields = ("batch_only",)
        alpha: float = 0.5
        tags: Union[List[str], str] = field(default_factory=lambda: ["a", "b"])
        batch_only: int = 10
        explicit_meta: str = field(default="hi", metadata={"level": "basic", "live": False})

    entries = {e["name"]: e for e in schema.fields_schema(_DummyCfg)}
    assert entries["tags"]["kind"] == "json"
    assert entries["alpha"]["advanced"] is False and entries["alpha"]["live"] is True
    assert entries["batch_only"]["advanced"] is True and entries["batch_only"]["live"] is False
    assert entries["explicit_meta"]["advanced"] is False and entries["explicit_meta"]["live"] is False


def test_steering_dim_mismatch_and_pt_file(tmp_path):
    class _MCfg:
        hidden_size = 8

    with pytest.raises(ValueError, match="does not match"):
        Steering(SteeringConfig(direction=[1.0, 2.0]), _MCfg(), None)

    pt_path = tmp_path / "vec.pt"
    torch.save(torch.arange(8, dtype=torch.float32), pt_path)
    plug = Steering(SteeringConfig(direction="", direction_file=str(pt_path), alpha=2.0), _MCfg(), None)
    assert plug.direction is not None and plug.direction.shape == (8,)
    x = torch.zeros(1, 3, 8)
    out = plug(x)
    assert torch.allclose(out[0, 0], torch.arange(8, dtype=torch.float32) * 2.0)


def test_mdat_open_reader_helper():
    from matformer.interface.gui.core.mdat import open_reader

    opened = []

    class _Renderer:
        def console_text(self, w):
            return w["text"]

        def result_window(self, app, title, text):
            opened.append((title, text))

    class _App:
        renderer = _Renderer()

        def toast(self, msg, error=False):
            opened.append(("toast", msg, error))

    class _Page:
        renderer = _Renderer()
        refs = {"doc": {"text": "Hello serif document"}}

    open_reader(_App(), _Page(), {"step": {"from": "doc", "title": "Reader"}})
    assert opened == [("Reader", "Hello serif document")]
