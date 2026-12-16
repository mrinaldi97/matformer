"""CPU unit tests for upgraded backend commands (fs, config_cmd, schema, plugins/param/steer, masking)."""
import json
from pathlib import Path

import pytest
import torch

from matformer.matformer_configs import MatformerConfigs
from matformer.matformer_registry import registry
from matformer.matformer_wrapper import load_model
from matformer.interface.commands.plugins import ParamCommands, PluginCommands, SteerCommands
from matformer.interface.commands.config import ConfigCommands
from matformer.interface.commands.fs import FsCommands
from matformer.interface.commands.tasks import TaskCommands, active_session
from matformer.utils import schema


@pytest.mark.fast
def test_fs_mdat_detection_info_preview_and_complete(tmp_path, monkeypatch):
    monkeypatch.setattr("matformer.interface.commands.fs.config", lambda: {"roots": [str(tmp_path)], "fav_file": str(tmp_path / "fav.json")})
    ds_dir = tmp_path / "my_mdat"
    ds_dir.mkdir()
    (ds_dir / "metadata.db").write_text("", encoding="utf-8")
    (ds_dir / "data.dat").write_text("", encoding="utf-8")
    jsonl = tmp_path / "sample.jsonl"
    jsonl.write_text('{"text": "hello", "label": 1}\n{"text": "world", "label": 0}\n', encoding="utf-8")

    fs = FsCommands()
    rows = {r["name"]: r for r in fs.list(str(tmp_path))}
    assert rows["my_mdat"]["mdat"] == "dataset"
    assert rows["sample.jsonl"]["mdat"] == ""

    info = fs.info(str(ds_dir))
    assert info["mdat"] == "dataset"
    assert info["kind"] == "directory"
    assert "permissions" in info and "owner" in info

    prev = fs.preview(str(jsonl), lines=10)
    assert prev["__table__"] is True
    assert len(prev["rows"]) == 2
    assert "text" in prev["columns"]

    hits = fs.complete(str(tmp_path / "my_"))
    assert any(h.endswith("my_mdat/") for h in hits)


@pytest.mark.fast
def test_schema_registry_dropdowns_and_config_variant_switch(tmp_path, monkeypatch):
    monkeypatch.setattr("matformer.interface.commands.fs.config", lambda: {"roots": [str(tmp_path)], "fav_file": str(tmp_path / "fav.json")})
    from matformer.dataclasses.model_dataclasses import LayerConfig
    from matformer.dataclasses.training_dataclasses import TrainingConfig

    layer_fields = {f["name"]: f for f in schema.fields_schema(LayerConfig)}
    assert layer_fields["normalization"]["kind"] == "choice"
    assert "rmsnorm" in layer_fields["normalization"]["options"]
    assert "nope" in layer_fields["normalization"]["options"]

    tr_fields = {f["name"]: f for f in schema.fields_schema(TrainingConfig)}
    assert tr_fields["optimizer"]["kind"] == "choice"
    assert "adamw" in tr_fields["optimizer"]["options"]
    assert tr_fields["learning_signal_selector"]["kind"] == "choice"
    assert "single" in tr_fields["learning_signal_selector"]["options"]

    cc = ConfigCommands()
    cfg_path = tmp_path / "exp.yaml"
    res = cc.new(str(cfg_path), sections=["model", "data.train", "training"])
    assert Path(res["path"]).is_file()

    # Reject directory path
    with pytest.raises(ValueError):
        cc.new(str(tmp_path), sections=["model"])

    read_payload = cc.read(str(cfg_path))
    names = [s["section"] for s in read_payload["sections"]]
    assert names.index("model") < names.index("data") < names.index("training")
    model_sec = next(s for s in read_payload["sections"] if s["section"] == "model")
    # default_layer expanded into structured dotted fields (not bare json!)
    assert any(f["name"].startswith("default_layer.") for f in model_sec["fields"])
    # Variant switching on data.train
    switched = cc.set_variant(str(cfg_path), section="data", variant="mdat", name="train")
    data_sec = next(s for s in switched["sections"] if s["section"] == "data" and s["name"] == "train")
    assert data_sec["variant"] == "mdat"
    assert "lazy" in data_sec["variants"] and "mdat" in data_sec["variants"]


@pytest.mark.fast
def test_plugin_collapse_schema_param_tables_channels_and_manual_steer(monkeypatch):
    cfg = MatformerConfigs.create_configs(stdin={
        "model": {
            "model_class": "language_model",
            "hidden_size": 16,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "vocab_size": 32,
            "ffn_factor": 2.0,
            "max_position_embeddings": 16,
            "rms_norm_eps": 1e-5,
            "is_causal": True,
            "default_layer": {
                "normalization": "rmsnorm",
                "normalization_position": "pre",
                "ffn_activation": "swiglu",
                "sequence_mixer": "attention",
                "sequence_mixer_config": {"positional_encoding": ["rope"]},
            },
        },
        "tokenizer": {"pretrained_name": None, "pad_token_id": 0},
    })
    wrapper = load_model(configs=cfg, map_location="cpu", dtype=torch.float32, inference=True)["model"]
    monkeypatch.setattr("matformer.interface.commands.plugins._model", lambda: wrapper)
    if True:
        pc, prc, sc = PluginCommands(), ParamCommands(), SteerCommands()

        full_socks = pc.sockets("*layer_output", collapse=False)["sockets"]
        coll_socks = pc.sockets("*layer_output", collapse=True)["sockets"]
        assert len(full_socks) == 3
        assert len(coll_socks) == 1 and ".N." in coll_socks[0]["address"]

        sch = pc.schema("steering")
        assert any(f["name"] == "alpha" for f in sch["fields"])

        # Stats & Directions return Table payloads
        wname = next(r["name"] for r in prc.list()["parameters"] if len(r["shape"]) == 2)
        st = prc.stats(wname)
        assert st["__table__"] is True
        dirs = prc.directions(wname, k=2)
        assert dirs["__table__"] is True and len(dirs["rows"]) == 2

        # Channel editor + ablate_top + restore
        vals = prc.values(wname, offset=0, limit=4)
        assert len(vals["rows"]) == 4
        edit_res = prc.set_channels(wname, {"0": 0.0})
        assert edit_res["delta"] > 0
        prc.restore(wname)
        ab_res = prc.ablate_top(wname, k=1, side="in")
        assert ab_res["leak"] < 1e-5
        prc.restore(wname)

        # Manual steering without any activation store + collapsed 'N' template expansion!
        res = sc.apply(direction=[0.1] * 16, socket=coll_socks[0]["address"], alpha=0.5)
        assert len(res["mounted"]) == 3
        sc.clear()
