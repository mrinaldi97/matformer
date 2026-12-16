"""Unit tests for GUI Step 1 core contracts and interpretability backend links (CPU, no Tk)."""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from matformer import vectors as V
from matformer import wizards
from matformer.interface.gui.core import expr, runs as core_runs, store as core_store
from matformer.interface.gui.core.page import _DIALOG_METHODS, _report_failure
from matformer.interface.commands.plugins import ParamCommands, PluginCommands, SteerCommands
from matformer.interface.server.client import Server
from matformer.interface.commands.vectors import VectorCommands
from matformer.interface.commands.wizard import WizardCommands


def test_contrastive_direction_math_and_errors():
    pos = [[3.0, 0.0], [5.0, 0.0]]   # mean [4, 0]
    neg = [[1.0, 0.0], [1.0, 0.0]]   # mean [1, 0]
    raw = V.contrastive_direction(pos, neg, normalize=False)
    assert torch.allclose(raw, torch.tensor([3.0, 0.0]))
    unit = V.contrastive_direction(pos, neg, normalize=True)
    assert torch.allclose(unit, torch.tensor([1.0, 0.0]))

    with pytest.raises(ValueError, match="at least one positive"):
        V.contrastive_direction([], neg)
    with pytest.raises(ValueError, match="dimension mismatch"):
        V.contrastive_direction([[1.0, 2.0]], [[1.0, 2.0, 3.0]])


def test_vector_commands_contrastive_from_prompts_and_store(tmp_path):
    store_path = str(tmp_path / "steer.lmdb")
    vc = VectorCommands()

    def fake_embed(texts=None, address=None, pool="mean", normalize=False, **kw):
        vecs = [[4.0, 0.0, 0.0] for _ in texts] if "good" in texts[0] else [[1.0, 0.0, 0.0] for _ in texts]
        return {"address": address, "dim": 3, "vectors": vecs, "texts": texts}

    with patch.object(vc, "embed", side_effect=fake_embed):
        res = vc.contrastive(
            name="politeness",
            address="decoder.blocks.layers.2.layer_output",
            positive_texts="good one\ngood two",
            negative_texts="bad one\nbad two",
            pool="last",
            alpha=1.5,
            normalize=True,
            store={"filename": store_path, "backend": "lmdb", "databank": "vectors"},
        )
    assert res["n_positive"] == 2
    assert res["n_negative"] == 2
    assert pytest.approx(res["separation_norm"], rel=1e-4) == 3.0
    assert res["vector"]["kind"] == "steering"
    assert res["vector"]["address"] == "decoder.blocks.layers.2.layer_output"

    got = vc.get(name="politeness", kind="steering",
                 store={"filename": store_path, "backend": "lmdb", "databank": "vectors"})
    assert torch.allclose(torch.tensor(got["direction"]), torch.tensor([1.0, 0.0, 0.0]), atol=1e-5)

    # Also test extraction from a mocked activation store with metadata labels
    fake_act_store = MagicMock()
    fake_act_store.__len__.return_value = 4
    fake_act_store.fetch.return_value = torch.tensor([
        [[0.0, 5.0, 0.0]],
        [[0.0, 3.0, 0.0]],
        [[0.0, 1.0, 0.0]],
        [[0.0, 1.0, 0.0]],
    ])
    fake_act_store.metadata.return_value = [
        {"label": "yes"}, {"label": "yes"}, {"label": "no"}, {"label": "no"},
    ]
    real_store = V.store
    def fake_open(spec):
        if spec.get("filename") == "acts.lmdb":
            return fake_act_store
        return real_store(spec)

    with patch("matformer.vectors.store", side_effect=fake_open):
        res2 = vc.contrastive(
            name="from-store",
            address="decoder.blocks.layers.1.layer_output",
            source_store={"filename": "acts.lmdb", "backend": "lmdb", "databank": "activations"},
            positive_label="yes",
            negative_label="no",
            pool="mean",
            normalize=True,
            store={"filename": store_path, "backend": "lmdb", "databank": "vectors"},
        )
    assert res2["n_positive"] == 2
    assert res2["n_negative"] == 2
    assert pytest.approx(res2["separation_norm"], rel=1e-4) == 3.0


def test_plugin_attach_and_steer_apply_list_sockets_and_freeze_many(tmp_path):
    fake_model = MagicMock()
    attached = []

    def fake_attach(sock, cfg, name=None):
        plug = SimpleNamespace(id=f"{name}@{sock}", socket=SimpleNamespace(address=sock), kind=name)
        attached.append(sock)
        return [plug]

    fake_model.attach.side_effect = fake_attach
    fake_model.edit = MagicMock()
    fake_model.freeze = MagicMock()
    fake_model.restore = MagicMock()

    with patch("matformer.interface.commands.plugins._model", return_value=fake_model), \
         patch("matformer.interface.commands.plugins._editor", return_value=fake_model):
        res = PluginCommands().attach(
            socket=["decoder.blocks.layers.0.layer_output", "decoder.blocks.layers.1.layer_output"],
            kind="activation_cache",
        )
        assert len(res["mounted"]) == 2
        assert attached == [
            "decoder.blocks.layers.0.layer_output",
            "decoder.blocks.layers.1.layer_output",
        ]

        fr = ParamCommands().freeze_many(["w.0", "w.1"], unfreeze=False)
        assert fr["count"] == 2 and fr["action"] == "frozen"
        assert fake_model.freeze.call_count == 2

        unfr = ParamCommands().freeze_many(["w.0"], unfreeze=True)
        assert unfr["count"] == 1 and unfr["action"] == "restored"
        fake_model.restore.assert_called_once_with("w.0")

        # SteerCommands.apply with a list of sockets
        store_path = str(tmp_path / "steer_multi.lmdb")
        V.save(V.store({"filename": store_path, "backend": "lmdb", "databank": "vectors"}),
               V.VectorRecord(name="dir1", vector=[1.0, 0.0], kind="steering"))
        attached.clear()
        sres = SteerCommands().apply(
            vector={"filename": store_path, "backend": "lmdb", "databank": "vectors", "name": "dir1"},
            socket=["s.0", "s.1"],
            alpha=0.5,
        )
        assert len(sres["mounted"]) == 2
        assert attached == ["s.0", "s.1"]


def test_steering_contrastive_wizard_catalog_and_plan(tmp_path):
    cat = wizards.catalog(category="Interpretability")
    ids = [w["id"] for w in cat]
    assert "steering_contrastive" in ids

    wiz = wizards.load("steering_contrastive")
    answers_prompts = {
        "mode": "prompts",
        "address": "decoder.blocks.layers.0.layer_output",
        "pool": "last",
        "positive_texts": "hello\nworld",
        "negative_texts": "goodbye\nvoid",
        "name": "greeting",
        "store_file": str(tmp_path / "vec.lmdb"),
        "store_backend": "lmdb",
        "store_databank": "vectors",
        "alpha": 1.0,
        "normalize": True,
        "apply": False,
    }
    plan = wizards.plan(wiz, answers_prompts)
    assert plan["errors"] == []
    assert plan["action"] == "contrastive"
    assert any("greeting" in ln for ln in plan["lines"])

    answers_store = {
        "mode": "store",
        "address": "decoder.blocks.layers.0.layer_output",
        "pool": "mean",
        "source_file": str(tmp_path / "acts.lmdb"),
        "source_backend": "lmdb",
        "source_databank": "activations",
        "label_key": "label",
        "positive_label": "1",
        "negative_label": "0",
        "name": "from_store",
        "store_file": str(tmp_path / "vec.lmdb"),
        "store_backend": "lmdb",
        "store_databank": "vectors",
    }
    plan2 = wizards.plan(wiz, answers_store)
    assert plan2["errors"] == []
    assert any("activation store" in ln for ln in plan2["lines"])


def test_server_inflight_snapshot():
    import queue
    srv = Server("local", "127.0.0.1:8799", queue.Queue())
    assert srv.inflight_snapshot() == []
    srv.inflight[1] = ("task.load", 10.0)
    srv.inflight[2] = ("train.start", 12.0)
    snap = srv.inflight_snapshot()
    assert [m for m, _t in snap] == ["task.load", "train.start"]


def test_gui_core_auto_panels_expr_and_store_open():
    # _auto_panels should match train/loss and never mix speed into Loss
    page = SimpleNamespace(data={
        "panels": [],
        "series": {
            ("r1", "train/loss"): [(1, 2.0)],
            ("r1", "train/lr"): [(1, 1e-4)],
            ("r1", "train/grad_norm"): [(1, 0.5)],
            ("r1", "train/speed"): [(1, 470000.0)],
        },
    })
    core_runs._auto_panels(page)
    by_title = {p["title"]: p["metrics"] for p in page.data["panels"]}
    assert core_runs.matches("train/loss", by_title["Loss"])
    assert not core_runs.matches("train/speed", by_title["Loss"])
    assert core_runs.matches("train/lr", by_title["Learning rate"])
    assert core_runs.matches("train/grad_norm", by_title["Gradient norm"])

    # expr float filter
    assert expr.resolve("{x:float}", {"x": "2.5"}) == 2.5
    assert expr.resolve("{x:float}", {"x": ""}) == 0.0

    # store_open dispatches store.inspect on activations page, direct fetch on steering page
    app = SimpleNamespace(server=MagicMock(), server_name="local", toast=MagicMock(), last_store=None)
    page_act = SimpleNamespace(
        page_id="activations",
        data={},
        getters={"store_filename": lambda: "/tmp/a.lmdb",
                 "store_backend": lambda: "lmdb",
                 "store_databank": lambda: "activations"},
        fetch=MagicMock(),
    )
    core_store.store_open(app, page_act, {})
    app.server.call.assert_called_once()
    assert app.server.call.call_args[0][0] == "store.inspect"

    app2 = SimpleNamespace(server=MagicMock(), server_name="local", toast=MagicMock(), last_store=None)
    page_steer = SimpleNamespace(
        page_id="steering",
        data={},
        getters={"store_filename": lambda: "/tmp/v.lmdb",
                 "store_backend": lambda: "lmdb",
                 "store_databank": lambda: "vectors"},
        fetch=MagicMock(),
    )
    core_store.store_open(app2, page_steer, {})
    page_steer.fetch.assert_called_once()
    app2.server.call.assert_not_called()


def test_page_report_failure_dialog_filter():
    assert "task.load" in _DIALOG_METHODS
    assert "steer.apply" in _DIALOG_METHODS
    renderer = SimpleNamespace(show_error=MagicMock())
    app = SimpleNamespace(
        renderer=renderer,
        record_error=MagicMock(),
        toast=MagicMock(),
        log=MagicMock(),
        server=None,
        server_of=lambda _name: None,
        servers={},
    )
    _report_failure(app, "local", "task.load", "FileNotFoundError: nope", dialog=True)
    app.record_error.assert_called_once()
    renderer.show_error.assert_called_once()

    renderer.show_error.reset_mock()
    app.record_error.reset_mock()
    _report_failure(app, "local", "jobs.log", "not ready", dialog=False)
    app.record_error.assert_called_once()
    renderer.show_error.assert_not_called()
