from pathlib import Path
from types import SimpleNamespace

from matformer.interface.gui.core import checkpoints as gui_ckpts
from matformer.interface.commands.checkpoints import CheckpointCommands
from matformer.training.ckpt_manager import CheckpointDirectoryManager, latest_checkpoint
from matformer.utils import matformer_assets


def _touch_ckpt(mgr: CheckpointDirectoryManager, step: int, with_plugin: bool = False) -> Path:
    p = mgr.return_save_path(step)
    p.write_bytes(b"ckpt")
    mgr.mark_saved(step, p)
    if with_plugin:
        pdir = mgr.plugins_dir(step)
        (pdir / f"probe_e0_s{step}.pt").write_bytes(b"plugin")
    return p


def test_nested_hierarchy_plugins_and_latest_sugar(tmp_path, monkeypatch):
    assets_root = tmp_path / "assets"
    monkeypatch.setenv("MATFORMER_ASSETS", str(assets_root))
    matformer_assets.reload()
    matformer_assets.ensure_layout(assets_root)

    # Default root resolves to $MATFORMER_ASSETS/checkpoints
    mgr = CheckpointDirectoryManager(
        None, "bert", version=1, project_name="nlp_proj", run_name="exp_a"
    )
    assert mgr.root_path == assets_root / "checkpoints"
    p1 = _touch_ckpt(mgr, 100, with_plugin=True)
    p2 = _touch_ckpt(mgr, 200)
    assert p1 == assets_root / "checkpoints" / "nlp_proj" / "exp_a" / "v1" / "bert_v_1_s_100.ckpt"
    assert mgr.plugins_dir(100).parent == p1.parent
    assert mgr.plugins_dir(100).name == "bert_v_1_s_100_plugins"

    # New version via start_from_scratch
    load_path, step, _ = mgr.decide_checkpoint(start_from_scratch=True)
    assert load_path is None and step == 0 and mgr.current_version == 2
    p3 = _touch_ckpt(mgr, 50)
    assert p3 == assets_root / "checkpoints" / "nlp_proj" / "exp_a" / "v2" / "bert_v_2_s_50.ckpt"

    # Sweep isolation sits under project/run/sweeps/<sweep>/v<version>/
    sw_mgr = CheckpointDirectoryManager(
        None, "bert", version=1, sweep="lr_1e-4", project_name="nlp_proj", run_name="exp_a"
    )
    ps = _touch_ckpt(sw_mgr, 300, with_plugin=True)
    assert ps == assets_root / "checkpoints" / "nlp_proj" / "exp_a" / "sweeps" / "lr_1e-4" / "v1" / "bert_v_1_s_300.ckpt"
    assert sw_mgr.plugins_dir(300).parent == ps.parent

    # Syntactic sugar: latest(), slash shorthand, and latest:// URI
    assert CheckpointDirectoryManager.latest("nlp_proj", "exp_a") == p3
    assert latest_checkpoint("nlp_proj/exp_a") == p3
    assert latest_checkpoint("nlp_proj/exp_a/v1") == p2
    assert latest_checkpoint("nlp_proj/exp_a/lr_1e-4") == ps
    assert CheckpointDirectoryManager.resolve_uri("latest://nlp_proj/exp_a") == p3
    assert CheckpointDirectoryManager.resolve_uri("latest://nlp_proj/exp_a/v1") == p2
    assert mgr.latest_checkpoint() == p3
    assert mgr.latest_checkpoint(version=1) == p2

    # Inspect, select, and resume log
    info = CheckpointDirectoryManager.inspect(assets_root / "checkpoints")
    assert info["is_checkpoint_dir"] is True
    assert info["projects"] == ["nlp_proj"]
    assert info["run_names"] == ["exp_a"]
    assert info["sweeps"] == ["lr_1e-4"]
    assert info["count"] == 4
    plugin_entries = [c for c in info["checkpoints"] if c["has_plugins"]]
    assert len(plugin_entries) == 2
    assert len(info["resume_log"]) == 4
    assert all(r["project"] == "nlp_proj" and r["run_name"] == "exp_a" for r in info["resume_log"])

    # RPC command facade
    cmds = CheckpointCommands()
    assert cmds.latest("nlp_proj", "exp_a")["path"] == str(p3)
    inspected = cmds.inspect(str(assets_root / "checkpoints"), project="nlp_proj", run_name="exp_a")
    assert inspected["count"] == 4


def test_trainer_setup_checkpoint_wiring_and_gui_rendering(tmp_path):
    from matformer.matformer_configs import MatformerConfigs
    from matformer.training.matformer_trainer import MatformerTrainer

    cfg = MatformerConfigs.create_configs(stdin={
        "training": {
            "save_dir": str(tmp_path),
            "project_name": "proj_x",
            "run_name": "run_y",
            "checkpoint_name": "mini",
            "version": 1,
        }
    })
    dummy = MatformerTrainer.__new__(MatformerTrainer)
    dummy.configs = cfg
    dummy.fabric = SimpleNamespace(print=lambda *a, **k: None)
    dummy._setup_checkpoint()

    assert dummy.ckpt_manager.project_name == "proj_x"
    assert dummy.ckpt_manager.run_name == "run_y"
    saved = _touch_ckpt(dummy.ckpt_manager, 40, with_plugin=True)
    assert saved == tmp_path / "proj_x" / "run_y" / "v1" / "mini_v_1_s_40.ckpt"

    # GUI filter & populate dry test (no Tk/CUDA)
    info = CheckpointDirectoryManager.inspect(tmp_path)
    state = {"rows": {}, "options": {}, "text": {}, "values": {}}

    class FakeRenderer:
        def set_rows(self, ref, rows, empty=""):
            state["rows"][ref] = rows

        def set_options(self, ref, opts, auto=False):
            state["options"][ref] = list(opts)

        def set_text(self, ref, text):
            state["text"][ref] = text

    refs = {
        k: k for k in (
            "ckpt_project_filter", "ckpt_run_filter", "ckpt_model_filter",
            "ckpt_sweep_filter", "ckpt_version_filter", "ckpt_table",
            "ckpt_info_table", "ckpt_resume_table", "ckpt_runs_table", "ckpt_summary",
        )
    }
    page = SimpleNamespace(
        data={},
        refs=refs,
        renderer=FakeRenderer(),
        getters={k: (lambda key=k: state["values"].get(key, "all")) for k in refs},
        set_value=lambda k, v: state["values"].__setitem__(k, v),
    )
    gui_ckpts.populate_checkpoint_page(page, info)
    assert state["options"]["ckpt_project_filter"] == ["all", "proj_x"]
    assert state["options"]["ckpt_run_filter"] == ["all", "run_y"]
    assert len(state["rows"]["ckpt_table"]) == 1
    assert state["rows"]["ckpt_table"][0]["project"] == "proj_x"
    assert state["rows"]["ckpt_table"][0]["run_name"] == "run_y"
    assert state["rows"]["ckpt_table"][0]["has_plugins"] == "yes"
    assert len(gui_ckpts.filter_checkpoints(info["checkpoints"], project="other")) == 0
    assert len(gui_ckpts.filter_checkpoints(info["checkpoints"], project="proj_x", run_name="run_y")) == 1
