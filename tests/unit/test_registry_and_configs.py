"""CPU unit tests for MatformerRegistry, MatformerConfigs, matformer_assets, and sweeps."""
import itertools
import json
import sys
from pathlib import Path

import pytest
import yaml

from matformer.dataclasses.training_dataclasses import FreezeConfig, TrainingConfig
from matformer.matformer_configs import (
    MatformerConfigs, SWEEP_NAME_LIMIT,
    _harvest_sweeps, _sweep_candidates, _sweep_point_name, scope_artifact,
)
from matformer.matformer_registry import registry
from matformer.matformer_wrapper import model_variant
from matformer.utils import matformer_assets
from matformer.utils.matformer_registry_implementation import MatformerRegistry, RegisteredVariant


# ── 1. Registry contracts ───────────────────────────────────────────────────────────────────────

def test_registry_two_tier_config_test_falls_back_without_blacklisting():
    reg = MatformerRegistry()
    variant = RegisteredVariant("demo", reg, name="tok")

    class FastTok:
        @staticmethod
        def _test_config(name=None, **_):
            return name == "supported"

        def __init__(self, name=None):
            self.kind = f"fast:{name}"

    class SlowTok:
        def __init__(self, name=None):
            self.kind = f"slow:{name}"

    reg.import_package = lambda pkg: FastTok if pkg == "FastTok" else SlowTok
    variant.register_implementation("fast", "FastTok", {"priority": 10})
    variant.register_implementation("slow", "SlowTok", {"priority": 0})

    assert variant.get_instance(name="other").kind == "slow:other"
    assert reg.test_results.get("FastTok") is None
    assert variant.get_instance(name="supported").kind == "fast:supported"


def test_registry_is_interpretable_and_scoped_constraints():
    lin = registry.create("linear", "linear", constraints=["is_interpretable"], in_features=8, out_features=4)
    norm = registry.create("norm", "rmsnorm", constraints=["is_interpretable"], normalized_shape=8)
    mlp = registry.create("mlp", "swiglu", constraints=["is_interpretable"], hidden_size=8, ffn_factor=2)
    assert type(lin).__name__ == "TorchLinear"
    assert type(norm).__name__ == "TorchRMSNorm"
    assert type(mlp).__name__ == "TorchSwiGLU"
    assert mlp._matformer_metadata.get("is_interpretable") is True

    mlp_train = registry.create(
        "mlp", "swiglu", constraints=["is_training", "is_interpretable"], hidden_size=8, ffn_factor=2
    )
    assert type(mlp_train).__name__ == "TorchSwiGLU"

    before = dict(registry.default_constraints)
    with registry.scoped_constraints(["is_training"]):
        assert registry.default_constraints.get("is_training") is True
    assert registry.default_constraints == before

    # Single default on plugin category (no duplicate default=True)
    assert registry.registry["plugin"].default_variant == "activation_cache"


def test_model_variant_and_config_roundtrip():
    for section_type, expected_variant in [
        ("default", "language_model"),
        ("classification", "classification"),
        ("multiprobe", "multiprobe"),
    ]:
        cfg = MatformerConfigs.create_configs(stdin={"model": {"type": section_type, "hidden_size": 32}})
        assert model_variant(cfg.model) == expected_variant
        dumped = cfg.asdict(include_defaults=False)
        assert dumped["model"]["type"] == section_type
        reloaded = MatformerConfigs.create_configs(stdin=dumped)
        assert model_variant(reloaded.model) == expected_variant

    tc = TrainingConfig(freeze="backbone", unfreeze=["plugin:classification"], freeze_config={"freeze": ["layer:0"]})
    fc = tc.effective_freeze()
    assert isinstance(fc, FreezeConfig)
    assert fc.freeze == ["layer:0", "backbone"]
    assert fc.unfreeze == ["plugin:classification"]


# ── 2. MATFORMER_ASSETS ─────────────────────────────────────────────────────────────────────────

def test_assets_layout_and_token_expansion(tmp_path, monkeypatch):
    target = tmp_path / "assets" / "nested"
    matformer_assets.ensure_layout(target)
    assert sorted(p.name for p in target.iterdir()) == sorted(matformer_assets.AREAS)

    monkeypatch.setattr(matformer_assets, "assets_root", lambda create=False: target)
    assert matformer_assets.expand("$ASSETS/x") == str(target / "x")
    assert matformer_assets.expand("$DATA_ASSETS/IRONITA/train.jsonl") == str(target / "dataset" / "IRONITA" / "train.jsonl")
    assert matformer_assets.expand("${CHECKPOINT_ASSETS}/pos") == str(target / "checkpoints" / "pos")
    assert matformer_assets.expand("$VENVS_ASSETS") == matformer_assets.expand("$VENV_ASSETS")

    for untouched in ("./checkpoints/pos", "$HOME/keepme", "no dollars", None, 3, ["a"], {"b": "c"}):
        assert matformer_assets.expand(untouched) == untouched

    with pytest.raises(ValueError, match="Unknown assets token"):
        matformer_assets.expand("$WHOOPS_ASSETS/file.jsonl")

    expanded = matformer_assets.expand("$DATA_ASSETS/IRONITA/train.jsonl")
    assert matformer_assets.shrink(expanded) == "$DATA_ASSETS/IRONITA/train.jsonl"
    assert matformer_assets.shrink(str(target)) == "$ASSETS"
    assert matformer_assets.expand(matformer_assets.shrink(expanded)) == expanded

    tree = matformer_assets.expand_tree({"data": [{"data_root": "$DATA_ASSETS/TE/test.jsonl"}], "n": 1})
    assert tree["n"] == 1 and tree["data"][0]["data_root"].endswith("/dataset/TE/test.jsonl")

    from matformer.interface.commands.config import _set_in_doc
    doc = {}
    _set_in_doc(doc, "data.train.data_root=" + json.dumps(matformer_assets.expand("$DATA_ASSETS/POS/train.jsonl")))
    assert doc["data"][0]["data_root"] == "$DATA_ASSETS/POS/train.jsonl"

    monkeypatch.setattr(matformer_assets, "assets_root", lambda create=False: None)
    with pytest.raises(ValueError, match="needs an assets folder"):
        matformer_assets.expand("$DATA_ASSETS/IRONITA/train.jsonl")


def test_extra_plugins_folder_is_scanned(tmp_path, monkeypatch):
    plugins = tmp_path / "extra_plugins" / "nested"
    plugins.mkdir(parents=True)
    (plugins / "probe_plugin.py").write_text(
        'from matformer.matformer_registry import registry\n'
        '@registry.register("assets_probe", "default", "default")\n'
        'class AssetsProbeImplementation:\n'
        '    def __init__(self, greeting="hello", **kwargs):\n'
        '        self.greeting = greeting\n'
    )
    monkeypatch.setattr(
        matformer_assets, "area",
        lambda name: tmp_path / "extra_plugins" if name == "extra_plugins" else None,
    )
    fresh = MatformerRegistry()
    fresh.walk_asset_plugins()
    fresh.ast_scan()
    assert any("probe_plugin" in mod for mod in fresh.external_modules)
    assert fresh.create("assets_probe", "default", greeting="ok").greeting == "ok"


# ── 3. Sweeps ───────────────────────────────────────────────────────────────────────────────────

SWEEP_YAML = """
model:
  type: classification
  scope: sequence
  num_classes: 2

training:
  lr: 2e-3 | 1e-4
  accumulate_grad_batches: 1 | 2
  max_epochs: 1
  save_dir: "{save_dir}"
  run_name: ironita
  checkpoint_name: ironita
  logger: sqlite
  log_db: "{save_dir}/matformer.db"

data:
  - name: train
    batch_size: 8
  - name: test
    batch_size: 4

task:
  - type: evaluation
    name: test
    topk: false | true
    ref_data: test
"""


def _write_yaml(tmp_path, text, name="exp.yaml"):
    p = Path(tmp_path) / name
    p.write_text(text, encoding="utf-8")
    return str(p)


@pytest.fixture
def swept(tmp_path):
    return MatformerConfigs.create_configs([_write_yaml(tmp_path, SWEEP_YAML.format(save_dir=tmp_path))])


def test_sweep_candidates_harvest_and_plan(swept, tmp_path):
    assert yaml.safe_load("lr: 2e-3 | 1e-4") == {"lr": "2e-3 | 1e-4"}
    assert _sweep_candidates("2e-3 | 1e-4") == ["2e-3", "1e-4"]
    assert _sweep_candidates("true | false") == [True, False]
    assert _sweep_candidates("alibi | [alibi, rope]") == ["alibi", ["alibi", "rope"]]
    assert _sweep_candidates("a\\|b | c") == ["a|b", "c"]
    assert _sweep_candidates("a | a | b") == ["a", "b"]
    assert _sweep_candidates("plain") is None
    with pytest.raises(ValueError, match="empty candidate"):
        _sweep_candidates("a |")

    base, found, _ = _harvest_sweeps({"targets": ["*a", "*b | *c"]}, "plugin.x")
    assert found == {"plugin.x.targets.1": ["*b", "*c"]} and base == {"targets": ["*a", "*b"]}

    assert swept.sweeps == {
        "training.lr": ["2e-3", "1e-4"],
        "training.accumulate_grad_batches": [1, 2],
        "task.test.topk": [False, True],
    }
    assert swept.training.lr == 2e-3

    # Redeclaration closes dimension
    _write_yaml(tmp_path, SWEEP_YAML.format(save_dir=tmp_path), "base.yaml")
    closed = MatformerConfigs.create_configs([
        str(tmp_path / "base.yaml"), _write_yaml(tmp_path, "training:\n  lr: 3e-4\n", "over.yaml")
    ])
    assert "training.lr" not in closed.sweeps and closed.training.lr == 3e-4

    # Override sweeps and pinning
    swept.set_override("model.pooling_type=cls | mean")
    assert swept.sweeps["model.pooling_type"] == ["cls", "mean"]
    swept.set_override("model.pooling_type=attention")
    assert "model.pooling_type" not in swept.sweeps

    points = swept.sweep_points()
    assert len(points) == 8 and len({p.name for p in points}) == 8
    assert [p.index for p in swept.sweep_points("1,3")] == [1, 3]
    assert all("lr-1e-4" in p.name for p in swept.sweep_points("lr-1e-4*"))
    with pytest.raises(ValueError, match="not a point"):
        swept.sweep_points("99")

    # Long names stay bounded and collision-free
    values = {f"training.field_number_{i}": [f"value_{i}", f"value_{i}x"] for i in range(6)}
    keys = list(values)
    names = [_sweep_point_name(dict(zip(keys, combo))) for combo in itertools.product(*(values[k] for k in keys))]
    assert len(set(names)) == len(names) and all(len(n) <= SWEEP_NAME_LIMIT for n in names)

    # Unknown swept field refused
    swept.sweeps["training.nonsense"] = [1, 2]
    with pytest.raises(ValueError, match="is not a field"):
        swept.sweep_points()


def test_sweep_variants_artifact_scoping_and_roundtrip(swept, tmp_path):
    from matformer.training.ckpt_manager import CheckpointDirectoryManager
    from matformer.logging import SQLiteLogger
    from matformer.logging.run_db import RunDB, database_path, run_label

    variants = swept.sweep_variants()
    assert len(variants) == 8
    assert len({v.training.run_name for v in variants}) == 8
    assert len({v.training.checkpoint_name for v in variants}) == 8
    assert swept.training.run_name == "ironita" and swept.active_sweep is None

    # Roundtrip as plain YAML
    dumped = yaml.safe_load(variants[3].save_config())
    assert "|" not in json.dumps(dumped)
    again = MatformerConfigs.create_configs(stdin=dumped)
    assert again.sweeps == {} and again.training.run_name == dumped["training"]["run_name"]

    # Each point writes distinct logs & checkpoints
    logs, ckpts, plugins = set(), set(), set()
    for variant in variants:
        logger = SQLiteLogger(configs=variant)
        logger.close()
        with RunDB(database_path(variant.training)) as store:
            row = store.resolve(variant.training.run_name)
            logs.add(run_label(row))
            assert store.parameters(row["id"]).get("training/lr") == float(variant.training.lr)
        mgr = CheckpointDirectoryManager(variant.training.save_dir, variant.training.checkpoint_name, variant.training.version)
        ckpts.add(str(mgr.return_save_path(1000)))
        plugins.add(str(mgr.plugins_dir(1000)))
    assert len(logs) == len(ckpts) == len(plugins) == 8

    # Readonly store keeps name; writable store & plugin store are scoped
    cfg = MatformerConfigs.create_configs(stdin={
        "training": {"lr": "1e-3 | 2e-3"},
        "activation_store": [
            {"name": "acts", "type": "duckdb", "filename": "acts.duckdb", "readonly": True},
            {"name": "writes", "type": "duckdb", "filename": "fresh.duckdb"},
        ],
        "plugin": [{"name": "store", "type": "activation_store_duckdb", "filename": "p.duckdb", "targets": "*"}],
    })
    v1 = cfg.sweep_variants()[1]
    assert v1.activation_store.acts.filename == "acts.duckdb"
    assert v1.activation_store.writes.filename != "fresh.duckdb"
    assert v1.plugin.store.filename != "p.duckdb"
    assert scope_artifact(scope_artifact("out.jsonl", "x"), "x") == "out.x.jsonl"

    # Literal escaped pipe & nested fields
    esc = MatformerConfigs.create_configs(stdin={
        "training": {"lr": 1e-3, "what_to_reset": "optimizer\\|steps | steps"},
        "model": {"type": "classification", "default_layer": {"sequence_mixer_config": {
            "positional_encoding": "alibi | [alibi, rope]"}}},
    })
    assert esc.sweep_variants()[0].training.what_to_reset == "optimizer|steps"
    pes = [v.model.default_layer.sequence_mixer_config.positional_encoding for v in esc.sweep_variants()]
    assert "alibi" in pes and ["alibi", "rope"] in pes


def test_checkpoint_series_sweep_and_launch_drivers(swept, tmp_path, monkeypatch):
    folder = tmp_path / "series"
    folder.mkdir()
    for name in ("ironita_v_1_s_0.ckpt", "ironita_v_1_s_1000.ckpt", "ironita_v_1_s_2000.ckpt", "notes.txt"):
        (folder / name).write_text("")
    cfg = MatformerConfigs.create_configs(stdin={
        "training": {"lr": 1e-3},
        "checkpoint": [{"name": "probes", "path": str(folder), "every_n_steps": 1000}],
    })
    assert [v.active_sweep.name for v in cfg.sweep_variants()] == ["probes-s0", "probes-s1000", "probes-s2000"]
    assert cfg.crosses_model() is True
    assert MatformerConfigs.create_configs(stdin={"training": {"lr": "1e-3 | 2e-3"}}).crosses_model() is False

    # Launch & run_task sweep drivers
    import matformer.training.launch as launch
    import train_model as cli
    import run_task

    calls = []

    class FakeTrainer:
        def __init__(self, configs, device="auto"):
            self.configs, self.probed = configs, []
            calls.append(self)

        def probe_memory(self, **kw):
            self.probed.append(kw)
            return {"rows_per_rank": 4}

        def run(self, **kw):
            return None

        def close(self):
            return None

    monkeypatch.setattr("matformer.training.matformer_trainer.MatformerTrainer", FakeTrainer)
    yaml_path = _write_yaml(tmp_path, SWEEP_YAML.format(save_dir=tmp_path), "run.yaml")
    spec = cli.spec_from_args(cli.parser().parse_args(["--cfg", yaml_path, "--sweep", "2,4", "--probe", "fill=0.8"]))
    launch.execute(spec)
    assert [t.configs.active_sweep.index for t in calls] == [2, 4]
    assert all(t.probed == [{"apply": False, "fill": 0.8}] for t in calls)

    built, sessions = [], []

    class FakeModel:
        model, device, runtime_mode, plugins = object(), "cpu", "live", {}

    class FakeSession:
        task_name = "test"

        def __init__(self, model, configs, **kw):
            self.model, self.configs, self.task_config = model, configs, configs.task.test
            self.source = kw.get("source")
            sessions.append(self)

        def use(self, name):
            self.configs.task.set_default(name)

        def run(self):
            return {"acc": 1.0}

    monkeypatch.setattr(run_task, "load_model", lambda path=None, configs=None, **_: (built.append(configs), {"model": FakeModel(), "configs": configs})[1])
    monkeypatch.setattr(run_task, "TaskSession", FakeSession)
    monkeypatch.setattr(sys, "argv", ["run_task", "--cfg", yaml_path])
    run_task.main()
    assert len(sessions) == 8 and len(built) == 1
