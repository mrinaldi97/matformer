import warnings
import pytest
import torch
import torch.nn as nn
import torch.nn.utils.parametrize as P

from matformer.matformer_configs import MatformerConfigs
from matformer.matformer_module import MatformerModule
from matformer.matformer_registry import registry
from matformer.matformer_wrapper import MatformerModelWrapper, load_model
from matformer.dataclasses.tensors_dataclasses import NormalTensor
from matformer.loading.utils import make_holder
from matformer.plugins.parametrization_classes import Parametrization, ParametrizationConfig
from matformer.plugins.parametrization_modules.lora import LoRAConfig, LoRAParametrization
from matformer.utils.initialization import init_transformer_weights_


def _tiny_configs(extra: dict | None = None) -> MatformerConfigs:
    base = {
        "tokenizer": {"vocab_size": 64, "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2},
        "model": {
            "vocab_size": 64,
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "ffn_factor": 2,
            "max_position_embeddings": 32,
            "is_causal": True,
            "tie_word_embeddings": True,
            "default_layer": {
                "sequence_mixer": "attention",
                "sequence_mixer_config": {"positional_encoding": "rope", "separate_qkv": True},
                "mlp_type": "swiglu",
                "normalization": "rmsnorm",
            },
        },
    }
    if extra:
        base.update(extra)
    return MatformerConfigs.create_configs(stdin=base)


def _tiny_wrapper(extra: dict | None = None, inference: bool = True) -> MatformerModelWrapper:
    torch.manual_seed(0)
    return MatformerModelWrapper(_tiny_configs(extra), device="cpu", inference=inference)


def test_registry_stamping_and_target_matching():
    assert "parametrization" in registry.list_categories(defined_only=True, multi_only=True)
    lin = registry.create("linear", "linear", in_features=16, out_features=8, bias=False)
    assert registry.identify(lin) == ("linear", "linear")
    assert registry.identify(lin.inner) == ("linear", "linear")
    assert LoRAParametrization.supports_module(lin.inner, "weight")

    # Custom non-nn.Linear module stamped via registry identity is matched; RMSNorm is skipped
    class CustomLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(8, 16))
            self._matformer_category = "linear"
            self._matformer_variant = "linear"

    norm = registry.create("norm", "rmsnorm", normalized_shape=16)
    assert LoRAParametrization.supports_module(CustomLinear(), "weight")
    assert not LoRAParametrization.supports_module(norm.inner, "weight")


def test_stable_keys_custom_param_names_and_module_mappings():
    class CustomModel(MatformerModule):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(16, 8, bias=False)
            self.proj._params_names = {"weight": "W"}

    from matformer.plugins.parametrization_manager import ParametrizationManager

    class Wrap(CustomModel, ParametrizationManager):
        pass

    w = Wrap()
    w.init_parametrizations()
    w.parametrize("proj", LoRAConfig(rank=4, lora_alpha=8.0, lora_dropout=0.1), name="lora_math")

    sd = w.stable_state_dict()
    assert "proj.W" in sd
    assert "proj.W.lora_math.A" in sd
    assert "proj.W.lora_math.B" in sd
    assert not any("dropout_mask" in k for k in sd)
    assert not any("parametrizations" in k for k in sd)
    assert w._module_mappings["proj"][1] is w.proj
    assert isinstance(w._module_mappings["proj.W.lora_math"][1], LoRAParametrization)


def test_yaml_configs_freeze_and_sweep():
    cfg = _tiny_configs({
        "training": {
            "learning_signals": ["autoregressive"],
            "freeze": ["backbone"],
        },
        "parametrization": [
            {"type": "lora", "name": "lora_math", "targets": ["*.q_proj", "*.v_proj"], "rank": 4, "lora_alpha": 8.0},
        ],
    })
    assert isinstance(cfg.parametrization.lora_math, LoRAConfig)
    wrapper = MatformerModelWrapper(cfg, device="cpu", inference=False)

    lora_params = wrapper.all_parametrization_params("lora_math")
    backbone_params = wrapper.params_for_target("backbone")
    assert len(lora_params) == 8  # 2 layers * 2 projs * (A, B)
    assert all(p.requires_grad for p in lora_params)
    assert all(not p.requires_grad for p in backbone_params)
    assert {id(p) for p in lora_params}.isdisjoint({id(p) for p in backbone_params})

    # Freeze all + unfreeze bare group name
    cfg2 = _tiny_configs({
        "training": {"learning_signals": ["autoregressive"], "freeze": ["all"], "unfreeze": ["lora_math"]},
        "parametrization": {"targets": ["*.q_proj"], "name": "lora_math", "rank": 4},
    })
    w2 = MatformerModelWrapper(cfg2, device="cpu", inference=False)
    assert all(p.requires_grad for p in w2.all_parametrization_params("lora_math"))
    assert all(not p.requires_grad for p in w2.params_for_target("backbone"))
    report_names = [r["name"] for r in w2.trainable_param_report().asdict()["rows"]]
    assert "parametrizations" in report_names

    # Sweep crossing model check
    sweep_cfg = _tiny_configs({
        "parametrization": {"type": "lora", "name": "lora_s", "targets": ["*.q_proj"], "rank": "4|8"},
    })
    pts = sweep_cfg.sweep_points()
    assert len(pts) == 2
    assert sweep_cfg.crosses_model()


def test_checkpoint_interop_train_step_merge_and_save_reload(tmp_path):
    x = NormalTensor(tensor=torch.randint(0, 64, (2, 8)))
    base = _tiny_wrapper()
    base.eval()
    base_sd = {k: v.clone() for k, v in base.stable_state_dict().items()}
    with torch.no_grad():
        base_out = base(x).tensor.clone()

    # Load base_sd into LoRA-equipped model -> bit-for-bit identical output (B=0)
    lora_w = _tiny_wrapper({
        "parametrization": {"type": "lora", "name": "lora_math", "targets": ["*.q_proj", "*.v_proj"], "rank": 4},
    })
    lora_w.eval()
    missing, unexpected = lora_w.load_stable_state_dict(base_sd)
    assert not unexpected
    assert all(".lora_math." in k for k in missing)
    with torch.no_grad():
        lora_init_out = lora_w(x).tensor.clone()
    assert torch.allclose(base_out, lora_init_out, atol=1e-6)

    # Train 1 step on LoRA parameters only
    lora_w.train()
    for p in lora_w.params_for_target("backbone"):
        p.requires_grad = False
    opt = torch.optim.AdamW(lora_w.all_parametrization_params(), lr=5e-2)
    loss = lora_w(x).tensor.pow(2).mean()
    loss.backward()
    opt.step()
    opt.zero_grad()

    lora_w.eval()
    with torch.no_grad():
        trained_out = lora_w(x).tensor.clone()
    assert not torch.allclose(base_out, trained_out, atol=1e-5)

    # Save full unmerged checkpoint & reload -> LoRA auto-remounts with trained weights
    full_ckpt = tmp_path / "lora_full.ckpt"
    lora_w.save_checkpoint(str(full_ckpt), merge_parametrizations=False)
    reloaded_unmerged = load_model(str(full_ckpt), map_location="cpu", dtype=torch.float32, inference=True)["model"]
    assert "lora_math" in reloaded_unmerged.parametrizations
    with torch.no_grad():
        assert torch.allclose(trained_out, reloaded_unmerged(x).tensor, atol=1e-5)

    # Save standalone LoRA bundle & reload onto fresh base model
    bundle_path = tmp_path / "lora_math.pt"
    lora_w.save_parametrization("lora_math", str(bundle_path))
    holder = make_holder(str(bundle_path))
    assert not holder.has_model_weights()
    assert len(holder.get_parametrizations()) == 1
    with pytest.raises(ValueError, match="saved parametrization"):
        load_model(str(bundle_path), map_location="cpu", dtype=torch.float32)

    fresh = _tiny_wrapper()
    fresh.load_stable_state_dict(base_sd)
    fresh.load_parametrization(str(bundle_path))
    fresh.eval()
    with torch.no_grad():
        assert torch.allclose(trained_out, fresh(x).tensor, atol=1e-5)

    # Also test subset filtering + rename on load, and YAML path: remount
    fresh2 = _tiny_wrapper()
    fresh2.load_stable_state_dict(base_sd)
    sub = fresh2.load_parametrization(str(bundle_path), name="q_only", targets="*q_proj*")
    assert len(sub) == 2 and "q_only" in fresh2.parametrizations

    yaml_loaded = _tiny_wrapper({"parametrization": {"path": str(bundle_path)}})
    yaml_loaded.load_stable_state_dict(base_sd)
    yaml_loaded.eval()
    with torch.no_grad():
        assert torch.allclose(trained_out, yaml_loaded(x).tensor, atol=1e-5)

    # Merge into base weights -> exact forward match, no parametrizations left, save merged .ckpt & reload
    merged_ckpt = tmp_path / "merged.ckpt"
    lora_w.save_checkpoint(str(merged_ckpt), merge_parametrizations=True)
    assert not lora_w.parametrizations
    assert not any("lora_math" in k for k in lora_w.stable_state_dict())
    with torch.no_grad():
        assert torch.allclose(trained_out, lora_w(x).tensor, atol=1e-5)

    reloaded_merged = load_model(str(merged_ckpt), map_location="cpu", dtype=torch.float32, inference=True)["model"]
    assert not reloaded_merged.parametrizations
    with torch.no_grad():
        assert torch.allclose(trained_out, reloaded_merged(x).tensor, atol=1e-5)


def test_stacked_parametrizations_and_disambiguation():
    w = _tiny_wrapper()
    x = NormalTensor(tensor=torch.randint(0, 64, (1, 6)))
    w.eval()
    with torch.no_grad():
        base_out = w(x).tensor.clone()

    m1 = w.parametrize("*.q_proj", LoRAConfig(rank=4), name="lora_math")
    m2 = w.parametrize("*.q_proj", LoRAConfig(rank=4), name="lora_code")
    m3 = w.parametrize("*.q_proj", LoRAConfig(rank=2), name="lora_math")  # collision -> lora_math_1
    assert m3[0].name == "lora_math_1"
    w.remove_parametrization("lora_math_1")

    for p in m1:
        nn.init.ones_(p.lora_B)
    for p in m2:
        nn.init.constant_(p.lora_B, 0.5)

    with torch.no_grad():
        both_out = w(x).tensor.clone()
    w.disable_parametrization("lora_code")
    with torch.no_grad():
        only_math_out = w(x).tensor.clone()
    assert not torch.allclose(both_out, only_math_out, atol=1e-5)
    assert not torch.allclose(base_out, only_math_out, atol=1e-5)
    w.enable_parametrization("lora_code")

    # Non-innermost merge raises
    with pytest.raises(ValueError, match="non-innermost"):
        w.merge_parametrization("lora_code")

    # Removing lora_math keeps lora_code keys intact
    w.remove_parametrization("lora_math")
    sd = w.stable_state_dict()
    assert not any("lora_math" in k for k in sd)
    assert any("lora_code.A" in k for k in sd)

    # Stack again and merge all at once
    w.parametrize("*.q_proj", LoRAConfig(rank=2), name="lora_extra")
    for p in w.parametrizations["lora_extra"].values():
        nn.init.constant_(p.lora_B, 0.25)
    with torch.no_grad():
        stacked_out = w(x).tensor.clone()
    w.merge_parametrization()
    assert not w.parametrizations
    with torch.no_grad():
        assert torch.allclose(stacked_out, w(x).tensor, atol=1e-5)


def test_multitensor_rejection_tied_weights_and_reinit():
    class BadMultiTensor(Parametrization):
        _parametrization_name = "bad_multi"
        def parametrize_forward(self, X):
            return X
        def forward(self, A, B):
            return A + B
        def right_inverse(self, X):
            return X, torch.zeros_like(X)

    w = _tiny_wrapper()
    with pytest.raises(NotImplementedError):
        w.parametrize("*.q_proj", BadMultiTensor)
    assert not w.parametrizations
    for _, mod in w.model._module_mappings.values():
        assert not getattr(mod, "parametrizations", None)

    # Tied embeddings warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        w.parametrize(["*embed*", "*lm_head*"], LoRAConfig(rank=4), name="tied_test")
    assert any("tied parameter" in str(c.message) for c in caught)
    w.remove_parametrization("tied_test")

    # init_transformer_weights_ modifies original and resets LoRA B=0
    w.parametrize("*.q_proj", LoRAConfig(rank=4), name="lora_init")
    tkey = next(iter(w.parametrizations["lora_init"]))
    p_mod = w.parametrizations["lora_init"][tkey]
    with torch.no_grad():
        p_mod.lora_B.fill_(3.0)
        orig_before = w._p(tkey).clone()
    w.model.apply(init_transformer_weights_)
    assert torch.allclose(p_mod.lora_B, torch.zeros_like(p_mod.lora_B))
    assert not torch.allclose(orig_before, w._p(tkey))


def test_parameter_editor_and_mech_interp_sugars():
    w = _tiny_wrapper()
    x = NormalTensor(tensor=torch.randint(0, 64, (1, 6)))
    w.eval()
    with torch.no_grad():
        base_out = w(x).tensor.clone()

    mounted = w.parametrize("*.q_proj", LoRAConfig(rank=4, lora_alpha=8.0), name="lora_a")
    mounted_b = w.parametrize("*.q_proj", LoRAConfig(rank=4, lora_alpha=8.0), name="lora_b")
    for p in mounted:
        nn.init.normal_(p.lora_B, std=0.2)
    for p in mounted_b:
        nn.init.normal_(p.lora_B, std=0.2)

    tkey = mounted[0].target_address
    base_w = w._p(tkey).detach()
    eff_w = w.effective_weight(tkey)
    delta_w = w.weight_delta(tkey)
    assert torch.allclose(eff_w - base_w, delta_w, atol=1e-6)
    assert delta_w.norm().item() > 0

    # ParameterEditor effective=True stats & directions
    st_base = w.stats(tkey, effective=False)
    st_eff = w.stats(tkey, effective=True)
    assert st_base["std"] != st_eff["std"]
    d_eff = w.directions(tkey, k=2, effective=True)
    assert d_eff.shape == (2, base_w.shape[1])

    # Low-rank QR SVD matches dense SVD of delta
    p_a = mounted[0]
    sv_fast = p_a.singular_values()
    sv_dense = torch.linalg.svdvals(p_a.delta().float())[:p_a.rank]
    assert torch.allclose(sv_fast, sv_dense, atol=1e-4)

    # Report & compare tables
    rep = w.parametrization_report("lora_a").asdict()["rows"]
    assert len(rep) == 2 and all(r["delta_norm"] > 0 for r in rep)
    cmp = w.compare_parametrizations("lora_a", "lora_b").asdict()["rows"]
    assert len(cmp) == 2 and all(-1.0 <= r["cosine"] <= 1.0 for r in cmp)

    # without_parametrizations context manager
    with w.without_parametrizations():
        with torch.no_grad():
            assert torch.allclose(base_out, w(x).tensor, atol=1e-6)
    assert all(p.enabled for p in mounted)

    # weight_hook context manager
    w.remove_parametrization()
    with w.weight_hook("*.q_proj", lambda W: W * 0.0):
        with torch.no_grad():
            hooked_out = w(x).tensor.clone()
        assert not torch.allclose(base_out, hooked_out, atol=1e-5)
    assert not w.parametrizations
    with torch.no_grad():
        assert torch.allclose(base_out, w(x).tensor, atol=1e-6)


def test_parametrization_commands(monkeypatch, tmp_path):
    from matformer.interface.commands import parametrizations as pcmd_mod

    w = _tiny_wrapper()
    monkeypatch.setattr(pcmd_mod, "active_model", lambda: w)
    cmd = pcmd_mod.ParametrizationCommands()

    assert any(r["kind"] == "lora" for r in cmd.kinds()["parametrizations"])
    assert any(f["name"] == "rank" for f in cmd.schema("lora")["fields"])
    tgts = cmd.targets(pattern="*.q_proj", kind="lora")
    assert tgts["count"] == 2

    res = cmd.attach(targets="*.q_proj", kind="lora", config={"rank": 4}, name="cmd_lora")
    assert res["name"] == "cmd_lora" and res["count"] == 2
    assert len(cmd.list()["parametrizations"]) == 1
    assert cmd.properties("cmd_lora")["properties"]["kind"] == "lora"

    cmd.disable("cmd_lora")
    assert cmd.list()["parametrizations"][0]["enabled"] is False
    cmd.enable("cmd_lora")
    assert cmd.list()["parametrizations"][0]["enabled"] is True

    rep = cmd.report("cmd_lora")
    assert len(rep["rows"]) == 2

    out_pt = tmp_path / "cmd_lora.pt"
    cmd.save(path=str(out_pt), name="cmd_lora")
    assert out_pt.is_file()

    cmd.remove("cmd_lora")
    assert not cmd.list()["parametrizations"]

    cmd.load(path=str(out_pt))
    assert len(cmd.list()["parametrizations"]) == 1
    cmd.merge("cmd_lora")
    assert not cmd.list()["parametrizations"]


def test_layer_rule_target_patterns_and_train_wizard():
    from matformer import wizards

    # 1. Layer-rule patterns on a 4-layer model: even MLP + all attention q_proj
    base = {
        "tokenizer": {"vocab_size": 64, "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2},
        "model": {
            "vocab_size": 64, "hidden_size": 32, "num_hidden_layers": 4, "num_attention_heads": 4,
            "ffn_factor": 2, "max_position_embeddings": 32, "is_causal": True,
            "default_layer": {
                "sequence_mixer": "attention",
                "sequence_mixer_config": {"positional_encoding": "rope", "separate_qkv": True},
                "ffn_activation": "swiglu", "normalization": "rmsnorm",
            },
        },
    }
    w = MatformerModelWrapper(MatformerConfigs.create_configs(stdin=base), device="cpu", inference=True)
    # Also verify freeze/socket/parametrization all share expand_template for layers.even/odd
    assert len(w.params_for_target("*layers.even.mlp.*")) == 6
    assert len(w.find_socket("*layers.even.mlp")) == 2
    targets = w.find_parametrization_targets(
        ["*.q_proj", "*layers.even.*.gate_proj", "*layers.even.*.up_proj", "*layers.even.*.down_proj"],
        parametrization_cls=LoRAParametrization,
    )
    keys = set(targets)
    # All 4 layers' q_proj
    assert sum(".q_proj." in k for k in keys) == 4
    # Only even layers (0, 2) MLP (3 projs * 2 layers = 6)
    mlp_keys = [k for k in keys if ".mlp." in k]
    assert len(mlp_keys) == 6
    assert all((".layers.0." in k or ".layers.2." in k) for k in mlp_keys)

    # Dict-form layer rule also works
    dict_targets = w.find_parametrization_targets(
        [{"layers": "odd", "components": ["q_proj"]}],
        parametrization_cls=LoRAParametrization,
    )
    assert len(dict_targets) == 2
    assert all((".layers.1." in k or ".layers.3." in k) for k in dict_targets)

    # 2. Train wizard: full finetune hides parametrization step; lora & other show it
    wiz = wizards.load("train")
    sch_full = wizards.schema(wiz, {"mode": "finetune", "finetune_method": "full", "model_kind": "autoregressive"})
    assert "parametrization" not in {s["id"] for s in sch_full["steps"]}

    sch_lora = wizards.schema(wiz, {"mode": "finetune", "finetune_method": "lora", "model_kind": "autoregressive"})
    assert "parametrization" in {s["id"] for s in sch_lora["steps"]}

    # Multi-rule builder: all attention q_proj + even MLP projections
    doc_lora = wizards.config_document(wiz, {
        "mode": "finetune",
        "base_model": "hf://Qwen/Qwen3-0.6B",
        "finetune_method": "lora",
        "model_kind": "autoregressive",
        "lora_name": "lora_math",
        "lora_rank": 16,
        "lora_alpha": 32.0,
        "lora_freeze_backbone": True,
        "lora_save_mode": "parametrizations",
        "param_target_mode": "builder",
        "param_attn_projs": ["q_proj"],
        "param_attn_layers": "all",
        "param_mlp_projs": ["gate_proj", "up_proj", "down_proj"],
        "param_mlp_layers": "even",
        "data_kind": "lazy",
        "data.data_root": "/tmp/train.jsonl",
        "training.run_name": "lora-run",
        "training.project_name": "proj",
    })
    assert len(doc_lora["parametrization"]) == 1
    p0 = doc_lora["parametrization"][0]
    assert p0["type"] == "lora" and p0["name"] == "lora_math" and p0["rank"] == 16
    assert p0["targets"] == [
        "*.q_proj", "*layers.even.*.gate_proj", "*layers.even.*.up_proj", "*layers.even.*.down_proj"
    ]
    assert doc_lora["training"]["freeze_config"] == {"freeze": ["backbone"]}
    assert doc_lora["training"]["save_what"] == "parametrizations"
    # Verify generated config parses cleanly into MatformerConfigs!
    parsed = MatformerConfigs.create_configs(stdin=doc_lora)
    assert isinstance(parsed.parametrization.lora_math, LoRAConfig)

    # Other parametrization with JSON config + custom patterns
    doc_other = wizards.config_document(wiz, {
        "mode": "finetune",
        "base_model": "hf://Qwen/Qwen3-0.6B",
        "finetune_method": "other_parametrization",
        "model_kind": "autoregressive",
        "other_param_type": "dora",
        "other_param_name": "dora_exp",
        "other_param_config": '{"rank": 12, "magnitude_eps": 1e-6}',
        "param_target_mode": "custom",
        "param_custom_targets": "*layers.odd.*.q_proj, *layers.even.mlp.*",
        "data_kind": "lazy",
        "data.data_root": "/tmp/train.jsonl",
        "training.run_name": "dora-run",
        "training.project_name": "proj",
    })
    p_other = doc_other["parametrization"][0]
    assert p_other["type"] == "dora" and p_other["name"] == "dora_exp"
    assert p_other["rank"] == 12 and p_other["magnitude_eps"] == 1e-6
    assert p_other["targets"] == ["*layers.odd.*.q_proj", "*layers.even.mlp.*"]

    # Centralized layer rules in params_for_target (range, even, dict with odd: 3 mlp + 1 mlp_norm per odd layer = 8)
    assert len(w.params_for_target("layer:0-1")) == len(w.params_for_target("layer:even"))
    assert len(w.params_for_target({"layer": "odd", "component": "mlp"})) == 8


def test_dora_identity_train_save_merge_and_wizard(tmp_path):
    from matformer import wizards
    from matformer.plugins.parametrization_modules.dora import DoRAConfig, DoRAParametrization

    x = NormalTensor(tensor=torch.randint(0, 64, (2, 8)))
    base = _tiny_wrapper()
    base.eval()
    base_sd = {k: v.clone() for k, v in base.stable_state_dict().items()}
    with torch.no_grad():
        base_out = base(x).tensor.clone()

    # Mount DoRA before loading base_sd -> must stay bit-for-bit identity after loading pretrained weights
    dora_w = _tiny_wrapper({
        "training": {"learning_signals": ["autoregressive"], "freeze": ["backbone"]},
        "parametrization": {"type": "dora", "name": "dora_math", "targets": ["*.q_proj", "*.v_proj"], "rank": 4},
    }, inference=False)
    missing, unexpected = dora_w.load_stable_state_dict(base_sd)
    assert not unexpected
    assert any(k.endswith(".dora_math.m") for k in missing)
    assert any(k.endswith(".dora_math.A") for k in missing)
    assert any(k.endswith(".dora_math.B") for k in missing)

    dora_w.eval()
    with torch.no_grad():
        init_out = dora_w(x).tensor.clone()
    assert torch.allclose(base_out, init_out, atol=1e-5)

    # Train 2 steps; verify gradients reach A, B, AND magnitude m while backbone stays frozen
    dora_w.train()
    opt = torch.optim.AdamW(dora_w.all_parametrization_params("dora_math"), lr=5e-2)
    for _ in range(2):
        loss = dora_w(x).tensor.pow(2).mean()
        loss.backward()
        p0 = next(iter(dora_w.parametrizations["dora_math"].values()))
        assert p0.lora_m.grad is not None and p0.lora_B.grad is not None
        opt.step()
        opt.zero_grad()

    dora_w.eval()
    with torch.no_grad():
        trained_out = dora_w(x).tensor.clone()
    assert not torch.allclose(base_out, trained_out, atol=1e-4)

    # Weight-space report on DoRA
    rep = dora_w.parametrization_report("dora_math").asdict()["rows"]
    assert len(rep) == 4 and all(r["delta_norm"] > 0 for r in rep)

    # Save bundle -> remount on fresh model -> exact output match
    bundle_path = tmp_path / "dora_math.pt"
    dora_w.save_parametrization("dora_math", str(bundle_path))
    fresh = _tiny_wrapper()
    fresh.load_stable_state_dict(base_sd)
    fresh.load_parametrization(str(bundle_path))
    fresh.eval()
    with torch.no_grad():
        assert torch.allclose(trained_out, fresh(x).tensor, atol=1e-5)

    # Merge into base weights -> exact forward match, zero parametrizations left
    fresh.merge_parametrization("dora_math")
    assert not fresh.parametrizations
    assert not any("dora_math" in k for k in fresh.stable_state_dict())
    with torch.no_grad():
        assert torch.allclose(trained_out, fresh(x).tensor, atol=1e-5)

    # Decorated DoRA in train wizard parses cleanly into DoRAConfig
    wiz = wizards.load("train")
    doc = wizards.config_document(wiz, {
        "mode": "finetune", "base_model": "hf://Qwen/Qwen3-0.6B", "finetune_method": "dora",
        "model_kind": "autoregressive", "dora_name": "dora_math", "dora_rank": 16, "dora_alpha": 32.0,
        "param_target_mode": "preset", "param_target_preset": "attn_qv",
        "data_kind": "lazy", "data.data_root": "/tmp/train.jsonl",
        "training.run_name": "dora-run", "training.project_name": "proj",
    })
    parsed = MatformerConfigs.create_configs(stdin=doc)
    assert isinstance(parsed.parametrization.dora_math, DoRAConfig)
    assert parsed.parametrization.dora_math.rank == 16 and parsed.parametrization.dora_math.detach_norm is True


