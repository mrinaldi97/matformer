"""Tests for registry.ini + configure_registry, interpretable_layers, nope sockets,
live component/layer replacement, fresh plugin init, and interactive interpretability sugars."""
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from matformer.dataclasses.model_dataclasses import parse_layer_spec
from matformer.dataclasses.tensors_dataclasses import NormalTensor
from matformer.interpretability import (
    attention_patterns,
    hook,
    hooks,
    logit_lens,
    plot_activation_distribution,
    plot_attention_head,
    plot_layer_metric,
    plot_logit_lens,
    run_with_cache,
    substitute,
    unembed,
)
from matformer.matformer_configs import MatformerConfigs
from matformer.matformer_registry import registry
from matformer.matformer_wrapper import load_model
from matformer.transformer_blocks.sequence_mixer.attention import MultiHeadAttention
from matformer.transformer_blocks.sequence_mixer.interpretable_attention import InterpretableMultiHeadAttention


def _tiny_cfg(**model_overrides):
    base = {
        "model": {
            "model_class": "language_model",
            "hidden_size": 32,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "vocab_size": 64,
            "ffn_factor": 2.0,
            "max_position_embeddings": 32,
            "rms_norm_eps": 1e-5,
            "is_causal": True,
            "default_layer": {
                "normalization": "rmsnorm",
                "normalization_position": "pre",
                "ffn_activation": "swiglu",
                "sequence_mixer": "attention",
                "sequence_mixer_config": {"positional_encoding": ["rope"]},
            },
            **model_overrides,
        },
        "tokenizer": {"pretrained_name": None, "pad_token_id": 0},
    }
    return MatformerConfigs.create_configs(stdin=base)


@pytest.mark.fast
def test_registry_ini_override_and_cli(tmp_path):
    ini = tmp_path / "registry.ini"
    prev_path, prev_ov = registry.ini_path, dict(registry.ini_overrides)
    try:
        r = subprocess.run(
            [sys.executable, "configure", "--file", str(ini), "--set", "attention.normal=sdpa"],
            capture_output=True, text=True, check=True,
        )
        assert "Saved 1 override" in r.stdout
        assert ini.is_file()
        registry.ini_path = ini
        registry.load_ini(ini)
        assert registry.ini_preferred("attention", "normal") == "sdpa"
        # Env var still beats registry.ini, registry.ini beats priority queue
        from matformer.utils.matformer_cache import CachedStuff
        inst = registry.create(
            "attention", "normal",
            nheads=4, head_dim=8, is_causal=True, sliding_window=None,
            positional_encoding=[], cache=CachedStuff(), device=torch.device("cpu"),
        )
        assert type(inst).__name__ == "SDPAKernel"

        r_list = subprocess.run(
            [sys.executable, "configure", "--file", str(ini), "--list"],
            capture_output=True, text=True, check=True,
        )
        assert "*sdpa*" in r_list.stdout

        subprocess.run(
            [sys.executable, "configure", "--file", str(ini), "--reset"],
            capture_output=True, text=True, check=True,
        )
        registry.load_ini(ini)
        assert registry.ini_preferred("attention", "normal") is None
    finally:
        registry.ini_path = prev_path
        registry.ini_overrides = prev_ov


@pytest.mark.fast
def test_parse_layer_spec():
    assert parse_layer_spec("all", 4) == {0, 1, 2, 3}
    assert parse_layer_spec("1-2", 4) == {1, 2}
    assert parse_layer_spec("0, -1", 4) == {0, 3}
    assert parse_layer_spec("1:3", 4) == {1, 2}
    assert parse_layer_spec(2, 4) == {2}
    assert parse_layer_spec([0, 3], 4) == {0, 3}
    assert parse_layer_spec(None, 4) == set()


@pytest.mark.fast
def test_interpretable_layers_at_init_and_live_swap():
    cfg = _tiny_cfg(interpretable_layers="1,3")
    wrapper = load_model(configs=cfg, map_location="cpu", dtype=torch.float32, inference=True)["model"]
    layers = wrapper._transformer_blocks().layers
    assert type(layers[0].self_attn) is MultiHeadAttention
    assert type(layers[1].self_attn) is InterpretableMultiHeadAttention
    assert type(layers[2].self_attn) is MultiHeadAttention
    assert type(layers[3].self_attn) is InterpretableMultiHeadAttention

    ids = torch.randint(1, 60, (1, 6))
    with torch.no_grad():
        out_before = wrapper(ids).pad().tensor.clone()

    # Live swap layers 0 and 2 -> interpretable with weight transfer: outputs must match closely!
    reports = wrapper.set_interpretable_layers("0,2", enabled=True, weights="transfer")
    assert all(not r["missing"] and not r["unexpected"] for r in reports.values())
    assert type(layers[0].self_attn) is InterpretableMultiHeadAttention
    assert any("layers.0.self_attn.attn_pattern" in a for a in wrapper.sockets)

    with torch.no_grad():
        out_after = wrapper(ids).pad().tensor
    assert torch.allclose(out_before, out_after, atol=1e-4), (out_before - out_after).abs().max().item()


@pytest.mark.fast
def test_nope_components_and_live_layer_replacement():
    # Attention-only + no norms + no final_norm
    cfg = _tiny_cfg(
        final_norm=False,
        default_layer={
            "normalization": "nope",
            "normalization_position": "pre",
            "ffn_activation": "nope",
            "sequence_mixer": "attention",
            "sequence_mixer_config": {"positional_encoding": ["rope"]},
        },
    )
    wrapper = load_model(configs=cfg, map_location="cpu", dtype=torch.float32, inference=True)["model"]
    b0 = wrapper._transformer_blocks().layers[0]
    assert not b0.sockets["mlp"].components
    assert not b0.sockets["pre_attn"].components
    assert not wrapper._transformer_blocks().sockets["final_norm"].components

    # Pure identity layer (both attention and mlp set to 'nope'): hidden state must pass through unchanged!
    wrapper.replace_component((0, "self_attn"), "nope")
    assert not b0.sockets["self_attn"].components
    x = NormalTensor(tensor=torch.randn(1, 5, 32))
    assert torch.allclose(b0(x).tensor, x.tensor)

    # Replace entire layer 1 with a fresh full block (with swiglu MLP)
    wrapper.replace_layer(1, layer_config={"ffn_activation": "swiglu", "normalization": "rmsnorm"}, weights="reinit")
    b1 = wrapper._transformer_blocks().layers[1]
    assert b1.sockets["mlp"].components
    ids = torch.randint(1, 60, (1, 5))
    with torch.no_grad():
        logits = wrapper(ids).pad().tensor
    assert logits.shape == (1, 5, 64)


@pytest.mark.fast
def test_fresh_plugin_init_device_dtype_and_mappings():
    cfg = _tiny_cfg()
    wrapper = load_model(configs=cfg, map_location="cpu", dtype=torch.bfloat16, inference=True)["model"]
    _ = wrapper._mappings  # populate cache first
    before_keys = set(wrapper._mappings)
    cls_cfg = registry.get_definition("plugin", "classification")(num_classes=3)
    mounted = wrapper.attach("*before_unembed", cls_cfg, name="probe")
    assert len(mounted) == 1
    p = mounted[0]
    # Fresh plugin inherits model dtype (bf16) and updates wrapper._mappings
    assert next(p.parameters()).dtype == torch.bfloat16
    assert set(wrapper._mappings) > before_keys


@pytest.mark.fast
def test_interactive_interpretability_sugars_and_plots(tmp_path):
    import matplotlib
    matplotlib.use("Agg")

    cfg = _tiny_cfg(interpretable_layers="all")
    wrapper = load_model(configs=cfg, map_location="cpu", dtype=torch.float32, inference=True)["model"]
    ids = torch.randint(1, 60, (1, 5))

    # 1. run_with_cache + ActivationBatch
    out, acts = run_with_cache(wrapper, ids, sockets="*layer_output")
    assert acts.layers("layer_output").shape == (4, 1, 5, 32)
    assert len(acts.summary().rows) == 4

    # 2. hook & hooks (Matformer plugin-based, NOT PyTorch forward hooks)
    seen = []
    with wrapper.hook("*layers.1.mlp", lambda x: (seen.append(x.tensor.shape), x.apply(lambda t: t * 0.0))[1]):
        out_ablated = wrapper(ids).pad().tensor
    assert len(seen) == 1
    assert not torch.allclose(out.pad().tensor, out_ablated)
    # Unmounted cleanly after exiting context
    assert torch.allclose(wrapper(ids).pad().tensor, out.pad().tensor)

    with hooks(wrapper, {"*layers.0.layer_output": lambda x: x, "*layers.2.layer_output": lambda x: x}):
        assert torch.allclose(wrapper(ids).pad().tensor, out.pad().tensor)

    # 3. substitute context manager (temporary ablation + auto restore)
    with substitute(wrapper, (2, "mlp"), "nope"):
        assert not wrapper._transformer_blocks().layers[2].sockets["mlp"].components
        out_sub = wrapper(ids).pad().tensor
        assert not torch.allclose(out_sub, out.pad().tensor)
    assert wrapper._transformer_blocks().layers[2].sockets["mlp"].components
    assert torch.allclose(wrapper(ids).pad().tensor, out.pad().tensor)

    # 4. unembed & logit_lens
    ll = logit_lens(wrapper, ids, top_k=3)
    assert ll.logits.shape == (5, 5, 64)  # embed + 4 layers
    assert len(ll.table(pos=-1).rows) == 5
    ll_png = tmp_path / "logit_lens.png"
    plot_logit_lens(ll, save_path=ll_png)
    assert ll_png.stat().st_size > 1000

    # 5. attention_patterns + rollout + Belinkov bipartite & heatmap plots
    attn = attention_patterns(wrapper, ids, layers="0,2")
    assert sorted(attn.patterns) == [0, 2]
    assert attn.head(0, 0).shape == (5, 5)
    assert attn.rollout().shape == (5, 5)
    assert attn.head_entropy().shape == (2, 4)

    p_heat = tmp_path / "attn_heat.png"
    p_bip = tmp_path / "attn_bip.png"
    p_grid = tmp_path / "attn_grid.png"
    p_metric = tmp_path / "metric.png"
    p_dist = tmp_path / "dist.png"
    plot_attention_head(attn.patterns, attn.tokens, layer=0, head=0, mode="heatmap", save_path=p_heat)
    plot_attention_head(attn.patterns, attn.tokens, layer=0, head=0, mode="bipartite", save_path=p_bip)
    plot_attention_head(attn.patterns, attn.tokens, layer=0, head="all", save_path=p_grid)
    plot_layer_metric(attn.head_entropy(), title="Entropy", save_path=p_metric)
    plot_activation_distribution(acts.layers("layer_output"), save_path=p_dist)
    for p in (p_heat, p_bip, p_grid, p_metric, p_dist):
        assert p.stat().st_size > 1000
