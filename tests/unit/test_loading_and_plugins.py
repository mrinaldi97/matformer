"""CPU unit tests for weight filtering, StableWeightsMixin, FreezeConfig, plugin mount/save/load, wrapper.capture(), and ActivationStore."""
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from matformer.dataclasses.tensors_dataclasses import NormalTensor, PaddedTensor
from matformer.loading.checkpoint_holder import CheckpointHolder
from matformer.loading.huggingface_publish import detect_model_type
from matformer.loading.matformer_holder import MatformerCheckpointHolder
from matformer.loading.utils import StableWeights, make_holder
from matformer.matformer_configs import MatformerConfigs
from matformer.matformer_module import MatformerModule, StableWeightsMixin
from matformer.matformer_registry import registry
from matformer.matformer_wrapper import MatformerModelWrapper
from matformer.plugins.plugin_modules.functional_localizer import FuncLocalScan, FuncLocalScanConfig
from matformer.plugins.plugin_modules.save_activations import (
    ActivationCache, ActivationCacheConfig, ActivationLMDBStore, ActivationLMDBStoreConfig,
)
from matformer.utils.matformer_cache import CachedStuff
from matformer.matformer_wrapper import memory_report


HIDDEN = 16


def _tiny_wrapper(plugins=None, weights=None):
    sections = {
        "model": {
            "hidden_size": HIDDEN,
            "num_hidden_layers": 2,
            "vocab_size": 32,
            "ffn_factor": 2.0,
            "max_position_embeddings": 32,
            "is_causal": True,
            "default_layer": {
                "sequence_mixer": "attention",
                "sequence_mixer_config": {
                    "num_attention_heads": 2,
                    "head_dim": 8,
                    "positional_encoding": "rope",
                },
            },
        },
        "plugin": plugins or [],
    }
    if weights is not None:
        sections["weights"] = weights
    configs = MatformerConfigs.create_configs(stdin=sections)
    configs.model.tokenizer = SimpleNamespace(pad_token_id=0, vocab_size=32)
    return MatformerModelWrapper(configs=configs, device="cpu")


# ── 1. get_weights filtering ────────────────────────────────────────────────────────────────────

class _FakeHolder(CheckpointHolder):
    def __init__(self, raw, definition):
        super().__init__("fake://nowhere", map_location="cpu")
        self.raw, self.definition = raw, definition
        self.num_layers = definition["num_layers"]
        self.applied_rules = []

    def get_configs(self): return None
    def _raw_weights(self, rename, rules, aliases): return self.raw

    def _apply_weight_transform(self, rule, raw, cfg, resolved):
        self.applied_rules.append(rule["outputs"])
        return super()._apply_weight_transform(rule, raw, cfg, resolved)


def _make_fake_holder():
    raw = {"embed_tokens.weight": torch.arange(6.0).reshape(2, 3)}
    for i in range(2):
        raw[f"layers.{i}.q_proj"] = torch.ones(3) * i
        raw[f"layers.{i}.k_proj"] = torch.ones(3) * (i + 10)
        raw[f"layers.{i}.v_proj"] = torch.ones(3) * (i + 20)
    definition = {
        "num_layers": 2,
        "weight_mapping": {"embeddings.weight": "embed_tokens.weight"},
        "weight_transforms": [{
            "sources": [f"layers.N.{p}_proj" for p in "qkv"],
            "outputs": [f"transformer.h.N.attn.qkv_proj.{p}" for p in "qkv"],
            "op": "rearrange", "pattern": "s c -> s c", "stack": True,
        }],
    }
    return _FakeHolder(raw, definition)


def test_checkpoint_holder_get_weights_wanted_and_discard():
    holder = _make_fake_holder()
    weights = holder.get_weights()
    assert isinstance(weights, StableWeights)
    all_keys = {k for k, _ in weights.items()}
    assert all_keys == {"embeddings.weight", *(f"transformer.h.{i}.attn.qkv_proj.{p}" for i in range(2) for p in "qkv")}

    # Wanted skips unused transforms & re-iterates cleanly
    holder = _make_fake_holder()
    w_emb = holder.get_weights(wanted=["embeddings.weight"])
    assert {k for k, _ in w_emb.items()} == {k for k, _ in w_emb.items()} == {"embeddings.weight"}
    assert holder.applied_rules == [] and holder.unresolved == []

    holder = _make_fake_holder()
    assert {k for k, _ in holder.get_weights(wanted="*.attn.qkv_proj.k").items()} == {
        f"transformer.h.{i}.attn.qkv_proj.k" for i in range(2)
    }

    holder = _make_fake_holder()
    assert {k for k, _ in holder.get_weights(discard=["embeddings.weight"]).items()} == all_keys - {"embeddings.weight"}

    with pytest.raises(ValueError):
        holder.get_weights(wanted=["embeddings.weight"], discard=["x"])

    # Native MatformerCheckpointHolder filtering
    native = MatformerCheckpointHolder.__new__(MatformerCheckpointHolder)
    native.definition, native.source_config, native.num_layers, native.unresolved = None, {}, None, []
    native.state_dict = {"a.weight": torch.ones(1), "probes.0.weight": torch.ones(1)}
    assert set(native.get_weights(wanted=["probes.*"]).keys()) == {"probes.0.weight"}
    assert set(native.get_weights(discard=["probes.*"]).keys()) == {"a.weight"}
    with pytest.raises(ValueError):
        native.get_weights(wanted=["a.weight"], discard=["probes.0.weight"])


# ── 2. StableWeightsMixin, FreezeConfig & Plugin save/load ──────────────────────────────────────

def test_stable_weights_mixin_buffers_and_memory_report():
    class TinyMod(MatformerModule):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(3, 3))
            self.register_buffer("buf", torch.arange(4, dtype=torch.float32))

    assert issubclass(MatformerModelWrapper, StableWeightsMixin)
    a, b = TinyMod(), TinyMod()
    with torch.no_grad():
        a.w.fill_(7.0)
        a.buf.fill_(9.0)
    missing, unexpected = b.load_stable_state_dict(a.stable_state_dict())
    assert not missing and not unexpected
    assert torch.equal(b.w, a.w) and torch.equal(b.buf, a.buf)

    rep = memory_report(nn.Linear(4, 4), tag="tiny", print_report=False)
    assert rep["total_bytes"] == (16 + 4) * 4


def test_plugin_save_and_load_via_holder_and_additional_weights(tmp_path):
    source = _tiny_wrapper(plugins=[{
        "type": "classification", "name": "probe0",
        "targets": "*.layers.0.layer_output", "num_classes": 3, "as_probe": True,
    }])
    probe = source.find_plugin("*probe0*")
    with torch.no_grad():
        probe.classification_head.inner.weight.fill_(2.5)
    file = tmp_path / "probe0.pt"
    probe.save(file)

    holder = make_holder(str(file))
    entries = holder.get_plugins()
    assert len(entries) == 1 and entries[0]["type"] == "classification" and entries[0]["name"] == "probe0"
    assert not holder.has_model_weights()

    target = _tiny_wrapper(weights=[{"name": "saved_probe", "path": str(file)}])
    report = target.load_additional_weights()
    assert len(report[0]["plugins"]) == 1 and report[0]["missing"] == set()
    mounted = target.find_plugin("*probe0*")
    assert torch.equal(mounted.classification_head.inner.weight, probe.classification_head.inner.weight)

    # Regular model state dict is NOT misidentified as a plugin
    raw_pt = tmp_path / "model.pt"
    torch.save({"encoder.blocks.layers.0.attn.qkv_proj.weight": torch.randn(4, 4)}, raw_pt)
    assert MatformerCheckpointHolder._plugin_entry(raw_pt) is None


# ── 3. wrapper.capture(), ActivationStore PaddedTensor, FuncLocalScan & detect_model_type ───────

def test_wrapper_capture_context_manager_mounts_captures_and_cleans_up():
    wrapper = _tiny_wrapper()
    before_plugins = dict(wrapper.plugins)
    ids = NormalTensor(tensor=torch.randint(0, 32, (2, 4)))

    with wrapper.capture("*layer_output", move_to_cpu=True) as acts:
        assert len(wrapper.plugins) == len(before_plugins) + 2
        wrapper(ids)
    assert len(acts) == 2
    assert all(addr.endswith("layer_output") for addr in acts)
    assert all(val.tensor.shape == (2, 4, HIDDEN) for val in acts.values())
    # Clean unmount & cache restore
    assert dict(wrapper.plugins) == before_plugins
    assert "activation_cache" not in wrapper.cache.storage


def test_activation_store_forward_supports_padded_normal_and_unpadded(tmp_path):
    cache = CachedStuff()
    store = ActivationLMDBStore(
        ActivationLMDBStoreConfig(filename=str(tmp_path / "acts.lmdb"), flush_every=1),
        model_config=None, cache=cache,
    )
    try:
        t = torch.randn(2, 4, 8)
        mask = torch.tensor([[False, False, True, True], [False, False, False, True]])
        pt = PaddedTensor(tensor=t, padding_mask=mask, attributes={"metadata": [{"k": 1}, {"k": 2}]})
        cache.storage["activation_cache"] = {"layer.0": pt}
        cache.storage["metadata_cache"] = [{"k": 1}, {"k": 2}]

        store.forward(pt)
        assert len(store) == 2
        fetched = store.fetch("layer.0", [0, 1])
        assert fetched.tensor.shape == (2, 3, 8)
        assert store.metadata([0, 1]) == [{"k": 1}, {"k": 2}]

        # 0-d / 1-d tensor without batch dim is safely skipped
        store.forward(torch.tensor(1.0))
        assert len(store) == 2
    finally:
        store.close()


def test_func_local_scan_computes_per_class_welch_t():
    cache = CachedStuff()
    scan = FuncLocalScan(FuncLocalScanConfig(trunk_regex=r"layer_0$"), model_config=None, cache=cache)
    # Dim 0 strongly separates class 1 (+10) vs class 0 (0); Dim 1 is identical across classes
    x = torch.tensor([
        [[0.0, 1.0], [0.1, 1.0]],
        [[0.2, 1.1], [0.0, 0.9]],
        [[10.0, 1.0], [10.2, 1.0]],
        [[9.8, 1.1], [10.1, 0.9]],
    ])
    tdc = NormalTensor(tensor=x, attributes={"labels": [0, 0, 1, 1]})
    cache.storage["activation_cache"] = {"blocks.layer_0": tdc}
    scan.forward(tdc)
    ranking = scan.t_values()
    assert ranking[0][1] == 0 and ranking[0][2] > 50.0
    assert abs(ranking[1][2]) < 1.0


def test_detect_model_type_with_language_model_class():
    causal = MatformerConfigs.create_configs(stdin={"model": {"model_class": "language_model", "is_causal": True}})
    masked = MatformerConfigs.create_configs(stdin={"model": {"model_class": "language_model", "is_causal": False}})
    assert detect_model_type(causal) == "causal"
    assert detect_model_type(masked) == "masked"
