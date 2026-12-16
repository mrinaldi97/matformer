"""Consolidated SAE tests: core training, sparsity/dtype preservation, GPU bf16+fp32, and opt-in pretrained parity.

Routine run (`pytest tests/integration/test_sae.py`) exercises TopK, BatchTopK, JumpReLU, Standard SAE
on synthetic models (CPU & CUDA bf16 backbone + fp32 SAE + float64 BatchTopK threshold).

Real-backbone pretrained parity against QwenScope (`Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_100`) downloads
multi-GB weights and is opt-in ONLY (`MATFORMER_RUN_SAE_PARITY=1 pytest tests/integration/test_sae.py -k pretrained`).
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from matformer.dataclasses.tensors_dataclasses import NormalTensor
from matformer.interpretability.sae.sparse_autoencoders import SparseAutoEncoderConfig
from matformer.matformer_configs import MatformerConfigs
from matformer.matformer_wrapper import MatformerModelWrapper, load_model

HIDDEN = 32


def _model_config(freeze=None, unfreeze=None, **plugin):
    return {
        "model": {
            "type": "default", "hidden_size": HIDDEN, "num_hidden_layers": 2,
            "ffn_factor": 2.0, "vocab_size": 64, "max_position_embeddings": 32,
            "bias": False, "tie_word_embeddings": False, "is_causal": False,
            "default_layer": {
                "normalization": "rmsnorm", "ffn_activation": "swiglu",
                "sequence_mixer": "attention",
                "sequence_mixer_config": {
                    "attn_impl": "sdpa", "positional_encoding": "rope",
                    "num_attention_heads": 4, "num_key_value_heads": 4,
                    "q_dim": HIDDEN, "k_dim": HIDDEN, "v_dim": HIDDEN,
                },
            },
        },
        "training": {
            "learning_signal_selector": "single", "learning_signals": ["sae_training"],
            "batch_size": 4, "logger": ["tqdm"], "freeze": freeze, "unfreeze": unfreeze,
        },
        "plugin": [
            dict(type="topk_sae", name="sae0", targets="*.layers.0.post_add_mlp", k=4, expansion_factor=4, **(plugin.get("topk") or {})),
            dict(type="jumprelu_sae", name="sae1", targets="*.layers.1.post_add_mlp", expansion_factor=4, **(plugin.get("jumprelu") or {})),
        ],
    }


class _RecordingLogger:
    def __init__(self):
        self.records = {}

    def log(self, key, value, step=None, **kwargs):
        self.records.setdefault(key, []).append(value)


def _build(plugin, **training):
    configs = MatformerConfigs.create_configs(stdin={**_model_config(**training), "plugin": plugin})
    configs.model.tokenizer = SimpleNamespace(pad_token_id=0, vocab_size=64)
    return MatformerModelWrapper(configs=configs, device="cpu")


def _topk_wrapper(**config):
    wrapper = _build([dict(type="topk_sae", name="sae0", targets="*.layers.0.post_add_mlp",
                           k=8, expansion_factor=2, **config)])
    return wrapper, wrapper.find_plugin("*sae0*")


@pytest.fixture(scope="module")
def trained():
    configs = MatformerConfigs.create_configs(stdin=_model_config(
        topk={"l1_coefficient": 1e-3, "log_every_n_steps": 1, "dead_feature_window": 5},
        jumprelu={"l0_coefficient": 1e-3, "log_every_n_steps": 1},
    ))
    configs.model.tokenizer = SimpleNamespace(pad_token_id=0, vocab_size=64)
    wrapper = MatformerModelWrapper(configs=configs, device="cpu")
    saes = wrapper.find_plugin("*sae*")
    optimizer = torch.optim.AdamW([p for sae in saes for p in sae.parameters()], lr=1e-3)
    logger = _RecordingLogger()
    wrapper.setup_logging(logger, [0])
    batch = NormalTensor(tensor=torch.randint(0, 64, (4, 16)))
    losses = []
    for step in range(40):
        optimizer.zero_grad(set_to_none=True)
        loss = wrapper.training_step(batch, step)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return wrapper, saes, losses, logger


def test_sae_training_loss_logs_and_gradients(trained):
    wrapper, saes, losses, logger = trained
    assert losses[-1] < losses[0]
    assert len([k for k in logger.records if k.endswith("/reconstruction")]) == len(saes)
    assert any(k.endswith("l1_loss") for k in logger.records)
    assert any(k.endswith("topk_aux_loss") for k in logger.records)
    assert any(k.endswith("l0_loss") for k in logger.records)
    for sae in saes:
        prefix = f"train/sae/{sae.id}"
        assert logger.records[f"{prefix}/explained_variance"][-1] > 0
        assert 0 < logger.records[f"{prefix}/l0"][-1] <= sae.d_sae
        assert sae.tokens_seen.item() == 40 * 4 * 16
        assert all(p.grad is not None for p in sae.parameters())
    assert (saes[1].activation_fn.threshold >= 0).all()


def test_sae_transparency_and_reconstruction_mode(trained):
    wrapper, saes, _, _ = trained
    x = NormalTensor(tensor=torch.randn(2, 5, HIDDEN))
    wrapper.train()
    assert saes[0](x) is None
    wrapper.eval()
    assert saes[0](x) is None
    saes[0].config = saes[0].config.update({"ignore_sae_output": False})
    out = saes[0](x)
    assert out.tensor.shape == x.tensor.shape and not torch.allclose(out.tensor, x.tensor)
    saes[0].config = saes[0].config.update({"ignore_sae_output": True})


def test_sae_config_guards_and_batchtopk():
    with pytest.raises(NotImplementedError):
        SparseAutoEncoderConfig(normalize_activations="layer_norm")
    with pytest.raises(ValueError):
        SparseAutoEncoderConfig(dtype="int8")

    wrapper = _build([dict(type="batchtopk_sae", name="bt", targets="*.layers.0.post_add_mlp",
                           k=2.0, expansion_factor=4, log_every_n_steps=1)])
    sae = wrapper.find_plugin("*bt*")
    opt = torch.optim.AdamW(list(sae.parameters()), lr=1e-3)
    batch = NormalTensor(tensor=torch.randint(0, 64, (4, 16)))
    for step in range(5):
        opt.zero_grad(set_to_none=True)
        loss = wrapper.training_step(batch, step)
        loss.backward()
        opt.step()
    acts, _ = sae.encode(torch.randn(64, HIDDEN))
    assert abs(int((acts > 0).sum()) - 2 * 64) <= 1
    assert sae.activation_fn.threshold.item() > 0


def test_sae_sparse_vs_dense_and_centering():
    _, dense = _topk_wrapper(sparse_activations=False)
    _, sparse = _topk_wrapper(sparse_activations=True)
    with torch.no_grad():
        for name in ("W_dec", "W_enc", "b_enc", "b_dec"):
            getattr(sparse, name).copy_(getattr(dense, name))
    x = torch.randn(12, HIDDEN)
    with torch.no_grad():
        da, _ = dense.encode(x)
        sa, _ = sparse.encode(x)
        assert sa.is_sparse and not da.is_sparse
        assert torch.allclose(sa.to_dense(), da, atol=1e-5)
        assert torch.allclose(dense.decode(da), sparse.decode(sa), atol=1e-5)
        assert torch.equal(dense.direction(3), dense.W_dec[3])


def test_sae_freezing_and_dtype_preservation():
    wrapper = _build([dict(type="topk_sae", name="sae0", targets="*.layers.0.post_add_mlp", k=4, expansion_factor=4)],
                     freeze=["all"], unfreeze=["plugin_type:topk_sae"])
    sae = wrapper.find_plugin("*sae0*")
    backbone = [p for n, p in wrapper.model.named_parameters() if "sae0" not in n]
    assert all(not p.requires_grad for p in backbone) and all(p.requires_grad for p in sae.parameters())

    wrapper.model.to(torch.bfloat16)
    assert all(p.dtype == torch.float32 for p in sae.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU dtype & load_model test requires CUDA")
def test_sae_fp32_and_batchtopk_fp64_preserved_in_load_model_bf16_gpu():
    cfg = MatformerConfigs.create_configs(stdin={
        "tokenizer": {"pad_token_id": 0},
        "model": {
            "hidden_size": 64, "num_hidden_layers": 2, "vocab_size": 128, "ffn_factor": 2.0,
            "max_position_embeddings": 64,
            "default_layer": {"sequence_mixer_config": {"num_attention_heads": 4, "num_key_value_heads": 4}},
        },
        "plugin": [
            {"name": "sae_std", "type": "standard_sae", "targets": "*layers.0.layer_output", "dtype": "float32", "d_sae": 128},
            {"name": "sae_btk", "type": "batchtopk_sae", "targets": "*layers.1.layer_output", "dtype": "float32", "d_sae": 128, "k": 8},
            {"name": "sae_jrl", "type": "jumprelu_sae", "targets": "*layers.1.layer_output", "dtype": "float32", "d_sae": 128},
        ],
    })
    w = load_model(configs=cfg, map_location="cuda", dtype=torch.bfloat16)["model"]
    assert next(w.model.parameters()).dtype == torch.bfloat16
    for pname, p in w.plugins.items():
        assert all(param.dtype == torch.float32 for param in p.parameters()), f"{pname} lost fp32"
        if hasattr(p.activation_fn, "threshold") and not isinstance(p.activation_fn.threshold, torch.nn.Parameter):
            assert p.activation_fn.threshold.dtype == torch.float64, f"{pname} threshold lost fp64"


@pytest.mark.gpu_huge
@pytest.mark.skipif(
    not torch.cuda.is_available() or not os.environ.get("MATFORMER_RUN_SAE_PARITY"),
    reason="Opt-in pretrained SAE parity (set MATFORMER_RUN_SAE_PARITY=1 on CUDA)",
)
def test_pretrained_qwenscope_sae_parity():
    """Single pinned pretrained SAE parity check (Qwen3-1.7B-Base layer 12, W32K-L0_100)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from matformer.interpretability.sae.load_pretrained import SAECheckpointHolder
    from matformer.plugins.plugin_modules.save_activations import ActivationCacheConfig

    base_model = "Qwen/Qwen3-1.7B-Base"
    sae_repo = "Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_100"
    layer, k = 12, 100
    prompt = "The capital of France is"

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    ids = torch.tensor([tokenizer(prompt)["input_ids"]], device="cuda")

    hf_model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float32).to("cuda").eval()
    captured = {}
    hook = hf_model.model.layers[layer].register_forward_hook(
        lambda _m, _i, out: captured.__setitem__("h", out[0].detach().float().cpu().reshape(-1, out[0].shape[-1]))
    )
    with torch.no_grad():
        hf_model(ids)
    hook.remove()
    del hf_model
    torch.cuda.empty_cache()

    holder = SAECheckpointHolder(f"{sae_repo}/layer{layer}.sae.pt")
    state = holder._state_dict(holder._fetch(f"layer{layer}.sae.pt"))
    ref_pre = captured["h"] @ state["W_enc"].T.float() + state["b_enc"].float()
    ref_vals, ref_idx = ref_pre.topk(k, dim=-1)

    cfg = MatformerConfigs.create_configs(stdin={
        "plugin": [{"path": f"sae://{sae_repo}/layer{layer}.sae.pt",
                    "targets": f"encoder.blocks.layers.{layer}.post_add_mlp"}],
    })
    wrapper = load_model(path=f"hf://{base_model}", configs=cfg, map_location="cuda",
                         dtype=torch.float32, inference=True)["model"].eval()
    wrapper.index_sockets()
    sae_in_addr = next(a for a in wrapper.sockets if a.endswith(".sae_input") and ".post_add_mlp_" in a)
    acts_addr = next(a for a in wrapper.sockets if a.endswith(".feature_acts") and ".post_add_mlp_" in a)
    wrapper.attach(sae_in_addr, ActivationCacheConfig(move_to_cpu=True), name="read_in")
    wrapper.attach(acts_addr, ActivationCacheConfig(move_to_cpu=True), name="read_acts")
    with torch.no_grad():
        wrapper(ids, return_type="hidden")
    cache = wrapper.cache.storage["activation_cache"]
    mf_in = cache[sae_in_addr].float().cpu().reshape(-1, captured["h"].shape[-1])
    mf_acts = cache[acts_addr]
    mf_dense = (mf_acts.to_dense() if mf_acts.is_sparse else mf_acts).float().cpu().reshape(-1, state["W_enc"].shape[0])

    assert (mf_in - captured["h"]).abs().max().item() < 2e-3
    mine_mask = mf_dense.abs() > 0
    ref_mask = torch.zeros_like(mine_mask).scatter_(-1, ref_idx, True)
    assert torch.equal(mine_mask, ref_mask)
    mine_vals = mf_dense.gather(-1, ref_idx)
    assert (mine_vals - ref_vals).abs().max().item() < 2e-2
