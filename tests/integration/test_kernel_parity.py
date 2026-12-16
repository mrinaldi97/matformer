"""DRY parametric GPU kernel parity suite across registered Matformer implementations.

Verifies on CUDA (bf16):
- Attention kernels (`flash`, `flash_kv`, `sdpa`, `sdpa_kv`): exact sliding-window receptive field
  and numerical parity across causal/bidirectional, GQA, ALiBi, padded & unpadded.
- Sequence mixer parity: `MultiHeadAttention` (Flash/SDPA) vs `InterpretableMultiHeadAttention`.
- RoPE parity: `FlashRotaryEmbedding` vs `TorchRotaryEmbedding` (padded & varlen, interleaved & non-interleaved).
- Registered MLP (`swiglu`, `geglu`) and Norm (`rmsnorm`, `layernorm`) implementations vs PyTorch reference.
- Paged KV cache incremental decode parity: `flash_kv` vs `sdpa_kv`.
- Optional FLA `ReverseBranch` bidirectional forward+backward check (if `fla` is installed).
"""
from __future__ import annotations

import pytest
import torch

from matformer.dataclasses.tensors_dataclasses import NormalTensor, PaddedTensor
from matformer.matformer_registry import registry
from matformer.modules.attention_implementations.flash import FlashAttentionKernel
from matformer.modules.attention_implementations.flash_kv import FlashAttentionKVCacheKernel
from matformer.modules.attention_implementations.sdpa import PagedSDPAKernel, SDPAKernel
from matformer.transformer_blocks.sequence_mixer.attention import AttentionConfig
from matformer.generation.kv_cache import PagedKVCache
from matformer.utils.matformer_cache import CachedStuff

pytestmark = [
    pytest.mark.gpu_medium,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU kernel parity requires CUDA"),
]


@pytest.mark.parametrize("is_causal", [True, False])
@pytest.mark.parametrize("sliding_window", [None, 4])
def test_attention_kernels_sliding_window_and_parity(is_causal, sliding_window):
    torch.manual_seed(0)
    device, dtype = "cuda", torch.bfloat16
    B, S, H, D = 2, 12, 4, 32
    q = torch.randn(B, S, H, D, device=device, dtype=dtype)
    k = torch.randn(B, S, H, D, device=device, dtype=dtype)
    v = torch.randn(B, S, H, D, device=device, dtype=dtype)
    inp = PaddedTensor(tensor=q, padding_mask=torch.zeros(B, S, dtype=torch.bool, device=device))
    kw = dict(nheads=H, head_dim=D, is_causal=is_causal, sliding_window=sliding_window,
              positional_encoding=[], cache=CachedStuff(), device=device)

    ref = SDPAKernel(**kw)(q=q, k=k, v=v, query_input=inp, key_input=inp)
    for name, cls in [("flash", FlashAttentionKernel), ("flash_kv", FlashAttentionKVCacheKernel), ("sdpa_kv", PagedSDPAKernel)]:
        out = cls(**kw)(q=q, k=k, v=v, query_input=inp, key_input=inp)
        diff = (out - ref).abs().max().item()
        assert diff < 0.02, f"{name} vs sdpa failed (is_causal={is_causal}, sw={sliding_window}): max_diff={diff}"

    # Exact receptive-field check when sliding_window=4
    if sliding_window == 4:
        q0 = torch.zeros(1, S, 1, 32, device=device, dtype=dtype)
        v_eye = torch.zeros(1, S, 1, 32, device=device, dtype=dtype)
        for j in range(S):
            v_eye[0, j, 0, j] = 1.0
        inp0 = PaddedTensor(tensor=q0, padding_mask=torch.zeros(1, S, dtype=torch.bool, device=device))
        kw0 = dict(nheads=1, head_dim=32, is_causal=is_causal, sliding_window=4,
                   positional_encoding=[], cache=CachedStuff(), device=device)
        expected = [3, 4, 5, 6] if is_causal else [3, 4, 5, 6, 7, 8, 9]
        for name, cls in [("flash", FlashAttentionKernel), ("flash_kv", FlashAttentionKVCacheKernel),
                          ("sdpa", SDPAKernel), ("sdpa_kv", PagedSDPAKernel)]:
            out0 = cls(**kw0)(q=q0, k=q0, v=v_eye, query_input=inp0, key_input=inp0)
            attended = [j for j in range(S) if out0[0, 6, 0, j].item() > 1e-4]
            assert attended == expected, f"{name} receptive field mismatch (is_causal={is_causal}): {attended} != {expected}"


@pytest.mark.parametrize("label,kw", [
    ("mha_rope", dict(num_attention_heads=4, num_key_value_heads=4, positional_encoding="rope")),
    ("gqa_rope_qknorm", dict(num_attention_heads=4, num_key_value_heads=2, positional_encoding="rope", q_norm=True, k_norm=True)),
    ("mha_alibi", dict(num_attention_heads=4, num_key_value_heads=4, positional_encoding="alibi")),
    ("gqa_gate", dict(num_attention_heads=4, num_key_value_heads=2, positional_encoding="rope", gated_attention=True)),
    ("gqa_softcap", dict(num_attention_heads=4, num_key_value_heads=2, positional_encoding="rope", attn_logit_softcap=30.0)),
    ("gqa_slidewin", dict(num_attention_heads=4, num_key_value_heads=2, positional_encoding="rope", sliding_window_size=4)),
])
@pytest.mark.parametrize("is_causal", [True, False])
def test_fast_vs_interpretable_attention_parity(label, kw, is_causal):
    torch.manual_seed(1)
    device, dtype = "cuda", torch.bfloat16
    ac = AttentionConfig(q_dim=64, **kw)
    with registry.scoped_constraints(["is_training"]):
        fast = registry.create("sequence_mixer", "attention", config=ac, hidden_size=64,
                               is_causal=is_causal, cache=CachedStuff(), device=device).to(device=device, dtype=dtype)
    with registry.scoped_constraints(["is_interpretable"]):
        interp = registry.create("sequence_mixer", "attention", config=ac, hidden_size=64,
                                 is_causal=is_causal, cache=CachedStuff(), device=device).to(device=device, dtype=dtype)
    interp.load_state_dict(fast.state_dict(), strict=False)
    for m in (fast, interp):
        for sub in m.modules():
            if getattr(sub, "alibi_slopes", None) is not None:
                sub.alibi_slopes = sub.alibi_slopes.to(torch.float32)

    x = torch.randn(2, 16, 64, device=device, dtype=dtype)
    pm = torch.zeros(2, 16, dtype=torch.bool, device=device)
    pm[0, 12:] = True
    pm[1, 10:] = True
    xp = PaddedTensor(tensor=x, padding_mask=pm)
    xu = xp.unpad()
    with torch.no_grad():
        dp = (fast(xp).tensor[~pm] - interp(xp).tensor[~pm]).abs().max().item()
        du = (fast(xu).tensor - interp(xu).tensor).abs().max().item()
    assert max(dp, du) < 0.03, f"{label} (causal={is_causal}): pad_diff={dp:.5f}, unpad_diff={du:.5f}"


@pytest.mark.parametrize("interleaved", [False, True])
def test_rope_flash_vs_torch_parity(interleaved):
    torch.manual_seed(2)
    device, dtype = "cuda", torch.bfloat16
    rope_flash = registry.create("positional_encoding", "rope", preferred="flash", interleaved=interleaved)
    rope_torch = registry.create("positional_encoding", "rope", preferred="torch", interleaved=interleaved)
    cache = CachedStuff()
    cos, sin = cache.get_rotary_cos_sin(32, 32, device=device, dtype=dtype)

    # Padded
    q = torch.randn(2, 12, 4, 32, device=device, dtype=dtype)
    k = torch.randn(2, 12, 2, 32, device=device, dtype=dtype)
    _, qf, kf = rope_flash(q=q, k=k, cos=cos, sin=sin, seqlen_offsets=3)
    _, qt, kt = rope_torch(q=q, k=k, cos=cos, sin=sin, seqlen_offsets=3)
    assert (qf - qt).abs().max().item() < 0.02
    assert (kf - kt).abs().max().item() < 0.02

    # Varlen
    cu = torch.tensor([0, 7, 16], dtype=torch.int32, device=device)
    qv = torch.randn(16, 4, 32, device=device, dtype=dtype)
    kv = torch.randn(16, 2, 32, device=device, dtype=dtype)
    _, qfv, kfv = rope_flash(q=qv, k=kv, cos=cos, sin=sin, cu_seqlens=cu, max_seq_len=9)
    _, qtv, ktv = rope_torch(q=qv, k=kv, cos=cos, sin=sin, cu_seqlens=cu, max_seq_len=9)
    assert (qfv - qtv).abs().max().item() < 0.02
    assert (kfv - ktv).abs().max().item() < 0.02


@pytest.mark.parametrize("category,variant,kwargs", [
    ("norm", "rmsnorm", {"normalized_shape": 64}),
    ("norm", "layernorm", {"normalized_shape": 64}),
    ("mlp", "swiglu", {"hidden_size": 64, "ffn_factor": 2.0}),
    ("mlp", "geglu", {"hidden_size": 64, "ffn_factor": 2.0}),
])
def test_registered_kernel_implementations_match_torch(category, variant, kwargs):
    torch.manual_seed(3)
    device, dtype = "cuda", torch.bfloat16
    ref = registry.create(category, variant, preferred="torch", **kwargs).to(device=device, dtype=dtype)
    x = NormalTensor(tensor=torch.randn(2, 10, 64, device=device, dtype=dtype))
    with torch.no_grad():
        ref_out = ref(x).tensor
    for impl_name in registry.registry[category].variants[variant].implementations:
        if impl_name == "torch":
            continue
        try:
            cand = registry.create(category, variant, preferred=impl_name, **kwargs).to(device=device, dtype=dtype)
        except Exception:
            continue  # optional library not installed in this venv
        cand.load_state_dict(ref.state_dict(), strict=False)
        with torch.no_grad():
            cand_out = cand(x).tensor
        diff = (cand_out - ref_out).abs().max().item()
        assert diff < 0.03, f"{category}.{variant}.{impl_name} vs torch diff={diff}"


def test_paged_kv_cache_flash_kv_vs_sdpa_kv_parity():
    torch.manual_seed(4)
    device, dtype = "cuda", torch.bfloat16
    H, Hkv, D = 4, 2, 32
    kw = dict(nheads=H, num_key_value_heads=Hkv, head_dim=D, is_causal=True,
              sliding_window=None, positional_encoding=[], cache=CachedStuff(), device=device, layer_idx=0)
    k_flash = FlashAttentionKVCacheKernel(**kw)
    k_sdpa = PagedSDPAKernel(**kw)

    cache_f = PagedKVCache(num_layers=1, num_kv_heads=Hkv, head_dim=D, dtype=dtype, device=device, page_size=256, max_tokens=256)
    cache_s = PagedKVCache(num_layers=1, num_kv_heads=Hkv, head_dim=D, dtype=dtype, device=device, page_size=16, max_tokens=64)
    st_f, st_s = cache_f.new_state(1), cache_s.new_state(1)

    # Prefill 6 tokens + 3 incremental decode steps
    for q_len in (6, 1, 1, 1):
        q = torch.randn(1, q_len, H, D, device=device, dtype=dtype)
        k = torch.randn(1, q_len, Hkv, D, device=device, dtype=dtype)
        v = torch.randn(1, q_len, Hkv, D, device=device, dtype=dtype)
        st_f.prepare([q_len])
        st_s.prepare([q_len])
        with torch.no_grad():
            of = k_flash(q=q, k=k, v=v, query_input=NormalTensor(tensor=q, attributes={"kv_state": st_f}))
            os_ = k_sdpa(q=q, k=k, v=v, query_input=NormalTensor(tensor=q, attributes={"kv_state": st_s}))
        diff = (of - os_).abs().max().item()
        assert diff < 0.02, f"kv_cache parity failed at q_len={q_len}: max_diff={diff}"


def test_fla_gated_deltanet_bidirectional_gpu():
    pytest.importorskip("fla")
    from matformer.transformer_blocks.sequence_mixer.fla_layers import GatedDeltaNetConfig

    device, dtype = "cuda", torch.bfloat16
    for is_causal in (True, False):
        fc = GatedDeltaNetConfig(num_heads=4, head_dim=16)
        mixer = registry.create("sequence_mixer", "gated_deltanet", config=fc, hidden_size=64,
                                is_causal=is_causal, cache=CachedStuff(), device=device).to(device=device, dtype=dtype)
        x = torch.randn(2, 16, 64, device=device, dtype=dtype, requires_grad=True)
        pm = torch.zeros(2, 16, dtype=torch.bool, device=device)
        pm[0, 12:] = True
        y = mixer(PaddedTensor(tensor=x, padding_mask=pm).unpad())
        y.tensor.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
