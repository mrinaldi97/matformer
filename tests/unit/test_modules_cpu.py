"""CPU unit tests for attention/interpretable parity, sockets, cache mixins, FLA, heads, and PagedKVCache."""
import pytest
import torch

from matformer.dataclasses.tensors_dataclasses import NormalTensor, PaddedTensor
from matformer.matformer_registry import registry
from matformer.transformer_blocks.head_helpers import AddPositions, AddTokenType, LMHeadTransform, ScaleEmbeddings
from matformer.transformer_blocks.sequence_mixer.attention import AttentionConfig, MultiHeadAttention
from matformer.transformer_blocks.sequence_mixer.interpretable_attention import InterpretableMultiHeadAttention
from matformer.generation.kv_cache import PagedKVCache
from matformer.utils.matformer_cache import AlibiCacheMixin, CachedStuff, KVCacheMixin, RopeCacheMixin


def _make_attention_pair(cfg: AttentionConfig, is_causal: bool = True):
    fast = registry.create("sequence_mixer", "attention", config=cfg, is_causal=is_causal, device="cpu", cache=CachedStuff())
    mi = registry.create(
        "sequence_mixer", "attention", constraints=["is_interpretable"],
        config=cfg, is_causal=is_causal, device="cpu", cache=CachedStuff(),
    )
    assert isinstance(fast, MultiHeadAttention) and not isinstance(fast, InterpretableMultiHeadAttention)
    assert isinstance(mi, InterpretableMultiHeadAttention)
    missing, unexpected = mi.load_stable_state_dict(fast.stable_state_dict())
    assert not missing and not unexpected
    return fast, mi


@pytest.mark.parametrize("pos_enc", ["alibi", "rope", "nope"])
@pytest.mark.parametrize("is_causal", [True, False])
@pytest.mark.parametrize("gqa", [False, True])
def test_attention_parity_normal_padded_and_unpadded(pos_enc, is_causal, gqa):
    torch.manual_seed(0)
    cfg = AttentionConfig(
        q_dim=32, num_attention_heads=4,
        num_key_value_heads=2 if gqa else 4,
        head_dim=8,
        positional_encoding=pos_enc,
        qkv_bias=True,
        attn_output_bias=True,
        q_norm=gqa,
        k_norm=gqa,
        gated_attention=gqa,
        attn_logit_softcap=25.0 if pos_enc == "nope" else None,
        sliding_window_size=3 if (pos_enc == "nope" and is_causal) else None,
        partial_rotary_factor=0.5 if (pos_enc == "rope" and gqa) else 1.0,
    )
    fast, mi = _make_attention_pair(cfg, is_causal=is_causal)

    nt = NormalTensor(tensor=torch.randn(2, 5, 32))
    assert torch.allclose(fast(nt).tensor, mi(nt).tensor, atol=1e-5, rtol=1e-4)

    x = torch.randn(2, 5, 32)
    mask = torch.tensor([[False, False, False, True, True], [False, False, False, False, True]])
    pt = PaddedTensor(tensor=x, padding_mask=mask)
    ut = pt.unpad()

    out_fast_u, out_mi_u = fast(ut), mi(ut)
    assert out_mi_u.isUnpadded
    assert torch.allclose(out_fast_u.tensor, out_mi_u.tensor, atol=1e-5, rtol=1e-4)
    assert torch.allclose(fast(pt).tensor[~mask], mi(pt).tensor[~mask], atol=1e-5, rtol=1e-4)


def test_attention_sockets_and_training_constraint():
    cfg = AttentionConfig(q_dim=16, num_attention_heads=2, head_dim=8, positional_encoding="rope")
    fast, mi = _make_attention_pair(cfg)

    fast_seen, mi_seen = {}, {}
    for name in ("z", "gate", "attn_out"):
        fast.sockets[name].add(lambda x, n=name: (fast_seen.__setitem__(n, x.tensor.shape), x)[1])
    for name in ("q", "k", "v", "attn_scores", "attn_pattern", "z", "gate", "attn_out"):
        mi.sockets[name].add(lambda x, n=name: (mi_seen.__setitem__(n, x.tensor.shape), x)[1])

    nt = NormalTensor(tensor=torch.randn(2, 4, 16))
    fast(nt)
    mi(nt)
    assert set(fast_seen) == {"z", "gate", "attn_out"}
    assert set(mi_seen) == {"q", "k", "v", "attn_scores", "attn_pattern", "z", "gate", "attn_out"}
    assert mi_seen["attn_pattern"] == (2, 2, 4, 4)

    mi_train = registry.create(
        "sequence_mixer", "attention",
        constraints=["is_training", "is_interpretable"],
        config=cfg, device="cpu", cache=CachedStuff(),
    )
    assert isinstance(mi_train, InterpretableMultiHeadAttention)


def test_cache_mixins_fla_lazy_import_and_head_helpers():
    cache = CachedStuff()
    assert isinstance(cache, AlibiCacheMixin) and isinstance(cache, RopeCacheMixin) and isinstance(cache, KVCacheMixin)
    assert not hasattr(cache, "get_flex_blockmask")
    assert cache.get_alibi_bias(4, 4, 4, torch.device("cpu"), torch.float32).shape == (1, 4, 4, 4)
    for stype in ("default", "linear", "yarn", "llama3"):
        cos, sin = cache.get_rotary_cos_sin(
            8, 16, torch.device("cpu"), torch.float32,
            scaling_type=stype, scaling_factor=2.0, original_max_position_embeddings=16,
        )
        assert cos.shape == (8, 16) and sin.shape == (8, 16)
    cache.clear_cache()
    assert all(v == 0 for v in cache.get_cache_size().values())

    import matformer.transformer_blocks.sequence_mixer.fla_layers as fl
    assert not hasattr(fl, "DilatedConvStack") and not hasattr(fl, "RegistryReverseBranch")
    assert registry.registry["sequence_mixer"].default_variant == "attention"

    emb = registry.create("embedding", "embedding", num_embeddings=16, embedding_dim=8)
    ids = NormalTensor(tensor=torch.randint(0, 16, (2, 4)))
    out = LMHeadTransform(8, eps=1e-5)(AddTokenType(emb)(AddPositions(emb)(ScaleEmbeddings(emb, 2.0)(ids))))
    assert out.tensor.shape == (2, 4, 8)


def test_paged_kv_cache_cpu_bookkeeping_and_bounds():
    cache = PagedKVCache(num_layers=2, num_kv_heads=2, head_dim=4, dtype=torch.float32,
                         device="cpu", page_size=4, max_tokens=16)
    state = cache.new_state(2)
    assert state.phase == "prefill" and state.backend_state == {}
    state.prepare([5, 3])
    assert state.lengths == [5, 3] and state.phase == "prefill"
    assert [len(pages) for pages in state.page_ids] == [2, 1]
    assert state.positions.tolist() == [0, 1, 2, 3, 4, 0, 1, 2]
    assert state.kv_last_page_len.tolist() == [1, 3]
    assert state.kv_indptr.tolist() == [0, 2, 3] and state.qo_indptr.tolist() == [0, 5, 8]

    k = torch.randn(8, 2, 4)
    v = torch.randn(8, 2, 4)
    keys, _ = state.write(0, k, v)
    assert keys.shape == (4, 4, 2, 4) and cache.layer(0) is cache.layer(0)
    gathered = state.gather(keys)
    assert gathered.shape == (2, 5, 2, 4)

    state.prepare([1, 1], phase="decode")
    assert state.lengths == [6, 4] and state.positions.tolist() == [5, 3]
    state.release()
    assert state.total_tokens == 0 and len(cache._free) == cache.max_pages

    with pytest.raises(RuntimeError, match="out of pages"):
        cache.new_state(1).prepare([17])
