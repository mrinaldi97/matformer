"""CPU unit tests for Maskerator across raw tensors, PaddedTensor, NormalTensor, and UnpaddedTensor."""
import pytest
import torch

from matformer.dataclasses.tensors_dataclasses import NormalTensor, PaddedTensor, UnpaddedTensor
from matformer.utils.masked_models import Maskerator


def _make_padded_ids(batch_size=16, seq_len=256, pad_token=0, mask_token=99, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(1, mask_token, (batch_size, seq_len), dtype=torch.long, generator=g)
    lens = torch.randint(10, seq_len + 1, (batch_size,), generator=g)
    pad_mask = torch.arange(seq_len) >= lens.unsqueeze(1)
    ids[pad_mask] = pad_token
    return ids, pad_mask


def test_bert_cloze_only_masking_and_padding_protection():
    ids, pad_mask = _make_padded_ids()
    non_pad = (~pad_mask).sum().item()
    m = Maskerator(mask_token=99, substitution_rate=0.15, pad_token_id=0, vocab_size=100, random_seed=42)
    out, cloze_mask, rate = m(ids)

    assert rate == 0.15
    assert out.shape == ids.shape and cloze_mask.shape == ids.shape and cloze_mask.dtype == torch.bool
    assert not cloze_mask[pad_mask].any()
    assert (out[pad_mask] == 0).all()
    assert (out[cloze_mask] == 99).all()
    assert abs(cloze_mask.sum().item() / non_pad - 0.15) < 0.04


def test_80_10_10_masking_proportions():
    ids, pad_mask = _make_padded_ids(batch_size=24, seq_len=256)
    m = Maskerator(
        mask_token=99, substitution_rate=0.5, pad_token_id=0, vocab_size=100,
        cloze_prob=0.8, random_prob=0.1, same_prob=0.1, random_seed=42,
    )
    out, cloze_mask, _ = m(ids)
    assert not cloze_mask[pad_mask].any()

    n = cloze_mask.sum().item()
    mask_pos = (out == 99) & cloze_mask
    same_pos = (out == ids) & cloze_mask
    rand_pos = cloze_mask & ~mask_pos & ~same_pos
    assert mask_pos.sum().item() + rand_pos.sum().item() + same_pos.sum().item() == n
    assert abs(mask_pos.sum().item() / n - 0.8) < 0.06
    assert abs(rand_pos.sum().item() / n - 0.1) < 0.06
    assert abs(same_pos.sum().item() / n - 0.1) < 0.06


def test_reproducibility_and_seed_isolation():
    ids = torch.randint(1, 100, (4, 32))
    m1 = Maskerator(mask_token=1, substitution_rate=0.2, pad_token_id=0, vocab_size=100, random_seed=123)
    m2 = Maskerator(mask_token=1, substitution_rate=0.2, pad_token_id=0, vocab_size=100, random_seed=123)
    m3 = Maskerator(mask_token=1, substitution_rate=0.2, pad_token_id=0, vocab_size=100, random_seed=999)

    for _ in range(4):
        o1, c1, r1 = m1(ids)
        o2, c2, r2 = m2(ids)
        assert torch.equal(o1, o2) and torch.equal(c1, c2) and r1 == r2
    o3, _, _ = m3(ids)
    assert not torch.equal(o1, o3)


def test_variable_rate_per_batch_per_document_and_external_schedule():
    ids = torch.randint(1, 100, (6, 40))

    m_var = Maskerator(
        mask_token=1, substitution_rate=(0.1, 0.3), pad_token_id=0,
        variable_masking_rate="per_batch", vocab_size=100, random_seed=7,
    )
    rates = [m_var(ids)[2] for _ in range(40)]
    assert all(0.1 <= r <= 0.3 for r in rates)
    assert max(rates) - min(rates) > 0.05

    m_doc = Maskerator(
        mask_token=1, substitution_rate=(0.1, 0.4), pad_token_id=0,
        variable_masking_rate="per_document", vocab_size=100, random_seed=7,
    )
    out, mask, _ = m_doc(ids)
    assert out.shape == ids.shape and mask.shape == ids.shape

    m_ext = Maskerator(mask_token=1, substitution_rate=None, pad_token_id=0, vocab_size=100, random_seed=7)
    with pytest.raises(ValueError):
        m_ext(ids)
    for target in (0.1, 0.4):
        _, mask_e, actual = m_ext(ids, substitution_rate=target)
        assert actual == target
        assert abs(mask_e.float().mean().item() - target) < 0.15


def test_1d_tensor_and_iterative_list_input():
    ids_1d = torch.randint(1, 99, (128,))
    ids_1d[-10:] = 0
    m = Maskerator(mask_token=99, substitution_rate=0.2, pad_token_id=0, vocab_size=100, random_seed=42)
    out, cloze_mask, rate = m(ids_1d)
    assert out.dim() == 1 and cloze_mask.dim() == 1 and rate == 0.2
    assert not cloze_mask[-10:].any()
    assert (out[cloze_mask] == 99).all()

    out_list, mask_list = m._iterative_masking_function([5, 6, 7, 8, 9])
    assert len(out_list) == 5 and len(mask_list) == 5


def test_maskerator_tensordc_normal_padded_and_unpadded():
    ids = torch.tensor([[10, 20, 30, 0, 0], [40, 50, 60, 70, 0]], dtype=torch.long)
    pad_mask = ids == 0
    m = Maskerator(mask_token=999, substitution_rate=0.4, pad_token_id=0, vocab_size=1000, random_seed=42)

    # NormalTensor
    nt_out, rate_n = m(NormalTensor(tensor=ids[:, :3]))
    assert isinstance(nt_out, NormalTensor) and rate_n == 0.4
    assert nt_out.following_attributes["cloze_mask"].shape == (2, 3)

    # PaddedTensor
    pt = PaddedTensor(tensor=ids, padding_mask=pad_mask)
    pt_out, rate_p = m(pt)
    assert isinstance(pt_out, PaddedTensor) and rate_p == 0.4
    assert pt_out.following_attributes["cloze_mask"].shape == ids.shape
    assert not pt_out.following_attributes["cloze_mask"][pad_mask].any()

    # UnpaddedTensor (including per_document variable rate)
    ut = pt.unpad()
    m_doc = Maskerator(
        mask_token=999, substitution_rate=(0.2, 0.5), pad_token_id=0,
        variable_masking_rate="per_document", vocab_size=1000, random_seed=42,
    )
    ut_out, _ = m_doc(ut)
    assert isinstance(ut_out, UnpaddedTensor)
    assert ut_out.tensor.shape == ut.tensor.shape
    assert ut_out.following_attributes["cloze_mask"].shape == ut.tensor.shape
    assert ut_out.cu_seqlens is ut.cu_seqlens
