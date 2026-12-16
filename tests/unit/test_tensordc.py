"""CPU unit tests for TensorDC, NormalTensor, PaddedTensor, and UnpaddedTensor."""
import dataclasses
import pytest
import torch

from matformer.dataclasses.tensors_dataclasses import (
    NormalTensor, PaddedTensor, TensorDC, UnpaddedTensor, apply_kernel,
)


def make_batch(batch_lens, seq_len, trailing_shape=(), dtype=torch.float32):
    B = len(batch_lens)
    tensor = torch.zeros(B, seq_len, *trailing_shape, dtype=dtype)
    padding_mask = torch.ones(B, seq_len, dtype=torch.bool)
    for b, n in enumerate(batch_lens):
        for s in range(n):
            tensor[b, s, ...] = b * 10000 + s + 1
        padding_mask[b, :n] = False
    return tensor, padding_mask


def expected_real_values(batch_lens):
    return [b * 10000 + s + 1 for b, n in enumerate(batch_lens) for s in range(n)]


BATCH_CONFIGS = [
    pytest.param([3, 5, 1, 4], 5, id="mixed_lengths"),
    pytest.param([5, 5, 5], 5, id="no_padding"),
    pytest.param([0, 3, 0], 5, id="some_empty_sequences"),
    pytest.param([1], 1, id="single_sample_single_token"),
    pytest.param([7], 7, id="single_sample_full"),
]


@pytest.mark.parametrize("batch_lens,seq_len", BATCH_CONFIGS)
def test_unpad_and_pad_roundtrip(batch_lens, seq_len):
    tensor, padding_mask = make_batch(batch_lens, seq_len)
    pt = PaddedTensor(tensor=tensor, padding_mask=padding_mask)
    ut = pt.unpad()

    expected = torch.tensor(expected_real_values(batch_lens), dtype=tensor.dtype)
    assert torch.equal(ut.tensor, expected)
    expected_cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(batch_lens), 0)), dtype=torch.int32)
    assert torch.equal(ut.cu_seqlens, expected_cu)
    assert int(ut.max_seq_len) == max(batch_lens)
    assert ut.batch_size == len(batch_lens) and len(ut) == len(batch_lens)
    assert ut.original_seq_len == seq_len
    assert ut.num_tokens == sum(batch_lens) and pt.num_tokens == sum(batch_lens)
    assert torch.equal(tensor.reshape(-1)[ut.indices], ut.tensor)

    roundtrip = ut.pad()
    assert torch.equal(roundtrip.tensor, pt.tensor)
    assert torch.equal(roundtrip.padding_mask, pt.padding_mask)
    assert torch.all(roundtrip.tensor[roundtrip.padding_mask] == 0)


def test_pad_custom_pad_token_and_seq_len():
    batch_lens, seq_len = [2, 1], 4
    tensor, padding_mask = make_batch(batch_lens, seq_len)
    pt = PaddedTensor(tensor=tensor, padding_mask=padding_mask,
                      following_attributes={"cloze_mask": torch.ones_like(tensor)})
    ut = pt.unpad()

    repadded = ut.pad(pad_token=7)
    assert torch.all(repadded.tensor[repadded.padding_mask] == 7)
    assert torch.all(repadded.following_attributes["cloze_mask"][repadded.padding_mask] == 0)

    wider = ut.pad(seq_len=8)
    assert wider.tensor.shape == (2, 8)
    assert torch.equal(wider.tensor[~wider.padding_mask],
                       torch.tensor(expected_real_values(batch_lens), dtype=tensor.dtype))


def test_following_and_non_following_attributes():
    batch_lens, seq_len, D = [2, 3, 1], 4, 6
    tensor, padding_mask = make_batch(batch_lens, seq_len)
    cloze = tensor * -1
    aux = torch.zeros(len(batch_lens), seq_len, D)
    for b, n in enumerate(batch_lens):
        for s in range(n):
            aux[b, s, :] = b * 100 + s
    rec = torch.tensor([[1, 0], [0, 1]])
    meta = {"doc_ids": ["a", "b", "c"]}

    pt = PaddedTensor(
        tensor=tensor, padding_mask=padding_mask,
        following_attributes={"cloze_mask": cloze, "aux": aux},
        attributes={"recurrence_mask": rec, "metadata": meta},
    )
    ut = pt.unpad()
    assert torch.equal(ut.following_attributes["cloze_mask"],
                       torch.tensor(expected_real_values(batch_lens)) * -1)
    assert ut.following_attributes["aux"].shape == (sum(batch_lens), D)
    assert torch.equal(ut.attributes["recurrence_mask"], rec)
    assert ut.attributes["metadata"] is meta

    rt = ut.pad()
    assert torch.equal(rt.following_attributes["cloze_mask"], cloze)
    assert torch.equal(rt.following_attributes["aux"], aux)
    assert rt.attributes["metadata"] is meta


@pytest.mark.parametrize("batch_lens,seq_len", BATCH_CONFIGS)
def test_detach_and_pad_right(batch_lens, seq_len):
    tensor, padding_mask = make_batch(batch_lens, seq_len)
    pt = PaddedTensor(tensor=tensor, padding_mask=padding_mask)

    detached = pt.detach()
    assert len(detached) == len(batch_lens)
    for b, n in enumerate(batch_lens):
        expected = torch.tensor([b * 10000 + s + 1 for s in range(n)], dtype=tensor.dtype)
        assert torch.equal(detached[b], expected)

    right = pt.pad_right()
    for b, n in enumerate(batch_lens):
        expected = torch.tensor([b * 10000 + s + 1 for s in range(n)], dtype=tensor.dtype)
        assert torch.equal(right.tensor[b, seq_len - n:], expected)
        if n > 0:
            assert not right.padding_mask[b, seq_len - n:].any()
        if n < seq_len:
            assert right.padding_mask[b, :seq_len - n].all()
            assert (right.tensor[b, :seq_len - n] == 0).all()


def test_edge_cases_and_base_methods():
    tensor, padding_mask = make_batch([0], 5)
    ut_empty = PaddedTensor(tensor=tensor, padding_mask=padding_mask).unpad()
    assert ut_empty.tensor.shape[0] == 0
    rt = ut_empty.pad()
    assert rt.padding_mask.all() and (rt.tensor == 0).all()

    t2, m2 = make_batch([2, 3], 4)
    pt = PaddedTensor(tensor=t2, padding_mask=m2)
    ut = pt.unpad()
    assert pt.pad() is pt and ut.unpad() is ut

    nt = NormalTensor(tensor=torch.ones(3, 4))
    assert nt.pad() is nt and len(nt.detach()) == 1
    assert torch.equal((nt + torch.ones(3, 4)).tensor, torch.full((3, 4), 2.0))
    assert torch.equal((nt + NormalTensor(tensor=torch.ones(3, 4) * 5)).tensor, torch.full((3, 4), 6.0))
    assert torch.equal((pt * torch.ones_like(t2)).tensor, pt.tensor)
    assert torch.equal(pt.apply(torch.nn.Identity()).tensor, pt.tensor)
    assert torch.equal(apply_kernel(torch.nn.Identity(), nt).tensor, nt.tensor)

    base = TensorDC(tensor=torch.randn(2, 2))
    for fn in (base.unpad, base.pad, base.detach):
        with pytest.raises(NotImplementedError):
            fn()


def test_to_preserves_int_bool_attrs_and_instance_caches():
    x = torch.randn(2, 4, 8)
    mask = torch.tensor([[False, False, True, True], [False, False, False, True]])
    labels = torch.tensor([[1, 2, -100, -100], [3, 4, 5, -100]], dtype=torch.long)
    pt = PaddedTensor(tensor=x, padding_mask=mask, following_attributes={"labels": labels})
    pt.to(torch.float64)
    assert pt.tensor.dtype == torch.float64
    assert pt.padding_mask.dtype == torch.bool
    assert pt.following_attributes["labels"].dtype == torch.long
    assert pt.num_tokens == 5

    ut = pt.unpad()
    _ = ut.cu_seqlens_device()
    ut2 = dataclasses.replace(ut, tensor=ut.tensor * 2)
    assert ut2._cu_cache is ut._cu_cache
    assert ut2.reverse_index() is ut.reverse_index()
    assert torch.equal(ut.reverse().reverse().tensor, ut.tensor)


def test_meta_and_meta_tensor_helpers():
    meta = [{"harmful": 1, "tag": "a"}, {"harmful": 0, "tag": "b"}]
    t = NormalTensor(tensor=torch.randn(2, 3), attributes={"metadata": meta})
    assert t.meta("tag") == ["a", "b"]
    assert torch.equal(t.meta_tensor("harmful"), torch.tensor([1, 0]))
    with pytest.raises(KeyError):
        t.meta_tensor("missing")
