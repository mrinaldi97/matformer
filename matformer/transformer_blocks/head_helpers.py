# matformer/transformer_blocks/head_helpers.py
from dataclasses import replace
import torch
import torch.nn as nn
import torch.nn.functional as F

from matformer.dataclasses.tensors_dataclasses import UnpaddedTensor
from matformer.matformer_registry import registry


class AddPositions:
    def __init__(self, embed_positions, offset=0):
        self.embed, self.offset = embed_positions, offset

    def __call__(self, embeddings, **kw):
        if isinstance(embeddings, UnpaddedTensor):
            # packed layout (total_tokens, D): exact per-token positions from `indices`
            # (the original flat (b*s) position of each packed token) — modulo the row
            # length this is the token's original column, for ANY padding pattern.
            ids = (embeddings.indices % embeddings.original_seq_len + self.offset).long().to(embeddings.tensor.device)
        else:
            batch, seq = embeddings.tensor.shape[:2]
            ids = torch.arange(seq, dtype=torch.long, device=embeddings.tensor.device)
            ids = (ids + self.offset).unsqueeze(0).expand(batch, -1)  # RoBERTa-style offset: positions start at padding_idx+1
        pos = self.embed(replace(embeddings, tensor=ids))
        return replace(embeddings, tensor=embeddings.tensor + pos.tensor)


class AddTokenType:
    """Adds segment ("token type") embeddings — BERT-style sentence A/B distinction."""
    def __init__(self, embed_token_type):
        self.embed = embed_token_type

    def __call__(self, embeddings, token_type_ids=None, **kw):
        if token_type_ids is None:
            token_type_ids = embeddings.following_attributes.get("token_type_ids")
        if token_type_ids is None:
            shape = embeddings.tensor.shape[:1] if isinstance(embeddings, UnpaddedTensor) else embeddings.tensor.shape[:2]
            token_type_ids = torch.zeros(shape, dtype=torch.long, device=embeddings.tensor.device)
        elif isinstance(embeddings, UnpaddedTensor) and token_type_ids.dim() > 1:
            token_type_ids = token_type_ids.reshape(-1)[embeddings.indices].to(embeddings.tensor.device)
        types = self.embed(replace(embeddings, tensor=token_type_ids))
        return replace(embeddings, tensor=embeddings.tensor + types.tensor)


class ScaleEmbeddings:
    """Scales token embeddings by a constant (Gemma-style normalizer)."""
    def __init__(self, embed_tokens, scale):
        self.embed, self.scale = embed_tokens, scale

    def __call__(self, ids, **kw):
        out = self.embed(ids, **kw)
        return replace(out, tensor=out.tensor * self.scale)


class LMHeadTransform(nn.Module):
    """HF BERT-style MLM head transform: dense -> gelu -> LayerNorm."""
    dense: "param_name:dense"
    norm: "param_name:norm"

    def __init__(self, hidden_size, eps, bias=True, norm_bias=True):
        super().__init__()
        self.dense = registry.create("linear", "linear", in_features=hidden_size, out_features=hidden_size, bias=bias)
        self.norm = registry.create("norm", "layernorm", normalized_shape=hidden_size, eps=eps, elementwise_affine=True, bias=norm_bias)

    def forward(self, x):
        x = self.dense(x)
        x = x.apply(F.gelu)
        return self.norm(x)
