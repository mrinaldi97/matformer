# matformer/transformer_blocks/sequence_mixer/interpretable_attention.py
from dataclasses import replace

import einops
import torch

from matformer.dataclasses.tensors_dataclasses import NormalTensor, TensorDC, UnpaddedTensor
from matformer.matformer_registry import registry
from matformer.transformer_blocks.sequence_mixer.attention import MultiHeadAttention


@registry.register(
    "sequence_mixer",
    "attention",
    "interpretability-friendly",
    priority=0,
    metadata={"is_interpretable": True},
)
class InterpretableMultiHeadAttention(MultiHeadAttention):
    """Explicit attention with MI weight views (W_*_MI / B_*_MI) and full intermediate sockets."""

    def _init_kernels(self, device):
        # Explicit einsum attention needs no fast attention or RoPE kernel.
        pass

    def _init_sockets(self):
        self.init_sockets()
        for name in ("q", "k", "v", "attn_scores", "attn_pattern", "z", "gate", "attn_out"):
            self.add_socket(name)

    def _tap(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        return self.sockets[name](NormalTensor(tensor=tensor)).tensor

    # --- Mechanistic interpretability weight views ---
    @property
    def W_Q_MI(self):
        if hasattr(self, 'packed_proj'):
            return self.packed_proj.inner.weight.view(3, self.config.num_attention_heads, self.head_dim, -1)[0].transpose(-1, -2)
        return self.q_proj.inner.weight.view(self.config.num_attention_heads, self.head_dim, -1).transpose(-1, -2)

    @property
    def W_K_MI(self):
        if hasattr(self, 'packed_proj'):
            return self.packed_proj.inner.weight.view(3, self.config.num_attention_heads, self.head_dim, -1)[1].transpose(-1, -2)
        return self.k_proj.inner.weight.view(self.config.num_key_value_heads, self.head_dim, -1).transpose(-1, -2)

    @property
    def W_V_MI(self):
        if hasattr(self, 'packed_proj'):
            return self.packed_proj.inner.weight.view(3, self.config.num_attention_heads, self.head_dim, -1)[2].transpose(-1, -2)
        return self.v_proj.inner.weight.view(self.config.num_key_value_heads, self.head_dim, -1).transpose(-1, -2)

    @property
    def W_O_MI(self):
        return self.out_proj.inner.weight.view(-1, self.config.num_attention_heads, self.head_dim).permute(1, 2, 0)

    @property
    def B_Q_MI(self):
        if not self.config.qkv_bias:
            return 0
        if hasattr(self, 'packed_proj'):
            return self.packed_proj.inner.bias.view(3, self.config.num_attention_heads, self.head_dim)[0]
        return self.q_proj.inner.bias.view(self.config.num_attention_heads, self.head_dim)

    @property
    def B_K_MI(self):
        if not self.config.qkv_bias:
            return 0
        if hasattr(self, 'packed_proj'):
            return self.packed_proj.inner.bias.view(3, self.config.num_attention_heads, self.head_dim)[1]
        return self.k_proj.inner.bias.view(self.config.num_key_value_heads, self.head_dim)

    @property
    def B_V_MI(self):
        if not self.config.qkv_bias:
            return 0
        if hasattr(self, 'packed_proj'):
            return self.packed_proj.inner.bias.view(3, self.config.num_attention_heads, self.head_dim)[2]
        return self.v_proj.inner.bias.view(self.config.num_key_value_heads, self.head_dim)

    @property
    def B_O_MI(self):
        if not self.config.attn_output_bias:
            return 0
        return self.out_proj.inner.bias

    def _apply_rope(self, x, cos, sin):
        rot_dim = cos.shape[-1]
        if self.config.rope_interleaved:
            half = rot_dim // 2
            cos = cos[..., :half].repeat_interleave(2, dim=-1)
            sin = sin[..., :half].repeat_interleave(2, dim=-1)
            rotate = lambda t: torch.stack([-t[..., 1::2], t[..., 0::2]], dim=-1).flatten(-2)
        else:
            rotate = lambda t: torch.cat([-t[..., t.shape[-1] // 2:], t[..., :t.shape[-1] // 2]], dim=-1)
        if rot_dim == x.shape[-1]:
            return x * cos + rotate(x) * sin
        x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
        return torch.cat([x_rot * cos + rotate(x_rot) * sin, x_pass], dim=-1)

    def forward(self, query_input, original_x=None, key_input=None, value_input=None,
                document_mask=None, is_causal=None, interpretability=True):
        if is_causal is None:
            is_causal = self.is_causal
        if key_input is None:
            key_input = query_input
        if value_input is None:
            value_input = query_input
        assert isinstance(query_input, TensorDC)

        was_unpadded = isinstance(query_input, UnpaddedTensor)
        q_pad, k_pad, v_pad = query_input.pad(), key_input.pad(), value_input.pad()
        q, k, v = q_pad.tensor, k_pad.tensor, v_pad.tensor
        padding_mask = getattr(k_pad, "padding_mask", None)

        # 1. Projections using MI weight views
        q = einops.einsum(q, self.W_Q_MI, "b s d, h d k -> b s h k") + self.B_Q_MI
        k = einops.einsum(k, self.W_K_MI, "b s d, h d k -> b s h k") + self.B_K_MI
        v = einops.einsum(v, self.W_V_MI, "b s d, h d k -> b s h k") + self.B_V_MI
        if self.config.qkv_clamp:
            c = self.config.qkv_clamp
            q, k, v = q.clamp(-c, c), k.clamp(-c, c), v.clamp(-c, c)
        q, k = self._qk_norm(q, k)
        q, k, v = self._tap("q", q), self._tap("k", k), self._tap("v", v)

        # 2. RoPE
        if 'rope' in self.config.positional_encoding:
            offset = int((getattr(query_input, 'attributes', None) or {}).get('seqlen_offsets', 0))
            rope_kwargs = dict(
                theta=self.config.rope_theta,
                partial_rotary_factor=self.config.partial_rotary_factor,
                scaling_type=self.config.rope_scaling_type,
                scaling_factor=self.config.rope_scaling_factor,
                original_max_position_embeddings=self.config.rope_scaling_original_max_position_embeddings,
                low_freq_factor=self.config.rope_scaling_low_freq_factor,
                high_freq_factor=self.config.rope_scaling_high_freq_factor,
                beta_fast=self.config.rope_scaling_beta_fast,
                beta_slow=self.config.rope_scaling_beta_slow,
                attention_factor=self.config.rope_scaling_attention_factor,
            )
            q_len, k_len = q.shape[1], k.shape[1]
            cos_q, sin_q = self.cache.get_rotary_cos_sin(q_len + offset, self.head_dim, q.device, q.dtype, **rope_kwargs)
            q = self._apply_rope(q, cos_q[offset:offset + q_len][None, :, None, :], sin_q[offset:offset + q_len][None, :, None, :])
            if key_input is query_input:
                k = self._apply_rope(k, cos_q[offset:offset + k_len][None, :, None, :], sin_q[offset:offset + k_len][None, :, None, :])
            else:
                cos_k, sin_k = self.cache.get_rotary_cos_sin(k_len, self.head_dim, k.device, k.dtype, **rope_kwargs)
                k = self._apply_rope(k, cos_k[None, :, None, :], sin_k[None, :, None, :])

        if self.n_groups > 1:
            k = k.repeat_interleave(self.n_groups, dim=2)
            v = v.repeat_interleave(self.n_groups, dim=2)

        # 3. Attention scores
        attn_scores = einops.einsum(q, k, "b q h d, b k h d -> b h q k") / (self.head_dim ** 0.5)
        if self.config.attn_logit_softcap:
            cap = self.config.attn_logit_softcap
            attn_scores = cap * torch.tanh(attn_scores / cap)
        if 'alibi' in self.config.positional_encoding:
            attn_scores = attn_scores + self.cache.get_alibi_bias(
                q.shape[1], k.shape[1], self.config.num_attention_heads, q.device, q.dtype
            )

        if padding_mask is not None or is_causal or self.config.sliding_window_size is not None or document_mask is not None:
            L, S = q.shape[1], k.shape[1]
            mask_bool = torch.ones(q.shape[0], L, S, dtype=torch.bool, device=q.device)
            if padding_mask is not None:
                mask_bool &= ~padding_mask.unsqueeze(1)
            if is_causal or self.config.sliding_window_size is not None:
                q_idx = torch.arange(L, device=q.device).view(L, 1)
                k_idx = torch.arange(S, device=q.device).view(1, S)
                if is_causal:
                    mask_bool &= (q_idx >= k_idx)
                if self.config.sliding_window_size is not None:
                    mask_bool &= (torch.abs(q_idx - k_idx) < self.config.sliding_window_size)
            if document_mask is not None:
                mask_bool &= (document_mask[:, :L, None] == document_mask[:, None, :S])
            attn_scores = attn_scores.masked_fill(~mask_bool.unsqueeze(1), float('-inf'))
        attn_scores = self._tap("attn_scores", attn_scores)

        # 4. Softmax (float32 for stability, NaN-safe on fully masked pad rows)
        attn_pattern = attn_scores.softmax(dim=-1, dtype=torch.float32).nan_to_num(0.0).to(q.dtype)
        attn_pattern = self._tap("attn_pattern", attn_pattern)

        # 5. Weighted sum of values + optional gate
        z = einops.einsum(v, attn_pattern, "b k h d, b h q k -> b q h d")
        z = self._tap("z", z)
        z = self._gate(z, q_pad.tensor)
        z = self._tap("gate", z)

        # 6. Output projection & TensorDC restoration
        attn_out = einops.einsum(z, self.W_O_MI, "b q h d, h d m -> b q m") + self.B_O_MI
        out = replace(q_pad, tensor=attn_out)
        if was_unpadded:
            out = out.unpad()
        return self.sockets["attn_out"](out)
