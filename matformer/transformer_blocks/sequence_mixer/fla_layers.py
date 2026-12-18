# matformer/transformer_blocks/sequence_mixer/fla_layers.py
from copy import deepcopy
from dataclasses import dataclass, fields, replace
import functools
import importlib
import inspect
from typing import List, Literal, Optional, Union

import torch
from torch import nn

from matformer.dataclasses.matformer_config import MatformerConfig
from matformer.matformer_module import MatformerModule
from matformer.matformer_registry import registry


@dataclass
class BidirectionalConfig:
    """Anticausal (future-context) branch knobs for non-causal FLA layers."""
    allow_bidirectionalize: bool = True
    bidirectional_merge_type: Literal["sum", "gated_sum", "concat_proj", "gated_concat_proj"] = "concat_proj"
    bidirectional_head_dim: int = 64
    bidirectional_num_heads: int = 6
    bidirectional_expand: Optional[int] = None
    bidirectional_state_size: Optional[int] = None
    bidirectional_is_mimo: Optional[bool] = None


@dataclass
class FLAConfig(MatformerConfig, BidirectionalConfig):
    positional_encoding: Optional[
        Union[
            List[Literal["alibi", "rope", "sinusoidal", "nope", "learnable"]],
            Literal["alibi", "rope", "sinusoidal", "nope", "learnable"],
        ]
    ] = "alibi"
    is_causal: bool = True


@registry.register_dataclass("sequence_mixer", "gated_deltanet")
@dataclass
class GatedDeltaNetConfig(FLAConfig):
    expand_v: float = 2.0
    head_dim: int = 256
    num_heads: int = 6
    num_v_heads: Optional[int] = None
    mode: Literal["chunk", "fused_recurrent"] = "chunk"
    use_gate: bool = True
    use_short_conv: bool = True
    allow_neg_eigval: bool = False
    conv_size: int = 4
    conv_bias: bool = False
    norm_eps: float = 1e-5


@registry.register_dataclass("sequence_mixer", "kda")
@dataclass
class KDAConfig(FLAConfig):
    expand_v: float = 1.0
    head_dim: int = 128
    num_heads: int = 16
    num_v_heads: Optional[int] = None
    mode: Literal["chunk", "fused_recurrent"] = "chunk"
    use_short_conv: bool = True
    allow_neg_eigval: bool = False
    safe_gate: bool = False
    lower_bound: Optional[float] = None
    conv_size: int = 4
    conv_bias: bool = False


class ReverseBranch(nn.Module):
    """Anticausal branch: reverse each packed segment, run causal FLA mixer, reverse back."""

    def __init__(self, fla_cls, **kwargs):
        super().__init__()
        self.mixer = fla_cls(**kwargs)

    def run(self, x, run_fn):
        packed = x if getattr(x, 'isUnpadded', False) else x.unpad()
        out = run_fn(self.mixer, packed.reverse(), False).reverse()
        return out if getattr(x, 'isUnpadded', False) else out.pad()


class FLASequenceMixer(MatformerModule):
    inner: "transparent"
    fla_path: tuple[str, str] = ("", "")

    @classmethod
    def _resolve_fla_cls(cls):
        mod, attr = cls.fla_path
        return getattr(importlib.import_module(mod), attr)

    @staticmethod
    @functools.lru_cache(maxsize=None)
    def _accepted_params(fla_cls):
        params = inspect.signature(fla_cls.__init__).parameters
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return None
        return frozenset(params)

    @classmethod
    def _layer_kwargs(cls, fla_cls, config, **runtime):
        kwargs = {**{k: v for k, v in config.asdict().items() if k != "name"}, **runtime}
        accepted = cls._accepted_params(fla_cls)
        return {k: v for k, v in kwargs.items() if accepted is None or k in accepted}

    @staticmethod
    def _override(config, name, value):
        if any(f.name == name for f in fields(config)):
            setattr(config, name, value)

    def _build_backward_branch(self, fla_cls, config, hidden_size, layer_idx):
        bwd_config = deepcopy(config)
        self._override(bwd_config, "head_dim", config.bidirectional_head_dim)
        self._override(bwd_config, "num_heads", config.bidirectional_num_heads)
        for field_name, value in (
            ("expand", config.bidirectional_expand),
            ("state_size", config.bidirectional_state_size),
            ("is_mimo", config.bidirectional_is_mimo),
        ):
            if value is not None:
                self._override(bwd_config, field_name, value)
        return ReverseBranch(fla_cls, **self._layer_kwargs(
            fla_cls, bwd_config, hidden_size=hidden_size, layer_idx=layer_idx))

    def __init__(self, config, hidden_size, device=None, layer_idx=None, cache=None,
                 is_causal=False, is_hybrid=False):
        super().__init__()
        self._diagnostics = False
        self._last_logs = {}
        fla_cls = self._resolve_fla_cls()
        self.inner = fla_cls(**self._layer_kwargs(fla_cls, config, hidden_size=hidden_size, layer_idx=layer_idx))
        self.layer_idx = layer_idx
        self.config = config
        self.merge = config.bidirectional_merge_type
        self.bidirectional = config.allow_bidirectionalize and ((not is_causal) or is_hybrid)

        if self.bidirectional:
            self.bwd = self._build_backward_branch(fla_cls, config, hidden_size, layer_idx)
            if self.merge in ("concat_proj", "gated_concat_proj"):
                self.merge_proj = registry.create(
                    "linear", "linear", in_features=2 * hidden_size, out_features=hidden_size, bias=False)
            if self.merge in ("gated_sum", "gated_concat_proj"):
                self.gate_proj = registry.create(
                    "linear", "linear", in_features=hidden_size, out_features=hidden_size, bias=True)

    def _run(self, mixer, x, use_cache):
        if getattr(x, 'isUnpadded', False):
            hidden, cu_seqlens, attn_mask = x.tensor.unsqueeze(0), x.cu_seqlens_device(), None
        elif getattr(x, 'isPadded', False) and x.padding_mask is not None:
            hidden, cu_seqlens, attn_mask = x.tensor, None, ~x.padding_mask
        else:
            hidden, cu_seqlens, attn_mask = x.tensor if hasattr(x, 'tensor') else x, None, None

        kv_state = (getattr(x, 'attributes', None) or {}).get('kv_state') if use_cache else None
        fla_cache = None
        if kv_state is not None:
            fla_cache = kv_state.backend_state.get('fla_cache')
            if fla_cache is None:
                from fla.models.utils import Cache as FLACache
                fla_cache = kv_state.backend_state['fla_cache'] = FLACache()
        out = mixer(hidden, attention_mask=attn_mask, cu_seqlens=cu_seqlens,
                    past_key_values=fla_cache, use_cache=(fla_cache is not None))[0]

        if self._diagnostics:
            with torch.no_grad():
                source, produced = hidden.detach().float(), out.detach().float()
                self._last_logs.update({
                    "input_norm_mean": source.norm(dim=-1).mean().item(),
                    "input_abs_max": source.abs().max().item(),
                    "output_norm_mean": produced.norm(dim=-1).mean().item(),
                    "output_abs_max": produced.abs().max().item(),
                    "output_nonfinite": int((~torch.isfinite(produced)).sum()),
                })
        if getattr(x, 'isUnpadded', False):
            out = out.squeeze(0)
        return replace(x, tensor=out) if hasattr(x, 'tensor') else out

    def _log(self):
        described = {"mixer": type(self.inner).__name__, "bidirectional": self.bidirectional}
        for name in ("mode", "num_heads", "head_dim", "state_size", "use_gate",
                     "use_short_conv", "expand", "expand_v", "is_mimo"):
            value = getattr(self.config, name, None)
            if value is not None:
                described[name] = value
        described.update(self._last_logs)
        return described

    def _merge(self, fwd_out, bwd_out):
        if self.merge == "sum":
            return replace(fwd_out, tensor=fwd_out.tensor + bwd_out.tensor)
        if self.merge == "concat_proj":
            return self.merge_proj(replace(fwd_out, tensor=torch.cat([fwd_out.tensor, bwd_out.tensor], dim=-1)))
        if self.merge == "gated_sum":
            gate = torch.sigmoid(self.gate_proj(fwd_out).tensor)
            return replace(fwd_out, tensor=gate * fwd_out.tensor + (1 - gate) * bwd_out.tensor)
        if self.merge == "gated_concat_proj":
            gate = torch.sigmoid(self.gate_proj(fwd_out).tensor)
            cat = torch.cat([gate * fwd_out.tensor, (1 - gate) * bwd_out.tensor], dim=-1)
            return self.merge_proj(replace(fwd_out, tensor=cat))
        raise ValueError(f"Unknown bidirectional_merge_type {self.merge}")

    def forward(self, x, original_x=None, is_causal=None, interpretability=False,
                document_mask=None, use_cache=True, **kwargs):
        fwd_out = self._run(self.inner, x, bool(use_cache and not self.bidirectional))
        if not self.bidirectional:
            return fwd_out
        return self._merge(fwd_out, self.bwd.run(x, self._run))


@registry.register("sequence_mixer", "gated_deltanet", "fla", requires=["fla"], priority=10)
class GatedDeltaNetMixer(FLASequenceMixer):
    fla_path = ("fla.layers.gated_deltanet", "GatedDeltaNet")


@registry.register("sequence_mixer", "kda", "fla", requires=["fla"], priority=10)
class KDAMixer(FLASequenceMixer):
    fla_path = ("fla.layers.kda", "KimiDeltaAttention")


@registry.register_dataclass("sequence_mixer", "gated_deltanet2")
@dataclass
class GatedDeltaNet2Config(FLAConfig):
    expand_v: float = 1.0
    head_dim: int = 128
    num_heads: int = 16
    num_v_heads: Optional[int] = None
    mode: Literal["chunk", "fused_recurrent"] = "chunk"
    use_short_conv: bool = True
    allow_neg_eigval: bool = False
    conv_size: int = 4
    conv_bias: bool = False


@registry.register("sequence_mixer", "gated_deltanet2", "fla", requires=["fla"], priority=10)
class GatedDeltaNet2Mixer(FLASequenceMixer):
    fla_path = ("fla.layers.gdn2", "GatedDeltaNet2")


@registry.register_dataclass("sequence_mixer", "mamba3")
@dataclass
class Mamba3Config(FLAConfig):
    state_size: int = 128
    expand: int = 2
    head_dim: int = 64
    n_groups: int = 1
    rope_fraction: Literal[0.5, 1.0] = 0.5
    dt_min: float = 0.001
    dt_max: float = 0.1
    dt_init_floor: float = 1e-4
    A_floor: float = 1e-4
    is_outproj_norm: bool = False
    is_mimo: bool = False
    mimo_rank: int = 4
    chunk_size: int = 64
    use_bias: bool = False
    norm_eps: float = 1e-5


@registry.register("sequence_mixer", "mamba3", "fla", requires=["fla"], priority=10)
class Mamba3Mixer(FLASequenceMixer):
    fla_path = ("fla.layers.mamba3", "Mamba3")


@registry.register_dataclass("sequence_mixer", "gla")
@dataclass
class GLAConfig(FLAConfig):
    mode: Literal["chunk", "fused_recurrent", "recurrent"] = "chunk"
    expand_k: float = 0.5
    expand_v: float = 1.0
    num_heads: int = 4
    num_kv_heads: Optional[int] = None
    feature_map: Optional[str] = None
    use_short_conv: bool = False
    conv_size: int = 4
    conv_bias: bool = False
    use_output_gate: bool = True
    gate_fn: Literal["swish", "relu", "sigmoid"] = "swish"
    elementwise_affine: Optional[bool] = True
    norm_eps: float = 1e-5
    gate_logit_normalizer: int = 16
    gate_low_rank_dim: int = 16
    clamp_min: Optional[float] = None
    fuse_norm: bool = True


@registry.register("sequence_mixer", "gla", "fla", requires=["fla"], priority=10)
class GLAMixer(FLASequenceMixer):
    fla_path = ("fla.layers.gla", "GatedLinearAttention")


@registry.register_dataclass("sequence_mixer", "rwkv7")
@dataclass
class RWKV7Config(FLAConfig):
    mode: Literal["chunk", "fused_recurrent", "recurrent"] = "chunk"
    head_dim: Optional[int] = 64
    num_heads: Optional[int] = None
    decay_low_rank_dim: Optional[int] = None
    gate_low_rank_dim: Optional[int] = None
    a_low_rank_dim: Optional[int] = None
    v_low_rank_dim: Optional[int] = None
    value_dim: Optional[int] = None
    num_hidden_layers: Optional[int] = 12
    elementwise_affine: Optional[bool] = True
    norm_eps: float = 1e-5
    fuse_norm: bool = False


@registry.register("sequence_mixer", "rwkv7", "fla", requires=["fla"], priority=10)
class RWKV7Mixer(FLASequenceMixer):
    fla_path = ("fla.layers.rwkv7", "RWKV7Attention")


@registry.register_dataclass("sequence_mixer", "delta_net")
@dataclass
class DeltaNetConfig(FLAConfig):
    mode: Literal["chunk", "fused_recurrent", "recurrent"] = "chunk"
    expand_k: float = 1.0
    expand_v: float = 1.0
    num_heads: int = 4
    use_beta: bool = True
    use_gate: bool = False
    use_short_conv: bool = True
    conv_size: int = 4
    conv_bias: bool = False
    allow_neg_eigval: bool = False
    qk_activation: Literal["silu", "relu"] = "silu"
    qk_norm: Literal["l2", "softmax", "none"] = "l2"
    norm_eps: float = 1e-5


@registry.register("sequence_mixer", "delta_net", "fla", requires=["fla"], priority=10)
class DeltaNetMixer(FLASequenceMixer):
    fla_path = ("fla.layers.delta_net", "DeltaNet")


@registry.register_dataclass("sequence_mixer", "hgrn2")
@dataclass
class HGRN2Config(FLAConfig):
    mode: Literal["chunk", "fused_recurrent", "recurrent"] = "chunk"
    num_heads: Optional[int] = None
    expand_ratio: Optional[int] = 128
    use_short_conv: bool = False
    conv_size: int = 4
    conv_bias: bool = False
    elementwise_affine: Optional[bool] = True
    norm_eps: float = 1e-5


@registry.register("sequence_mixer", "hgrn2", "fla", requires=["fla"], priority=10)
class HGRN2Mixer(FLASequenceMixer):
    fla_path = ("fla.layers.hgrn2", "HGRN2Attention")
