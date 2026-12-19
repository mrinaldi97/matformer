"""
File: matformer/transformer_blocks/transformer.py
"""
from typing import Optional
import torch.nn as nn

from matformer.matformer_module import MatformerModule
from matformer.dataclasses.model_dataclasses import ModelConfig, LayerConfig
from matformer.plugins.socket_mixin import transfer_module_weights
from matformer.utils.matformer_cache import ensure_cache
from matformer.matformer_registry import registry

def repeat(layers, times):
    return list(layers) * times

def cut(ids, start=None, stop=None):
    """start: enter at the first visit of that layer. stop: exit after its last visit."""
    if start is not None:
        ids = ids[ids.index(start):]
    if stop is not None:
        ids = ids[:len(ids) - ids[::-1].index(stop)]
    return ids


def _norm_kwargs(config):
    kw = {
        "normalized_shape": config.hidden_size,
        "eps": config.rms_norm_eps,
        "elementwise_affine": getattr(config, "norm_affine", True),
    }
    if not getattr(config, "norm_bias", True):
        kw["bias"] = False  # RMSNorm kernels reject a bias kwarg

    return kw


class TransformerBlock(MatformerModule):
    """Transformer block with configurable pre/post norms, residual stream, and hot-swappable sockets.
    Each layer resolves its own LayerConfig from ModelConfig (or takes a LayerConfig directly).
    """

    # Stable parameter names (independent of internal implementation changes)
    attn_norm: "param_name:attn_norm"
    mlp_norm: "param_name:mlp_norm"
    self_attn: "param_name:attn"
    mlp: "param_name:mlp"
    NORM_SLOTS = ("pre_attn", "post_attn", "post_add_attn", "pre_mlp", "post_mlp", "post_add_mlp")

    def __init__(self, config, layer_idx=None, cache=None, layer_config=None):
        super().__init__()
        self.cache = ensure_cache(cache)
        if layer_config is None:
            layer_config = (
                config.get_layer_config(layer_idx) if layer_idx is not None else config.default_layer
            ) if isinstance(config, ModelConfig) else config

        self.config = config
        self.layer_idx = layer_idx
        self.layer_config = layer_config
        self.init_sockets(stream_type=layer_config.stream_type)

        # Normalization slots (empty sockets act as identity while reserving attr for hot-swapping)
        self.norm_style = registry.create("norm_style", layer_config.normalization_position)
        for slot in self.NORM_SLOTS:
            attr = self.norm_style.attr(slot) or f"{slot}_norm"
            norm = self.build_component(slot) if self.norm_style(slot) else None
            self.register_socket(slot, norm, attr=attr)

        # sequence mixer and MLP
        constraints = ["is_interpretable"] if layer_config.interpretability_friendly else []
        with registry.scoped_constraints(constraints):
            self.register_socket("self_attn", self.build_component("self_attn"), attr="self_attn") #Still called self_attn but can be any sequence_mixer
            self.register_socket("mlp", self.build_component("mlp"), attr="mlp")

        self.add_socket("layer_output")

    def forward(self, x, block_mask=None, sliding=False, is_causal=None, interpretability=False):
        """Apply attention and MLP residual branches; empty norm slots are identity ops."""
        self.stream.init(x)
        if self.sockets["self_attn"].components:
            with self.stream.branch() as s:
                s.apply("pre_attn")
                s.apply("self_attn", original_x=None, is_causal=is_causal, interpretability=interpretability)
                s.apply("post_attn")
        self.stream.apply("post_add_attn")

        if self.sockets["mlp"].components:
            with self.stream.branch() as s:
                s.apply("pre_mlp")
                s.apply("mlp")
                s.apply("post_mlp")
        self.stream.apply("post_add_mlp")
        self.stream.apply("layer_output")
        return self.stream.exit()

    def build_component(self, slot, variant=None, preferred=None, constraints=None, **overrides):
        """Instantiate the registered module for each slot (attn/norm/mlp) or None if disabled."""
        lc, cfg = self.layer_config, self.config
        if slot in self.NORM_SLOTS:
            v = lc.normalization if variant is None else variant
            if v in (None, "nope"):
                return None
            category, kw = "norm", _norm_kwargs(cfg)
        elif slot == "self_attn":
            v = lc.sequence_mixer if variant is None else variant
            if v in (None, "nope"):
                return None
            category, kw = "sequence_mixer", {
                "config": lc.sequence_mixer_config, "hidden_size": cfg.hidden_size,
                "layer_idx": self.layer_idx, "cache": self.cache, "is_causal": cfg.is_causal,
                "is_hybrid": cfg.training_objective == "hybrid", "device": self.device,
            }
        elif slot == "mlp":
            v = lc.ffn_activation if variant is None else variant
            if v in (None, "nope"):
                return None
            category, kw = "mlp", {
                "hidden_size": cfg.hidden_size, "ffn_factor": cfg.ffn_factor, "bias": lc.mlp_bias,
            }
        else:
            raise KeyError(f"Unknown TransformerBlock slot '{slot}'")

        return registry.create(category, v, preferred=preferred, constraints=constraints, **{**kw, **overrides})

    def replace_component(self, slot, component=None, *, variant=None, preferred=None,
                          constraints=None, weights="transfer", **overrides):
        """Replace the slot with a module (either given or supplied by registry) or disable it"""
        has_build_args = any(x is not None for x in (variant, preferred, constraints)) or bool(overrides)
        if isinstance(component, nn.Module):
            new_comp = component
        elif component in (None, "nope") and not has_build_args:
            new_comp = None
        else:
            v = component if isinstance(component, str) and variant is None else variant
            new_comp = self.build_component(slot, variant=v, preferred=preferred, constraints=constraints, **overrides)
        return self.replace_socket(slot, new_comp, weights=weights)


class NakedTransformer(MatformerModule):
    """
    This transformer module misses the embedding as well as the "unembedding" layer.
    The reason is that is a Transformer meant to run only on "patches".
    It applies n transformer blocks as defined in the ModelConfig
    """ 
    # Stable parameter names
    norm: "param_name:norm"
    layers: "param_name:layers"

    def __init__(self, config: ModelConfig, cache=None, **kwargs):
        super().__init__()
        self.config = config
        self.cache = ensure_cache(cache)
        self.init_sockets(stream_type=config.stream_type)

        n = config.num_hidden_layers
        self.schedule = config.layer_schedule or list(range(n))  # Supports looped transformers
        self.layers = nn.ModuleList([
            TransformerBlock(config=config, layer_idx=i, cache=self.cache) for i in range(n)
        ])
        for i, layer in enumerate(self.layers):
            self.register_socket(f"layer_{i}", layer)

        norm_type = config.default_layer["normalization"]
        final_norm = (
            registry.create("norm", norm_type, **_norm_kwargs(config))
            if getattr(config, "final_norm", True) and norm_type not in (None, "nope")
            else None
        )
        self.register_socket("final_norm", final_norm, attr="norm")
        self.add_socket("before_unembed")

    def forward(self, x, start=None, stop=None, skip_final_norm=False, **kwargs):
        self.stream.init(x)
        for i in cut(self.schedule, start, stop):
            self.stream.apply(f"layer_{i}", **kwargs)
        if not skip_final_norm:
            self.stream.apply("final_norm")
            self.stream.apply("before_unembed")
        return self.stream.exit()

    def replace_layer(self, layer_idx: int, layer_config=None, module: Optional[nn.Module] = None,
                      weights: str = "transfer"):
        """Replace transformer block `layer_idx` with a new TransformerBlock or custom nn.Module."""
        n = len(self.layers)
        idx = layer_idx + n if layer_idx < 0 else layer_idx
        if not (0 <= idx < n):
            raise IndexError(f"Layer index {layer_idx} out of range for {n} layers")

        old_layer = self.layers[idx]
        if module is not None:
            new_layer = module
        else:
            if isinstance(layer_config, dict):
                from matformer.dataclasses.matformer_config import deep_merge
                base = self.config.get_layer_config(idx).asdict()
                layer_config = LayerConfig.from_dict(deep_merge(base, layer_config))
            new_layer = TransformerBlock(config=self.config, layer_idx=idx, cache=self.cache, layer_config=layer_config)

        report = transfer_module_weights(old_layer, new_layer, mode=weights, fallback_owner=self)
        self.layers[idx] = new_layer
        sock = self.sockets[f"layer_{idx}"]
        pos = next((i for i, c in enumerate(sock.components) if c is old_layer), 0)
        sock.components[pos] = new_layer
        self.invalidate_mappings()
        return report
