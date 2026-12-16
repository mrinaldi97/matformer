"""
File: matformer/transformer_blocks/transformer.py
"""
#Torch
import torch
import torch.nn as nn
import torch.nn.functional as F
#Matformer
from matformer.matformer_module import MatformerModule
from matformer.dataclasses.tensors_dataclasses import TensorDC, NormalTensor, PaddedTensor, UnpaddedTensor
from matformer.dataclasses.model_dataclasses import ModelConfig, LayerConfig, is_disabled_component
from matformer.plugins.socket_mixin import transfer_module_weights
from matformer.utils.matformer_cache import ensure_cache, CachedStuff
from matformer.matformer_registry import registry

#Other
from contextlib import nullcontext
from dataclasses import replace
from typing import Optional, List, Literal, Any
def repeat(layers, times):
    return list(layers) * times

def cut(ids, start=None, stop=None):
    """start: enter at the first visit of that layer. stop: exit after its last visit."""
    if start is not None:
        ids = ids[ids.index(start):]
    if stop is not None:
        ids = ids[:len(ids) - ids[::-1].index(stop)]
    return ids
class TransformerBlock(MatformerModule):
    """Transformer self-attention block with pre/post normalization and flexible hooks.
    
    Architecture:
        - Configurable normalization position (pre/post)
        - Self-attention layer
        - Feed-forward (MLP) layer
        - Residual connections
        - Optional hook system for custom interventions
    
    Configuration is layer-specific: each layer can have different settings
    as defined in ModelConfig, or use a direct LayerConfig.
    """
    
    # Stable parameter names (independent of internal implementation changes)
    attn_norm: "param_name:attn_norm"
    mlp_norm: "param_name:mlp_norm"
    self_attn: "param_name:attn"
    mlp: "param_name:mlp"
    NORM_SLOTS = ["pre_attn", "post_attn", "post_add_attn", "pre_mlp", "post_mlp", "post_add_mlp"]

    def __init__(self, config, layer_idx=None, cache=None, layer_config=None):
        #@ Todo: the separation in build_component, the with scope and so on made the code heavier to read. I will recheck my own previous version and find a middle ground. 
        """Initialize transformer block. 
        Args:
            config: ModelConfig or LayerConfig for this layer
            layer_idx: Layer index for layer-specific configs
            cache: Shared cache for registry and precomputed values
        """
        super().__init__()
        self.cache = ensure_cache(cache)
        
        if layer_config is None:
            if isinstance(config, ModelConfig):
                layer_config = (config.get_layer_config(layer_idx)
                              if layer_idx is not None
                              else config.default_layer)
            else:
                layer_config = config
        self.config = config
        self.layer_idx = layer_idx
        self.layer_config = layer_config
        self.init_sockets(stream_type=layer_config.stream_type)
        self.norm_style = registry.create("norm_style", layer_config.normalization_position)
        for slot in self.NORM_SLOTS:
            self.add_socket(slot)
            self.sockets[slot].attr = self.norm_style.attr(slot) or f"{slot}_norm"
            if self.norm_style(slot) and not is_disabled_component(layer_config.normalization):
                self.register_socket(slot, self.build_component(slot), attr=self.norm_style.attr(slot))

        scope = registry.scoped_constraints(['is_interpretable']) if layer_config.interpretability_friendly else nullcontext()
        with scope:
            for slot in ("self_attn", "mlp"):
                self.add_socket(slot)
                self.sockets[slot].attr = slot
                comp = self.build_component(slot)
                if comp is not None:
                    self.register_socket(slot, comp, attr=slot)
        self.add_socket("layer_output")

    def _norm_kwargs(self):
        kw = {"normalized_shape": self.config.hidden_size,
              "eps": self.config.rms_norm_eps,
              "elementwise_affine": getattr(self.config, "norm_affine", True)}
        if not getattr(self.config, "norm_bias", True):
            kw["bias"] = False
        return kw

    def build_component(self, slot, variant=None, preferred=None, constraints=None, **overrides):
        """Instantiate the registered module for `slot` ('self_attn', 'mlp', or a norm slot), or None if disabled."""
        lc = self.layer_config
        if slot in self.NORM_SLOTS:
            v = lc.normalization if variant is None else variant
            if is_disabled_component(v):
                return None
            return registry.create("norm", v, preferred=preferred, constraints=constraints, **{**self._norm_kwargs(), **overrides})
        if slot == "self_attn":
            v = lc.sequence_mixer if variant is None else variant
            if is_disabled_component(v):
                return None
            kw = dict(config=lc.sequence_mixer_config, hidden_size=self.config.hidden_size,
                      layer_idx=self.layer_idx, cache=self.cache, is_causal=self.config.is_causal,
                      is_hybrid=self.config.training_objective == "hybrid", device=self.device)
            kw.update(overrides)
            return registry.create("sequence_mixer", v, preferred=preferred, constraints=constraints, **kw)
        if slot == "mlp":
            v = lc.ffn_activation if variant is None else variant
            if is_disabled_component(v):
                return None
            kw = dict(hidden_size=self.config.hidden_size, ffn_factor=self.config.ffn_factor, bias=lc.mlp_bias)
            kw.update(overrides)
            return registry.create("mlp", v, preferred=preferred, constraints=constraints, **kw)
        raise KeyError(f"Unknown TransformerBlock slot '{slot}'")

    def replace_component(self, slot, component=None, *, variant=None, preferred=None,
                          constraints=None, weights="transfer", **overrides):
        """Replace `slot` with a module, 'nope'/None, or a freshly built registry variant/implementation."""
        if is_disabled_component(component) and variant is None and preferred is None and constraints is None and not overrides:
            new_comp = None
        elif isinstance(component, nn.Module):
            new_comp = component
        else:
            v = component if isinstance(component, str) and variant is None else variant
            new_comp = self.build_component(slot, variant=v, preferred=preferred, constraints=constraints, **overrides)
        return self.replace_socket(slot, new_comp, weights=weights)

    def forward(self, x, block_mask=None, sliding=False, is_causal=None, interpretability=False):
        """Forward pass through transformer block.     
        If self.norm_position == pre:
            pre_attn => norm => attn => residual => pre_mlp => norm => mlp => residual => output
        else (self.norm_position == post):
            pre_attn => attn => norm => residual => pre_mlp => mlp => norm => residual => output
        # WERSA attention requires original input

        """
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
        
        # bias only when explicitly disabled: RMSNorm kernels take no bias argument
        norm_kwargs = {
            "normalized_shape": config.hidden_size,
            "eps": config.rms_norm_eps,
            "elementwise_affine": getattr(config, "norm_affine", True)
        }
        if not getattr(config, "norm_bias", True):
            norm_kwargs["bias"] = False
        n = config.num_hidden_layers
        self.schedule = config.layer_schedule or list(range(n)) #Can be used for looped transformers
        self.layers = nn.ModuleList([
            TransformerBlock(config=config, layer_idx=i, cache=self.cache) for i in range(n)])
        for i, layer in enumerate(self.layers):
            self.register_socket(f"layer_{i}", layer)           
        if getattr(config, "final_norm", True) and not is_disabled_component(config.default_layer["normalization"]):
            self.register_socket("final_norm",
                registry.create("norm", config.default_layer["normalization"], **norm_kwargs),
                attr="norm")
        else:
            self.add_socket("final_norm")
            self.sockets["final_norm"].attr = "norm"

        self.add_socket("before_unembed")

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
                base = self.config.get_layer_config(idx).asdict()
                from matformer.dataclasses.matformer_config import deep_merge
                layer_config = LayerConfig.from_dict(deep_merge(base, layer_config))
            new_layer = TransformerBlock(config=self.config, layer_idx=idx, cache=self.cache, layer_config=layer_config)
        report = transfer_module_weights(old_layer, new_layer, mode=weights, fallback_owner=self)
        self.layers[idx] = new_layer
        sock = self.sockets[f"layer_{idx}"]
        pos = next((i for i, c in enumerate(sock.components) if c is old_layer), 0)
        sock.components[pos] = new_layer
        self.invalidate_mappings()
        return report

    def forward(self, x, start=None, stop=None, skip_final_norm=False, **kwargs):
        self.stream.init(x)
        for i in cut(self.schedule, start, stop):
            name = f"layer_{i}"
            self.stream.apply(name, **kwargs)
        if not skip_final_norm:
            self.stream.apply("final_norm")
            self.stream.apply("before_unembed")
        return self.stream.exit()

