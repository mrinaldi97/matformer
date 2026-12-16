"""
File: matformer/transformer_blocks/heads.py
"""
#Torch
import torch
import torch.nn as nn
import torch.nn.functional as F
#Matformer
from matformer.matformer_module import MatformerModule
from matformer.dataclasses.tensors_dataclasses import TensorDC, NormalTensor, PaddedTensor, UnpaddedTensor
from matformer.dataclasses.model_dataclasses import ModelConfig  
from matformer.utils.matformer_cache import ensure_cache, CachedStuff
from matformer.matformer_registry import registry
from matformer.transformer_blocks import NakedTransformer
from matformer.transformer_blocks.head_helpers import AddPositions, AddTokenType, LMHeadTransform, ScaleEmbeddings
from matformer.utils import env_variables
#Other
from dataclasses import replace
from warnings import warn
from typing import Optional, List, Literal, Any


class TransformerWithEmbeddingHead(MatformerModule):
    # Stable parameter names
    embed_tokens: "param_name:embed_tokens"
    embed_positions: "param_name:embed_positions"
    embed_token_type: "param_name:embed_token_type"
    embeddings_norm: "param_name:embeddings_norm"
    blocks: "param_name:blocks"

    def __init__(self, config: ModelConfig, cache=None):
        super().__init__()
        self.config = config
        self.cache = ensure_cache(cache)
        self.init_sockets(stream_type=config.stream_type)
        # Token embeddings (optionally scaled by config.embedding_scale, Gemma-style)
        self.embed_tokens = registry.create(
            "embedding", "embedding", num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size, padding_idx=config.tokenizer.pad_token_id)
        scale = getattr(config, "embedding_scale", None)
        if scale:
            self.register_socket("embed_tokens", ScaleEmbeddings(self.embed_tokens, float(scale)))
        else:
            self.register_socket("embed_tokens", self.embed_tokens, attr="embed_tokens")

        # Learnable positional embeddings (if configured)
        smc = config.default_layer.sequence_mixer_config
        learnable = "learnable" in (getattr(smc, "positional_encoding", None) or ())
        self.embed_positions = registry.create(
            "embedding", "embedding", num_embeddings=config.max_position_embeddings,
            embedding_dim=config.hidden_size) if learnable else None
        if learnable:
            self.register_socket("embed_positions", AddPositions(
                self.embed_positions, offset=getattr(config, "position_embedding_offset", 0) or 0))
        else:
            self.add_socket("embed_positions")            # empty = identity

        # Segment ("token type") embeddings (BERT-style) (if configured)
        if config.type_vocab_size:
            self.embed_token_type = registry.create(
                "embedding", "embedding", num_embeddings=config.type_vocab_size,
                embedding_dim=config.hidden_size)
            self.register_socket("embed_token_type", AddTokenType(self.embed_token_type))
        else:
            self.add_socket("embed_token_type")           # empty = identity

        # Norm applied to the embedded stream (word + position + type), BERT-style
        if getattr(config, "embedding_norm", False):
            # bias only when explicitly disabled: RMSNorm kernels take no bias argument
            norm_kwargs = {"normalized_shape": config.hidden_size,
                           "eps": config.rms_norm_eps, "elementwise_affine": True}
            if not getattr(config, "norm_bias", True):
                norm_kwargs["bias"] = False
            self.embeddings_norm = registry.create(
                "norm", config.default_layer["normalization"], **norm_kwargs)
            self.register_socket("embeddings_norm", self.embeddings_norm)
        else:
            self.add_socket("embeddings_norm")            # empty = identity

        self.add_socket("model_input")
        # Core transformer
        self.register_socket("blocks", NakedTransformer(config, cache=self.cache), attr="blocks")
    def forward(self, x, **kwargs):
        """Embed tokens (+ positions + token types) then process through transformer."""
        self.stream.init(x)
        self.stream.apply("model_input")
        self.stream.apply("embed_tokens")
        self.stream.apply("embed_positions")
        self.stream.apply("embed_token_type", token_type_ids=kwargs.get("token_type_ids"))
        self.stream.apply("embeddings_norm")
        self.stream.apply("blocks", **kwargs)
        return self.stream.exit()


class TransformerWithLMHead(MatformerModule):
    """
    Complete language model with embeddings and language modeling head.
    Suitable for autoregressive (GPT-like) or masked (BERT-like) language models.
    Supports weight tying between embeddings and output projection.
    """
    
    # Stable parameter names
    lm_head: "param_name:lm_head"
    lm_head_transform: "param_name:lm_head_transform"
    encoder: "param_name:encoder"
    
    def __init__(self, config: ModelConfig, device=None, cache=None, **kwargs):
        super().__init__()
        self.config = config
        self.cache = ensure_cache(cache)
        self.init_sockets(stream_type=config.stream_type)
        # Optional transform before the output projection (BERT-style MLM heads)
        if getattr(config, "lm_head_transform", False):
            self.register_socket("lm_head_transform", LMHeadTransform(
                config.hidden_size, config.rms_norm_eps,
                bias=getattr(config, "lm_head_transform_bias", True),
                norm_bias=getattr(config, "norm_bias", True)),
                attr="lm_head_transform")
        else:
            self.add_socket("lm_head_transform")     # empty = identity
        # Language modeling head (output projection)
        self.register_socket("lm_head", registry.create(
            "linear", "linear", in_features=config.hidden_size, out_features=config.vocab_size,
            bias=getattr(config, "lm_head_bias", True)),
            attr="lm_head")
        # Transformer with embeddings
        self.register_socket("encoder", TransformerWithEmbeddingHead(config, cache=self.cache),
                             attr="encoder")
        
        if config.tie_word_embeddings and env_variables.allow_weight_tying():
            self.lm_head.inner.weight = self.encoder.embed_tokens.inner.weight
            
    def forward(self, x, return_type='logits', **kwargs):
        """Forward pass with optional return type.
        
        Args:
            x: Input token IDs
            return_type: 'logits' for language modeling head output,
                        'hidden' for transformer hidden states
        """
        self.stream.init(x)
        self.stream.apply("encoder", **kwargs)
        self.stream.apply("lm_head_transform")
        if return_type == "logits":
            self.stream.apply("lm_head")
            cap = getattr(self.config, "final_logit_softcap", None)
            if cap:
                self.stream.x = self.stream.x.apply(lambda t: cap * torch.tanh(t / cap))
        return self.stream.exit()
        

# Work in progress, no documentation yet.
class MultiModalModel(MatformerModule):
    def __init__(self, config: ModelConfig, device=None, cache=None):
        self.router=None
        pass
    def forward(self, x, modality):
        # 1. "Preludio"
        x=self.preludi[modality](x)
        # 2. "Atto"
        x=self.atto(x)
        # 3. Router
        router_output=router(x)
        chosen_modality=torch.argmax(router_output)

        # 4. "Coda"
        x=self.code[modality](x)

        return x, chosen_modality
        pass
