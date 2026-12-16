---
title: Transformer architecture
sources:
  - matformer/transformer_blocks/transformer.py
  - matformer/transformer_blocks/heads.py
category_docs: [model, sequence_mixer]
---
# Transformer architecture

Matformer defines several blocks of the transformer model that can be used to define new models.

The single, highly customizable **[[file:matformer/transformer_blocks/transformer.py:TransformerBlock | TransformerBlock]]** is the core of any transformer model. Each layer is customizable independently and it contains:

- A configurable normalization (pre or post) such as [[registry:norm.layernorm | LayerNorm]] or [[registry:norm.rmsnorm | RMSNorm]]
- A [[registry_category:sequence_mixer | sequence mixer]], such as [[registry:sequence_mixer.attention | multihead self-attention layer]]
- A feed-forward ([[registry_category:mlp | MLP]]) layer
- A [[components/plugins | plugin system]] ready for your wildest experimentations

These blocks can either be used independently if you are building a new model from scratch or composed in a **[[file:matformer/transformer_blocks/transformer.py:NakedTransformer | NakedTransformer]]** module.

The Naked Transformer is composed of N transformer blocks but it misses embedding and unembedding layers. This was designed to allow for models different from the classic tokenization → model → de-tokenization flow, for example for tokenizer-free models or multimodal models.

If you need the most common scenario (embedding head or Lmhead) you can just use the **[[file:matformer/transformer_blocks/heads.py:TransformerWithEmbeddingHead | TransformerWithEmbeddingHead]]** or **[[file:matformer/transformer_blocks/heads.py:TransformerWithLMHead | TransformerWithLMHead]]** classes. [[file:matformer/transformer_blocks/models/language_models.py:LanguageModel | LanguageModel]] combines them for training and generation.

The TransformerWithLMHead is ready for Autoregressive or Masked models: Matformer comes with two predefined implementations: **[[file:matformer/transformer_blocks/models/language_models.py:Autoregressive_Model | AutoregressiveModel]]** and **[[file:matformer/transformer_blocks/models/language_models.py:BERTModel | BERTModel]]** ready for these two common scenario.

After you've composed your module, you just have to wrap it in the [[training/wrapper | ModelWrapper]] class, that handles all the training related part.

## Model registration

Models should be registered in the `model` category of the [[components/registry | MatformerRegistry]] using as class decorator `@registry.register("model", "model_name", "default")` and they should subclass [[components/matformer-module | MatformerModule]]. For the development of transformer models, however, it is possible to use the classes already available for this family of models.

Matformer's transformer model implementation tries to be the most abstract and compatible possible. Indeed, at the current state, it is already able to correctly define all the most important families of common open weights LLMs and this abstract design pattern allow the experimenter to have a great flexibility in defining transformer models. (see [[dataclass:model.default | model dataclasses]]) If this flexibility is not enough, it is always possible to expand the definition of the models by writing [[components/plugins | Plugins]] or, if even this is not enough, neural modules can be added into the registry and new models registered in the [[registry_category:model | model category]].

Transformer's implementations lives in the `transformer_blocks` [[dir:matformer/transformer_blocks | folder]] and, in particular, in the files [[file:matformer/transformer_blocks/transformer.py | transformer.py]], which defines the core transformer blocks, and [[file:matformer/transformer_blocks/heads.py | heads.py]] containing input and output heads required for language modelling. Multimodal support is in development. Full models, which subclass the core components contained in `transformer.py` and `heads.py`, can be found in the `transformer_blocks/models` folder, and are directly explorable using the [[registry:model | model registry]].

## NakedTransformer

[[file:matformer/transformer_blocks/transformer.py:NakedTransformer | NakedTransformer]] defines a transformer backbone without input and output heads. With the default configuration settings, it works like any standard transformer implementation: it instantiates a list of [[file:matformer/transformer_blocks/transformer.py:TransformerBlock | TransformerBlock]] and passes the output of each block to the input of the next one. However, it contains useful features such a flexible `layer_schedule`, which gives the native support for looped models, and the possibility of asking directly to the forward to have the signal to entry at a specific transformer block and exit before the full list is iterated. The, optional, final norm, with or without bias, is configurable.

The NakedTransformer defaults to a standard [[registry:stream.residual_stream | additive residual stream]] but this is configurable too (see the [[components/sockets-and-stream | Socket, Plugins & Stream]] section). The NakedTransformer exposes the following sockets:

* `layer_{i}` => by default, mounted with the i-esim TransformerBlock
* `final_norm` => if configured, mounted to the final normalisation, Identity if empty
* `before_unembed` => an optional, defaulting to Identity, socket useful for interpretability or extra functionalities. Executed after the `final_norm`.

## TransformerBlock

Each TransformerBlock can be configured with a [[registry:norm_style | normalisation style]] so that it can support pre-norm, post-norm, sandwich norm and personalized normalization position. It creates a stream with an [[registry:mlp | MLP]], for example a [[registry:mlp.swiglu | SwiGLU]] block, a [[registry:sequence_mixer | sequence_mixer]], such as a [[registry:sequence_mixer.attention | self-attention]] block, and, for each normalisation slot configured in the normalisation style implementation, a [[registry:normalization | normalisation]] block (ex. RMSNorm).

The forward pass executes [[components/sockets-and-stream | sockets]] in this order:

* `pre_attn`
* `self_attn`
* `post_attn`
* `post_add_attn`
* `pre_mlp`
* `mlp`
* `post_mlp`
* `post_add_mlp`
* `layer_output`

<a id="transformerwithembeddinghead"></a>
<a id="transformerwithlmhead"></a>

## Heads

`TransformerWithEmbeddingHead` is for the input, as it creates the token embeddings (with many possible options) and then delegates them to the NakedTransformer.
`TransformerWithLMHead` includes the output part instead and, by default, it creates a full transformer model.
The NakedTransformer has no embedding and no unembedding. That allows a tokenizer-free model, a multimodal model and a classification model to share the same block code.

