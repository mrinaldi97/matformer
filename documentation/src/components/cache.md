---
title: The cache
short_description: What is the CachedStuff object that each neural model has access to. Definitions of additional Logs and Loss functions.
sources:
  - matformer/utils/matformer_cache.py
category_docs: [activation_store]
---
# The cache (CachedStuff)

Every model and [[components/plugins | plugins]] inside Matformer receive a [[file:matformer/utils/matformer_cache.py:CachedStuff | CachedStuff]] object as cache. "Stuff" in its name is to note that it is an object designed to hold arbitrary things, but in an organised manner, either to avoid wasteful recomputations or to transmit information between different components of the framework, as a sort of global variables holder.
It is created by default at the highest possible level of the model; the function [[file:matformer/utils/matformer_cache.py:ensure_cache | ensure_cache(cache)]] builds one if a caller forgot.
If you are [[tutorials/write-a-plugin | writing a plugin]] for Matformer, be sure to read this documentation page because being the cache accessible to the plugins means that it is possible to extend a lot what a plugin does without having to hack or monkey-patch the framework.

## What it is contained inside

### cache.storage

It is the most free, but also disorganized, object: it is just a shared dictionary, writable and readable from any component, such as plugins or [[training/learning-signals | learning signals]]. For this reason, it is important to use it very wisely and, if during the development you realizing you are relying too much on it (expecially if it turns out to be used for too many scenarios), ask to yourself if perhaps a new structured object directly in the cache's top level should be created.

### cache.additional_losses

A list that contains [[file:matformer/utils/matformer_cache.py:AdditionalLoss | AdditionalLoss]] objects. It is very useful to add auxiliary loss to the model, for example MoE or SAEs additional losses. It is indeed read by the [[MatformerWrapper]] at each training step: the loss they carries is summed to the main loss coming from the [[training/learning-signals | learning signal]] and, by default, they log each of them as `train/<name>` and their sum as `train/aux_loss`. After the MatformerWrapper uses them, the list is cleared.

### cache.additional_logs

A simple `name -> value` dictionary for numbers worth logging that are not part of the objective, logged each as `train/<name>`.

### Default table

| Attribute | Contents |
|-----------|----------|
| `slope_cache` | ALiBi slopes, keyed by head count, device and dtype |
| `bias_cache` | ALiBi bias matrices, keyed by length, head count, device and dtype |
| `mask_cache` | FlexAttention block masks, keyed by shape and mask options (in deprecation) |
| `rotary_emb_cache` | `cos`/`sin` tables for [[registry:positional_encoding.rope | RoPE]], including YaRN and Llama-3 scaling |
| `cu_seqlens_cache` | `cu_seqlens` as a Python list, with at most one device sync per tensor |
| `storage` | free-form dictionary shared by plugins and learning signals |
| `additional_losses` | named losses a component wants added to the step, summed and logged by the wrapper |
| `additional_logs` | named numbers a component measured, logged by the wrapper and dropped |
| `layer_states` | per-layer sequential state, for recurrent mixers (WIP)|
| `kv_layers` | what each attention layer says a cached step needs (WIP) |


