---
title: Activation and vector stores
short_description: Save hidden activations on disk, pool them into vectors, and run latent-space analysis.
sources:
  - matformer/plugins/plugin_modules/save_activations.py
  - matformer/vectors/__init__.py
  - matformer/vectors/pooling.py
  - matformer/vectors/clustering.py
  - matformer/vectors/reference_basis.py
  - matformer/vectors/batch_project.py
category_docs: [activation_store, clusterer]
---
# Activation and vector stores

Many interpretability experiments share the same bottleneck: running a transformer over a dataset to collect hidden states, saving them cleanly together with document metadata, and then reusing those representations across probes, sparse autoencoders, steering vectors, dimensionality reductions, and clustering. Matformer handles both full token-level activations and pooled 1-D vectors through one unified storage layer: **ActivationStore** and **VectorStore**.

## Capturing activations: `ActivationCache` and `ActivationStore`

Capturing activations from a live model is split into two [[components/plugins | plugins]]:

1. **[[registry:plugin.activation_cache | `activation_cache`]]** (`ActivationCache`) sits on the sockets you want to record (for instance, `*layer_output`, `*post_add_mlp`, or `*model_input`). On every forward pass, it caches each socket's tensor into `cache.storage["activation_cache"][address]` (optionally detaching and moving it to CPU) and forwards the batch's `attributes["metadata"]` into `cache.storage["metadata_cache"]`.
2. **An activation store plugin** ([[registry:plugin.activation_store_lmdb | `activation_store_lmdb`]] or [[registry:plugin.activation_store_duckdb | `activation_store_duckdb`]]) sits downstream, typically at the very end of the forward pass, such as `*before_unembed`, reads everything accumulated in `cache.storage["activation_cache"]`, strips padding from `PaddedTensor`/`UnpaddedTensor`, encodes the tensors in their native dtype (including `bfloat16`), attaches per-sequence metadata, and saves them in batches to disk.

The usual way to populate a store is to pair those two plugins with the dummy [[registry:task.forward | `forward`]] task (or run the `collect` [[tools/wizards | wizard]]):

```yaml
task:
  - name: collect_train
    type: forward
    ref_data: train

plugin:
  - type: activation_cache
    name: cache
    targets:
      - "*model_input"
      - "*layers.*.layer_output"
      - "*before_unembed"
  - type: activation_store_lmdb
    name: store
    filename: "$STORE_ASSETS/activations.lmdb"
    databank: train
    targets: "*before_unembed"
```

> [!WARNING]
> Execution order matters: because the store plugin reads what `activation_cache` wrote during the same forward pass, mount the store plugin on a socket that runs *after* all cached sockets. Mounting it earlier means downstream sockets will not be saved.

### Databanks

Inside a single store file, datasets or splits can be put in separate **databanks** (such as `train`, `val`, or `test`): it is possible to list, switch (`switch_databank`), clone, or export filtered subsets (`export_subset` by rows, labels, text search, addresses, or cluster membership) without duplicating the whole file. Alongside raw activations, a store also persists the source model's `model_config` (useful for [[components/virtual-models | VirtualModel]]), saved cluster catalogs, and arbitrary binary artifacts such as frozen reference bases.

<a id="vector-stores"></a>
## Vector stores and `VectorRecord`

Matformer stores vectors inside the same `ActivationStore` infrastructure. Every stored vector is described by a [[file:matformer/vectors/__init__.py:VectorRecord | VectorRecord]] carrying its identity and provenance.

On top of those records, `matformer.vectors` provides direct vector-level operations: nearest-neighbor search (`nearest`), similarity-weighted k-NN classification (`classify`), pairwise comparison (`compare`), contrastive direction extraction (`contrastive_direction`, computing `mean(pos) - mean(neg)`), and JSON import/export. Any vector saved here can be referenced by name from a [[interpretability/steering | Steering]] plugin.

Once activations or vectors are saved in a store, Matformer provides useful tools to explore their geometry, such as **Dimensionality reduction** (2D and 3D projections using **PCA**, **t-SNE**, and **UMAP**) and **clustering algorithms** (registered under the [[registry_category:clusterer | `clusterer`]] category)

## Pooling, word embeddings, and generation trajectories

Turning `[S, D]` activations into 1-D vectors is handled uniformly across offline stores and live runs ([[file:matformer/vectors/pooling.py | pooling.py]]):

* **Pooling modes**: `mean`, `last`, `first`, `max`, `min`, `sum`, `norm_max`, explicit token indices (`token:<idx>`, `tokens:<i,j,k>`), substring match (`match:<substr>`), and `in_context` span pooling (aligning a character span in the original text to its exact token span).
* **Offline vs. online collection**: `pool_activation_store` pools an existing `ActivationStore` into a vector store offline, while `BatchVectorCollector` acts as a task postprocessor that pools `activation_cache` tensors directly into a vector store on the fly, skipping full sequence storage when you only need pooled vectors.
* **Contextual word embeddings**: `extract_word_embeddings` scans a corpus for verbatim word or lemma occurrences, pools each occurrence in context at a chosen socket, and can optionally aggregate occurrences into per-lemma `"prototype"` vectors (also accessible via the `word_embeddings` wizard).
* **Generation trajectories**: the [[registry:plugin.generation_trajectory | `generation_trajectory`]] plugin (`GenerationTrajectoryRecorder`) hooks into autoregressive generation to record a sequence of hidden-state vectors step by step as tokens are produced, so you can track how a generation moves through latent space.



