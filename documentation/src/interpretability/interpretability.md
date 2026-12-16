---
title: Interpretability
---
# Matformer and Interpretability
Matformer is a library designed also to provide easy deployment and execution of interpretability studies.
Apart from specific modules and classes, such as the Sparse Autoencoders plugin, the architecture of the library itself is designed to faciliate interpretability studies.
Low-level modules, such as the Attention or MLP modules, can expose an optional registry constraint "is_interpretable". This means that, together with the standard, high speed implementation which is optimal for model training and inference, many components can be replaceable with less optimized, but still mathematical exact, alternatives exposing an easier access to their internal. For example, inside Matformer there is an attention class that follows the style of Elhage et al. (2021) and provides useful views over the single attention heads weights in order to capture attention pattern and other useful features.
Each component is replaceable with another one, not just at model's instantiation time, but also live, allowing the execution of interactive experiments. Adding a component is trivial, thanks to the [[MatformerRegistry]] and, for non-standard components, the [[Plugin]] class can be used to design either "passive" components, capturing activations, or "active" components, that interact with the computational graph as if they were normal components of the model. Plugins can be saved, loaded and trained together with the model, keeping the backbone frozen or not.
Sockets and Plugins can be considered as an improvement over the classical Pytorch's hooks system, providing a direct, standardized and native access to the models' internals.
The [[VirtualModel]] system gives the opportunity to save a model's activation on disk, and then replay those activations with plugins attached. In this way, it is possible to test different experimental settings without having to recompute the activations every time. Being the VirtualModel addressed exactly like a "Live" model, it is then trivial to switch to a live model to perform further analysis.

# Currently in-progress
Very soon Matformer will be enriched with important tools to perform interpretability experiments, such as:
* Direct logit attribution
* Causal tracing / Activation / Path patching
* Logit Lens / J-Lens
* Tools for circuits discovery
* Functional localizer
...and much more... Stay tuned!

# Analysis of the embedding space

Matformer also provides dedicated tools to explore and manipulate the model's latent space without writing boilerplate pipelines from scratch.

Hidden activations collected from any socket can be saved into an [[components/stores | ActivationStore]] (LMDB or DuckDB) or pooled directly into first-class 1-D vectors in a [[components/stores#vector-stores | VectorStore]], whether sentence embeddings, in-context word embeddings, contrastive concept directions, probe normals, or step-by-step generation trajectories. Over those stores, Matformer supports 2D/3D **dimensionality reduction** (**PCA**, **t-SNE**, and **UMAP**), frozen **reference bases** for projecting new live prompts or trajectories into a fixed coordinate frame, **clustering** (with extensible registered clusterers and persistent `ClusterCatalog`s), high-dimensional geometry diagnostics (effective rank, participation ratio, class separation), and finding the **top-activating** tokens and examples for a channel, direction, or SAE latent.

For interactive notebook or script exploration, Matformer also exposes lightweight primitives built directly on its socket system, temporary function hooks, component substitution, cached forward passes, logit lens projections, and attention-pattern inspection via `InterpretableMultiHeadAttention`.

To dive into the main interpretability workflows in Matformer, see:

* [[interpretability/probing | Probing]], linear/MLP probes, `MultiProbeClassifier`, and exporting probes as early-exit classifiers.
* [[interpretability/sae | Sparse Autoencoders (SAE)]], training built-in SAEs, loading `sae://` community releases, and live feature clamping.
* [[interpretability/steering | Activation Steering]], steering or ablating representations along stored or contrastive directions.
* [[components/stores | Activation and vector stores]], persistent activation stores, vector records, pooling, dimensionality reduction, and clustering.

