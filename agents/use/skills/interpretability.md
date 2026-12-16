# Skill: Activation Stores, Probing, SAEs & Steering (SCOP1 / SCOP2)

Pointer guide for mechanistic interpretability workflows over LMDB/DuckDB stores and live models via MCP.

## Docs to Read First
- `docs(action="read", path="interpretability/interpretability")`
- `docs(action="read", path="interpretability/probing")`
- `docs(action="read", path="interpretability/sae")`
- `docs(action="read", path="interpretability/steering")`
- `docs(action="read", path="components/stores")` and `docs(action="read", path="components/virtual-models")`

## Activation Store Exploration (`store.*` namespace)
1. **Open detached read-only:** `commands(action="call", method="store.inspect", params={"path": "$STORE_ASSETS/hs_act.lmdb"})` — returns databanks, sequence count, socket addresses, and metadata keys.
2. **Sample metadata & stats:** `store.sequences(start=0, limit=10)`, `store.summary(address=...)`, `store.histogram(address=..., mode="values"|"l2_norm"|"cosine_mean"|"sparsity")` (auto-rendered as PNG).
3. **2D/3D Projection, Geometry & Linear Probing:**
   - `store.reduce(address=..., method="pca"|"umap"|"tsne", pool="mean", color_by="label", limit=500)` — auto-attaches PNG scatter plot (pass `render_plots=false` or `max_chars=0` for raw coordinates).
   - `store.geometry(reduction_id=...)` — effective dim / participation ratio, `rank_50`/`rank_90`/`rank_95`, pairwise class distances.
   - `store.linear_probe(...)` — 5-fold CV Ridge probe on **original high-D** pooled activations; supports single `address` or wildcard sweep `addresses="encoder.blocks.layers.*.layer_output"` (no PCA needed!). Pass `save_vector_name` + `vector_store` to save the direction straight for `steer.apply`.
   - `store.cluster_get(catalog_uuid=..., with_members=false)` — compact cluster summaries.
4. **Always close when finished:** `commands(action="call", method="store.forget")`.

## Probing, SAEs (`sae://`), Steering & Live Surgery
- Inspect RPCs: `commands(action="list", namespace="vectors"|"steer"|"sae"|"plugin"|"param")`.
- Guided workflows: `wizard(action="list")` (`collect`, `train_multiprobe`, `train_sae`, `steering_contrastive`, `top_activating`, `word_embeddings`, `batch_project`).
- **Pretrained SAEs:** List repo contents without downloading weights via `plugin.available` on `sae://org/repo`; mount a single file via `sae://org/repo/path/to/file`.
- **Inspect model sockets cleanly:** `commands(action="call", method="plugin.sockets", params={"collapse": true})`. To inspect internal attention/MLP sockets (`attn_pattern`, `q`/`k`/`v`), enable `is_interpretable` layers (`wrapper.set_interpretable_layers(...)` or `model.interpretable_layers`).
- **Early-exit probe export:** Any trained `MultiProbe` layer probe can be promoted (`wrapper.activate_classifier(pid, early_exit=True)`) and packed into a truncated standalone `.ckpt` (`wrapper.pack_classification_model(pid, out_path, truncate_layers=True)`).
