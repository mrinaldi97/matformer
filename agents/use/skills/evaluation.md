# Skill: Interactive Inference, Evaluation & Diagnostics (SCOP1)

Pointer guide for running models interactively (generation, masking/cloze, classification) or evaluating and analyzing models over datasets.

## Docs to Read First (if needed)
- `docs(action="read", path="tasks/index")`
- `docs(action="read", path="training/analysis")` (`static_model_analysis`, `activation_analysis`)
- `registry(action="inspect", category="task")` (built-in tasks: `forward`, `evaluation`, `generation`, `masking`, `sandbox_train`, `static_model_analysis`, `activation_analysis`)

## Interactive Session (`task.*` namespace)
1. **Load model** (supports local `.ckpt`, `latest://project/run`, `hf://org/model`, `modelscope://...`):
   - `commands(action="call", method="task.load", params={"model": "hf://Qwen/Qwen3-0.6B", "task": "generation", "device": "cuda:0"})`
   - For masked/BERT checkpoints: `task="masking"` (requires `tokenizer.mask_token_id` to be set).
2. **Enable chat template (if causal chat model):**
   - Inspect: `commands(action="call", method="task.chat")`
   - Configure: `commands(action="call", method="task.chat", params={"use": true, "options": {"enable_thinking": false}})`
   - Caveat: `use_chat_template=True` silently stays in plain mode if the model has no `chat_template`; cross-turn paged KV reuse (`use_cache=True`, requiring `flash_kv`/`sdpa_kv`/`flashinfer`) is disabled in chat mode.
3. **Run prompts cleanly (avoid huge `cells` payloads):**
   - Pass `fields=["rendered", "status", "used_chat_template"]` (generation) or `fields=["rendered", "status", "masked_positions", "restored"]` (masking) to `commands(action="call", method="task.feed", params={"text": "..."})`.
4. **Release GPU when done:** `commands(action="call", method="task.unload")` — a loaded session holds a GPU reservation in the job queue.

## Batch Evaluation & Analysis Caveats
- Guided setup: `wizard(action="list", category="tasks")` (`eval_benchmark`, `annotate`).
- Inspect task schema: `definition(category="task", variant="evaluation"|"static_model_analysis"|"activation_analysis", yaml_skeleton=True)`.
- **`evaluation` caveats:** `compute_confusion_matrix: true` allocates `O(num_classes^2)` memory — **never enable on vocab-sized LM heads**, and do not enable `compute_confusion_matrix` or `compute_perplexity_by_token` when `learning_signal: null` (no targets).
- Queue offline task with RunDB persistence: `commands(action="call", method="task.enqueue", params={"mode": "run", "task": "static_model_analysis", "model": "<ckpt>", "log_to_rundb": true, "project": "<proj>", "run_name": "<run>"})` (also supports multi-checkpoint sweeps).
- Read RunDB task results with layer collapse & metric filtering: `monitor(action="tasks", run="project/run", last_only=True, collapse=True, metric="...")`.
