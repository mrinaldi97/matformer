# Skill: Live Training Control, Checkpoints, RunDB & Memory Probe (SCOP1)

Pointer guide for supervising running training jobs, querying RunDB, resolving checkpoints, and sizing batches automatically.

## Docs to Read First
- `docs(action="read", path="training/control")`
- `docs(action="read", path="training/checkpointing")`
- `docs(action="read", path="training/logger")`
- `docs(action="read", path="training/analysis")`

## Key Operational Caveats
- **Live `Control` (`matformer/training/control.py`):**
  - Works via atomic JSON files in the run log folder (`control.json`, `status.json`, `control_result.json`, `saved.json`) — zero hot-path overhead, rank-0 reads and DDP-broadcasts at optimizer step boundaries.
  - Commands: `save`, `save_and_stop`, `stop`, `pause`, `resume`, `flush`, `set` (`lr`, `weight_decay`, `max_steps`/`total_steps`, `gradient_clip_val`, `save_every_n_steps`, `accumulate_grad_batches`, `validate_every_n_steps`, `save_what`, or dotted config overrides), and `task`/`eval`.
  - Setting `lr` via `Control` updates optimizer `param_groups` AND rescales scheduler `base_lrs` proportionally so decay curves do not snap back.
  - `SIGTERM`/`SIGINT`/`SIGUSR1` automatically trigger graceful `save_and_stop` (safe for SLURM preemptions).
  - Ad-hoc `task` via `Control` defaults `ref_data` to `"test"` (if present) or the default data entry when omitted; `static_model_analysis` needs no data (`requires_data = False`).
- **Memory Probe (`batch_size: auto`):**
  - Runs mock batches at `max_seq_len` through all configured learning signals with Maskerator pinned to worst-case rate, fits linear VRAM slope up to `fill=0.94`, confirms over `steps=3` optimizer steps, restores weights & optimizer state, and writes `memory_probe.json`.
  - Temporarily sets `strict_steps=True` so OOMs raise cleanly during probing.
- **Checkpoints & `latest://` (`CheckpointDirectoryManager`):**
  - Non-destructive versioning (`v1`, `v2`, ...): resume continues highest step of current version; `start_from_scratch`, `start_from_step`, or explicit external `checkpoint` advances the version.
  - Use URI shorthand `latest://project/run` (or `project/run/sweep`, `project/run/v2`) anywhere a checkpoint path is accepted.
  - `training.save_what`: `'model'` | `'plugins'` | `'both'` — use `'plugins'` when training frozen-backbone probes/SAEs so companion `*_plugins/` folders stay tiny.
- **RunDB (`matformer/logging/run_db.py`) & Loggers (`matformer/logging/`):**
  - Default DB is `$LOG_ASSETS/<project>.db` (fallback `matformer.db`; override via `training.log_db`). WAL mode allows concurrent live reads.
  - Validation and analysis tasks open a `task_runs` row (`phase='training'` with `(step, epoch)`) linking `task_summaries` and `task_records`.
  - Use `monitor(action="snapshot"|"metrics"|"tasks", ...)` via MCP (with `collapse=True` and `metric=...` for clean layer-collapsed analysis tables).
- **Analysis Tasks Caveats (`tasks/analysis.py`):**
  - `activation_analysis` uses `torch.autograd.grad` (never overwrites live training `.grad` buffers), and restores `model.train(...)` mode afterwards.
  - `spectral` defaults to `"auto"` on weights and `"never"` on activations (SVD on large tensors is expensive).
