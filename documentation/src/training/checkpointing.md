---
title: CheckpointManager
sources:
- matformer/training/ckpt_manager.py
---
# The CheckpointManager

By default, the [[MatformerTrainer]] uses the [[CheckpointManager]] (`CheckpointDirectoryManager`) to organize the checkpoints saved during the training process.
CheckpointManager saves everything under `$MATFORMER_ASSETS/checkpoints` (the `"checkpoints"` area of [[MatformerAssets]], falling back to `./checkpoints` when assets are not configured, or to an explicit `training.save_dir`).
This class has a clean, predictable structure designed to keep the filesystem tidy even when many projects, runs, and sweeps are executed.
It enforces a machine-readable layout, ensuring seamless integration with the rest of the framework, including the CLI and the GUI.

## Folder hierarchy, versioning, and sweep isolation

Every training run is organized by **project**, **run name**, optional **sweep**, and **version** (`v1`, `v2`, ...). Each checkpoint encodes its model name, version, and training step in the filename, and its companion plugins folder sits right alongside it inside the same version directory:

```text
$MATFORMER_ASSETS/checkpoints/
├── matformer_resume.csv                                       
└── my_project/
    └── my_run/
        ├── matformer_resume.csv                               
        ├── v1/
        │   ├── my_model_v_1_s_1000.ckpt                       # Version 1, step 1000
        │   ├── my_model_v_1_s_1000_plugins/                   # Companion plugin states (*.pt), if any
        │   └── my_model_v_1_s_2000.ckpt
        ├── v2/
        │   └── my_model_v_2_s_500.ckpt                        # New version (e.g. restarted or branched)
        └── sweeps/
            └── lr_1e-4/                                       # Sweep folder
                ├── matformer_resume.csv                       # Sweep-specific resume log
                └── v1/
                    ├── my_model_v_1_s_1000.ckpt
                    └── my_model_v_1_s_1000_plugins/
```

The core principle behind the manager is **non-destructive versioning**. Resuming a normal run picks up from the highest step of the current version. Starting from scratch, branching from an earlier step, or loading an explicit external checkpoint automatically **advances the version** (`v1` → `v2`) so earlier history is never overwritten.

When `project_name`, `run_name`, or `sweep` are omitted (or when inspecting legacy flat folders), the manager degrades gracefully and remains fully backward-compatible.

## Quick retrieval of the latest checkpoint

Because the directory layout is nested, `CheckpointDirectoryManager` provides syntactic sugar to grab the latest checkpoint without assembling paths by hand:

```python
from matformer.training.ckpt_manager import CheckpointDirectoryManager, latest_checkpoint

# By project and run name (defaults to $MATFORMER_ASSETS/checkpoints)
path = CheckpointDirectoryManager.latest("my_project", "my_run")

# Slash shorthand (supports optional sweep and/or version)
path = latest_checkpoint("my_project/my_run")
path = latest_checkpoint("my_project/my_run/lr_1e-4")
path = latest_checkpoint("my_project/my_run/v2")

# URI form (also accepted by make_holder(), trainer checkpoint=, and CLI/RPC commands)
path = CheckpointDirectoryManager.resolve_uri("latest://my_project/my_run")
```

An instance of `CheckpointDirectoryManager` also exposes `mgr.latest_checkpoint(version=...)` to return the most recent `.ckpt` for that manager.

## Starting a run: `decide_checkpoint`

The most important method during training initialization is [[file:matformer/training/ckpt_manager.py:decide_checkpoint | decide_checkpoint()]]. Given the run's configuration, it figures out what weights to load, updates the version if needed, and returns `(load_path, step, reason)`:

- **Default (resume):** Loads the latest step of the current version, or starts fresh if no checkpoints exist yet.
- **`start_from_scratch=True`:** Advances to a new version (`v{N+1}`) and returns `None` so nothing is loaded.
- **`start_from_step=N`:** Finds the closest checkpoint at or above step `N` in the current version, then advances the version so the new branch does not overwrite the old one.
- **`checkpoint="..."`:** Resolves an explicit `.ckpt` file, a checkpoint directory's latest file, or a `latest://project/run` URI, and advances the version.

During training, [[MatformerTrainer]] calls [[file:matformer/training/ckpt_manager.py:return_save_path | return_save_path(step)]] for the model checkpoint, [[file:matformer/training/ckpt_manager.py:plugins_dir | plugins_dir(step)]] for the co-located plugins folder inside `v{version}/`, and [[file:matformer/training/ckpt_manager.py:mark_saved | mark_saved(step, path)]] (on rank 0) to append the entry to `matformer_resume.csv`.

## Inspecting, selecting, and exporting

Because the directory layout is strictly machine-readable, `CheckpointDirectoryManager` provides class-level utilities used by evaluation scripts, the CLI, and the GUI—without needing to instantiate a trainer:

- [[file:matformer/training/ckpt_manager.py:inspect | inspect(location, project=..., run_name=..., model_name=..., sweep=...)]]: Walks a checkpoint tree and returns projects, runs, models, sweeps, versions, file sizes, co-located plugin folders, and the resume log.
- [[file:matformer/training/ckpt_manager.py:resolve_checkpoint | resolve_checkpoint(location, project=..., run_name=..., version=..., step=...)]]: Resolves a single checkpoint path, defaulting to the latest version and step.
- [[file:matformer/training/ckpt_manager.py:select | select(location, project=..., run_name=..., every_n_steps=..., last=...)]]: Filters a list of checkpoints for batch evaluation (for example, every 1,000 steps or the last 3 saves).
- [[file:matformer/training/ckpt_manager.py:export_checkpoint | export_checkpoint(ckpt_path, out_path)]]: Converts a training checkpoint into a standalone `.ckpt` (stripping optimizer, scheduler, and datamodule state by default), a weights-only `.pt` file, or `.safetensors`.
