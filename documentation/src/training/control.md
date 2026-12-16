---
title: Live training control
short_description: Supervise, pause, retune, or diagnose a running training loop without restarting it.
sources:
  - matformer/training/control.py
---
# Live training control

Long training runs, especially on shared GPU servers or time-bounded [[tools/cluster | SLURM]] allocations, often need intervention while they are in flight: lowering a learning rate that started spiking, grabbing an extra checkpoint before a wall-time cutoff, pausing briefly, or running an [[training/analysis | activation analysis]] you forgot to put in the original YAML.

[[file:matformer/training/control.py:Control | Control]] attaches a lightweight, filesystem-based supervision channel directly to [[training/trainer | MatformerTrainer]]. Because it works through atomic JSON files in the run's directory rather than open sockets or heavy IPC, it works identically on a local workstation, behind the [[tools/server | Matformer server]], or on an isolated compute node inside a cluster job.

## Mailbox and heartbeat

When the trainer starts, `Control` attaches to the run's log folder (or explicit paths set via `MATFORMER_CONTROL` and `MATFORMER_STATUS`) and manages four small JSON files, all written atomically via temp-file + `os.replace`:

* **`control.json`** (the mailbox): external callers (CLI, GUI, RPC `train.*` / `jobs.*`, or `send_command(...)`) drop a JSON command with a unique `id`. At every optimizer step boundary, rank 0 checks the file's `(mtime, size)` with a single `stat()` call, virtually zero overhead when idle, reads any new command, and broadcasts it across all DDP ranks so every GPU stays synchronized.
* **`status.json`** (the heartbeat): written on rank 0 at most every 5 seconds (and immediately after any command), recording step, total steps, progress percentage, ETA, epoch, current loss, throughput, learning rate, GPU memory usage, and paused/stopped state.
* **`control_result.json`** and **`saved.json`**: written on rank 0 after executing a command or completing a requested save, so callers can see the exact checkpoint path or task summary.

`Control` also installs handlers for `SIGTERM`, `SIGINT`, and `SIGUSR1`. When a cluster scheduler warns that an allocation is about to end (or you interrupt a run cleanly), the signal is queued as a `save_and_stop` command, letting the trainer finish the current step, write a complete resumable checkpoint, and exit cleanly instead of dying mid-step.

## Supported live commands

Commands are executed safely at optimizer step boundaries:

* **`save` / `save_and_stop` / `stop`**: write a checkpoint immediately (respecting `training.save_what`), save and exit cleanly, or stop without saving.
* **`pause` / `resume`**: hold the training loop in a low-CPU polling wait at the next step boundary until resumed (or stopped).
* **`flush`**: drain buffered metrics from the [[training/logger | logger]] immediately (useful when inspecting fresh metrics in `RunDB`).
* **`set`**: retune training settings on the fly. Changing `lr` updates every optimizer param group *and* rescales each scheduler's `base_lrs` proportionally so the active decay curve continues smoothly from the new rate instead of jumping back on the next step. `weight_decay`, `max_steps` / `total_steps`, `gradient_clip_val`, `save_every_n_steps`, `accumulate_grad_batches`, `validate_every_n_steps`, `save_what`, and general dotted config paths are all supported.
* **`task`** (aliases `run_task`, `eval`, `evaluate`): run either a task already declared in the config (with optional field overrides) or a brand-new ad-hoc [[tasks/index | MatformerTask]], for example, firing an on-demand `static_model_analysis` or `activation_analysis` to inspect a sudden loss spike, using the same runner and logger as scheduled validations.

## Example

From Python, sending a command to a running job is a single call (and the GUI, CLI, and [[intro/agents_mcp | MCP]] expose the same actions through the job/training commands):

```python
from pathlib import Path
from matformer.training.control import send_command

run_dir = Path("logs/my_run_v1")
send_command(run_dir, "set", field="training.lr", value=1e-4)
send_command(run_dir, "task", type="static_model_analysis", name="mid_check")
send_command(run_dir, "save_and_stop", reason="manual checkpoint")
```
