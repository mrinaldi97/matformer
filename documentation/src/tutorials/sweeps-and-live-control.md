---
title: Sweeps and live training supervision
short_description: Preview and filter hyperparameter sweeps from YAML, monitor RunDB, and steer a live training run with Control.
sources:
  - matformer/matformer_configs.py
  - matformer/training/control.py
  - matformer/utils/run_db.py
---
# Sweeps and live training supervision

Running a grid of experiments usually involves copy-pasting YAML files, accidentally overwriting checkpoints from an earlier run, or killing a 12-hour job just because the learning rate was slightly too high. This short tutorial shows how Matformer's [[components/configuration#sweeps | sweeps]] and [[training/control | Control]] handle both cleanly.

## 1. Declare a sweep in one YAML

Start from any working training config (say `base.yaml`) and create a tiny wrapper file `lr_sweep.yaml` using `includes:` and `|`:

```yaml
includes:
  - base.yaml

training:
  project_name: lr_study
  run_name: tiny_exp
  checkpoint_name: tiny_exp
  lr: 1e-3 | 5e-4 | 2e-4
  weight_decay: 0.01 | 0.1
```

You can also inject a sweep directly from the command line without touching any file:

```bash
python3 train_model.py --cfg base.yaml --override 'training.lr=1e-3|5e-4|2e-4'
```

## 2. Preview before running, and run a single point

Never launch a large grid blind. `--sweeps` prints every combination in the Cartesian product with its 1-based index and generated short name, without loading a model:

```bash
python3 train_model.py --cfg lr_sweep.yaml --sweeps
```

To smoke-test just point 2, or run only the `5e-4` points, filter with `--sweep`:

```bash
python3 train_model.py --cfg lr_sweep.yaml --sweep 2
python3 train_model.py --cfg lr_sweep.yaml --sweep "*lr-5e-4*"
```

Each point automatically gets its own scoped `run_name` and `checkpoint_name` (and its own sweep folder under `$CHECKPOINT_ASSETS/lr_study/.../sweeps/`), so runs never clobber one another.

## 3. Steer a running job with `Control`

Suppose point 1 is 30% through training and you notice the loss oscillating. Instead of killing the job, send commands to its [[training/control | Control]] mailbox (`$LOG_ASSETS` / the run's log folder, or directly through the server/GUI/MCP `train.control` / `jobs.control` commands):

```python
from pathlib import Path
from matformer.training.control import read_json, send_command

run_dir = Path("checkpoints/logs/tiny_exp_lr-1e-3_weight_decay-0.01_v1")

# Check the latest heartbeat (step, loss, lr, speed, GPU memory, ETA)
print(read_json(run_dir / "status.json"))

# Lower the learning rate smoothly (rescales the scheduler's base_lrs too)
send_command(run_dir, "set", field="training.lr", value=3e-4)

# Run an ad-hoc weight health check mid-training without restarting
send_command(run_dir, "task", type="static_model_analysis", name="mid_weights")

# Or pause / resume / save cleanly before an allocation ends
send_command(run_dir, "pause")
send_command(run_dir, "resume")
send_command(run_dir, "save_and_stop", reason="looks converged")
```

All ranks pick up the command together at the next optimizer step boundary, write the outcome to `control_result.json`, and keep your `RunDB` metrics and checkpoints completely intact.
