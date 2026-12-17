---
title: Cluster
sources:
  - matformer/utils/slurm.py
  - matformer/utils/slurm.ini
  - matformer/dataclasses/slurm_dataclasses.py
---
# Cluster

Matformer integrates with SLURM through [[file:matformer/utils/slurm.py | slurm.py]], [[file:matformer/dataclasses/slurm_dataclasses.py:SlurmConfig | SlurmConfig]], and [[file:matformer/interface/commands/slurm.py:SlurmCommands | SlurmCommands]]. On hosts without SLURM, normal local execution is unaffected and cluster queries return empty results instead of raising.

SLURM queries prefer structured `--json` output (SLURM 22+) and fall back automatically to `scontrol -o`, `squeue -O`, `sinfo -o`, `sprio -o`, and `sacct -P` on older installations.

## First-time setup

Run the read-only discovery assistant on the login node:

```bash
python -m matformer.utils.slurm setup           # preview inferred slurm.ini (no jobs submitted)
python -m matformer.utils.slurm setup --apply   # write $PREFERENCES_ASSETS/slurm.ini
```

Discovery reads partitions, hardware architectures, GPUs, accounts/QOS (via `sacctmgr` when available), and local virtualenvs under `$VENV_ASSETS`, mapping `[venv.by_arch]` and `[venv.by_partition]` automatically. No probe or build job is ever queued unless you ask for it.

Per-partition overrides can be updated directly:

```bash
python -m matformer.utils.slurm configure_partition gpu_a100 time=04:00:00 cpus=8
```

To build a virtualenv for a specific partition or architecture (reusing the `uv`/venv installer from `fleet.py`):

```bash
# Same architecture as login node: runs locally (free)
python -m matformer.utils.slurm create_venv matformer_x86 partition=gpu_x86 bind=True

# Different architecture (e.g. aarch64 from an x86_64 login node): requires explicit opt-in
python -m matformer.utils.slurm create_venv matformer_arm partition=gpu_arm run_on_compute=True bind=True
```

Machine defaults live in [[file:matformer/utils/slurm.ini | matformer/utils/slurm.ini]] and are overridden by `$PREFERENCES_ASSETS/slurm.ini` (TOML format). Internal timeouts, cache TTLs, and limits are configurable via `MATFORMER_SLURM_*` variables in [[file:matformer/utils/env_variables.py | env_variables.py]].

## Configuring jobs (`SlurmConfig`)

Jobs accept SLURM settings in three ways, merged in order of precedence (`slurm.ini` < YAML `slurm:` < CLI/RPC overrides):

1. **YAML config** (`slurm:` top-level section, or nested under `training.slurm` / `task.<name>.slurm`):

```yaml
slurm:
  partition: gpu_a100
  nodes_count: 2          # integer or "auto"
  gpus_per_node: 2
  time: "04:00:00"        # walltime or "auto"
  requeue: true
  chain_depth: 2          # keep 2 sequential dependent jobs queued
```

Composing a cluster file works with both entry points:

```bash
python train_model.py --cfg model.yaml --cfg cluster.yaml
python train_model.py --cfg model.yaml --partition gpu_a100 --override slurm.time=04:00:00
python run_task.py --cfg eval.yaml --partition gpu_a100
```

2. **CLI / RPC**: `slurm.submit`, `slurm.preflight`, `slurm.probe`, `slurm.cancel`, `slurm.requeue`, `slurm.save`, `slurm.stop`, `slurm.setvar`.
3. **GUI**: When connected to a login-node server, the Training dialog appends `SlurmConfig` fields automatically (with live partition, GPU model, and virtualenv choices) and the **Cluster** page exposes jobs, queue, nodes, GPUs, node sets, partitions, environments, Doctor, Analyze, and Setup preview. Off-cluster, these fields are hidden.

## Walltime, checkpointing, requeue, and job chains

Each job gets an isolated directory under `$ASSETS/logs/slurm/jobs/<id>/` holding `job.sh`, `job.out`, `spec.json`, `control.json`, `status.json`, `saved.json`, and termination markers (`done.json`, `stopped.json`, `fatal.json`, `cancelled.json`).

- **Overlap guard**: `preflight` blocks submitting a second active job targeting the same `(project, run_name, sweep, save_dir)` unless chained with `depends_on` or explicitly forced (`allow_overlap=true`).
- **Walltime signal**: `#SBATCH --signal=B:USR1@<warn>` (clamped safely for short slots) fires a bash trap immediately while `srun` runs in the background, writes an atomic `save_and_stop` command to `control.json`, waits for the trainer to checkpoint and exit, and requeues only if the run has not finished.
- **Resume safety**: Resumed segments automatically strip `start_from_scratch=true` (and one-shot initial `checkpoint` paths once a checkpoint exists) so runs never restart from step 0.
- **Crash-loop protection**: Manual stops (`slurm stop`) and deterministic crashes (`crash_requeue = false` by default) write termination markers and never burn `max_requeues`.
- **Sequential chains**: Setting `chain_depth > 1` (capped by `chain_max`) queues dependent `afterany` segments sharing one runtime directory. The server's `maintain` tick tops up the chain as segments finish, and any completed (`done.json`) or fatal (`fatal.json`) segment cancels remaining pending successors immediately.

## Queue analysis and opt-in auto-tuning

`slurm analyze` combines queue wait time, SLURM estimated start time, `REASON` classification (`impossible`, `blocked_capacity`, `blocked_priority`, `blocked_reservation`, `blocked_dependency`), `sprio` priority factors, and current free hardware shapes (`slurm shapes`).

An optional active optimizer (`[autotune]` in `slurm.ini`, **disabled by default**: `enabled = false`) can step a long-waiting pending job down a fallback ladder (`time` -> `nodes` -> `gpus`) after `max_wait_sec`:

```toml
[autotune]
enabled = false
auto_spend = false        # guardrail: never exceed original GPU-hour budget or change partition
max_wait_sec = 1200
ladder = ["time", "nodes", "gpus"]
time_steps = ["04:00:00", "02:00:00", "01:00:00", "00:30:00"]
min_time = "00:30:00"
min_nodes = 1
min_gpus = 1
max_adjustments = 3
```

Auto-tuning can also be enabled per job (`autotune: true` in `SlurmConfig`). Before swapping a pending job, it re-checks that the job has not started running, enforces the `auto_spend` budget guardrail, and logs every evaluation and adjustment to `tuning_log.jsonl` (readable via `slurm autotune_report`). Preview planned actions at any time with `slurm maintain` (dry-run by default).

The full command list is generated in [[tools/commands | Commands]].
