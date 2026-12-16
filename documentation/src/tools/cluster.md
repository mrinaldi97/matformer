---
title: Cluster
sources:
  - matformer/utils/slurm.py
  - matformer/utils/slurm.ini
---
# Cluster

[[file:matformer/utils/slurm.py | matformer/utils/slurm.py]] provides [[file:matformer/utils/slurm.py:SlurmCommands | SlurmCommands]], the interface used by the command line, the [[tools/server | server]] and the GUI to submit and monitor jobs. A job directory contains `job.sh`, `job.out`, `spec.json`, `control`, `status.json` and `saved.json`.

The module covers cluster state, allocations, environments, submission, cancellation, requeue, logs, status and diagnostics. On a host without SLURM, calls return empty tables and a note instead of raising.

Settings are read from [[file:matformer/utils/slurm.ini | matformer/utils/slurm.ini]] and from [[env_vars:MATFORMER_ASSETS | $CONFIG_ASSETS]]/slurm.ini. The command line is `python -m matformer.utils.slurm <line>`, and `python -m matformer.utils.slurm run <spec.json>` is the entry point used inside an allocation.

The method list is generated in [[tools/commands | Commands]].
