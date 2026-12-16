---
title: Logging
short_description: Unified logging architecture, custom logger backends, scoped loggers, and the SQLite RunDB.
sources:
  - matformer/training/logger/base.py
  - matformer/training/logger/sqlite.py
  - matformer/training/logger/writers.py
  - matformer/utils/run_db.py
category_docs: [logger]
---
# Logging

Logging in Matformer follows the same modular philosophy as the rest of the framework: neither [[training/trainer | MatformerTrainer]], [[components/wrapper | MatformerModelWrapper]], nor [[tasks/index | MatformerTask]] knows where metrics, task summaries, or per-item records end up. Everything flows through a single dispatcher, [[file:matformer/training/logger/base.py:MatformerLogger | MatformerLogger]], which fans out to whatever backends are enabled in the configuration (and registered in the [[registry_category:logger | `logger`]] category of the registry).

```yaml
training:
  logger: [sqlite, tqdm]
```

## MatformerLogger and the step lifecycle

`MatformerLogger` separates its attached components into two kinds: **backends** (persistent or in-memory writers) and **progress bars** (anything exposing a `buffer` method, such as `tqdm`).

During a training step, the wrapper, learning signals, plugins (via `cache.additional_logs`), and the trainer all call `logger.log(key, value, step=..., prog_bar=...)`. Values are accumulated into a single row for the current step (detaching tensors automatically) and, when `prog_bar=True`, forwarded to the progress bar buffer. When the optimizer step finishes, `advance()` flushes the complete row to every backend in one shot and increments the step counter. `flush()` emits the current row without advancing, `drain()` additionally flushes each backend's internal buffers to disk, `reset()` resets progress bars between epochs, and `close()` flushes and closes everything cleanly.

The same logger also owns **task execution logging**: when a [[tasks/index | MatformerTask]] runs (either during validation or standalone), it brackets its work with `start_task(task, step=..., epoch=..., phase=...)` and `finish_task(handle)`, writes end-of-task metrics via `log_summary(...)`, and, when `save_batch: true`, emits per-item outputs via `log_records(...)`. That keeps training curves, periodic evaluations, model diagnostics, and dataset annotations aligned under a single interface.

### Scoped loggers

Sometimes a training run launches nested inner runs, for instance, [[registry:task.sandbox_train | `sandbox_train`]] running probe fine-tunes inside a validation step. Calling `logger.scoped("prefix")` returns a lightweight `_ScopedLogger` that prefixes every logged key and task name with `prefix/` and tracks its own `prefix/step`, without advancing the parent trainer's step counter or closing the parent backends when the inner run finishes.

## Writing a custom backend (`LoggerBackend`)

Every persistent backend inherits from [[file:matformer/training/logger/base.py:LoggerBackend | LoggerBackend]] and registers itself with `@registry.register("logger", "<name>", "default")`.

`LoggerBackend` handles two recurring distributed-training concerns for you:

* **Rank-0 gating**: `self._zero` is `True` only on global rank 0 (or in non-distributed runs), so backends avoid duplicate writes automatically.
* **Distributed record gathering**: `LoggerBackend.gather_records(records)` gathers per-rank record lists onto rank 0 via `torch.distributed.gather_object` before writing, returning `None` on non-zero ranks.

A subclass only needs to override the hooks it cares about, `log(metrics, step)`, `log_hyperparameters(configs)` (using `flatten_configs(configs)` to turn a `MatformerConfigs` tree into `section/entry/field` keys), `log_summary(...)`, `log_records(...)`, `flush()`, and `close()`. Backends that integrate with Lightning Fabric can also implement `build_fabric_logger(training_configs)`.

## Built-in backends and the RunDB

Out of the box, Matformer registers six backends under [[registry_category:logger | `logger`]]:

* **`sqlite`** (default): writes runs, flattened hyperparameters, step metrics, task executions, task summaries, and per-item records into a single WAL-mode SQLite database (`$LOG_ASSETS/matformer.db`, or `training.log_db`). Writes are buffered in memory and committed in batches so logging adds negligible overhead, while the server, CLI, GUI, and [[intro/agents_mcp | MCP]] can read live runs concurrently through [[file:matformer/utils/run_db.py:RunDB | RunDB]] without parsing ad-hoc log files.
* **`tqdm`**: terminal progress bar (rank 0 only) displaying buffered `prog_bar=True` metrics.
* **`wandb`**: integrates Weights & Biases through Fabric's `WandbLogger`, including scoped step metrics for nested runs.
* **`jsonl`**: writes plain-text JSONL (`run.jsonl`, `meta.json`, `config.json`, `summary.jsonl`, `records.jsonl`) in training mode, or streams task annotations to an explicit file path.
* **`mdat`**: writes task records directly into an [[data/mdat | MDAT]] dataset (including compact `keys_only` label outputs).
* **`memory`**: keeps task summaries and records in Python memory for programmatic scripts and tests.

### Reading runs programmatically

When using the default `sqlite` backend, `RunDB` provides a clean read API over the database (covering the `runs`, `parameters`, `metrics`, `task_runs`, `task_summaries`, and `task_records` tables):

```python
from matformer.utils.run_db import RunDB

with RunDB("$LOG_ASSETS/matformer.db") as db:
    run = db.resolve("my-project/my-run")
    params = db.parameters(run["id"])
    curves = db.metrics(run["id"])        # {key: [[step, value], ...]}
    tasks = db.task_runs(run["id"])       # every validation / analysis execution
    summaries = db.summaries(run["id"])   # structured end-of-task summaries
```

### Standard metric namespaces

During training, the wrapper logs `train/loss`, `train/aux_loss` (plus individual `train/<name>` terms from `cache.additional_losses` and `cache.additional_logs`), learning-signal metrics from `post_loss`, `lr` / `lr0`..., and exception counters (`train/skipped_oom`, `train/EXCEPTIONS`). The trainer adds throughput metrics under `speed/*` every `log_speed_every_n_steps` steps. Validation and [[training/analysis | analysis tasks]] log their summaries under their task name (`weights/*`, `activations/*`, `gradients/*`, `diagnostics/*`, `profile/*`) linked to the exact `(step, epoch)` row in `task_runs`.
