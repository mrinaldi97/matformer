---
title: Model and activation analysis
short_description: Inspect weight spectra, activation distributions, gradients, module diagnostics, and component timings.
sources:
  - matformer/tasks/analysis.py
  - matformer/utils/tensor_stats.py
  - matformer/utils/profiling.py
---
# Model and activation analysis

When a training run diverges, stalls, or starts producing NaNs, a scalar loss curve rarely tells you *where* inside the network things went wrong. Matformer includes two built-in [[tasks/index | analysis tasks]], [[registry:task.static_model_analysis | `static_model_analysis`]] and [[registry:task.activation_analysis | `activation_analysis`]], that can be run standalone on a checkpoint, scheduled periodically as `validation:` entries, or triggered on demand in the middle of a training run without altering the training loop.

## Shared tensor statistics

Both analysis tasks, `TensorDC.stats()`, and `ParameterEditor.stats(name)` share a single implementation: [[file:matformer/utils/tensor_stats.py:compute_tensor_stats | compute_tensor_stats(tensor)]]. Across multiple batches or parameter groups, [[file:matformer/utils/tensor_stats.py:RunningStats | RunningStats]] combines per-tensor dictionaries using weighted means, combined standard deviations, and exact min/max tracking while safely skipping non-finite values so one corrupted tensor does not poison the aggregate.

The statistics cover seven groups:

| Group | Fields |
|-------|--------|
| Distribution | `mean`, `var`, `std`, `skewness`, `kurtosis`, `min`, `max`, quantiles (`1%`, `50%`, `99%`, sampled safely on huge tensors) |
| Magnitude | `abs_mean`, `abs_max`, `rms`, `l1_norm`, `l2_norm` |
| Sparsity | `zero_fraction`, `sparsity_1e-6`, `sparsity_1e-3` |
| Outliers | `outlier_threshold`, `outlier_fraction`, `max_abs_z`, `outlier_vectors` (controlled by `outlier_sigma`, default `6.0`) |
| Per-token geometry | `vector_norm_mean/std/min/max`, `vector_norm_p50/p90/p99`, `vector_max_abs_mean/max`, `top1/top2/top5/top10_share` |
| Spectrum (2-D) | `frobenius`, `nuclear_norm`, `spectral_norm`, `stable_rank`, `effective_rank`, `effective_rank_centered`, `condition_number` |
| Health | `shape`, `numel`, `nonfinite`, `nonfinite_fraction` |

Computing singular values on gigantic embedding tables or every activation batch can be expensive, so the `spectral` option accepts `"auto"` (compute SVD only below the configured element threshold, the default for weights), `"always"`, or `"never"` (the default for activations).

## `static_model_analysis`

[[registry:task.static_model_analysis | `static_model_analysis`]] inspects the model's weights directly without running a forward pass (`requires_data = False`), making it very cheap to schedule as a periodic weight-health check during training:

```yaml
task:
  - name: weights
    type: static_model_analysis
    per_parameter: true
    gradients: true       # also summarize parameter.grad when present
    spectral: auto
    include: []           # optional fnmatch globs on stable parameter names
    exclude: []
    families: []          # optional filter: attention, mlp, norm, embedding, head, other
```

Every parameter is addressed by its [[components/matformer-module#parameterrenamer | stable name]] and tagged with its layer index and architectural family (`attention`, `mlp`, `norm`, `embedding`, `head`, `other`). The summary reports model-, family-, and layer-level parameter/byte totals (trainable vs. frozen) alongside aggregated and optional per-parameter `weights/*` and `gradients/*` statistics.

## `activation_analysis`

[[registry:task.activation_analysis | `activation_analysis`]] runs a dataset (or interactive prompts) through the model and traces the output of every socket-holding module, automatically excluding padding tokens:

```yaml
task:
  - name: activations
    type: activation_analysis
    ref_data: test
    learning_signal: null     # null mirrors the model's own learning_signal_selector
    gradients: true
    outlier_sigma: 6.0
    record_outliers: true     # log individual outlier tokens (with decoded text)
    spectral: never
    module_logs: true
    profile: true             # component-level timing and CUDA memory
```

Three features make it especially useful during live training:

* **Non-destructive gradient inspection**: when `gradients: true`, it differentiates the learning-signal loss via `torch.autograd.grad`, computing global and per-parameter gradient norms and statistics without touching the trainer's live `.grad` buffers.
* **Outlier token tracking**: with `record_outliers: true` (or in interactive mode), any token whose activation norm exceeds `mean + outlier_sigma * std` is recorded with its module name, token index, norm, max-abs value, and decoded text.
* **Module-specific diagnostics (`_log()`)**: any module, for example, a recurrent sequence mixer tracking gate saturation or decay rates, can implement a `_log()` method. With `module_logs: true`, the wrapper turns on `module._diagnostics` for the duration of the task and aggregates the returned metrics under `diagnostics/*`.

### Component profiling

When `profile: true`, [[file:matformer/utils/profiling.py:ComponentProfiler | ComponentProfiler]] attaches lightweight forward hooks for the duration of the task only (zero overhead during normal training), groups calls by architectural component (`embedding`, `attention`, `mlp`, `norm`, `head`, `block`), and reports wall time / CUDA event time (`seconds`, `fraction`, `mean_ms`, `max_ms`) and CUDA allocator deltas under `profile/*`. Set `profile_per_module: true` if you need per-layer granularity.

## Running an analysis mid-training

Both tasks write their results through the standard [[training/logger | MatformerLogger]] into the same `RunDB` `task_runs` / `task_summaries` tables as any validation task. Even if you did not declare them in your training YAML, [[training/control | Control]] lets you trigger either one on a live training job without interrupting or restarting it:

```text
train.task  {"id": "<job>", "type": "activation_analysis", "name": "extra",
             "fields": {"ref_data": "test", "profile": true}}
```
