---
title: Add a task
short_description: Write a custom MatformerTask, handle TensorDC layouts and caveats, and wire it into CLI, interactive mode, and training validation.
sources:
  - matformer/tasks/task.py
  - matformer/tasks/evaluation.py
---
# Add a task

Whenever you want to run a model over a dataset (or interactively on single prompts) and collect per-item outputs or an aggregated summary, write a [[tasks/index | MatformerTask]] rather than a one-off Python loop. Doing so gives you dataloader setup, `VirtualModel` compatibility, `RunDB` logging, JSONL/MDAT annotation, sweeps, mid-training validation scheduling, and interactive console support for free.

Here we write a task that measures next-token entropy and top-1 confidence on a dataset, logs a run summary, optionally saves per-example scores, and formats nicely in interactive mode, while calling out the practical caveats that trip people up the first time.

Save the file under `$PLUGIN_ASSETS/entropy_task.py` (automatically scanned by the [[components/registry | registry]]).

## 1. The configuration dataclass

Subclass [[file:matformer/tasks/task.py:TaskConfig | TaskConfig]] and register it under category `"task"`:

```python
from dataclasses import dataclass
from matformer.matformer_registry import registry
from matformer.tasks.task import TaskConfig


@registry.register_dataclass("task", "entropy_probe")
@dataclass
class EntropyTaskConfig(TaskConfig):
    temperature: float = 1.0
    high_entropy_threshold: float = 3.0
```

`TaskConfig` is a `MatformerMultiConfig`, so multiple tasks can coexist in one YAML. It already inherits `ref_data` (defaulting to `"test"` and linking to the `data:` section), `tokenizer`, `batch_preprocessors`, `batch_postprocessors`, `save_batch`, `save_summary`, `save_input_ids`, `save_attributes`, `flatten_dict`, and `presentation`.

> [!NOTE]
> **Caveat for data-free tasks**: if your task inspects the model itself and needs no dataset (like `static_model_analysis`), set `requires_data = False` on the task class **and** override `_ref_fields: ClassVar[dict] = {}` on its config dataclass, otherwise `MatformerConfigs` will try to resolve `ref_data: test` whenever a `data` section exists.

## 2. The task class

```python
import torch
import torch.nn.functional as F
from matformer.matformer_registry import registry
from matformer.tasks.task import MatformerTask


@registry.register("task", "entropy_probe", "default")
class EntropyTask(MatformerTask):
    def begin_task(self):
        super().begin_task()   # important: switches VirtualModel databank to ref_data
        self.reset()

    def reset(self):
        self.total_entropy = 0.0
        self.total_tokens = 0
        self.high_entropy_tokens = 0

    def process_batch(self, batch):
        with torch.no_grad():
            logits = self.model(batch)   # returns a TensorDC

        # Handle both PaddedTensor and UnpaddedTensor cleanly
        if logits.isPadded:
            padded_logits = logits.tensor.float() / self.config.temperature
            valid = ~logits.padding_mask
        else:
            padded = logits.pad()
            padded_logits = padded.tensor.float() / self.config.temperature
            valid = ~padded.padding_mask if hasattr(padded, "padding_mask") else torch.ones(
                padded_logits.shape[:2], dtype=torch.bool, device=padded_logits.device
            )

        probs = F.softmax(padded_logits, dim=-1)
        ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)   # (B, S)

        valid_ent = ent[valid]
        self.total_entropy += float(valid_ent.sum())
        self.total_tokens += int(valid_ent.numel())
        self.high_entropy_tokens += int((valid_ent > self.config.high_entropy_threshold).sum())

        # Per-item mean entropy: shape (B,) so save_batch splits it one row per sequence
        seq_ent = (ent * valid).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1)
        return batch, {"mean_entropy": seq_ent.cpu()}

    def compute(self):
        denom = max(self.total_tokens, 1)
        return {
            "mean_entropy": self.total_entropy / denom,
            "high_entropy_frac": self.high_entropy_tokens / denom,
            "tokens": self.total_tokens,
        }

    def present(self, rows):
        # Optional pretty text when driven interactively on a single prompt
        if not rows:
            return None
        val = rows[0].get("mean_entropy")
        return f"  Mean next-token entropy: {float(val):.3f} nats" if val is not None else None
```

## 3. Subtle caveats to keep in mind

* **Always return `(batch, result)` from `process_batch`**: `wrap_process_batch` unpacks a 2-tuple so `batch_postprocessors` and `save_batch` can see the batch (and count items via `len(batch)`). Returning only `result` will crash. If your task does not produce per-batch outputs (for example, a pure accumulator or plugin driver), return `(batch, None)`.
* **Always call `super().begin_task()`**: `MatformerTask.begin_task()` switches the [[components/stores | ActivationStore]] databank and rewinds it when running on a [[components/virtual-models | VirtualModel]]. Skipping `super()` silently breaks virtual-model evaluation.
* **Batch-sized splitting in `save_batch`**: when `save_batch: true`, `MatformerTask._split(result, len(batch))` splits any tensor or list whose leading dimension equals `len(batch)` into one record per sequence, and repeats scalars across all items in the batch. Returning a tensor of shape `(B, ...)` (like `seq_ent` above) ensures each item gets its own value rather than the whole batch tensor.
* **Don't expect `save_batch` to fire in interactive mode by default**: calling `task(single_batch)` sets `self.interactive = True` and `self.save_results = False` so interactive probing never pollutes output files unless you explicitly pass `save=True`.
* **Layout awareness (`TensorDC`)**: `wrap_process_batch` moves `batch` to `self.model.device` automatically, but the batch may arrive as an `UnpaddedTensor` (packed training layout), a `PaddedTensor`, or a `NormalTensor` (interactive single prompt). Calling `.pad()` or checking `isPadded` / `isUnpadded` keeps the task working across all three.
* **Batch pre/post-processors**: if you want reusable batch transforms or side-effect collectors (such as `BatchVectorCollector` pooling activations into a [[components/stores#vector-stores | VectorStore]]), subclass [[file:matformer/tasks/task.py:BatchProcessor | BatchProcessor]] (`process(self, batch, result=None)`) and pass it via `batch_preprocessors` or `batch_postprocessors` rather than duplicating code inside tasks.

## 4. Running the task standalone, interactively, or inside training

```yaml
task:
  - name: entropy_check
    type: entropy_probe
    ref_data: test
    temperature: 1.0
    save_batch: true
    flatten_dict: true

validation:
  - name: track_entropy
    ref_task: entropy_check
    every_n_steps: 500
```

* **Standalone over a dataset**: `python3 run_task.py --model hf://Qwen/Qwen3-0.6B --cfg entropy.yaml`
* **Interactively**: `python3 run_task.py --model hf://Qwen/Qwen3-0.6B --task entropy_probe -i`
* **Inside training**: adding the `validation:` block above logs `entropy_check/mean_entropy` and `entropy_check/high_entropy_frac` directly into `RunDB` every 500 steps, or you can trigger it on demand on a live training job through [[training/control | Control]].
* **From Python**: `summary = configs.instantiate("task", "entropy_check", model=model)()`
