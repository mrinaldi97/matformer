# Skill: Write a Custom Task (SCOP2)

Pointer guide for writing custom `MatformerTask` subclasses for evaluation, dataset annotation, interpretability sweeps, or mid-training validation.

## Docs to Read First
- `docs(action="read", path="tasks/index")`
- `docs(action="read", path="tutorials/add-a-task")`
- `docs(action="read", path="training/logger")` (for `task_runs`, `task_summaries`, `task_records`)

## Implementation Checklist & Caveats
1. **Check existing tasks first:** `registry(action="inspect", category="task")` (`forward`, `evaluation`, `generation`, `masking`, `sandbox_train`, `static_model_analysis`, `activation_analysis`).
2. **Where to place custom code:** `$MATFORMER_ASSETS/extra_plugins/<my_task>.py`, then `registry(action="rescan")` and `server(action="restart")`.
3. **Config dataclass:** Subclass `TaskConfig` (`matformer/tasks/task.py`) + `@registry.register_dataclass("task", "<variant>")`.
   - `TaskConfig` already sets `_ref_fields = {"ref_data": "data"}` and `_linked_fields = ["tokenizer"]`.
   - If your task needs NO dataset (`requires_data = False` on the task class), override `_ref_fields: ClassVar[dict] = {}` on the config so `ref_data: test` is not required.
4. **Task class:** Subclass `MatformerTask` + `@registry.register("task", "<variant>", "default")`.
   - Constructor signature accepted by registry/configs: `(config, model=None, num_devices=None, logger=None, trainer=None)`. Always call `super().__init__(...)`.
   - **`process_batch(self, batch)` MUST return `(batch, result)`** — returning only `result` breaks `wrap_process_batch`! Return `(batch, None)` if nothing should be saved per batch.
   - **`batch` is a `TensorDC` already moved to `model.device`** by `wrap_process_batch`. Respect `UnpaddedTensor` vs `PaddedTensor` (`batch.pad()` / `batch.unpad()`).
   - **Lifecycle:** override `begin_task()` / `end_task()` (always call `super()` so `VirtualModel` switches databanks cleanly!), `compute() -> dict` for run-level summary, `reset()`/`clear()` to clear state between runs, and `present(rows) -> str | None` for custom interactive rendering.
   - **Record splitting (`save_batch: true`):** `MatformerTask._split(result, len(batch))` splits batch-sized tensors/lists/dicts into one record per item. `save_following_attributes` is not implemented yet (raises `NotImplementedError`).
   - **Interactive vs full run:** `task()` calls `run()` (loops over `self.dataloader`, opens `task_runs` row, logs summary); `task(batch, save=False)` runs interactively on one batch with `self.interactive = True` and `self.save_results = save`.
   - **Batch pre/post-processors:** Subclass `BatchProcessor` (`process(batch, result=None)`) for reusable batch transforms or side-effect collectors (e.g. `BatchVectorCollector`).
   - **Mid-training validation:** Any registered task can be referenced by a `validation:` entry (`every_n_steps`, `every_percent_steps`, `every_n_epochs`) or triggered live via `Control` (`train.task`). Check `self.is_training` (`self.trainer is not None`) if behavior differs inside training.
