# Skill: Learning Signals & Selectors (SCOP2)

Pointer guide for combining built-in objectives or implementing custom `LearningSignal` / `LearningSignalSelector` classes.

## Docs to Read First
- `docs(action="read", path="training/learning-signals")`
- `docs(action="read", path="tutorials/custom-learning-signal")`
- `docs(action="read", path="components/wrapper")`
- `docs(action="read", path="components/cache")` (`additional_losses` & `storage`)

## Built-in Signals & Selectors
- Check live registry first:
  - `registry(action="inspect", category="learning_signal")` (`autoregressive`, `masked`, `sequence_classification`, `token_classification`, `multiprobe_ls`, `sae_training`)
  - `registry(action="inspect", category="learning_signal_selector")` (`single`, `multitask`, `stochastic`)
- Note: `training.learning_signals` is a list, but `single` uses only the first entry — set `learning_signal_selector: multitask` (sum losses) or `stochastic` (weighted/curriculum sampling via `selector_config`) when using multiple signals.

## Writing a Custom Learning Signal & Caveats
1. Reference `matformer/training/learning_signals/masked.py` or `tutorials/custom-learning-signal` as templates.
2. Subclass `LearningSignal` (`matformer/training/learning_signals/learning_signals.py`) and register with `@registry.register("learning_signal", "<name>", "default")`.
3. Implement the 4-stage pipeline called by `MatformerModelWrapper.training_step`:
   - `prepare_inputs(batch) -> (input_sequence, metadata)`
   - `model_kwargs(metadata) -> dict` (e.g. `{"is_causal": True}` or `{"return_type": "hidden"}`)
   - `select_targets(predictions, batch, metadata) -> (flat_preds, flat_targets)`
   - `loss_function(predictions, targets)` + optional `post_loss(loss, predictions, targets)` hook for logging via `self.log(...)`.
4. **Packed `UnpaddedTensor` caveat:** Use `self._flatten(predictions, targets, masks=...)` for aligned token objectives; for shifted causal objectives on `UnpaddedTensor`, mask out sequence boundary positions using `predictions.cu_seqlens_device(device, torch.long)` so one document never predicts the next document's first token.
5. **Auxiliary losses:** Push extra loss terms to `self.wrapper.cache.additional_losses` as `AdditionalLoss(name, tensor)` — the wrapper logs `train/<name>` + `train/aux_loss`, adds them to total loss, and clears the list automatically.
6. **Custom routing/curriculum:** Subclass `LearningSignalSelector` implementing `populate_learning_signals()` (populate `self.learning_signals` so `memory_probe` tests every signal!), optional `pre_step(batch)`, and `pick(batch, batch_idx) -> list[LearningSignal]`.
7. Place under `$MATFORMER_ASSETS/extra_plugins/`, then run `registry(action="rescan")` and `server(action="restart")`.
