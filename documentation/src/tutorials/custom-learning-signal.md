---
title: Custom learning signals and curriculum training
short_description: Implement a custom LearningSignal, combine objectives with multitask or stochastic curriculum selectors, and add auxiliary losses.
sources:
  - matformer/training/learning_signals/learning_signals.py
  - matformer/training/learning_signals_selectors/learning_signals_selectors.py
  - matformer/matformer_wrapper.py
---
# Custom learning signals and curriculum training

One of the cleanest design choices in Matformer is that [[components/wrapper | MatformerModelWrapper]] has no idea *what objective* you are training with. Causal language modeling, masked language modeling, classification, multi-layer probing, and sparse autoencoder reconstruction all run through the exact same `training_step` because every objective is factored into a [[training/learning-signals | LearningSignal]] chosen by a `LearningSignalSelector`.

In this tutorial we build a custom `LearningSignal` (causal LM with a label-smoothing + z-loss regularizer injected through `CachedStuff.additional_losses`), combine it with masked language modeling using the built-in `stochastic` curriculum selector, and write a custom metadata-routing `LearningSignalSelector`.

## 1. Writing a custom `LearningSignal`

Put this file in `$PLUGIN_ASSETS/zloss_signal.py`. A `LearningSignal` implements four pieces:

1. `prepare_inputs(batch) -> (input_sequence, metadata)`
2. `model_kwargs(metadata) -> dict` (forwarded straight into `model(...)`, e.g. `{"is_causal": True}`)
3. `select_targets(predictions, batch, metadata) -> (flat_preds, flat_targets)`
4. `loss_function(predictions, targets)` plus an optional `post_loss(loss, predictions, targets)` hook for logging.

The trickiest part of writing a learning signal from scratch is handling both `PaddedTensor` and `UnpaddedTensor` (packed training sequences) without introducing padding bugs or cross-document leakage. The base class's `self._flatten(predictions, targets, masks=...)` handles the flattening and pad-masking for you, while `cu_seqlens` tells you where packed sequences start and end:

```python
import torch
import torch.nn.functional as F
from matformer.dataclasses.tensors_dataclasses import UnpaddedTensor
from matformer.matformer_registry import registry
from matformer.training.learning_signals.learning_signals import LearningSignal
from matformer.utils.matformer_cache import AdditionalLoss


@registry.register("learning_signal", "causal_zloss", "default")
class CausalZLossSignal(LearningSignal):
    def __init__(self, wrapper=None, config=None, **kwargs):
        super().__init__(wrapper=wrapper, config=config, **kwargs)
        self.z_weight = 1e-4

    def prepare_inputs(self, batch):
        # Nothing to corrupt for causal LM; keep the raw token batch as input
        return batch, {}

    def model_kwargs(self, metadata):
        return {"is_causal": True}

    def select_targets(self, predictions, batch, metadata):
        if isinstance(predictions, UnpaddedTensor):
            # In a packed UnpaddedTensor, shift by 1 and mask out sequence boundaries via cu_seqlens
            logits = predictions.tensor[:-1]
            targets = batch.tensor[1:]
            cu = predictions.cu_seqlens_device(logits.device, torch.long)
            boundary = torch.zeros(logits.shape[0], dtype=torch.bool, device=logits.device)
            # Positions right before each sequence boundary must not predict the next document's token 0
            ends = cu[1:-1] - 1
            boundary[ends] = True
            valid = ~boundary
            return logits[valid], targets[valid]

        # PaddedTensor / NormalTensor path: standard next-token shift
        pad_id = getattr(getattr(self.configs, "tokenizer", None), "pad_token_id", 0) or 0
        logits = predictions.tensor[:, :-1, :].reshape(-1, predictions.tensor.size(-1))
        targets = batch.tensor[:, 1:].reshape(-1)
        valid = targets != pad_id
        return logits[valid], targets[valid]

    def loss_function(self, predictions, targets):
        ce = F.cross_entropy(predictions.float(), targets.long(), label_smoothing=0.05)
        # Emit logit z-loss as an AdditionalLoss so the wrapper logs it separately under train/aux_loss
        log_z = torch.logsumexp(predictions.float(), dim=-1)
        z_loss = self.z_weight * log_z.pow(2).mean()
        self.wrapper.cache.additional_losses.append(AdditionalLoss("z_loss", z_loss))
        return ce

    def post_loss(self, loss, predictions, targets):
        with torch.no_grad():
            acc = (predictions.argmax(dim=-1) == targets).float().mean()
            self.log("train/causal_acc", acc, prog_bar=True)
```

Notice how clean `CachedStuff.additional_losses` makes auxiliary objectives: `loss_function` returns only the main cross-entropy loss (logged as `train/loss`), while `z_loss` is automatically logged as `train/z_loss`, summed into `train/aux_loss`, added to the backward pass, and cleared at the end of the step.

## 2. Combining objectives with `multitask` or `stochastic` curriculum

By default, `training.learning_signal_selector` is `"single"`, which uses only the first entry of `training.learning_signals`. Switching to `"multitask"` runs every listed signal on every batch and sums their losses; switching to `"stochastic"` samples one signal per step according to a curriculum schedule.

For example, training a hybrid bidirectional/causal model that starts mostly masked (80% MLM, 20% our `causal_zloss`), gradually shifts toward causal generation, and finishes with an even 50/50 mix during the last 2,000 steps:

```yaml
training:
  ref_data: train
  learning_signal_selector: stochastic
  learning_signals: [causal_zloss, masked]
  selector_config:
    curriculum: true
    weights_start: [0.2, 0.8]
    weights_end: [0.8, 0.2]
    final_steps: 2000
    final_weights: [0.5, 0.5]
```

Because each signal passes its own `model_kwargs` (`{"is_causal": True}` vs `{"is_causal": False}`), the exact same transformer backbone seamlessly switches between causal and bidirectional attention from step to step.

## 3. Writing a custom routing `LearningSignalSelector`

What if different examples in your stream carry different objectives, say a mixed corpus where documents tagged `metadata["mode"] == "masked"` should train with MLM and everything else with `causal_zloss`? Subclass [[file:matformer/training/learning_signals_selectors/learning_signals_selectors.py:LearningSignalSelector | LearningSignalSelector]]:

```python
from matformer.matformer_registry import registry
from matformer.training.learning_signals_selectors.learning_signals_selectors import LearningSignalSelector


@registry.register("learning_signal_selector", "by_metadata", "default")
class MetadataRoutingSelector(LearningSignalSelector):
    def populate_learning_signals(self):
        self.by_name = {
            name: self._create_signal(name)
            for name in self.configs.training.learning_signals
        }
        self.learning_signals = list(self.by_name.values())

    def pick(self, batch, batch_idx):
        meta = (batch.attributes.get("metadata") or [None])[0] or {}
        chosen = meta.get("mode")
        if chosen in self.by_name:
            return [self.by_name[chosen]]
        return [self.learning_signals[0]]
```

Then set `learning_signal_selector: by_metadata` and `keep_metadata: true` in your data section. Because `self.learning_signals` is populated with all candidates, even the [[training/trainer#the-memory-probe | memory probe]] automatically cycles through every signal in your selector when sizing `batch_size: auto`.
