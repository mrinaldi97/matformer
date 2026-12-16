---
title: MatformerWrapper
sources:
  - matformer/matformer_wrapper.py
  - matformer/plugins/plugin_manager.py
---
# MatformerWrapper

The ModelWrapper contains methods to load checkpoints, weights as well as everything required to train the model.
Some of the training procedure itself, however, is not hard-coded into the Wrapper but is handled through another class,
called [[training/learning-signals | LearningSignal]]. The LearningSignal is the one containing the actual preparation of the inputs
(ex. masking for Bert-like models) and the selection of targets for the loss function.

For more complex scenario, it is possible to use a "[[LearningSignalSelector]]", another class that select the correct LearningSignal according
to specific criteria step by step (ex. to randomly mix more LearningSignal(s) or to correctly route the data according
to info present in the batch's metadata.)
The LearningSignal, LearningSignalSelector and the model class are all accessed through the [[components/registry | MatformerRegistry]].

[[MatformerModelWrapper]] is one of the most important components of the architecture: any [[MatformerModel]] must be wrapped inside the ModelWrapper to enable frameworks' functionalities. MatformerModelWrapper inherits from [[components/matformer-module | MatformerModule]] and [[file:matformer/plugins/plugin_manager.py:PluginManager | PluginManager]], which means that [[components/plugins | Plugins]], a fundamental feature of Matformer, are managed by the Wrapper.
Any model executed or trained by matformer is initialized inside the wrapper, and its reference is stored as `self.model`.
The Wrapper is also responsible for the handling of [[components/virtual-models | VirtualModels]], that is, models that are not executed live but whose activations are rather retrieved from an activation store, which is a useful feature for interpretability, distillation or model's debugging. To understand VirtualModels, the activation store and how the wrapper is able to switch from "live" to "virtual" `runtime_mode`, please see the [[components/virtual-models | VirtualModels]] section.

In the `__init__`, after having initialized plugins and the eventual virtualmodel, the model is created and the [[registry_category:tokenizer | tokenizer]] attached. If the wrapper is initialized in training mode (the [[components/configuration | MatformerConfigs]] contains a "training" section), the [[training/learning-signals | LearningSignal]] is initialized, and models' weight are [[file:matformer/utils/initialization.py | initialized]] and, if necessary, some of them may be frozen according to the "freeze" config (see: [[training/wrapper#freezing | Freezing]]).
Because any forward pass to a Matformer model will pass from the MatformerModelWrapper makes sure that any tensor passed to the forward will be wrapped in a [[components/tensors | TensorDC]] before getting inside the model. Thanks to this, Matformer's neural network modules don't have to worry about the tensor being a TensorDC or not: plain `torch.Tensor` will never pass the barrier of the MatformerModelWrapper's forward.
The MatformerModelWrapper is responsible for the inner part of the training step, the one called by the [[training/trainer | MatformerTrainer]].

## Training step

1. Check if the batch's [[components/tensors | TensorDC]] has the special attribute "worker_has_finished" set to True. In this case, loss is immediately set to 0.0; this is necessary when ranks get out of sync during distributed training, for example when a GPUs exhaust the training data while other GPUs are still busy.
2. LearningSignalSelector is asked for the list of active learning signals, and they are used to compute the loss. Check [[training/learning-signals | the learning signals]] for detail!
3. Loss is logged
4. The wrapper then reads two lists of the [[components/cache | CachedStuff]]: every `AdditionalLoss` in `cache.additional_losses` is logged under its own name and summed into the loss (also as `train/aux_loss`), and every number in `cache.additional_logs` is logged.
5. Learning rate is logged
6. Total loss is returned.

The whole training step is guarded by a try except block. If an Exception is found, particularly if this step got OOM, the current batch is skipped and gradients cleared. It is a dirty workaround, but it may be helpful to avoid a catasthrophic training run loss if just few batch errors out. Clearly, it must be thought as a workaround that breaks training correctness: it is duty of the user to decide how many failed training steps can be tolerated. [[dataclass:training.default | strict_steps]] disables the workaround.

## Model loading

The wrapper is also the entry point for loading models, either for inference or for finetuning / inheriting of weights.
The loading system is very flexible and will be explained in two steps, here and in the [[loading/checkpoint-holder | CheckpointHolder]] documentation page.
the [[file:matformer/matformer_wrapper.py:load_model | load_model function]] builds a model from scratch and returns it to the caller.

This function can create a model in different ways:

- If you provide just a [[components/configuration | MatformerConfigs]] object, it creates a fresh model ready for training
- If you provide a path OR a [[loading/checkpoint-holder | CheckpointHolder]], the config and models are loaded from the checkpoint (with the term 'checkpoints' we intend also published weights, such as HuggingFace repositories);
- If you provide BOTH (path/checkpointholder) + configs, what happens is that the config is at first initialized from the path and then overriden with the fields provided with the configs argument. This is particularly useful to train derived models, for example a classification fine-tuning starting from a pre-trained language model. The sections that are inherited from the base checkpoint can be chosen with the `inherit_sections` argument.

After the weights are loaded or initialized, the wrapper checks for the presence of the "weights" section in the [[components/configuration | MatformerConfigs]]; if this section is set, it allows to load full or partial weights from arbitrary many other models. This is helpful for experimental settings, as it allows to perform model stiching.

`load_model` returns a dictionary:

```python
result = load_model(path="repo/or/file", configs=configs, map_location="cpu")
model = result["model"]
configs = result["configs"]
missing, unexpected = result["missing"], result["unexpected"]
```

The [[training/trainer | trainer]] uses the returned configs because a checkpoint can add sections. The missing and unexpected keys are part of the load report. `additional_weights_results` contains one entry per extra weight source.

<a id="freezing"></a>
## Freezing

When fine-tuning a pre-trained model or training a mounted plugin (such as a probe or a sparse autoencoder) it is possible to freeze specific components of the model. [[dataclass:training.default | training.freeze]] and `training.unfreeze`, or a nested `freeze_config` block can be used to set which parameters should receive gradient. The wrapper resets all parameters to trainable, applies every rule in `freeze` first, and then applies every rule in `unfreeze`.

```yaml
training:
  freeze: ["backbone"]     # or ["all"]
  unfreeze: ["plugin:classification"]
```

Each entry in `freeze` or `unfreeze` is resolved to a set of parameters by `params_for_target`:

* **Presets**: `"all"` (every parameter), `"backbone"` (everything except mounted plugins), `"plugins"` (every mounted plugin).
* **Explicit prefixes**:
  * `"plugin:<pattern>"` or `"plugin_type:<pattern>"`: plugins whose registered kind or instance name matches the glob.
  * `"socket:<pattern>"`: plugins mounted on sockets matching the glob.
  * `"layer:<pattern>"`: every parameter of layers matching a layer pattern (`odd`, `even`, `every_N`, `S_E`, indices...).
  * `"component:<name>"`: any parameter whose stable name contains `<name>` as a dot-separated segment (e.g. `component:attn`, `component:mlp`).
  * `"param:<glob>"`: direct `fnmatch` or prefix match against [[components/matformer-module#parameterrenamer | stable parameter names]] (e.g. `param:*norm*`).
* **Layer + component dict**: `{"layer": "<pattern>", "component": "<name>"}` scopes freezing to a specific child component on matching layers only (`component` is optional).
* **Bare name**: tried in order as a socket pattern, then a plugin kind/name, then a component segment, and finally a stable parameter glob.


## Live structural editing and probes

Because `MatformerModelWrapper` sits above the registry, the socket tree, and `ParametersRenamer`, it can modify an already-loaded model in place without rebuilding from scratch. `set_interpretable_layers(layers="all", enabled=True)` switches selected transformer layers between fast kernels (such as FlashAttention or Liger) and their `is_interpretable` equivalents, transferring stable weights automatically. More generally, `replace_component(target, ...)` and `replace_layer(layer_idx, ...)` swap individual structural slots (an attention layer, MLP, or norm) or an entire `TransformerBlock` while preserving attached runtime plugins and refreshing socket and parameter mappings.

For interactive experimentation, the wrapper also ships lightweight context managers so you do not have to wire hooks by hand: `with model.capture("*.layers.*.post_add_mlp") as acts:` temporarily mounts `ActivationCache` plugins and returns a `{address: tensor}` dictionary, `with model.diagnostics() as collect:` enables module-level `_log()` diagnostics for the duration of the block, and `model.component_profiler()` attaches per-component timing and memory profiling. Finally, if you trained multiple probes on a model (see [[interpretability/probing | Probing]]), the wrapper can switch any mounted `ClassificationPlugin` into an active early-exit classifier (`activate_classifier`) or export it together with the truncated backbone as a standalone `.ckpt` (`pack_classification_model`).


