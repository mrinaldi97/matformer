---
title: Build and train a model from YAML
short_description: Start from a minimal training YAML and layer on hybrid mixers, looped schedules, periodic analysis, sweeps, and custom plugins.
sources:
  - train_model.py
  - run_task.py
  - matformer/training/matformer_trainer.py
  - matformer/dataclasses/model_dataclasses.py
---
# Build and train a model from YAML

If you only need a standard pretraining or fine-tuning configuration, the `train` [[tools/wizards | wizard]] generates a ready-to-run YAML in a few prompts. This tutorial takes a different angle: we start from a tiny, self-contained training file and layer Matformer's architectural and experimental features onto it one subparagraph at a time, hybrid sequence mixers, per-layer customizations, looped depth schedules, scheduled evaluations and diagnostics, sweeps, and custom trainable plugins, without modifying a single line of the framework's core code.

## 1. The minimal baseline

Every training run needs four ingredients: a `model`, a `tokenizer`, at least one `data` entry, and a `training` block. Save this as `exp.yaml`:

```yaml
model:
  type: language_model
  hidden_size: 256
  num_hidden_layers: 6
  ffn_factor: 4
  vocab_size: 151936
  max_position_embeddings: 512
  is_causal: true
  lm_head_bias: false
  default_layer:
    normalization: rmsnorm
    normalization_position: pre
    ffn_activation: swiglu
    sequence_mixer: attention
    sequence_mixer_config:
      num_attention_heads: 8
      num_key_value_heads: 4
      positional_encoding: rope

tokenizer:
  type: huggingface
  pretrained_name: Qwen/Qwen3-0.6B

data:
  - name: train
    type: lazy
    data_root: roneneldan/TinyStories
    file_format: hf
    head_samples: 32000
    max_seq_len: 512
    precompute_len: true

training:
  ref_data: train
  project_name: tutorial_runs
  run_name: baseline
  checkpoint_name: tiny_lm
  learning_signals: [autoregressive]
  optimizer: adamw
  lr: 5e-4
  scheduler: cosine
  warmup_steps_fraction: 0.05
  batch_size: auto
  max_epochs: 1
  logger: [sqlite, tqdm]
```

Launch it with:

```bash
python3 train_model.py --cfg exp.yaml --gpu 1 --start-from-scratch
```

A few things happen automatically: `batch_size: auto` triggers the [[training/trainer#the-memory-probe | memory probe]] to find the largest batch that fits cleanly in VRAM, `data` inherits `batch_size` and `varlen_strategy: unpadding` from `training`, and metrics stream into `$LOG_ASSETS/matformer.db` ([[training/logger | RunDB]]) while checkpoints land under `$CHECKPOINT_ASSETS/tutorial_runs/baseline/v1/`.

## 2. Custom layers and hybrid sequence mixers

In Matformer, `default_layer` is only the baseline template. Adding `custom_layers` to `model:` lets you override any subset of layers using exact indices (`0`, `5`), ranges (`0_3`, `[0, 3)`), parity (`odd`, `even`), or strides (`every_4`, `every_4_offset_3`). Nested dictionaries deep-merge onto `default_layer`, so you only state what changes.

For instance, to turn our 6-layer transformer into a **hybrid** architecture that uses `gated_deltanet` on most layers, full sliding-window attention on every 3rd layer, and skips pre-attention normalization on layer 0 (ModernBERT-style `pre_no_attn`):

```yaml
model:
  default_layer:
    normalization: rmsnorm
    normalization_position: pre
    ffn_activation: swiglu
    sequence_mixer: gated_deltanet
  custom_layers:
    0:
      normalization_position: pre_no_attn
    every_3_offset_2:
      sequence_mixer: attention
      sequence_mixer_config:
        num_attention_heads: 8
        num_key_value_heads: 4
        positional_encoding: rope
        sliding_window_size: 256
```

You can also flag specific layers (for example `interpretable_layers: "2,5"`) to instantiate with `is_interpretable` kernels when you want internal attention-head sockets exposed on those layers while keeping fused kernels everywhere else.

## 3. Looped models with `layer_schedule`

Want to test weight-tied recurrent depth (looping a core block several times before the output layers)? `NakedTransformer` supports an explicit `layer_schedule` listing the sequence of layer indices executed during each forward pass:

```yaml
model:
  num_hidden_layers: 4
  # Entry layer 0, loop layers 1 and 2 three times, exit through layer 3
  layer_schedule: [0, 1, 2, 1, 2, 1, 2, 3]
```

No custom model class is required: the model allocates only 4 `TransformerBlock`s, runs 8 effective blocks per forward pass, and every socket increments its `visits` counter on repeated passes so attached plugins can tell which loop iteration they are seeing.

## 4. Scheduled validation, weight health, and activation analysis

Training blind until the end of an epoch hides both overfitting and numerical pathologies. Add a validation split to `data:`, define the [[tasks/index | tasks]] you want under `task:`, and wire them into `validation:`:

```yaml
data:
  - name: train
    type: lazy
    data_root: roneneldan/TinyStories
    file_format: hf
    split: train
    head_samples: 32000
    precompute_len: true
  - name: val
    type: lazy
    data_root: roneneldan/TinyStories
    file_format: hf
    split: validation
    head_samples: 512

task:
  - name: val_ppl
    type: evaluation
    ref_data: val
    learning_signal: autoregressive
  - name: weight_health
    type: static_model_analysis
    per_parameter: false
    gradients: true
    spectral: auto
  - name: act_health
    type: activation_analysis
    ref_data: val
    gradients: true
    module_logs: true
    profile: true

validation:
  - name: periodic_eval
    ref_task: val_ppl
    every_n_steps: 250
  - name: periodic_weights
    ref_task: weight_health
    every_percent_steps: 0.1      # 10 times across the run, scaled to total_steps
  - name: epoch_activations
    ref_task: act_health
    every_n_epochs: 1
```

Notice two handy details: `every_percent_steps` automatically translates a fraction of `total_steps` into an exact step cadence once the dataloader is set up, and `static_model_analysis` sets `requires_data = False`, so it needs no `ref_data` and costs almost nothing to run ten times during training. Every task logs its structured summary into `RunDB` tied to the exact `(step, epoch)`.

## 5. Composing configs and running sweeps

As experiments grow, splitting reusable blocks (like `model_base.yaml` and `data_tinystories.yaml`) and pulling them together with `includes:` keeps your experiment files tiny. To test multiple hyperparameters or architectural choices in one file, separate candidates with `|`:

```yaml
includes:
  - model_base.yaml
  - data_tinystories.yaml

training:
  lr: 5e-4 | 2e-4
  optimizer: adamw | muon
```

Always inspect the Cartesian product before launching, and optionally run a single point:

```bash
python3 train_model.py --cfg sweep.yaml --sweeps          # dry-run preview
python3 train_model.py --cfg sweep.yaml --sweep 2         # run point 2 only
python3 train_model.py --cfg sweep.yaml                   # run all 4 points
```

Each point automatically scopes its `run_name` and `checkpoint_name` so checkpoints and `RunDB` curves stay neatly separated.

## 6. Attaching custom trainable plugins

Finally, suppose you wrote a custom active [[components/plugins | plugin]] (saved under `$PLUGIN_ASSETS/my_adapter.py`, as shown in [[tutorials/write-a-plugin | Write a plugin]]) and want to attach it to every even layer's post-MLP residual stream, either trained jointly with the backbone, or fine-tuned alone while keeping a pretrained backbone frozen:

```yaml
plugin:
  - name: resid_adapter
    type: my_adapter
    targets: "*.layers.*.post_add_mlp"
    bottleneck_dim: 64

training:
  # Keep the backbone frozen if fine-tuning from a base_model; omit to train jointly
  freeze: ["backbone"]
  unfreeze: ["plugin:my_adapter"]
  save_what: both           # or "plugins" when the backbone is frozen
```

At startup, [[components/wrapper | MatformerModelWrapper]] mounts `my_adapter` on every matching socket, verifies your freeze rules with `trainable_param_report()`, trains the plugin's parameters alongside any `cache.additional_losses` it emits, and saves both the checkpoint and the companion `*_plugins/` directory.

For weight-space adapters such as **LoRA** (see [[components/parametrizations | Parametrizations]]), use the symmetrical `parametrization:` section with `model.base_model` and `save_what: parametrizations` (to write only the small `.pt` adapter bundle, or `model` / `both` for full checkpoints):

```yaml
model:
  base_model: "hf://Qwen/Qwen3-0.6B"
parametrization:
  - type: lora
    name: lora_math
    targets: ["*.q_proj", "*.v_proj"]
    rank: 8
    lora_alpha: 16.0
training:
  freeze: ["backbone"]
  save_what: parametrizations
```

## 7. Running tasks on the trained model

Once training finishes (or on any intermediate save), inspect or evaluate the result via `latest://`:

```bash
python3 run_task.py --model latest://tutorial_runs/baseline --task generation -i
python3 run_task.py --model latest://tutorial_runs/baseline --cfg exp.yaml
```
