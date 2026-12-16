---
title: Tracking emergent capabilities during pretraining
short_description: Run mid-pretraining sandbox fine-tunes and MultiProbes via sandbox_train, inspect developmental curves in RunDB, and pack an early-exit classifier.
sources:
  - matformer/tasks/sandbox_train.py
  - matformer/transformer_blocks/models/classification_models.py
  - matformer/matformer_wrapper.py
  - matformer/utils/run_db.py
---
# Tracking emergent capabilities during pretraining

A classic question in mechanistic and developmental interpretability is *when* during pretraining a capability emerges, and *at which layer* it first becomes linearly readable. The usual workaround is painful: dump dozens of checkpoints, wait for pretraining to finish, and orchestrate hundreds of separate downstream fine-tuning or probing jobs by hand, trying to line up their logs afterward.

Matformer lets you run the entire developmental study inside the pretraining loop itself by composing three features that were built to talk to each other: [[registry:task.sandbox_train | `sandbox_train`]], [[interpretability/probing | `MultiProbeClassifier`]], and [[components/wrapper#live-structural-editing-and-probes | early-exit model packing]].

## 1. Define the downstream probe config (`probe_sandbox.yaml`)

First, write the self-contained training YAML for the downstream probe (or full fine-tune) you want to run at each developmental checkpoint. Notice that `model.base_model` is intentionally omitted: `sandbox_train` injects the temporary snapshot path automatically and forces `training.start_from_scratch: true`.

```yaml
model:
  type: multiprobe
  num_classes: 2
  pooling_type: mean
  probe_targets:
    - "*.layers.*.layer_output"
    - "*final_norm"

data:
  - name: probe_train
    type: lazy
    data_root: data/syntax_agreement_train.jsonl
    file_format: jsonl
    text_column: text
    label_column: label
    task: sentence-level
    precompute_len: true
  - name: probe_val
    type: lazy
    data_root: data/syntax_agreement_val.jsonl
    file_format: jsonl
    text_column: text
    label_column: label
    task: sentence-level

task:
  - name: probe_eval
    type: evaluation
    ref_data: probe_val
    learning_signal: multiprobe_ls

validation:
  - name: end_eval
    ref_task: probe_eval
    every_n_epochs: 1

training:
  ref_data: probe_train
  run_name: syntax_probe
  learning_signals: [multiprobe_ls]
  freeze: ["backbone"]
  unfreeze: ["plugins"]
  optimizer: adamw
  lr: 2e-3
  max_epochs: 2
  batch_size: 32
```

Because `sandbox_train` gives the inner trainer a [[training/logger#scoped-loggers | scoped logger]] (`sandbox/syntax_probe`), every metric and validation summary from this inner run is prefixed cleanly and written to the *same* `RunDB` run without advancing the outer pretraining step counter or closing the parent logger.

## 2. Wire `sandbox_train` into your pretraining YAML

In your main pretraining config, declare a `sandbox_train` task pointing at one or more sandbox YAMLs and schedule it through `validation:`:

```yaml
task:
  - name: dev_probes
    type: sandbox_train
    sandbox_configs:
      - probe_sandbox.yaml
    keep_snapshot: false

validation:
  - name: developmental_check
    ref_task: dev_probes
    every_n_steps: 1000
```

Here is what happens every 1,000 pretraining steps without touching your training loop:

1. `SandboxTrain` saves a temporary snapshot of the current model into the checkpoint folder (scoped by run name and step so sweeps never collide).
2. It clears `.grad`, offloads the outer model and optimizer states to CPU, drops the DDP wrapper, and frees CUDA memory so the inner run has the full GPU to itself.
3. For each YAML in `sandbox_configs`, it spawns a nested `MatformerTrainer` starting from the snapshot, trains the probes across every layer, runs `probe_eval`, and flushes the scoped summaries to `RunDB`.
4. Finally, it moves the outer model and optimizer states back onto the GPU, rebuilds DDP, deletes the temporary snapshot (unless `keep_snapshot: true`), and resumes pretraining from step 1,001.

Even better: if you realize halfway through a pretraining run that you want to probe a *new* capability you did not anticipate before launch, you can fire `sandbox_train` on the live job via [[training/control | Control]] (`train.task`) without restarting pretraining.

## 3. Read the developmental trajectory from `RunDB`

Every `sandbox_train` invocation is recorded under the parent run in `RunDB`, making it a five-line script to pull out the `(pretraining_step, layer) -> accuracy` surface:

```python
from matformer.utils.run_db import RunDB

with RunDB("$LOG_ASSETS/matformer.db") as db:
    run = db.resolve("my_project/my_pretrain")
    summaries = db.summaries(run["id"])
    for entry in summaries.get("sandbox/syntax_probe/probe_eval", []):
        if entry["key"].endswith("/accuracy"):
            print(entry["step"], entry["key"], entry["value"])
```

## 4. Turn the winning layer's probe into a truncated early-exit model

Suppose your developmental curves show that layer 6 of a 12-layer model already reaches 96% accuracy on the task, matching layer 12 at half the depth. Once you train (or load) a `MultiProbe` on your final checkpoint, you can test early exit live and export a standalone, half-depth `ClassificationModel` checkpoint in three lines:

```python
from matformer.matformer_wrapper import load_model

loaded = load_model("latest://my_project/my_pretrain", map_location="cuda", inference=True)
wrapper = loaded["model"]

# Mount the saved probes and activate layer 6 with early exit (stops after layer 6, skips lm_head)
chosen, _ = wrapper.load_probe_as_classifier(
    "path/to/probe_plugins_dir",
    target="*layers.6.layer_output",
    early_exit=True,
)

# Export layers 0..6 + the chosen probe as a standalone ClassificationModel .ckpt
report = wrapper.pack_classification_model(
    chosen.id,
    output_path="out/syntax_early_exit_l6.ckpt",
    truncate_layers=True,
)
print(report["msg"])
```

`pack_classification_model` builds a zero-memory meta model to align stable keys, drops layers 7–11 from the state dict, updates `num_hidden_layers` and `classification_target`, and saves a clean `.ckpt` that loads anywhere in Matformer (and can be published straight to HuggingFace with [[loading/huggingface | `huggingface_publish`]]).
