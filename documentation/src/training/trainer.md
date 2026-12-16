---
title: MatformerTrainer
sources:
  - matformer/training/matformer_trainer.py
tutorial:
  - train-and-run
---
# MatformerTrainer

The single entry point for anything related to models' training is the MatformerTrainer class. Its role is to correctly set up the training procedure, including handling distributed training, iterating through the batches of data performing the training steps, launch evaluations or generic tasks whenever certain conditions are met and finally save the trained models.

Its init is divided in eight steps, that we will briefly enumerate; more details can be understood by directly looking at the code.

1. **"_setup_fabric()"** => Currently, Matformer is hardcoded to rely on torch fabric, which is a good choice to simplify the code regarding distributed training and mixed precision strategies. In th future, this function could became an optional step. Its scope it's very simple: it sets up the parallelism strategy (currently hardcoded to "ddp", see the Limitations page and, if training runs on more than one rank, distributed the work on all the requested accelerator.
2. **_setup_checkpoint()** => This function works with [[file:matformer/training/ckpt_manager.py:CheckpointDirectoryManager | CheckpointDirectoryManager]] class to understand if the present training run should be started from scratch or resume (either from the latest trained step or for a specific step/version specified by the user). If a checkpoint is resumed, a [[loading/checkpoint-holder | CheckpointHolder]] (of native matformer type) is created; if the training starts from a pre-trained model, a [[loading/checkpoint-holder | CheckpointHolder]] of the correct type is created (for example, an huggingface's checkpoint holder to fine-tune a model coming from HF); it returns None if the training starts/restarts from scratch.
3. **_setup_model()** => Creates or load the model using the [[training/wrapper | MatformerModelWrapper]]. NOTE: this steps expands the original [[MatformerConfigs]] object with the configuration of the loaded model: this allows, for example, to have a ClassificationModel agnostic to stuff such as hidden_size or layer number, because those fields depend on the base model loaded and are populated in this step, inside the [[training/wrapper | MatformerModelWrapper]]. After, missing/unexpected keys, both from the base model/checkpoint as well as from the [[loading/checkpoint-holder#additional-weights | AdditionalWeights]], is reported. Finally, model is eventually compiled respecting the [[components/configuration | configuration]] configuration.
4. **_setup_data()** => here a [[data/data-module | MatformerDataModule]] is instantiated, and the total number of training steps, batches and token per batch is computed (see [[file:matformer/training/matformer_trainer.py:count_training_steps()]]
5. **setup_optimization()** => [[this.optimizers | Optimizers]] and [[this.lr_schedulers]] are configured;
6. **_restore_states()** => If training is resuming from a checkpoint, states of optimisers, lr_scheduler, datamodule, step and epoch are restored from the [[loading/checkpoint-holder | CheckpointHolder]]
7. **_setup_logger()**
8. **_setup_fabric_wrapping()**

After the trainer is initialized, `run()` launch the training, which is handled by the `train()` function, which wraps the trainig loop and, if requested, saves model and/or pugins in the checkpoint's folder at the training's end.

## The training loop

Before starting the training loop, validation groups are normalised so that, if they are set in the config with a fraction of total steps, the config is overridden with their actual value according to the total training steps.
After this, the training starts, optionally controlled by [[file:matformer/training/control.py:Control | Control]] which allow for dynamically stop the training or perform an arbitrary [[tasks/index | task]] during the training, useful for scenarios like booked Slurm clusters or to do model's diagnosis without interrupting the training. The actual loop proceeds through all the epochs and steps, performs evaluations (actually, any [[tasks/index | MatformerTasks]]) at the requested step/epochs and save intermediate checkpoints. It exposes useful generic callbacks:

- `self.model.on_epoch_start` at each epoch start
- currently other callbacks are commented out

When the model runs as a [[components/virtual-models | VirtualModel]], the validation step replays a databank. At the end of a step-based validation the trainer calls `activation_store.switch_databank(training.data.name, rewind=False)`, so the next pass resumes from its position. After an epoch-based validation it calls it with `rewind=True`, so the next epoch starts from the beginning.

## Optimizers and Schedulers

To see which optimizers are available, take look at their [[registry_category:optimizers | registry page]] and configure them through the training dataclass. [[dataclass:training.default | training.optimizer]].
The learning rate scheduler are configure by [[file:matformer/training/lr_scheduler.py:configure_lr_schedulers | configure_lr_schedulers(training_config, optimizers)]]. When the data module could not report a length, lr scheduling is automatically disabled by the trainer and a warning is given to the user. 

Currently, the scheduler can be configured in three, all optional, phases. For "fraction" we mean "fraction of total training steps".

1. **Warmup**: `warmup_steps_fraction * total_steps` steps, linear from 0 to 1.
2. **Hold**: `hold_steps_fraction * total_steps` steps at the peak learning rate.
3. **Decay**: from the peak (lr) to `final_lr using the `scheduler` function:
   * `cosine`: cosine decay;
   * `linear`: linear decay;
   * `polynomial`: `(1 - p) ** polynomial_lr_power`;
   * `constant`

## Saving
Saving of models and plugins is managed by default from the [[training/checkpointing | CheckpointDirectoryManager]] to have a clear file organization, particularly for intermediate checkpoints and different restarts/sweeps.
In order to provide a good restart mechanism, a model save contains the stable state dict, the optimizer and scheduler states, the datamodule state, step, epoch and the configuration. Periodic saves are controlled by `save_every_n_steps` and `save_every_n_epochs`, while `save_what` (`'model'`, `'plugins'`, or `'both'`) lets you save only lightweight plugin files when the backbone is frozen. Checkpoints are written to a temporary file on rank 0 and atomically renamed into place so an interrupted save never corrupts an existing file.

## The memory probe

Guessing the largest batch size that fits on a given GPU and sequence length usually means wasting several aborted runs on OOM errors. Setting `training.batch_size: auto` (or calling `trainer.probe_memory(...)` explicitly) lets the trainer measure it automatically before the loop starts.

The probe synthesizes mock batches at the target sequence length using the datamodule's actual `collate_fn`, cycles through every configured [[training/learning-signals | learning signal]], and temporarily pins any [[components/maskerator | Maskerator]] to its worst-case masking rate so the estimate is conservative. Starting from batch size 1, it measures peak CUDA memory across a few candidate sizes, fits a linear memory-per-row slope to jump directly toward the configured VRAM ceiling (`fill`, defaulting to 94%), and then confirms the winning size over several full optimizer steps, bisecting downward if it trips the budget or hits OOM. Once finished, the original weights, optimizer states, and masking settings are restored cleanly, the chosen batch size and throughput are applied and logged, and a full breakdown is written to `memory_probe.json` in the run's log folder.

## Live control

Every trainer attaches a [[training/control | Control]] supervisor to the run directory. Without stopping or restarting training, you can adjust learning rate or other settings, pause and resume at step boundaries, trigger an immediate save or graceful shutdown (including automatically on `SIGTERM`/`SIGUSR1` for time-limited cluster allocations), or launch an ad-hoc evaluation or [[training/analysis | analysis task]] right inside the loop. See [[training/control | Control]] for details.

