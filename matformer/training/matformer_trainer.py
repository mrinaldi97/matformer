#matformer/training/matformer_trainer.py
import math, os, time, torch
from pathlib import Path
from tqdm import tqdm

from matformer.loading.utils import make_holder
from matformer.matformer_registry import registry
from matformer.matformer_wrapper import load_model
from matformer.training import control
from matformer.training.ckpt_manager import CheckpointDirectoryManager
from matformer.logging import MatformerLogger, run_dir_for
from matformer.training.lr_scheduler import configure_lr_schedulers
from matformer.training.memory_probe import probe_memory as run_memory_probe, write_memory_report
from matformer.training.utils import precision_dtype
from matformer.utils import env_variables
from matformer.utils.distributed import Runtime, build_fabric


class MatformerTrainer:
    def __init__(self, configs, device='auto', logger=None, fabric=None, fabric_loggers=None,
                 hooks=None):
        assert "training" in configs.list_configs(),"You cannot call the trainer without a 'trainer' section in the configs"
        self.configs = configs
        self._auto_batch = str(getattr(configs.training, "batch_size", "") or "").strip().lower() == "auto"
        if self._auto_batch:
            self.configs.set_override("training.batch_size=1") #@TODO: More elegant?
        self.device = device
        self.logger = logger
        self.fabric = fabric
        self.fabric_loggers = fabric_loggers if fabric_loggers is not None else {}
        self.hooks = hooks 
        self.epoch = 0
        self.step = 0
        self._setup_fabric()
        self._setup_checkpoint()
        self._setup_model()
        self._setup_data()
        self._setup_optimization()
        self._restore_states()
        self._setup_logger()
        self._setup_fabric_wrapping()
        if self._auto_batch:
            self._resolve_auto_batch()
        self._pending_tasks = []
        self.control = control.Control()
        self.control.attach(run_dir_for(self.configs.training))
        self.control.install_signals()

    def _setup_fabric(self):
        """Setups Lightning Fabric for distributed training via the shared strategy/runtime factory."""
        if self.fabric is None:
            self.fabric_loggers = {
                name: fl for name in self.configs.training.logger
                if (fl := registry.create("logger", name).build_fabric_logger(self.configs.training)) is not None
            }
            self.fabric = build_fabric(
                accelerator=self.device,
                devices=self.configs.training.device_count,
                num_nodes=self.configs.training.num_nodes,
                precision=self.configs.training.precision,
                strategy=self.configs.training.parallel_strategy,
                loggers=list(self.fabric_loggers.values()),
                seed=self.configs.training.get('seed', 27),
                inference=False,
            )
        self.runtime = Runtime.from_fabric(
            self.fabric,
            strategy=self.configs.training.parallel_strategy or "ddp",
            precision=self.configs.training.precision,
        )

    def _setup_checkpoint(self):
        """ Uses the CheckpointDirectoryManager to decide if to resume from a checkpoint or start from scratch
            Return the checkpoint_holder instance that will be used for training (either wrapping an existing checkpoint or a base model to be further trained) or None if the training starts/restarts from scratch.
        """
        self.ckpt_manager = CheckpointDirectoryManager(
            self.configs.training.save_dir,
            self.configs.training.checkpoint_name,
            self.configs.training.version,
            sweep=getattr(self.configs, "active_sweep", None),
            project_name=getattr(self.configs.training, "project_name", None),
            run_name=getattr(self.configs.training, "run_name", None),
        )
        explicit_ckpt = self.configs.training.checkpoint or self.configs.checkpoint_path()
        self.load_path, _, reason = self.ckpt_manager.decide_checkpoint(
            explicit_ckpt, self.configs.training.start_from_scratch, self.configs.training.start_from_step)
        self.fabric.print(f"======== STARTING TRAINING ========")
        self.fabric.print(f"Checkpoint: {reason}")
        model_cfg = getattr(self.configs, "model", None)
        base_model = getattr(model_cfg, "base_model", None) if model_cfg is not None else None
        if self.load_path:
            self.checkpoint_holder = registry.create("checkpoint_holder", "matformer", path=self.load_path,
                                    what_to_reset=self.configs.training.what_to_reset)
            if base_model:
                self.fabric.print("Checkpoint is loaded instead of the base model.")
        elif base_model:
            self.fabric.print(f"Training is inheriting weights and config from the base model: {base_model}.")
            self.checkpoint_holder = make_holder(base_model)
        else:
            self.checkpoint_holder = None

    def _num_classes_targets(self):
        model_cfg = getattr(self.configs, "model", None)
        return ([model_cfg] if model_cfg is not None else []) + (
            [cfg for _, cfg in self.configs.plugin.items()] if hasattr(self.configs, "plugin") else []
        )

    def _resolved_label2id(self):
        dm = getattr(self, "datamodule", None)
        if dm is not None and hasattr(dm, "get_label_maps"):
            try:
                l2i, _ = dm.get_label_maps()
                if l2i:
                    return dict(l2i)
            except Exception:
                pass
        data_cfg = getattr(getattr(self.configs, "training", None), "data", None)
        l2i = getattr(data_cfg, "label2id", None)
        return dict(l2i) if l2i else None

    def _sync_label2id(self, label2id=None):
        l2i = dict(label2id) if label2id else self._resolved_label2id()
        if not l2i:
            return
        for cfg in self._num_classes_targets():
            if hasattr(cfg, "label2id") and not getattr(cfg, "label2id", None):
                cfg.label2id = dict(l2i)
        model = getattr(self, "model", None)
        plugins = getattr(model, "plugins", None) if model is not None else None
        if isinstance(plugins, dict):
            for plug in plugins.values():
                pcfg = getattr(plug, "config", None)
                if pcfg is not None and hasattr(pcfg, "label2id") and not getattr(pcfg, "label2id", None):
                    pcfg.label2id = dict(l2i)

    def _setup_model(self):
        label2id = getattr(getattr(self.configs.training, "data", None), "label2id", None)
        if label2id:
            for cfg in self._num_classes_targets():
                if hasattr(cfg, "num_classes") and cfg.num_classes != len(label2id):
                    self.fabric.print(f"WARNING: overriding num_classes={cfg.num_classes} -> {len(label2id)} from data.label2id")
                    cfg.num_classes = len(label2id)
                if hasattr(cfg, "label2id") and not getattr(cfg, "label2id", None):
                    cfg.label2id = dict(label2id)
        model_dict = load_model(
            checkpoint_holder=self.checkpoint_holder,
            configs=self.configs,
            inference=False,
            dtype=precision_dtype(self.configs.training.precision),
            map_location=self.runtime.device
        )
        self.configs = model_dict['configs'] # Configs are returned by the model and overwrite the original
        self.model = model_dict['model']
        if label2id:
            self._sync_label2id(label2id)

        self.fabric.print(f"MISSING: {model_dict['missing']}")
        self.fabric.print(f"UNEXPECTED: {model_dict['unexpected']}")
        if isinstance(model_dict['additional_weights_results'], list):
            for r in model_dict['additional_weights_results']:
                print(f"Additional weights: path {r['path']}, MISSING: {r['missing']}, UNEXPECTED: {r['unexpected']}")

        if self.configs.training.compile:
            raise NotImplementedError
            #self.model = compile_model(self.model)

    def _setup_data(self):
        # Configure datamodule
        self.datamodule = self.configs.training.data.instantiate()
        self.datamodule.setup() # It's done here to correctly count the total training steps
        self._update_step_counts()
        self.fabric.print(f"token_per_batch: {self.configs.training.token_per_batch}")
        if self.total_steps is None:
            self.fabric.print("The Datamodule is not returning the length. Thus, LR scheduling is disabled")
            self.configs.set_override("training.lr_scheduling=False")
        if getattr(getattr(self.datamodule, "config", None), "task", None) != "regression":
            try:
                num_labels = self.datamodule.get_num_labels()
            except Exception:
                num_labels = None
            if num_labels:
                for cfg in self._num_classes_targets():
                    if hasattr(cfg, "num_classes") and (cfg.num_classes or 2) != num_labels:
                        raise ValueError(
                            f"num_classes={cfg.num_classes} mismatches dataset labels ({num_labels}); "
                            f"set num_classes={num_labels} or data.label2id."
                        )
        self._sync_label2id()

    def _setup_optimization(self):
        train_config = self.configs.training
        opt = registry.create("optimizer", train_config.optimizer, model=self.model, config=train_config)
        self.optimizers = opt if isinstance(opt, list) else [opt]
        self.schedulers = configure_lr_schedulers(train_config, self.optimizers)

    def _restore_states(self):
        if self.load_path is not None and self.checkpoint_holder is not None:
            state_holder = self.checkpoint_holder.get_states()
            if state_holder:
                self._restore_state(self.optimizers, state_holder.optimizer, "optimizer",
                                    on_load=lambda o: self._optimizer_state_to_device(o, self.fabric.device))
                self._restore_state(self.schedulers, state_holder.lr_scheduler, "lr_scheduler")
                self._restore_state(self.datamodule, state_holder.datamodule, "datamodule")
                self.step = state_holder.step
                self.epoch = state_holder.epoch

    def _setup_logger(self):
        # Setup logger
        self.step_ref = [self.step]

        if self.logger is not None:
            # Sandbox mode: use the scoped logger provided by the caller.
            # It already prefixes keys and delegates to the parent's loggers.
            pass
        else:
            # Normal training: create a fresh logger group and add adapters.
            self.logger = MatformerLogger()
            for name in self.configs.training.logger:
                self.logger.add(
                    registry.create(
                        "logger",
                        name,
                        fabric=self.fabric,
                        fabric_logger=self.fabric_loggers.get(name),
                        total=self.total_steps,
                        initial=self.step_ref[0],
                        configs=self.configs,
                    )
                )

        self.model.setup_logging(self.logger, self.step_ref)

    def _setup_fabric_wrapping(self):
        self.dataloader = self.fabric.setup_dataloaders(self.datamodule.train_dataloader())
        self.model, *self.optimizers = self.fabric.setup(self.model, *self.optimizers)
        if hasattr(self.model, "mark_forward_method"):
            self.model.mark_forward_method("training_step")

    def count_training_steps(self):
        """
        Return the training steps count for each epoch
        Expects the datamodule to return the *per rank* length (already divided by rank size)
        Will divide the training steps by the number of nodes
        """
        batch_size = self.configs.training.batch_size
        accumulate_grad_batches = self.configs.training.accumulate_grad_batches
        num_nodes = self.configs.training.num_nodes
        max_steps = self.configs.training.max_steps
        if hasattr(self.datamodule, '__len__'):
            per_rank_data_len = len(self.datamodule)
            print(f"PER RANK: {per_rank_data_len}")
            print(f"BATCH SIZE: {batch_size}")
            if per_rank_data_len and per_rank_data_len > 0:
                num_batches = math.ceil(per_rank_data_len / batch_size)
                print(f"NUM BATCHES: {num_batches}")
                total_steps = (num_batches // accumulate_grad_batches) // num_nodes # Dividi anche per i nodi
                print(f"Accumulate: {accumulate_grad_batches}, nodi: {num_nodes}, total: {total_steps}")
                if max_steps:
                    total_steps = max_steps

                return total_steps, num_batches
            else:
                return None, None
        else:
            return None, None

    def _update_step_counts(self):
        self.total_steps, self.total_batches = self.count_training_steps()
        self.configs.set_override(f"training.total_steps={self.total_steps}")
        self.configs.set_override(f"training.total_batches={self.total_batches}")
        max_seq_len = getattr(self.datamodule.config, "max_seq_len", None)
        batch_size = getattr(self.datamodule.config, "batch_size", None)
        if max_seq_len and batch_size:
            self.configs.set_override(
                f"training.token_per_batch={max_seq_len * batch_size * self.configs.training.accumulate_grad_batches}"
            )
        if getattr(self.logger, "set_total", None):
            self.logger.set_total(self.total_steps)
        if getattr(self.logger, "log_hyperparameters", None):
            self.logger.log_hyperparameters(self.configs)

    def _resolve_auto_batch(self):
        try:
            max_rows = max(int(len(self.datamodule) or 0), 0)
        except Exception:
            max_rows = 0
        self.probe_memory(apply=True, max_rows=max_rows)
        self._update_step_counts()
        self.schedulers = configure_lr_schedulers(self.configs.training, self.optimizers)

    @staticmethod
    def _optimizer_state_to_device(optimizer, device):
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)

    @staticmethod
    def _restore_state(targets, states, label, tolerant=False, on_load=None):
        if targets is None or states is None:
            return
        as_list = lambda x: x if isinstance(x, list) else [x]
        try:
            for t, s in zip(as_list(targets), as_list(states)):
                t.load_state_dict(s)
                if on_load:
                    on_load(t)
        except Exception as e:
            if not tolerant:
                raise
            print(f"WARNING! Impossible to resume {label}'s state: {e}")

    def save_plugins(self, step, epoch, save_path=None):
        if not getattr(self.model, "plugins", None):
            return
        self._sync_label2id()
        use_manager = save_path is None
        if use_manager:
            assert isinstance(self.ckpt_manager, CheckpointDirectoryManager)
            save_path = self.ckpt_manager.plugins_dir(step)
        save_path = Path(save_path)
        for plugin_name, plugin in tqdm(self.model.plugins.items()):
            plugin_save_path = save_path.joinpath(f"{plugin_name}_e{epoch}_s{step}.pt")
            plugin.save(plugin_save_path)
            print(f"Saved {plugin_name} at {plugin_save_path}")

    def save_parametrizations(self, step, epoch, save_path=None):
        wrapper = getattr(self.model, "module", self.model)
        if not getattr(wrapper, "parametrizations", None):
            return []
        if save_path is None:
            assert isinstance(self.ckpt_manager, CheckpointDirectoryManager)
            save_path = self.ckpt_manager.plugins_dir(step)
        save_path = Path(save_path)
        saved = []
        for gname in list(wrapper.parametrizations):
            out = save_path.joinpath(f"{gname}_e{epoch}_s{step}.pt")
            wrapper.save_parametrization(gname, str(out))
            print(f"Saved parametrization '{gname}' at {out}")
            saved.append(out)
        return saved

    @staticmethod
    def as_state(obj,name):
        if isinstance(obj,list):
            return [x.state_dict() for x in obj]
        elif hasattr(obj,"state_dict"):
            return obj.state_dict()
        else:
            print(f"Impossible to save {name}")
            return None
    def save(self, step, epoch, what="model", model_path=None, plugins_path=None):
        what = {
            "plugin": "plugins",
            "parametrization": "parametrizations",
            "adapter": "parametrizations",
            "adapters": "parametrizations",
        }.get(what, what)
        assert what in ("model", "plugins", "parametrizations", "both"), f"Unknown save target: {what}"
        save_path = None
        if what in ("model", "both"):
            save_path = self.save_checkpoint(step=step, epoch=epoch, save_path=model_path)
        if what in ("plugins", "both"):
            self.save_plugins(step=step, epoch=epoch, save_path=plugins_path)
            self.save_parametrizations(step=step, epoch=epoch, save_path=plugins_path)
            if save_path is None and plugins_path is not None:
                save_path = plugins_path
        elif what == "parametrizations":
            saved = self.save_parametrizations(step=step, epoch=epoch, save_path=plugins_path)
            if save_path is None:
                save_path = plugins_path or (saved[0] if saved else None)
        return save_path

    def save_checkpoint(self, step, epoch, save_path=None, exclude=None):
        use_manager = save_path is None
        if use_manager:
            assert isinstance(self.ckpt_manager, CheckpointDirectoryManager)
            save_path = self.ckpt_manager.return_save_path(step)
        save_path = Path(save_path)
        excl = list(exclude or [])
        if not getattr(self.model, "parametrizations", None) and "parametrization" not in excl:
            excl.append("parametrization")

        #as_state = lambda x: [o.state_dict() for o in x] if isinstance(x, list) else x.state_dict()
        checkpoint = {
            "state_dict": self.model.stable_state_dict(),
            "optimizer":  self.as_state(obj=self.optimizers, name="Optimizer"),
            "scheduler":  self.as_state(obj=self.schedulers, name="Scheduler"),
            "datamodule": self.datamodule.state_dict(),
            "step":       step,
            "epoch":      epoch,
            "configs":    self.model.configs.save_config(exclude=excl, fmt='dict'),
        }

        tmp_path = save_path.with_name(save_path.name + ".tmp")
        if self.fabric:  # Fabric writes on rank 0 only
            self.fabric.save(tmp_path, checkpoint)
            self.fabric.barrier()
            if self.fabric.is_global_zero:
                os.replace(tmp_path, save_path)
            self.fabric.barrier()  # no rank moves on before the rename is done
        else:
            torch.save(checkpoint, tmp_path)
            os.replace(tmp_path, save_path)

        if use_manager and (self.fabric is None or self.fabric.is_global_zero):
            self.ckpt_manager.mark_saved(step, save_path)
        return save_path

    def train(self):
        train_config = self.configs.training
        validation_group = self.configs.validation if hasattr(self.configs, 'validation') else None
        val_every = train_config.validate_every_n_steps
        speed_every = int(getattr(train_config, 'log_speed_every_n_steps', 0) or 0)
        speed_t0, speed_step0, speed_tokens, speed_seqs = time.perf_counter(), self.step, 0, 0

        total_steps = getattr(train_config, 'total_steps', None)
        if validation_group:
            for vname, vcfg in validation_group.items():
                if vcfg.every_percent_steps is not None:
                    if total_steps is None:
                        raise ValueError(f"Validation '{vname}' sets every_percent_steps={vcfg.every_percent_steps} "
                                        f"but training.total_steps is None.")
                    self.configs.set_override(f"validation.{vname}.every_n_steps={int(total_steps * vcfg.every_percent_steps)}")
        # Start of the training steps
        for i, epoch in enumerate(range(train_config.max_epochs)): # EPOCH LOOP HERE
            if self.control.stop:
                break
            print(f"Epoch {i}/{train_config.max_epochs}")
            getattr(self.model, 'on_epoch_start', lambda: None)()  
            for batch_idx, batch in enumerate(self.dataloader): # BATCH LOOP HERE
                if self.total_steps is not None and self.step >= self.total_steps:
                    print(f"Total steps: {self.total_steps} reached.", flush=True)
                    break
                if speed_every:
                    speed_tokens += batch.num_tokens if hasattr(batch, "num_tokens") else 0
                    speed_seqs += len(batch) if hasattr(batch, "__len__") else 0
                is_accumulating = (batch_idx + 1) % train_config.get('accumulate_grad_batches',1) != 0

                with self.fabric.no_backward_sync(self.model, enabled=is_accumulating):
                    ###
                    loss = self.model.training_step(batch, batch_idx) # MODEL TRAINING STEP HERE
                    ###
                    self._last_loss = loss.detach() if torch.is_tensor(loss) else loss
                    self.fabric.backward(loss / train_config.get('accumulate_grad_batches',1))

                if not is_accumulating:
                    self.fabric.clip_gradients(self.model, self.optimizers[0], max_norm=train_config.gradient_clip_val)
                    #if self.hooks.on_before_optimizer: self.hooks.on_before_optimizer(self.model, self.optimizers)
                    for optimizer in self.optimizers: optimizer.step()
                    #if self.hooks.on_after_optimizer:  self.hooks.on_after_optimizer(self.model, self.optimizers)
                    if self.schedulers:
                        for s_idx, scheduler in enumerate(self.schedulers):
                            scheduler.step()
                            self.logger.log(f"lr{s_idx}", scheduler.get_last_lr()[0], step=self.step, prog_bar=True, on_step=True, on_epoch=False)
                    for optimizer in self.optimizers: optimizer.zero_grad()
                    self.step += 1
                    self.step_ref[0] = self.step
                    self.logger.advance()
                    if speed_every and self.step - speed_step0 >= speed_every:
                        self._report_speed(time.perf_counter() - speed_t0, speed_tokens, speed_seqs, self.step - speed_step0)
                        speed_t0, speed_step0, speed_tokens, speed_seqs = time.perf_counter(), self.step, 0, 0
                    #if self.hooks.on_step_end: self.hooks.on_step_end(self.model, self.step, loss)
                    #for every_n, fn in self.hooks.periodic.items():
                    #    if self.step % every_n == 0: fn(self.model, self.step)

                    if validation_group:
                        for vname, vcfg in validation_group.items():
                            if vcfg.every_n_steps and self.step % vcfg.every_n_steps == 0:
                                self._execute_task_config(vcfg.task, rewind_virtual=False)
                    self._drain_pending_tasks()
                    #if self.hooks.on_validation and val_every > 0 and self.step % val_every == 0:
                    #    self.hooks.on_validation(self.model, self.step)

                    if train_config.save_every_n_steps > 0 and self.step % train_config.save_every_n_steps == 0:
                        self.save(step=self.step, epoch=self.epoch, what=train_config.save_what)
                    if self.control.poll(self):
                        print(f"[control] ending the loop at step {self.step}", flush=True)
                        break
                    if self.control.paused:
                        self.control.wait(self)
                        if self.control.stop:
                            print(f"[control] ending the paused loop at step {self.step}", flush=True)
                            break

            self.epoch += 1
            if train_config.save_every_n_epochs > 0 and self.epoch % train_config.save_every_n_epochs == 0:
                self.save(step=self.step, epoch=self.epoch, what=train_config.save_what)
            if validation_group:
                for vname, vcfg in validation_group.items():
                    if vcfg.every_n_epochs and self.epoch % vcfg.every_n_epochs == 0:
                        self._execute_task_config(vcfg.task, rewind_virtual=True)
            #if self.hooks.on_epoch_end: self.hooks.on_epoch_end(self.model, self.epoch)
            self.logger.reset()
        # training finished

    def _report_speed(self, seconds, tokens, sequences, steps):
        seconds = max(float(seconds), 1e-9)
        steps = max(int(steps), 1)
        world = max(int(getattr(self.fabric, "world_size", 1) or 1), 1)
        tok_s = tokens / seconds
        speed = {
            "tokens_per_second": tok_s,
            "tokens_per_second_cluster": world * tok_s,
            "sequences_per_second": sequences / seconds,
            "steps_per_second": steps / seconds,
            "step_ms": 1000.0 * seconds / steps,
        }
        for key, value in speed.items():
            self.logger.log(f"speed/{key}", value, prog_bar=(key == "tokens_per_second"))
        self._last_speed = speed
        return speed

    def probe_memory(self, fill=0.94, max_rows=0, steps=3, seq_len=None, apply=False,
                     keep_weights=True, report_path=None):
        return run_memory_probe(
            self, fill=fill, max_rows=max_rows, steps=steps, seq_len=seq_len,
            apply=apply, keep_weights=keep_weights, report_path=report_path,
        )

    def _execute_task_config(self, task_config, rewind_virtual: bool = False):
        try:
            task_model = self.runtime.unwrap_for_inference(self.model)
            return task_config.instantiate(
                model=task_model, logger=self.logger, trainer=self, runtime=self.runtime, use_cache=False
            )()
        finally:
            if getattr(self.model, "runtime_mode", None) == "virtual":
                self.model.activation_store.switch_databank(self.configs.training.data.name, rewind=rewind_virtual)
            getattr(self.logger, "drain", self.logger.flush)()

    def _resolve_task_config(self, spec: dict):
        from matformer.matformer_configs import MatformerConfigs

        fields = {**(spec.get("fields") or {}), **(spec.get("config") or {})}
        name = spec.get("name") or spec.get("task") or spec.get("type") or "analysis"
        task_type = spec.get("type")
        copy = MatformerConfigs.create_configs(stdin=self.configs.asdict(include_defaults=False))
        configured = getattr(getattr(self.configs, "task", None), "objects", [])
        if task_type is None and name in configured:
            for key, value in fields.items():
                copy.set_override(f"task.{name}.{key}={value}")
        else:
            task_type = task_type or name
            data_group = getattr(copy, "data", None)
            if (
                "ref_data" not in fields
                and data_group is not None
                and data_group.objects
                and "ref_data" in getattr(registry.get_definition("task", task_type), "__dataclass_fields__", {})
            ):
                fields["ref_data"] = "test" if "test" in data_group.objects else data_group.default
            copy.import_config({"task": [{"name": name, "type": task_type, **fields}]})
        copy.resolve_references()
        return getattr(copy.task, name)

    def queue_task(self, spec: dict) -> None:
        self._pending_tasks.append(spec)

    def _drain_pending_tasks(self) -> None:
        while self._pending_tasks:
            self.run_task(self._pending_tasks.pop(0))

    def run_task(self, spec: dict):
        """Run an ad-hoc or configured task through the same runner used by validation."""
        task_config = self._resolve_task_config(spec)
        print(f"[control] running task '{task_config.name}' ({task_config._matformer_variant}) at step {self.step}", flush=True)
        return self._execute_task_config(task_config, rewind_virtual=False)

    def run(self, save_at_end=True, save_model=True, save_plugins=False, save_parametrizations=None,
            force_model_save_dir=None, force_plugins_save_dir=None):
        self.train()
        write_memory_report(self)
        # A stop requested through the control channel already wrote its checkpoint in the loop.
        if save_at_end and not self.control.stop:
            print("Training completed. Saving model.")
            if save_parametrizations is None and getattr(self.configs.training, "save_what", None) == "parametrizations":
                what = "parametrizations"
            elif save_parametrizations and not save_model and not save_plugins:
                what = "parametrizations"
            else:
                save_att = bool(save_plugins or save_parametrizations)
                what = "both" if save_model and save_att else "plugins" if save_att else "model" if save_model else None
            if what:
                self.save(step=self.step, epoch=self.epoch, what=what,
                          model_path=force_model_save_dir, plugins_path=force_plugins_save_dir)
        self.logger.close()
