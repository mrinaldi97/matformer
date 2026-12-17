#matformer/training/matformer_trainer.py
import math, os, random, socket, time, uuid, numpy as np, torch
from pathlib import Path
from tqdm import tqdm

from matformer.dataclasses.tensors_dataclasses import PaddedTensor, UnpaddedTensor

from matformer.loading.utils import make_holder
from matformer.matformer_registry import accelerator, registry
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
        self._dynamic_accumulate = str(getattr(configs.training, "accumulate_grad_batches", "") or "").strip().lower() == "dynamic"
        raw_target_tok = getattr(configs.training, "target_tok_per_batch", None)
        self._target_tok_per_batch = int(raw_target_tok) if raw_target_tok else None
        if self._dynamic_accumulate:
            if not self._target_tok_per_batch or self._target_tok_per_batch <= 0:
                raise ValueError(
                    "training.accumulate_grad_batches='dynamic' requires a positive training.target_tok_per_batch."
                )
            self.configs.set_override("training.accumulate_grad_batches=1")
        self.device = device
        self.logger = logger
        self._is_sandbox = logger is not None
        self.fabric = fabric
        self.fabric_loggers = fabric_loggers if fabric_loggers is not None else {}
        self.hooks = hooks 
        self.epoch = 0
        self.step = 0
        self._last_epoch_completed = False
        self._version_advanced = False
        self.run_uid = None
        self._resuming_log = False
        self._saved_scheduler_state = None
        self._saved_training_meta = None
        self._resumed_from_meta = None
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
        if not self._is_sandbox:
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
        prev_version = int(self.ckpt_manager.current_version)
        runtime = getattr(self, "runtime", None)
        if runtime is not None and runtime.is_distributed:
            if runtime.is_global_zero:
                lp, _, rsn = self.ckpt_manager.decide_checkpoint(
                    explicit_ckpt, self.configs.training.start_from_scratch, self.configs.training.start_from_step
                )
                ver = int(self.ckpt_manager.current_version)
                decision = (str(lp) if lp is not None else None, ver, rsn, ver != prev_version)
            else:
                decision = None
            lp_str, ver, reason, ver_adv = runtime.broadcast_object(decision, src=0)
            self.ckpt_manager.set_version(ver)
            self.load_path = Path(lp_str) if lp_str is not None else None
            self._version_advanced = bool(ver_adv)
        else:
            self.load_path, _, reason = self.ckpt_manager.decide_checkpoint(
                explicit_ckpt, self.configs.training.start_from_scratch, self.configs.training.start_from_step
            )
            self._version_advanced = int(self.ckpt_manager.current_version) != prev_version
        self.configs.training.version = int(self.ckpt_manager.current_version)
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
            map_location=self.runtime.device,
            release_holder=False,
        )
        self.configs = model_dict['configs'] # Configs are returned by the model and overwrite the original
        self.configs.training.version = int(self.ckpt_manager.current_version)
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

    def _effective_seq_len(self) -> int:
        dm_seq = getattr(getattr(getattr(self, "datamodule", None), "config", None), "max_seq_len", None)
        if dm_seq:
            return int(dm_seq)
        model_seq = getattr(getattr(self.configs, "model", None), "max_position_embeddings", None)
        return int(model_seq) if model_seq else 0

    def _effective_world_size(self) -> int:
        runtime = getattr(self, "runtime", None)
        if runtime is not None:
            return max(int(runtime.world_size), 1)
        dev = int(getattr(self.configs.training, "device_count", 1) or 1)
        nodes = int(getattr(self.configs.training, "num_nodes", 1) or 1)
        return max(dev * nodes, 1)

    def _global_tok_per_batch(self) -> int | None:
        seq_len = self._effective_seq_len()
        bs = int(getattr(self.configs.training, "batch_size", 0) or 0)
        acc = int(getattr(self.configs.training, "accumulate_grad_batches", 1) or 1)
        if seq_len > 0 and bs > 0:
            return seq_len * bs * acc * self._effective_world_size()
        return None

    def _resolve_dynamic_accumulate(self, target: int | None = None) -> int:
        target_val = int(target or self._target_tok_per_batch or getattr(self.configs.training, "target_tok_per_batch", 0) or 0)
        if target_val <= 0:
            raise ValueError("Dynamic accumulate_grad_batches requires a positive target_tok_per_batch.")
        seq_len = self._effective_seq_len()
        if seq_len <= 0:
            raise ValueError(
                "Dynamic accumulate_grad_batches requires data.max_seq_len or model.max_position_embeddings."
            )
        batch_size = max(int(self.configs.training.batch_size or 1), 1)
        world_size = self._effective_world_size()
        micro_tokens = seq_len * batch_size * world_size
        low_k = max(1, target_val // micro_tokens)
        high_k = low_k + 1
        k = low_k if abs(low_k * micro_tokens - target_val) <= abs(high_k * micro_tokens - target_val) else high_k
        actual = k * micro_tokens
        delta = actual - target_val
        self._target_tok_per_batch = target_val
        self.configs.training.accumulate_grad_batches = k
        self.configs.set_override(f"training.accumulate_grad_batches={k}")
        printer = self.fabric.print if getattr(self, "fabric", None) is not None else print
        note = " (clamped to minimum 1)" if micro_tokens > target_val else ""
        printer(
            f"[accum] seq_len={seq_len}, batch_size={batch_size}, world_size={world_size} -> "
            f"setting accumulate_grad_batches={k} to reach {actual:,} token_per_batch "
            f"(target: {target_val:,}, delta: {delta:+,}){note}"
        )
        return k

    def _new_run_uid(self) -> str:
        runtime = getattr(self, "runtime", None)
        if runtime is not None and runtime.is_distributed:
            uid = uuid.uuid4().hex if runtime.is_global_zero else None
            return runtime.broadcast_object(uid, src=0)
        return uuid.uuid4().hex

    def _setup_data(self):
        # Configure datamodule
        self.datamodule = self.configs.training.data.instantiate(runtime=self.runtime)
        self.datamodule.setup() # It's done here to correctly count the total training steps
        if self._dynamic_accumulate and not self._auto_batch:
            self._resolve_dynamic_accumulate()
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
        if not any(p.requires_grad for p in self.model.parameters()):
            raise ValueError("Cannot start training: model has no trainable parameters (all parameters are frozen).")
        opt = registry.create("optimizer", train_config.optimizer, model=self.model, config=train_config)
        self.optimizers = opt if isinstance(opt, list) else [opt]
        self.schedulers = configure_lr_schedulers(train_config, self.optimizers)

    @staticmethod
    def _sync_optimizer_lr_from_scheduler(scheduler):
        if scheduler is None or not hasattr(scheduler, "optimizer"):
            return
        try:
            lrs = scheduler.get_last_lr()
        except Exception:
            return
        for group, lr in zip(scheduler.optimizer.param_groups, lrs):
            group["lr"] = lr

    def _capture_local_rng_state(self) -> dict:
        state = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
        }
        acc_state = accelerator.get_rng_state(self.runtime.device)
        if acc_state is not None:
            state["torch_accelerator"] = acc_state
        return state

    def _gather_rng_state(self):
        local = self._capture_local_rng_state()
        return self.runtime.gather_object(local, dst=0)

    def _restore_rng_state(self, rng_states) -> None:
        if not rng_states:
            return
        states = rng_states if isinstance(rng_states, list) else [rng_states]
        rank = self.runtime.rank
        if rank < len(states) and isinstance(states[rank], dict):
            st = states[rank]
            try:
                if "python" in st:
                    random.setstate(st["python"])
                if "numpy" in st:
                    np.random.set_state(st["numpy"])
                if "torch_cpu" in st and torch.is_tensor(st["torch_cpu"]):
                    torch.set_rng_state(st["torch_cpu"].cpu().to(torch.uint8))
                acc_state = st.get("torch_accelerator")
                if acc_state is None:
                    acc_state = st.get("torch_cuda")
                if acc_state is not None:
                    accelerator.set_rng_state(acc_state, self.runtime.device)
            except Exception as e:
                self.fabric.print(f"WARNING: could not restore RNG state on rank {rank}: {e}")
        else:
            # New rank added by world-size expansion: derive a distinct deterministic stream
            base_seed = int(self.configs.training.get("seed", 27) or 27)
            derived = (base_seed + int(self.step) * 1009 + rank * 7919) % (2**31 - 1)
            random.seed(derived)
            np.random.seed(derived)
            torch.manual_seed(derived)
            accelerator.manual_seed(derived, self.runtime.device)

    def _reconcile_resumed_schedule(self, meta: dict, *, after_auto_batch: bool = False) -> None:
        if not meta:
            return
        train_config = self.configs.training
        saved_world = meta.get("world_size")
        epoch_finished = bool(meta.get("epoch_finished", False))
        cur_world = self.runtime.world_size
        world_changed = saved_world is not None and int(saved_world) != cur_world
        if world_changed and not after_auto_batch:
            self.fabric.print(f"Resuming with changed world size: {saved_world} -> {cur_world}")
        saved_bs = meta.get("batch_size")
        saved_acc = meta.get("accumulate_grad_batches")
        cur_bs = int(train_config.batch_size or 1)
        bs_changed = (not self._auto_batch or after_auto_batch) and saved_bs is not None and int(saved_bs) != cur_bs
        saved_target = meta.get("target_tok_per_batch") or meta.get("global_tok_per_batch")

        accum_resized = False
        if saved_target:
            auto_resize = bool(getattr(train_config, "auto_resize_accum", True))
            if auto_resize and not self._dynamic_accumulate and (world_changed or bs_changed or self._auto_batch):
                self._dynamic_accumulate = True
                self._target_tok_per_batch = int(saved_target)
                if not self._auto_batch or after_auto_batch:
                    self._resolve_dynamic_accumulate(target=int(saved_target))
                    accum_resized = True
            elif self._dynamic_accumulate and not getattr(train_config, "target_tok_per_batch", None):
                self._target_tok_per_batch = int(saved_target)
                if not after_auto_batch and not self._auto_batch:
                    self._resolve_dynamic_accumulate(target=int(saved_target))
                accum_resized = True
            elif self._dynamic_accumulate and after_auto_batch:
                accum_resized = True

        if accum_resized:
            max_seq_len = self._effective_seq_len()
            if max_seq_len and cur_bs:
                self.configs.set_override(
                    f"training.token_per_batch={max_seq_len * cur_bs * int(train_config.accumulate_grad_batches or 1)}"
                )

        if saved_world and saved_bs and saved_acc and (not self._auto_batch or after_auto_batch):
            old_gbs = int(saved_world) * int(saved_bs) * int(saved_acc)
            new_gbs = cur_world * cur_bs * int(train_config.accumulate_grad_batches or 1)
            if old_gbs != new_gbs:
                self.fabric.print(f"WARNING: global batch size changed on resume ({old_gbs} -> {new_gbs}).")

        if train_config.max_steps:
            return
        if not (world_changed or bs_changed or accum_resized) or epoch_finished:
            return
        if self._auto_batch and not after_auto_batch:
            return
        rem_fn = getattr(self.datamodule, "remaining_length", None)
        rem_items = rem_fn() if callable(rem_fn) else None
        if rem_items is None:
            return
        if self.runtime.is_distributed:
            rem_items = int(self.runtime.all_reduce_scalars([rem_items], op="max")[0])
        batch_size = max(cur_bs, 1)
        accum = max(int(train_config.accumulate_grad_batches or 1), 1)
        rem_batches = math.ceil(rem_items / batch_size) if rem_items > 0 else 0
        rem_steps = rem_batches // accum
        max_epochs = max(int(getattr(train_config, "max_epochs", 1) or 1), 1)
        future_epochs = max(0, max_epochs - 1 - int(self.epoch))
        full_epoch_steps = (self.total_batches // accum) if self.total_batches else 0
        new_total = int(self.step) + rem_steps + future_epochs * full_epoch_steps
        if new_total > 0 and new_total != self.total_steps:
            self.fabric.print(
                f"Adjusting total_steps on resume ({self.total_steps} -> {new_total}, "
                f"step={self.step}, remaining_this_epoch={rem_steps})."
            )
            self.total_steps = new_total
            self.configs.set_override(f"training.total_steps={self.total_steps}")
            if getattr(self.logger, "set_total", None):
                self.logger.set_total(self.total_steps)
            self.schedulers = configure_lr_schedulers(self.configs.training, self.optimizers)

    def _restore_states(self):
        if self.checkpoint_holder is None:
            self.run_uid = self._new_run_uid()
            self._resuming_log = False
            return
        try:
            if self.load_path is None:
                self.run_uid = self._new_run_uid()
                self._resuming_log = False
                return
            state_holder = self.checkpoint_holder.get_states()
            reset_set = getattr(self.checkpoint_holder, "what_to_reset", None) or set()
            if state_holder:
                meta = state_holder.training_meta if isinstance(getattr(state_holder, "training_meta", None), dict) else {}
                can_resume_log = (
                    not bool(self.configs.training.start_from_scratch)
                    and self.configs.training.start_from_step is None
                    and not self._version_advanced
                    and "steps" not in reset_set
                    and "logs" not in reset_set
                )
                if can_resume_log:
                    self.run_uid = meta.get("run_uid") or self._new_run_uid()
                    self._resuming_log = True
                    self._resumed_from_meta = dict(meta)
                else:
                    self.run_uid = self._new_run_uid()
                    self._resuming_log = False
                    self._resumed_from_meta = None
                self.step = state_holder.step
                self.epoch = state_holder.epoch
                self._restore_state(self.optimizers, state_holder.optimizer, "optimizer",
                                    on_load=lambda o: self._optimizer_state_to_device(o, self.fabric.device))
                if not meta.get("epoch_finished", False):
                    self._restore_state(self.datamodule, state_holder.datamodule, "datamodule")
                self._reconcile_resumed_schedule(meta)
                self._restore_state(
                    self.schedulers,
                    state_holder.lr_scheduler,
                    "lr_scheduler",
                    on_load=self._sync_optimizer_lr_from_scheduler,
                )
                if self._auto_batch:
                    self._saved_scheduler_state = state_holder.lr_scheduler
                    self._saved_training_meta = meta
                if "rng" not in reset_set and "steps" not in reset_set:
                    self._restore_rng_state(meta.get("rng_state"))
            else:
                self.run_uid = self._new_run_uid()
                self._resuming_log = False
        finally:
            self.checkpoint_holder.release()

    def _build_resume_info(self) -> dict:
        prev = self._resumed_from_meta or {}
        t = self.configs.training
        gpu_name = accelerator.device_name(self.runtime.device) or None
        return {
            "step": int(self.step),
            "epoch": int(self.epoch),
            "host": socket.gethostname(),
            "prev_host": prev.get("host"),
            "world_size": self.runtime.world_size,
            "prev_world_size": prev.get("world_size"),
            "device_count": int(getattr(t, "device_count", 1) or 1),
            "num_nodes": int(getattr(t, "num_nodes", 1) or 1),
            "batch_size": int(getattr(t, "batch_size", 1) or 1),
            "accumulate_grad_batches": int(getattr(t, "accumulate_grad_batches", 1) or 1),
            "global_tok_per_batch": self._global_tok_per_batch(),
            "precision": getattr(t, "precision", None),
            "checkpoint": self.load_path.name if self.load_path is not None else None,
            "meta": {
                "target_tok_per_batch": self._target_tok_per_batch,
                "auto_batch": self._auto_batch,
                "dynamic_accumulate": self._dynamic_accumulate,
                "prev_batch_size": prev.get("batch_size"),
                "prev_accumulate_grad_batches": prev.get("accumulate_grad_batches"),
                "prev_global_tok_per_batch": prev.get("global_tok_per_batch"),
                "gpu_name": gpu_name,
            },
        }

    def _setup_logger(self):
        # Setup logger
        self.step_ref = [self.step]
        if self.run_uid is None:
            self.run_uid = self._new_run_uid()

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
                        run_uid=self.run_uid,
                        resume_run=self._resuming_log,
                    )
                )
            if self._resuming_log and not self._auto_batch:
                self.logger.log_resume(self._build_resume_info())

        self.model.setup_logging(self.logger, self.step_ref)

    def _setup_fabric_wrapping(self):
        self.dataloader = self.fabric.setup_dataloaders(self.datamodule.train_dataloader())
        self.model, *self.optimizers = self.fabric.setup(self.model, *self.optimizers)
        if hasattr(self.model, "mark_forward_method"):
            self.model.mark_forward_method("training_step")

    def count_training_steps(self):
        """
        Return the total training steps count and per-epoch batch count.
        Expects the datamodule to return the *per rank* length.
        """
        batch_size = self.configs.training.batch_size
        accumulate_grad_batches = self.configs.training.accumulate_grad_batches
        num_nodes = self.configs.training.num_nodes
        max_steps = self.configs.training.max_steps
        max_epochs = max(int(getattr(self.configs.training, "max_epochs", 1) or 1), 1)
        if hasattr(self.datamodule, '__len__'):
            per_rank_data_len = len(self.datamodule)
            runtime = getattr(self, "runtime", None)
            if runtime is not None and runtime.is_distributed:
                per_rank_data_len = int(runtime.all_reduce_scalars([per_rank_data_len], op="max")[0])
            print(f"PER RANK: {per_rank_data_len}")
            print(f"BATCH SIZE: {batch_size}")
            if per_rank_data_len and per_rank_data_len > 0:
                num_batches = math.ceil(per_rank_data_len / batch_size)
                print(f"NUM BATCHES: {num_batches}")
                div_nodes = 1 if getattr(self.datamodule, "distributed_initialized", False) else max(int(num_nodes or 1), 1)
                steps_per_epoch = (num_batches // accumulate_grad_batches) // div_nodes
                total_steps = max_steps if max_steps else steps_per_epoch * max_epochs
                print(f"Accumulate: {accumulate_grad_batches}, nodi: {num_nodes}, total: {total_steps}")

                return total_steps, num_batches
            else:
                return (max_steps, None) if max_steps else (None, None)
        else:
            return (max_steps, None) if max_steps else (None, None)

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
        if self._dynamic_accumulate and self._target_tok_per_batch:
            seq_len = self._effective_seq_len()
            world_size = self._effective_world_size()
            if seq_len > 0:
                target_rows = max(1, int(self._target_tok_per_batch) // (seq_len * world_size))
                max_rows = min(max_rows, target_rows) if max_rows > 0 else target_rows
        self.probe_memory(apply=True, max_rows=max_rows)
        if self._dynamic_accumulate:
            self._resolve_dynamic_accumulate()
        self._update_step_counts()
        if self._saved_training_meta is not None:
            self._reconcile_resumed_schedule(self._saved_training_meta, after_auto_batch=True)
            self.schedulers = configure_lr_schedulers(self.configs.training, self.optimizers)
            self._restore_state(
                self.schedulers,
                self._saved_scheduler_state,
                "lr_scheduler",
                on_load=self._sync_optimizer_lr_from_scheduler,
            )
            self._saved_scheduler_state = None
            self._saved_training_meta = None
        else:
            self.schedulers = configure_lr_schedulers(self.configs.training, self.optimizers)
        if self._resuming_log and not self._is_sandbox:
            self.logger.log_resume(self._build_resume_info())

    @staticmethod
    def _optimizer_state_to_device(optimizer, device):
        keep_step_cpu = not any(
            bool(g.get("capturable") or g.get("fused")) for g in getattr(optimizer, "param_groups", ())
        )
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    if keep_step_cpu and k == "step" and v.ndim == 0:
                        state[k] = v.to("cpu")
                    else:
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
        wrapper = self.runtime.unwrap_for_inference(self.model)
        if not getattr(wrapper, "plugins", None):
            return
        self._sync_label2id()
        use_manager = save_path is None
        if use_manager:
            assert isinstance(self.ckpt_manager, CheckpointDirectoryManager)
            save_path = self.ckpt_manager.plugins_dir(step)
        save_path = Path(save_path)
        self.runtime.barrier()
        if self.fabric is None or self.fabric.is_global_zero:
            save_path.mkdir(parents=True, exist_ok=True)
            for plugin_name, plugin in tqdm(wrapper.plugins.items()):
                plugin_save_path = save_path.joinpath(f"{plugin_name}_e{epoch}_s{step}.pt")
                plugin.save(plugin_save_path)
                print(f"Saved {plugin_name} at {plugin_save_path}")
        self.runtime.barrier()

    def save_parametrizations(self, step, epoch, save_path=None):
        wrapper = self.runtime.unwrap_for_inference(self.model)
        if not getattr(wrapper, "parametrizations", None):
            return []
        if save_path is None:
            assert isinstance(self.ckpt_manager, CheckpointDirectoryManager)
            save_path = self.ckpt_manager.plugins_dir(step)
        save_path = Path(save_path)
        saved = []
        self.runtime.barrier()
        if self.fabric is None or self.fabric.is_global_zero:
            save_path.mkdir(parents=True, exist_ok=True)
            for gname in list(wrapper.parametrizations):
                out = save_path.joinpath(f"{gname}_e{epoch}_s{step}.pt")
                wrapper.save_parametrization(gname, str(out))
                print(f"Saved parametrization '{gname}' at {out}")
                saved.append(out)
        self.runtime.barrier()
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
    def save(self, step, epoch, what="model", model_path=None, plugins_path=None, epoch_finished=False):
        what = {
            "plugin": "plugins",
            "parametrization": "parametrizations",
            "adapter": "parametrizations",
            "adapters": "parametrizations",
        }.get(what, what)
        assert what in ("model", "plugins", "parametrizations", "both"), f"Unknown save target: {what}"
        save_path = None
        if what in ("model", "both"):
            save_path = self.save_checkpoint(step=step, epoch=epoch, save_path=model_path, epoch_finished=epoch_finished)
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

    def save_checkpoint(self, step, epoch, save_path=None, exclude=None, epoch_finished=False):
        use_manager = save_path is None
        if use_manager:
            assert isinstance(self.ckpt_manager, CheckpointDirectoryManager)
            save_path = self.ckpt_manager.return_save_path(step)
        save_path = Path(save_path)
        excl = list(exclude or [])
        wrapper = self.runtime.unwrap_for_inference(self.model)
        if not getattr(wrapper, "parametrizations", None) and "parametrization" not in excl:
            excl.append("parametrization")

        global_tok = self._global_tok_per_batch()
        checkpoint = {
            "state_dict": self.model.stable_state_dict(),
            "optimizer":  self.as_state(obj=self.optimizers, name="Optimizer"),
            "scheduler":  self.as_state(obj=self.schedulers, name="Scheduler"),
            "datamodule": None if epoch_finished else self.datamodule.state_dict(),
            "step":       step,
            "epoch":      epoch,
            "configs":    self.model.configs.save_config(exclude=excl, fmt='dict'),
            "training_meta": {
                "world_size": self.runtime.world_size,
                "host": socket.gethostname(),
                "epoch_finished": bool(epoch_finished),
                "total_steps": self.total_steps,
                "batch_size": self.configs.training.batch_size,
                "accumulate_grad_batches": self.configs.training.accumulate_grad_batches,
                "target_tok_per_batch": self._target_tok_per_batch or global_tok,
                "global_tok_per_batch": global_tok,
                "run_uid": self.run_uid,
                "rng_state": self._gather_rng_state(),
            },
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

    def _dummy_finished_batch(self):
        dev = self.runtime.device
        if getattr(self.configs.training, "varlen_strategy", "unpadding") == "unpadding":
            return UnpaddedTensor(
                tensor=torch.zeros(1, dtype=torch.long, device=dev),
                indices=torch.zeros(1, dtype=torch.long, device=dev),
                cu_seqlens=torch.tensor([0, 1], dtype=torch.int32, device=dev),
                max_seq_len=1,
                original_seq_len=int(getattr(self.datamodule.config, "max_seq_len", 1) or 1),
                batch_size=1,
                following_attributes={},
                attributes={"worker_has_finished": True},
            )
        return PaddedTensor(
            tensor=torch.zeros((1, 1), dtype=torch.long, device=dev),
            padding_mask=torch.ones((1, 1), dtype=torch.bool, device=dev),
            following_attributes={},
            attributes={"worker_has_finished": True},
        )

    def train(self):
        train_config = self.configs.training
        validation_group = self.configs.validation if hasattr(self.configs, 'validation') else None
        speed_every = int(getattr(train_config, 'log_speed_every_n_steps', 0) or 0)
        speed_t0, speed_step0, speed_tokens, speed_seqs = time.perf_counter(), self.step, 0, 0
        self._last_epoch_completed = False

        total_steps = getattr(train_config, 'total_steps', None)
        if validation_group:
            for vname, vcfg in validation_group.items():
                if vcfg.every_percent_steps is not None:
                    if total_steps is None:
                        raise ValueError(f"Validation '{vname}' sets every_percent_steps={vcfg.every_percent_steps} "
                                        f"but training.total_steps is None.")
                    self.configs.set_override(f"validation.{vname}.every_n_steps={int(total_steps * vcfg.every_percent_steps)}")
        # Start of the training steps
        for epoch in range(self.epoch, train_config.max_epochs): # EPOCH LOOP HERE
            if self.control.stop:
                break
            step_limit = getattr(train_config, 'max_steps', None)
            if step_limit is not None and self.step >= step_limit:
                self.fabric.print(f"Max steps: {step_limit} reached.", flush=True)
                break
            self.fabric.print(f"Epoch {epoch}/{train_config.max_epochs}")
            getattr(self.model, 'on_epoch_start', lambda: None)()
            dl_iter = iter(self.dataloader)
            batch_idx = 0
            window_bad = False
            accum_dirty = False
            stopped_early = False
            while True: # BATCH LOOP HERE
                step_limit = getattr(train_config, 'max_steps', None)
                if step_limit is not None and self.step >= step_limit:
                    self.fabric.print(f"Max steps: {step_limit} reached.", flush=True)
                    stopped_early = True
                    break
                try:
                    batch = next(dl_iter)
                    has_batch = True
                except StopIteration:
                    batch = None
                    has_batch = False
                if self.runtime.is_distributed:
                    if not self.runtime.any_active(has_batch):
                        break
                    if not has_batch:
                        batch = self._dummy_finished_batch()
                elif not has_batch:
                    break

                if speed_every and not (isinstance(getattr(batch, "attributes", None), dict) and batch.attributes.get("worker_has_finished", False)):
                    speed_tokens += batch.num_tokens if hasattr(batch, "num_tokens") else 0
                    speed_seqs += len(batch) if hasattr(batch, "__len__") else 0
                accum = max(int(train_config.get('accumulate_grad_batches', 1) or 1), 1)
                is_accumulating = (batch_idx + 1) % accum != 0
                wrapper = self.runtime.unwrap_for_inference(self.model)

                with self.fabric.no_backward_sync(self.model, enabled=is_accumulating):
                    ###
                    loss = self.model.training_step(batch, batch_idx) # MODEL TRAINING STEP HERE
                    ###
                    step_failed = bool(getattr(wrapper, "_last_step_failed", False))
                    non_finite = torch.is_tensor(loss) and not bool(torch.isfinite(loss).all().item())
                    if step_failed or non_finite:
                        window_bad = True
                        loss = wrapper._zero_loss()
                    self._last_loss = loss.detach() if torch.is_tensor(loss) else loss
                    self.fabric.backward(loss / accum)
                accum_dirty = True
                batch_idx += 1

                if not is_accumulating:
                    any_bad = self.runtime.any_active(window_bad) if self.runtime.is_distributed else window_bad
                    window_bad = False
                    accum_dirty = False
                    if any_bad:
                        for optimizer in self.optimizers:
                            optimizer.zero_grad(set_to_none=True)
                        self.logger.log("train/skipped_nonfinite", 1, step=self.step, on_step=True, on_epoch=False)
                        if self.control.poll(self):
                            self.fabric.print(f"[control] ending the loop at step {self.step}", flush=True)
                            stopped_early = True
                            break
                        if self.control.paused:
                            self.control.wait(self)
                            if self.control.stop:
                                self.fabric.print(f"[control] ending the paused loop at step {self.step}", flush=True)
                                stopped_early = True
                                break
                        continue

                    clip_val = train_config.gradient_clip_val
                    if clip_val is not None and clip_val > 0:
                        for optimizer in self.optimizers:
                            self.fabric.clip_gradients(self.model, optimizer, max_norm=clip_val)
                    for optimizer in self.optimizers:
                        optimizer.step()
                    if self.schedulers:
                        for s_idx, scheduler in enumerate(self.schedulers):
                            scheduler.step()
                            self.logger.log(f"lr{s_idx}", scheduler.get_last_lr()[0], step=self.step, prog_bar=True, on_step=True, on_epoch=False)
                    for optimizer in self.optimizers:
                        optimizer.zero_grad()
                    self.step += 1
                    self.step_ref[0] = self.step
                    self.logger.advance()
                    if speed_every and self.step - speed_step0 >= speed_every:
                        self._report_speed(time.perf_counter() - speed_t0, speed_tokens, speed_seqs, self.step - speed_step0)
                        speed_t0, speed_step0, speed_tokens, speed_seqs = time.perf_counter(), self.step, 0, 0

                    if validation_group:
                        for vname, vcfg in validation_group.items():
                            if vcfg.every_n_steps and self.step % vcfg.every_n_steps == 0:
                                self._execute_task_config(vcfg.task, rewind_virtual=False)
                    self._drain_pending_tasks()

                    if train_config.save_every_n_steps > 0 and self.step % train_config.save_every_n_steps == 0:
                        self.save(step=self.step, epoch=self.epoch, what=train_config.save_what)
                    if self.control.poll(self):
                        self.fabric.print(f"[control] ending the loop at step {self.step}", flush=True)
                        stopped_early = True
                        break
                    if self.control.paused:
                        self.control.wait(self)
                        if self.control.stop:
                            self.fabric.print(f"[control] ending the paused loop at step {self.step}", flush=True)
                            stopped_early = True
                            break

            if accum_dirty:
                for optimizer in self.optimizers:
                    optimizer.zero_grad(set_to_none=True)
            if stopped_early or self.control.stop:
                break
            self.epoch += 1
            self._last_epoch_completed = True
            if train_config.save_every_n_epochs > 0 and self.epoch % train_config.save_every_n_epochs == 0:
                self.save(step=self.step, epoch=self.epoch, what=train_config.save_what, epoch_finished=True)
            if validation_group:
                for vname, vcfg in validation_group.items():
                    if vcfg.every_n_epochs and self.epoch % vcfg.every_n_epochs == 0:
                        self._execute_task_config(vcfg.task, rewind_virtual=True)
            self.logger.flush()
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

    def probe_memory(self, fill=None, max_rows=0, steps=3, seq_len=None, apply=False,
                     keep_weights=True, report_path=None):
        return run_memory_probe(
            self, fill=fill, max_rows=max_rows, steps=steps, seq_len=seq_len,
            apply=apply, keep_weights=keep_weights, report_path=report_path,
        )

    def _execute_task_config(self, task_config, rewind_virtual: bool = False):
        task_model = self.runtime.unwrap_for_inference(self.model)
        was_training = bool(getattr(task_model, "training", True)) if task_model is not None else True
        try:
            return task_config.instantiate(
                model=task_model, logger=self.logger, trainer=self, runtime=self.runtime, use_cache=False
            )()
        finally:
            if task_model is not None and hasattr(task_model, "train"):
                task_model.train(was_training)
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
                          model_path=force_model_save_dir, plugins_path=force_plugins_save_dir,
                          epoch_finished=self._last_epoch_completed)
        self.logger.close()
