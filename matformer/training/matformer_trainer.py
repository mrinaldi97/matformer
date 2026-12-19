import math, os, socket, time, torch
from pathlib import Path
from tqdm import tqdm

from matformer.loading.utils import make_holder
from matformer.logging import MatformerLogger, run_dir_for
from matformer.matformer_registry import accelerator, registry
from matformer.matformer_wrapper import load_model
from matformer.training import control, utils as train_utils
from matformer.training.ckpt_manager import CheckpointDirectoryManager
from matformer.training.lr_scheduler import configure_lr_schedulers
from matformer.training.memory_probe import probe_memory as run_memory_probe, write_memory_report
from matformer.utils import env_variables
from matformer.utils.distributed import Runtime, build_fabric


class MatformerTrainer:
    def __init__(self, configs, device='auto', logger=None, fabric=None, fabric_loggers=None, hooks=None):
        assert "training" in configs.list_configs(), "You cannot call the trainer without a 'trainer' section in the configs"
        self.configs = configs
        tcfg = configs.training
        self._auto_batch = str(getattr(tcfg, "batch_size", "") or "").strip().lower() == "auto"
        if self._auto_batch:
            self.configs.set_override("training.batch_size=1")  # @TODO: More elegant?
        self._dynamic_accumulate = str(getattr(tcfg, "accumulate_grad_batches", "") or "").strip().lower() == "dynamic"
        self._target_tok_per_batch = int(raw) if (raw := getattr(tcfg, "target_tok_per_batch", None)) else None
        if self._dynamic_accumulate:
            if not self._target_tok_per_batch or self._target_tok_per_batch <= 0:
                raise ValueError("training.accumulate_grad_batches='dynamic' requires a positive training.target_tok_per_batch.")
            self.configs.set_override("training.accumulate_grad_batches=1")
        self.device, self.logger, self.fabric, self.hooks = device, logger, fabric, hooks
        self._is_sandbox = logger is not None
        self.fabric_loggers = fabric_loggers if fabric_loggers is not None else {}
        self.epoch = self.step = 0
        self._last_epoch_completed = self._version_advanced = self._resuming_log = False
        self.run_uid = self._saved_scheduler_state = self._saved_training_meta = self._resumed_from_meta = None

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
        tcfg = self.configs.training
        if self.fabric is None:
            self.fabric_loggers = {
                name: fl for name in tcfg.logger
                if (fl := registry.create("logger", name).build_fabric_logger(tcfg)) is not None
            }
            self.fabric = build_fabric(
                accelerator=self.device, devices=tcfg.device_count, num_nodes=tcfg.num_nodes,
                precision=tcfg.precision, strategy=tcfg.parallel_strategy,
                loggers=list(self.fabric_loggers.values()), seed=tcfg.get('seed', 27), inference=False,
            )
        self.runtime = Runtime.from_fabric(self.fabric, strategy=tcfg.parallel_strategy or "ddp", precision=tcfg.precision)

    def _setup_checkpoint(self):
        """Uses CheckpointDirectoryManager to decide whether to resume from a checkpoint or start from scratch."""
        tcfg = self.configs.training
        self.ckpt_manager = CheckpointDirectoryManager(
            tcfg.save_dir, tcfg.checkpoint_name, tcfg.version,
            sweep=getattr(self.configs, "active_sweep", None),
            project_name=getattr(tcfg, "project_name", None), run_name=getattr(tcfg, "run_name", None),
        )
        explicit_ckpt = tcfg.checkpoint or self.configs.checkpoint_path()
        prev_version = int(self.ckpt_manager.current_version)
        distributed = getattr(self, "runtime", None) is not None and self.runtime.is_distributed
        if not distributed or self.runtime.is_global_zero:
            self.load_path, _, reason = self.ckpt_manager.decide_checkpoint(explicit_ckpt, tcfg.start_from_scratch, tcfg.start_from_step)
            ver = int(self.ckpt_manager.current_version)
            self._version_advanced = ver != prev_version
            decision = (str(self.load_path) if self.load_path is not None else None, ver, reason, self._version_advanced)
        else:
            decision = None
        if distributed:
            lp_str, ver, reason, ver_adv = self.runtime.broadcast_object(decision, src=0)
            self.ckpt_manager.set_version(ver)
            self.load_path = Path(lp_str) if lp_str is not None else None
            self._version_advanced = bool(ver_adv)
        tcfg.version = int(self.ckpt_manager.current_version)
        self.fabric.print("======== STARTING TRAINING ========")
        self.fabric.print(f"Checkpoint: {reason}")
        base_model = getattr(getattr(self.configs, "model", None), "base_model", None)
        if self.load_path:
            self.checkpoint_holder = registry.create("checkpoint_holder", "matformer", path=self.load_path, what_to_reset=tcfg.what_to_reset)
            if base_model:
                self.fabric.print("Checkpoint is loaded instead of the base model.")
        elif base_model:
            self.fabric.print(f"Training is inheriting weights and config from the base model: {base_model}.")
            self.checkpoint_holder = make_holder(base_model)
        else:
            self.checkpoint_holder = None

    def _setup_model(self):
        label2id = getattr(getattr(self.configs.training, "data", None), "label2id", None)
        if label2id:
            for cfg in train_utils.num_classes_targets(self.configs):
                if hasattr(cfg, "num_classes") and cfg.num_classes != len(label2id):
                    self.fabric.print(f"WARNING: overriding num_classes={cfg.num_classes} -> {len(label2id)} from data.label2id")
                    cfg.num_classes = len(label2id)
            train_utils.sync_label2id(self.configs, label2id=label2id)
        model_dict = load_model(
            checkpoint_holder=self.checkpoint_holder, configs=self.configs, inference=False,
            dtype=train_utils.precision_dtype(self.configs.training.precision),
            map_location=self.runtime.device, release_holder=False,
        )
        self.configs = model_dict['configs']  # Configs are returned by the model and overwrite the original
        self.configs.training.version = int(self.ckpt_manager.current_version)
        self.model = model_dict['model']
        if label2id:
            train_utils.sync_label2id(self.configs, model=self.model, label2id=label2id)
        self.fabric.print(f"MISSING: {model_dict['missing']}")
        self.fabric.print(f"UNEXPECTED: {model_dict['unexpected']}")
        if isinstance(model_dict['additional_weights_results'], list):
            for r in model_dict['additional_weights_results']:
                print(f"Additional weights: path {r['path']}, MISSING: {r['missing']}, UNEXPECTED: {r['unexpected']}")
        if self.configs.training.compile:
            raise NotImplementedError

    def _effective_seq_len(self) -> int:
        seq = getattr(getattr(getattr(self, "datamodule", None), "config", None), "max_seq_len", None)
        if not seq:
            seq = getattr(getattr(self.configs, "model", None), "max_position_embeddings", None)
        return int(seq) if seq else 0

    def _effective_world_size(self) -> int:
        if getattr(self, "runtime", None) is not None:
            return max(int(self.runtime.world_size), 1)
        tcfg = self.configs.training
        return max(int(getattr(tcfg, "device_count", 1) or 1) * int(getattr(tcfg, "num_nodes", 1) or 1), 1)

    def _global_tok_per_batch(self) -> int | None:
        seq_len, tcfg = self._effective_seq_len(), self.configs.training
        bs, acc = int(getattr(tcfg, "batch_size", 0) or 0), int(getattr(tcfg, "accumulate_grad_batches", 1) or 1)
        return seq_len * bs * acc * self._effective_world_size() if (seq_len > 0 and bs > 0) else None

    def _resolve_dynamic_accumulate(self, target: int | None = None) -> int:
        tcfg = self.configs.training
        target_val = int(target or self._target_tok_per_batch or getattr(tcfg, "target_tok_per_batch", 0) or 0)
        if target_val <= 0:
            raise ValueError("Dynamic accumulate_grad_batches requires a positive target_tok_per_batch.")
        seq_len = self._effective_seq_len()
        if seq_len <= 0:
            raise ValueError("Dynamic accumulate_grad_batches requires data.max_seq_len or model.max_position_embeddings.")
        batch_size, world_size = max(int(tcfg.batch_size or 1), 1), self._effective_world_size()
        micro_tokens = seq_len * batch_size * world_size
        low_k = max(1, target_val // micro_tokens)
        k = low_k if abs(low_k * micro_tokens - target_val) <= abs((low_k + 1) * micro_tokens - target_val) else low_k + 1
        actual = k * micro_tokens
        self._target_tok_per_batch = target_val
        tcfg.accumulate_grad_batches = k
        self.configs.set_override(f"training.accumulate_grad_batches={k}")
        printer = self.fabric.print if getattr(self, "fabric", None) is not None else print
        note = " (clamped to minimum 1)" if micro_tokens > target_val else ""
        printer(
            f"[accum] seq_len={seq_len}, batch_size={batch_size}, world_size={world_size} -> "
            f"setting accumulate_grad_batches={k} to reach {actual:,} token_per_batch "
            f"(target: {target_val:,}, delta: {actual - target_val:+,}){note}"
        )
        return k

    def _setup_data(self):
        self.datamodule = self.configs.training.data.instantiate(runtime=self.runtime)
        self.datamodule.setup()  # Done here to correctly count the total training steps
        if self._dynamic_accumulate and not self._auto_batch:
            self._resolve_dynamic_accumulate()
        self._update_step_counts()
        self.fabric.print(f"token_per_batch: {self.configs.training.token_per_batch}")
        if self.total_steps is None:
            self.fabric.print("The Datamodule is not returning the length. Thus, LR scheduling is disabled")
            self.configs.set_override("training.lr_scheduling=False")
        train_utils.validate_num_classes(self.configs, self.datamodule)
        train_utils.sync_label2id(self.configs, model=self.model, datamodule=self.datamodule)

    def _setup_optimization(self):
        tcfg = self.configs.training
        if not any(p.requires_grad for p in self.model.parameters()):
            raise ValueError("Cannot start training: model has no trainable parameters (all parameters are frozen).")
        opt = registry.create("optimizer", tcfg.optimizer, model=self.model, config=tcfg)
        self.optimizers = opt if isinstance(opt, list) else [opt]
        self.schedulers = configure_lr_schedulers(tcfg, self.optimizers)

    def _reconcile_resumed_schedule(self, meta: dict, *, after_auto_batch: bool = False) -> None:
        if not meta:
            return
        tcfg = self.configs.training
        saved_world, saved_bs, saved_acc = meta.get("world_size"), meta.get("batch_size"), meta.get("accumulate_grad_batches")
        cur_world, cur_bs = self.runtime.world_size, int(tcfg.batch_size or 1)
        world_changed = saved_world is not None and int(saved_world) != cur_world
        if world_changed and not after_auto_batch:
            self.fabric.print(f"Resuming with changed world size: {saved_world} -> {cur_world}")

        saved_target = meta.get("target_tok_per_batch") or meta.get("global_tok_per_batch")
        auto_resize = bool(getattr(tcfg, "auto_resize_accum", True))
        explicit_target = getattr(tcfg, "target_tok_per_batch", None)
        if self._auto_batch and not after_auto_batch:
            # Defer resizing/step recalculation until probe_memory picks the real batch_size.
            if saved_target and ((auto_resize and not self._dynamic_accumulate) or (self._dynamic_accumulate and not explicit_target)):
                self._dynamic_accumulate, self._target_tok_per_batch = True, int(saved_target)
            return

        bs_changed = saved_bs is not None and int(saved_bs) != cur_bs
        accum_resized = False
        if saved_target:
            if auto_resize and not self._dynamic_accumulate and (world_changed or bs_changed or self._auto_batch):
                self._dynamic_accumulate = accum_resized = True
                self._resolve_dynamic_accumulate(target=int(saved_target))
            elif self._dynamic_accumulate and (not explicit_target or after_auto_batch):
                accum_resized = True
                if not explicit_target:
                    self._target_tok_per_batch = int(saved_target)
                    if not after_auto_batch:
                        self._resolve_dynamic_accumulate(target=int(saved_target))

        cur_acc = max(int(self.configs.training.accumulate_grad_batches or 1), 1)
        if accum_resized and (seq_len := self._effective_seq_len()) and cur_bs:
            self.configs.set_override(f"training.token_per_batch={seq_len * cur_bs * cur_acc}")
        if saved_world and saved_bs and saved_acc:
            old_gbs, new_gbs = int(saved_world) * int(saved_bs) * int(saved_acc), cur_world * cur_bs * cur_acc
            if old_gbs != new_gbs:
                self.fabric.print(f"WARNING: global batch size changed on resume ({old_gbs} -> {new_gbs}).")

        if self.configs.training.max_steps or meta.get("epoch_finished", False) or not (world_changed or bs_changed or accum_resized):
            return
        rem_fn = getattr(self.datamodule, "remaining_length", None)
        rem_items = rem_fn() if callable(rem_fn) else None
        if rem_items is None:
            return
        if self.runtime.is_distributed:
            rem_items = int(self.runtime.all_reduce_scalars([rem_items], op="max")[0])
        rem_steps = (math.ceil(rem_items / max(cur_bs, 1)) if rem_items > 0 else 0) // cur_acc
        future_epochs = max(0, max(int(getattr(self.configs.training, "max_epochs", 1) or 1), 1) - 1 - int(self.epoch))
        new_total = int(self.step) + rem_steps + future_epochs * ((self.total_batches // cur_acc) if self.total_batches else 0)
        if new_total > 0 and new_total != self.total_steps:
            self.fabric.print(f"Adjusting total_steps on resume ({self.total_steps} -> {new_total}, step={self.step}, remaining_this_epoch={rem_steps}).")
            self.total_steps = new_total
            self.configs.set_override(f"training.total_steps={new_total}")
            if getattr(self.logger, "set_total", None):
                self.logger.set_total(new_total)
            self.schedulers = configure_lr_schedulers(self.configs.training, self.optimizers)

    def _restore_states(self):
        self.run_uid, self._resuming_log, self._resumed_from_meta = None, False, None
        tcfg = self.configs.training
        if self.checkpoint_holder is not None:
            try:
                state_holder = self.checkpoint_holder.get_states() if self.load_path is not None else None
                if state_holder:
                    reset_set = getattr(self.checkpoint_holder, "what_to_reset", None) or set()
                    meta = state_holder.training_meta if isinstance(getattr(state_holder, "training_meta", None), dict) else {}
                    if (
                        not tcfg.start_from_scratch and tcfg.start_from_step is None
                        and not self._version_advanced and "steps" not in reset_set and "logs" not in reset_set
                    ):
                        self.run_uid, self._resuming_log, self._resumed_from_meta = meta.get("run_uid"), True, dict(meta)
                    self.step, self.epoch = state_holder.step, state_holder.epoch
                    train_utils.restore_state(self.optimizers, state_holder.optimizer, "optimizer", on_load=lambda o: train_utils.optimizer_state_to_device(o, self.fabric.device))
                    if not meta.get("epoch_finished", False):
                        train_utils.restore_state(self.datamodule, state_holder.datamodule, "datamodule")
                    self._reconcile_resumed_schedule(meta)
                    train_utils.restore_state(self.schedulers, state_holder.lr_scheduler, "lr_scheduler", on_load=train_utils.sync_optimizer_lr_from_scheduler)
                    if self._auto_batch:
                        self._saved_scheduler_state, self._saved_training_meta = state_holder.lr_scheduler, meta
                    if "rng" not in reset_set and "steps" not in reset_set:
                        train_utils.restore_rng_state(self.runtime, meta.get("rng_state"), step=self.step, base_seed=int(self.configs.training.get("seed", 27) or 27), printer=self.fabric.print)
            finally:
                self.checkpoint_holder.release()
        if not self.run_uid:
            self.run_uid = train_utils.new_run_uid(getattr(self, "runtime", None))
            
    def _build_resume_info(self) -> dict:
        prev, tcfg = self._resumed_from_meta or {}, self.configs.training
        return {
            "step": int(self.step), "epoch": int(self.epoch),
            "host": socket.gethostname(), "prev_host": prev.get("host"),
            "world_size": self.runtime.world_size, "prev_world_size": prev.get("world_size"),
            "device_count": int(getattr(tcfg, "device_count", 1) or 1), "num_nodes": int(getattr(tcfg, "num_nodes", 1) or 1),
            "batch_size": int(getattr(tcfg, "batch_size", 1) or 1),
            "accumulate_grad_batches": int(getattr(tcfg, "accumulate_grad_batches", 1) or 1),
            "global_tok_per_batch": self._global_tok_per_batch(),
            "precision": getattr(tcfg, "precision", None),
            "checkpoint": self.load_path.name if self.load_path is not None else None,
            "meta": {
                "target_tok_per_batch": self._target_tok_per_batch,
                "auto_batch": self._auto_batch, "dynamic_accumulate": self._dynamic_accumulate,
                "prev_batch_size": prev.get("batch_size"),
                "prev_accumulate_grad_batches": prev.get("accumulate_grad_batches"),
                "prev_global_tok_per_batch": prev.get("global_tok_per_batch"),
                "gpu_name": accelerator.device_name(self.runtime.device) or None,
            },
        }

    def _setup_logger(self):
        self.step_ref = [self.step]
        if not self.run_uid:
            self.run_uid = train_utils.new_run_uid(getattr(self, "runtime", None))
        if self.logger is None:
            self.logger = MatformerLogger()
            for name in self.configs.training.logger:
                self.logger.add(registry.create(
                    "logger", name, fabric=self.fabric, fabric_logger=self.fabric_loggers.get(name),
                    total=self.total_steps, initial=self.step_ref[0], configs=self.configs,
                    run_uid=self.run_uid, resume_run=self._resuming_log,
                ))
            if self._resuming_log and not self._auto_batch:
                self.logger.log_resume(self._build_resume_info())
        self.model.setup_logging(self.logger, self.step_ref)

    def _setup_fabric_wrapping(self):
        self.dataloader = self.fabric.setup_dataloaders(self.datamodule.train_dataloader())
        self.model, *self.optimizers = self.fabric.setup(self.model, *self.optimizers)
        if hasattr(self.model, "mark_forward_method"):
            self.model.mark_forward_method("training_step")

    def count_training_steps(self):
        """Return (total_steps, per_epoch_batches). Expects per-rank length from datamodule."""
        tcfg = self.configs.training
        batch_size, accum, num_nodes, max_steps = tcfg.batch_size, tcfg.accumulate_grad_batches, tcfg.num_nodes, tcfg.max_steps
        max_epochs = max(int(getattr(tcfg, "max_epochs", 1) or 1), 1)
        if hasattr(self.datamodule, "__len__"):
            per_rank_data_len = len(self.datamodule)
            if getattr(self, "runtime", None) is not None and self.runtime.is_distributed:
                per_rank_data_len = int(self.runtime.all_reduce_scalars([per_rank_data_len], op="max")[0])
            print(f"PER RANK: {per_rank_data_len}\nBATCH SIZE: {batch_size}")
            if per_rank_data_len and per_rank_data_len > 0:
                num_batches = math.ceil(per_rank_data_len / batch_size)
                div_nodes = 1 if getattr(self.datamodule, "distributed_initialized", False) else max(int(num_nodes or 1), 1)
                total_steps = max_steps if max_steps else ((num_batches // accum) // div_nodes) * max_epochs
                print(f"NUM BATCHES: {num_batches}\nAccumulate: {accum}, nodi: {num_nodes}, total: {total_steps}")
                return total_steps, num_batches
        return (max_steps, None) if max_steps else (None, None)

    def _update_step_counts(self):
        self.total_steps, self.total_batches = self.count_training_steps()
        self.configs.set_override(f"training.total_steps={self.total_steps}")
        self.configs.set_override(f"training.total_batches={self.total_batches}")
        max_seq_len, batch_size = getattr(self.datamodule.config, "max_seq_len", None), getattr(self.datamodule.config, "batch_size", None)
        if max_seq_len and batch_size:
            self.configs.set_override(f"training.token_per_batch={max_seq_len * batch_size * self.configs.training.accumulate_grad_batches}")
        if getattr(self.logger, "set_total", None):
            self.logger.set_total(self.total_steps)
        if getattr(self.logger, "log_hyperparameters", None):
            self.logger.log_hyperparameters(self.configs)

    def _resolve_auto_batch(self):
        try:
            max_rows = max(int(len(self.datamodule) or 0), 0)
        except Exception:
            max_rows = 0
        if self._dynamic_accumulate and self._target_tok_per_batch and (seq_len := self._effective_seq_len()) > 0:
            target_rows = max(1, int(self._target_tok_per_batch) // (seq_len * self._effective_world_size()))
            max_rows = min(max_rows, target_rows) if max_rows > 0 else target_rows
        self.probe_memory(apply=True, max_rows=max_rows)
        if self._dynamic_accumulate:
            self._resolve_dynamic_accumulate()
        self._update_step_counts()
        if self._saved_training_meta is not None:
            self._reconcile_resumed_schedule(self._saved_training_meta, after_auto_batch=True)
        self.schedulers = configure_lr_schedulers(self.configs.training, self.optimizers)
        if self._saved_training_meta is not None:
            train_utils.restore_state(self.schedulers, self._saved_scheduler_state, "lr_scheduler", on_load=train_utils.sync_optimizer_lr_from_scheduler)
            self._saved_scheduler_state = self._saved_training_meta = None
        if self._resuming_log and not self._is_sandbox:
            self.logger.log_resume(self._build_resume_info())

    @staticmethod
    def as_state(obj, name):
        if isinstance(obj, list):
            return [x.state_dict() for x in obj]
        if hasattr(obj, "state_dict"):
            return obj.state_dict()
        print(f"Impossible to save {name}")
        return None

    def save(self, step, epoch, what="model", model_path=None, plugins_path=None, epoch_finished=False):
        what = {"plugin": "plugins", "parametrization": "parametrizations", "adapter": "parametrizations", "adapters": "parametrizations"}.get(what, what)
        assert what in ("model", "plugins", "parametrizations", "both"), f"Unknown save target: {what}"
        save_path = self.save_checkpoint(step=step, epoch=epoch, save_path=model_path, epoch_finished=epoch_finished) if what in ("model", "both") else None
        if what == "model":
            return save_path

        wrapper = self.runtime.unwrap_for_inference(self.model)
        plugins = getattr(wrapper, "plugins", None) if what in ("plugins", "both") else None
        params = list(getattr(wrapper, "parametrizations", None) or ())
        if not plugins and not params:
            return save_path if save_path is not None else plugins_path

        if plugins:
            train_utils.sync_label2id(self.configs, model=wrapper, datamodule=self.datamodule)
        if plugins_path is None:
            assert isinstance(self.ckpt_manager, CheckpointDirectoryManager)
            out_dir = Path(self.ckpt_manager.plugins_dir(step))
        else:
            out_dir = Path(plugins_path)

        saved_params = []
        self.runtime.barrier()
        if self.fabric is None or self.fabric.is_global_zero:
            out_dir.mkdir(parents=True, exist_ok=True)
            for plugin_name, plugin in (tqdm(plugins.items()) if plugins else ()):
                out = out_dir / f"{plugin_name}_e{epoch}_s{step}.pt"
                plugin.save(out)
                print(f"Saved {plugin_name} at {out}")
            for gname in params:
                out = out_dir / f"{gname}_e{epoch}_s{step}.pt"
                wrapper.save_parametrization(gname, str(out))
                print(f"Saved parametrization '{gname}' at {out}")
                saved_params.append(out)
        self.runtime.barrier()

        if save_path is None:
            save_path = plugins_path or (saved_params[0] if what == "parametrizations" and saved_params else None)
        return save_path

    def save_checkpoint(self, step, epoch, save_path=None, exclude=None, epoch_finished=False):
        use_manager = save_path is None
        if use_manager:
            assert isinstance(self.ckpt_manager, CheckpointDirectoryManager)
            save_path = self.ckpt_manager.return_save_path(step)
        save_path, excl = Path(save_path), list(exclude or [])
        wrapper = self.runtime.unwrap_for_inference(self.model)
        if not getattr(wrapper, "parametrizations", None) and "parametrization" not in excl:
            excl.append("parametrization")

        tcfg, global_tok = self.configs.training, self._global_tok_per_batch()
        checkpoint = {
            "state_dict": self.model.stable_state_dict(),
            "optimizer":  self.as_state(obj=self.optimizers, name="Optimizer"),
            "scheduler":  self.as_state(obj=self.schedulers, name="Scheduler"),
            "datamodule": None if epoch_finished else self.datamodule.state_dict(),
            "step": step, "epoch": epoch,
            "configs": self.model.configs.save_config(exclude=excl, fmt='dict'),
            "training_meta": {
                "world_size": self.runtime.world_size, "host": socket.gethostname(),
                "epoch_finished": bool(epoch_finished), "total_steps": self.total_steps,
                "batch_size": tcfg.batch_size, "accumulate_grad_batches": tcfg.accumulate_grad_batches,
                "target_tok_per_batch": self._target_tok_per_batch or global_tok,
                "global_tok_per_batch": global_tok, "run_uid": self.run_uid,
                "rng_state": train_utils.gather_rng_state(self.runtime),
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

    def _iter_batches(self):
        iterator, sentinel = iter(self.dataloader), object()
        while True:
            batch = next(iterator, sentinel)
            has_batch = batch is not sentinel
            if self.runtime.is_distributed:
                if not self.runtime.any_active(has_batch):
                    break
                yield batch if has_batch else train_utils.make_dummy_finished_batch(
                    self.runtime.device,
                    varlen_strategy=getattr(self.configs.training, "varlen_strategy", "unpadding"),
                    max_seq_len=getattr(self.datamodule.config, "max_seq_len", 1),
                )
            elif not has_batch:
                break
            else:
                yield batch

    def train(self):
        train_config = self.configs.training
        validation_group = getattr(self.configs, "validation", None)
        speed_every = int(getattr(train_config, "log_speed_every_n_steps", 0) or 0)
        speed_t0, speed_step0, speed_tokens, speed_seqs = time.perf_counter(), self.step, 0, 0
        self._last_epoch_completed = False

        total_steps = getattr(train_config, "total_steps", None)
        for vname, vcfg in (validation_group or {}).items():
            if vcfg.every_percent_steps is not None:
                if total_steps is None:
                    raise ValueError(f"Validation '{vname}' sets every_percent_steps={vcfg.every_percent_steps} but training.total_steps is None.")
                self.configs.set_override(f"validation.{vname}.every_n_steps={int(total_steps * vcfg.every_percent_steps)}")

        for epoch in range(self.epoch, train_config.max_epochs):  # EPOCH LOOP HERE
            if self.control.stop:
                break
            if (step_limit := getattr(train_config, "max_steps", None)) is not None and self.step >= step_limit:
                self.fabric.print(f"Max steps: {step_limit} reached.", flush=True)
                break
            self.fabric.print(f"Epoch {epoch}/{train_config.max_epochs}")
            getattr(self.model, "on_epoch_start", lambda: None)()
            window_bad = accum_dirty = stopped_early = False

            for batch_idx, batch in enumerate(self._iter_batches()):  # BATCH LOOP HERE
                if speed_every:
                    attrs = getattr(batch, "attributes", None)
                    if not (isinstance(attrs, dict) and attrs.get("worker_has_finished", False)):
                        speed_tokens += getattr(batch, "num_tokens", 0)
                        speed_seqs += len(batch) if hasattr(batch, "__len__") else 0
                accum = max(int(train_config.get("accumulate_grad_batches", 1) or 1), 1)
                is_accumulating = (batch_idx + 1) % accum != 0
                wrapper = self.runtime.unwrap_for_inference(self.model)

                with self.fabric.no_backward_sync(self.model, enabled=is_accumulating):
                    loss = self.model.training_step(batch, batch_idx)  # MODEL TRAINING STEP HERE
                    if getattr(wrapper, "_last_step_failed", False) or (torch.is_tensor(loss) and not torch.isfinite(loss).all().item()):
                        window_bad, loss = True, wrapper._zero_loss()
                    self._last_loss = loss.detach() if torch.is_tensor(loss) else loss  # Used by control.py
                    self.fabric.backward(loss / accum)
                accum_dirty = True
                if is_accumulating:
                    continue

                any_bad = self.runtime.any_active(window_bad) if self.runtime.is_distributed else window_bad
                window_bad = accum_dirty = False
                if any_bad:
                    for opt in self.optimizers:
                        opt.zero_grad(set_to_none=True)
                    self.logger.log("train/skipped_nonfinite", 1, step=self.step, on_step=True, on_epoch=False)
                else:
                    if (clip_val := train_config.gradient_clip_val) is not None and clip_val > 0:
                        for opt in self.optimizers:
                            self.fabric.clip_gradients(self.model, opt, max_norm=clip_val)
                    for opt in self.optimizers:
                        opt.step()
                    for s_idx, sched in enumerate(self.schedulers or ()):
                        sched.step()
                        self.logger.log(f"lr{s_idx}", sched.get_last_lr()[0], step=self.step, prog_bar=True, on_step=True, on_epoch=False)
                    for opt in self.optimizers:
                        opt.zero_grad()
                    self.step += 1
                    self.step_ref[0] = self.step
                    self.logger.advance()
                    if speed_every and self.step - speed_step0 >= speed_every:
                        self._report_speed(time.perf_counter() - speed_t0, speed_tokens, speed_seqs, self.step - speed_step0)
                        speed_t0, speed_step0, speed_tokens, speed_seqs = time.perf_counter(), self.step, 0, 0
                    for _, vcfg in (validation_group or {}).items():
                        if vcfg.every_n_steps and self.step % vcfg.every_n_steps == 0:
                            self._execute_task_config(vcfg.task, rewind_virtual=False)
                    while self._pending_tasks:
                        self.run_task(self._pending_tasks.pop(0))
                    if train_config.save_every_n_steps > 0 and self.step % train_config.save_every_n_steps == 0:
                        self.save(step=self.step, epoch=self.epoch, what=train_config.save_what)

                if self.control.poll(self):
                    self.fabric.print(f"[control] ending the loop at step {self.step}", flush=True)
                    stopped_early = True
                elif self.control.paused:
                    self.control.wait(self)
                    if self.control.stop:
                        self.fabric.print(f"[control] ending the paused loop at step {self.step}", flush=True)
                        stopped_early = True
                if not stopped_early and (step_limit := getattr(train_config, "max_steps", None)) is not None and self.step >= step_limit:
                    self.fabric.print(f"Max steps: {step_limit} reached.", flush=True)
                    stopped_early = True
                if stopped_early:
                    break

            if accum_dirty:
                for opt in self.optimizers:
                    opt.zero_grad(set_to_none=True)
            if stopped_early or self.control.stop:
                break
            self.epoch += 1
            self._last_epoch_completed = True
            if train_config.save_every_n_epochs > 0 and self.epoch % train_config.save_every_n_epochs == 0:
                self.save(step=self.step, epoch=self.epoch, what=train_config.save_what, epoch_finished=True)
            for _, vcfg in (validation_group or {}).items():
                if vcfg.every_n_epochs and self.epoch % vcfg.every_n_epochs == 0:
                    self._execute_task_config(vcfg.task, rewind_virtual=True)
            self.logger.flush()

    def _report_speed(self, seconds, tokens, sequences, steps):
        seconds, steps = max(float(seconds), 1e-9), max(int(steps), 1)
        world = max(int(getattr(self.fabric, "world_size", 1) or 1), 1)
        tok_s = tokens / seconds
        speed = {
            "tokens_per_second": tok_s, "tokens_per_second_cluster": world * tok_s,
            "sequences_per_second": sequences / seconds, "steps_per_second": steps / seconds,
            "step_ms": 1000.0 * seconds / steps,
        }
        for key, value in speed.items():
            self.logger.log(f"speed/{key}", value, prog_bar=(key == "tokens_per_second"))
        self._last_speed = speed
        return speed

    def probe_memory(self, fill=None, max_rows=0, steps=3, seq_len=None, apply=False, keep_weights=True, report_path=None):
        return run_memory_probe(self, fill=fill, max_rows=max_rows, steps=steps, seq_len=seq_len, apply=apply, keep_weights=keep_weights, report_path=report_path)

    def _execute_task_config(self, task_config, rewind_virtual: bool = False):
        task_model = self.runtime.unwrap_for_inference(self.model)
        was_training = bool(getattr(task_model, "training", True)) if task_model is not None else True
        try:
            return task_config.instantiate(model=task_model, logger=self.logger, trainer=self, runtime=self.runtime, use_cache=False)()
        finally:
            if task_model is not None and hasattr(task_model, "train"):
                task_model.train(was_training)
            if getattr(self.model, "runtime_mode", None) == "virtual":
                self.model.activation_store.switch_databank(self.configs.training.data.name, rewind=rewind_virtual)
            getattr(self.logger, "drain", self.logger.flush)()

    def queue_task(self, spec: dict) -> None:
        self._pending_tasks.append(spec)

    def run_task(self, spec: dict):
        """Run an ad-hoc or configured task through the same runner used by validation."""
        task_config = train_utils.resolve_task_config(self.configs, spec)
        print(f"[control] running task '{task_config.name}' ({task_config._matformer_variant}) at step {self.step}", flush=True)
        return self._execute_task_config(task_config, rewind_virtual=False)

    def run(self, save_at_end=True, save_model=True, save_plugins=False, save_parametrizations=None,
            force_model_save_dir=None, force_plugins_save_dir=None):
        self.train()
        write_memory_report(self)
        # A stop requested through the control channel already wrote its checkpoint in the loop.
        if save_at_end and not self.control.stop:
            print("Training completed. Saving model.")
            save_att = bool(save_plugins or save_parametrizations)
            if (save_parametrizations is None and getattr(self.configs.training, "save_what", None) == "parametrizations") or (save_parametrizations and not save_model and not save_plugins):
                what = "parametrizations"
            else:
                what = "both" if (save_model and save_att) else ("plugins" if save_att else ("model" if save_model else None))
            if what:
                self.save(
                    step=self.step, epoch=self.epoch, what=what,
                    model_path=force_model_save_dir, plugins_path=force_plugins_save_dir,
                    epoch_finished=self._last_epoch_completed,
                )
        self.logger.close()
