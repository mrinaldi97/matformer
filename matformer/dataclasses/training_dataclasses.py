from dataclasses import dataclass, field
from typing import Optional, Union, List, Tuple, ClassVar, Literal, Any
from matformer.dataclasses.matformer_config import MatformerConfig, RuntimeConfig
from matformer.matformer_registry import registry


@dataclass
class FreezeConfig(MatformerConfig):
    """Freeze/unfreeze rules: presets ('all', 'backbone', 'plugins', 'plugin:<kind>'),
    socket globs ('socket:<glob>'), layer/component/stable-param globs, or {layer, component} dicts."""
    freeze: List[Any] = field(default_factory=list)
    unfreeze: List[Any] = field(default_factory=list)

    def __post_init__(self):
        if isinstance(self.freeze, (str, dict)):
            self.freeze = [self.freeze]
        if isinstance(self.unfreeze, (str, dict)):
            self.unfreeze = [self.unfreeze]

@registry.register_dataclass("training", "default", default=True)
@dataclass
class TrainingConfig(MatformerConfig, RuntimeConfig):
    ref_data: str = field(default="train", kw_only=True) # Default train the 'train' dataset
    _ref_fields: ClassVar[dict] = {"ref_data": "data"}
    # Everything a run writes hangs off these two names: the log folder and the wandb run off
    # run_name, the .ckpt files and their plugin folders off checkpoint_name.
    _sweep_scoped: ClassVar[list] = ["run_name", "checkpoint_name"]
    # Learning objective
    learning_signal_selector: str = "single"
    learning_signals: List[str] = field(default_factory=lambda: ["masked"])
    selector_config: dict = field(default_factory=dict) # This dict is passed to the selector, check its own documentation



    # Optimizer 
    optimizer: str = "adamw"
    fused_optimizer: bool = False  # Opt-in fused CUDA optimizer kernel (PyTorch 2.9 default foreach=True is often faster on bf16)
    lr: float = 5e-4
    final_lr: float = 2e-5
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-10
    no_decay_for_embedding: bool = False
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    muon_nesterov: bool = True
    clip_threshold: float = 50.0
    clip_alpha: float = 0.5

    # LR scheduling
    lr_scheduling: bool = True
    scheduler: str = "cosine"
    warmup_steps_fraction: float = 0.05 # Fraction of total steps spent warming up (not an absolute step count)
    hold_steps_fraction: float = 0.2    # Fraction of total steps held at peak LR before decay
    polynomial_lr_power: int = 2
    annealing_start_step: Optional[int] = None
    annealing_lr: Optional[float] = None
    gradient_clip_val: float = 1.0
    accumulate_grad_batches: Union[int, str] = 1   # positive int, or "dynamic" (requires target_tok_per_batch)
    target_tok_per_batch: Optional[int] = None     # global target tokens per optimizer step (seq_len * batch_size * accum * world_size)
    auto_resize_accum: bool = True                 # auto-adjust accumulate_grad_batches on resume when world/batch size changes

    # Checkpointing & logging
    save_every_n_steps: int = 5000
    save_every_n_epochs: int = 0   # 0 = disabled; saves at the end of every n-th epoch
    save_what: Literal['model', 'plugins', 'parametrizations', 'both'] = 'both'   # what periodic saves (n steps / n epochs) write
    validate_every_n_steps: int = -1
    max_epochs: int = 1
    checkpoint_name: str = "checkpoint"
    save_dir: Optional[str] = None  # default: $MATFORMER_ASSETS/checkpoints (or ./checkpoints)
    logger: Union[List[str], str] = field(default_factory=lambda: ['sqlite', 'tqdm'])
    log_db: Optional[str] = None   # database location; default: $LOG_ASSETS/matformer.db
    project_name: str = "default_project"
    run_name: str = "default_run"
    sweep_group: Optional[str] = None

    # Runtime (device_count, num_nodes, precision, parallel_strategy, seed inherited from RuntimeConfig)
    varlen_strategy: str = "unpadding"
    batch_size: Optional[Union[int, str]] = None   # a number, or "auto": the probe finds the largest that fits
    token_per_batch: Optional[int] = None # Automatically populated: max_seq_len * batch_size * accumulate_grad_batches
    log_speed_every_n_steps: int = 50 # Throughput is reported every n optimizer steps: 0 switches it off
    total_steps: Optional[int] = 0 # Will be automatically populated
    total_batches: Optional[int] = 0 # Will be automatically populated
    checkpoint: Optional[str] = None
    start_from_scratch: Optional[bool] = False
    start_from_step: Optional[int] = None
    what_to_reset: Optional[Any] = None
    max_steps: Optional[int] = None
    version: Optional[int] = 1
    compile: Optional[bool] = False
    virtual_only: Optional[bool] = False #Use only the virtual model without loading weights
    # Freezing (either flat freeze/unfreeze lists or structured FreezeConfig)
    freeze: Optional[Union[List[Any], str]] = None
    unfreeze: Optional[Union[List[Any], str]] = None
    freeze_config: Optional[Union[FreezeConfig, dict]] = None

    def effective_freeze(self) -> FreezeConfig:
        if isinstance(self.freeze_config, FreezeConfig):
            base_f, base_u = list(self.freeze_config.freeze), list(self.freeze_config.unfreeze)
        elif isinstance(self.freeze_config, dict):
            fc = FreezeConfig.from_dict(self.freeze_config, strict=False)
            base_f, base_u = list(fc.freeze), list(fc.unfreeze)
        else:
            base_f, base_u = [], []
        extra_f = [self.freeze] if isinstance(self.freeze, (str, dict)) else list(self.freeze or [])
        extra_u = [self.unfreeze] if isinstance(self.unfreeze, (str, dict)) else list(self.unfreeze or [])
        return FreezeConfig(freeze=base_f + extra_f, unfreeze=base_u + extra_u)

    def __post_init__(self):
        if isinstance(self.freeze_config, dict):
            self.freeze_config = FreezeConfig.from_dict(self.freeze_config, strict=False)
        if self.target_tok_per_batch is not None:
            self.target_tok_per_batch = int(self.target_tok_per_batch)
            if self.target_tok_per_batch <= 0:
                raise ValueError(f"training.target_tok_per_batch must be a positive integer, got {self.target_tok_per_batch}.")
        if isinstance(self.accumulate_grad_batches, str):
            raw_acc = self.accumulate_grad_batches.strip().lower()
            if raw_acc == "dynamic":
                if not self.target_tok_per_batch:
                    raise ValueError(
                        "training.accumulate_grad_batches='dynamic' requires training.target_tok_per_batch "
                        "to be set to a positive integer."
                    )
                self.accumulate_grad_batches = "dynamic"
            else:
                try:
                    self.accumulate_grad_batches = int(raw_acc)
                except ValueError:
                    raise ValueError(
                        f"training.accumulate_grad_batches must be a positive integer or 'dynamic', got {self.accumulate_grad_batches!r}."
                    ) from None
        if isinstance(self.accumulate_grad_batches, int) and self.accumulate_grad_batches < 1:
            raise ValueError(f"training.accumulate_grad_batches must be >= 1, got {self.accumulate_grad_batches}.")
        if isinstance(self.logger, str):
            raw = self.logger.strip()
            if raw.startswith(("[", "(")) and raw.endswith(("]", ")")):
                import ast
                try:
                    parsed = ast.literal_eval(raw)
                    if isinstance(parsed, (list, tuple)):
                        self.logger = [str(v).strip() for v in parsed if v is not None and str(v).strip()]
                    else:
                        self.logger = [str(parsed).strip()]
                except (ValueError, SyntaxError):
                    self.logger = [p.strip().strip("'\"") for p in raw[1:-1].split(",") if p.strip().strip("'\"")]
            elif "," in raw:
                self.logger = [p.strip().strip("'\"") for p in raw.split(",") if p.strip().strip("'\"")]
            else:
                self.logger = [raw] if raw else ["sqlite"]
        elif isinstance(self.logger, (list, tuple)):
            flat = []
            for entry in self.logger:
                values = entry if isinstance(entry, (list, tuple)) else [entry]
                for value in values:
                    if value is None:
                        continue
                    s = str(value).strip()
                    if s.startswith(("[", "(")) and s.endswith(("]", ")")):
                        import ast
                        try:
                            parsed = ast.literal_eval(s)
                            if isinstance(parsed, (list, tuple)):
                                flat.extend(str(v).strip() for v in parsed if v is not None and str(v).strip())
                                continue
                        except (ValueError, SyntaxError):
                            pass
                    if s:
                        flat.append(s)
            self.logger = flat or ["sqlite"]
