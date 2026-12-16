# matformer/tasks/matformer_task.py
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar

import torch
import torch.distributed as dist

from matformer.dataclasses.matformer_config import MatformerMultiConfig
from matformer.matformer_registry import registry
from matformer.utils.presentations.progress import progress


@dataclass
class TaskConfig(MatformerMultiConfig):
    ref_data: str = field(default="test", kw_only=True)
    _ref_fields: ClassVar[dict] = {"ref_data": "data"}
    _linked_fields: ClassVar[list] = ['tokenizer']
    _mandatory_references: ClassVar[list] = []
    _non_live_fields: ClassVar[frozenset] = frozenset({
        "ref_data", "batch_preprocessors", "batch_postprocessors",
        "save_batch", "save_summary", "save_input_ids", "save_attributes",
        "save_following_attributes", "flatten_dict",
    })
    batch_preprocessors: list = field(default_factory=list)
    batch_postprocessors: list = field(default_factory=list)
    save_batch: bool = False
    save_summary: bool = True
    save_input_ids: bool = False
    save_attributes: bool = False
    save_following_attributes: bool = False
    flatten_dict: bool = False
    presentation: str = "probs"

PRESENTATIONS = ("probs", "argmax", "full", "table")


def per_position(tensor: torch.Tensor) -> torch.Tensor:
    """Reshape a batch result to (positions, classes), one row per prediction."""
    while tensor.dim() > 2:
        tensor = tensor[0]
    return tensor.unsqueeze(0) if tensor.dim() == 1 else tensor


def surface(token: Any) -> str:
    """Display form of a subword ('Ġ' and '▁' become a space, 'Ċ' a newline), only for printing."""
    return (str(token).replace("Ġ", " ").replace("▁", " ")
            .replace("Ċ", "\n").replace("ĉ", "\t"))


def top_k(k: int, n_classes: int) -> int:
    """Number of candidates to keep: k, all of them if k < 0, none if k is 0."""
    return 0 if not k else n_classes if k < 0 else min(k, n_classes)


def class_label(cls_id: Any, *, id2label: dict | None = None, tokenizer: Any = None) -> str:
    """Class id -> human name: the label set when present, otherwise decoded vocabulary token."""
    idx = int(cls_id)
    if id2label and idx in id2label:
        return id2label[idx]
    if tokenizer is not None:
        try:
            text = tokenizer.decode([idx])
            if text:
                return text
        except Exception:
            pass
        try:
            return surface(tokenizer.tokens([idx])[0])
        except Exception:
            pass
    return str(idx)


def _as_list(val: Any) -> list | None:
    if isinstance(val, str):
        return [val]
    if hasattr(val, "tolist"):
        val = val.tolist()
    return list(val) if isinstance(val, (list, tuple)) else None


def prediction_cells(rows: Any, *, id2label: dict | None = None, tokenizer: Any = None) -> list[dict] | None:
    """Build one prediction cell per predicted position from the first result row."""
    if not rows or not isinstance(rows[0], dict) or "topk_ids" not in rows[0]:
        return None
    row = rows[0]
    ids, probs = per_position(row["topk_ids"]), per_position(row["topk_probs"])
    tokens = _as_list(row.get("tokens")) or []
    holes = _as_list(row.get("holes"))
    positions = _as_list(row.get("positions"))
    masked_positions = _as_list(row.get("masked_positions"))
    masked_set = {int(i) for i in masked_positions} if masked_positions is not None else None

    def _cell(row_idx: int, tok: str, position: int, **extra: Any) -> dict:
        return {
            "tok": tok,
            "label": class_label(ids[row_idx][0], id2label=id2label, tokenizer=tokenizer),
            "p": float(probs[row_idx][0]),
            "index": int(row_idx),
            "position": int(position),
            "top": [
                [class_label(c, id2label=id2label, tokenizer=tokenizer), float(q)]
                for c, q in zip(ids[row_idx].tolist(), probs[row_idx].tolist())
            ],
            **extra,
        }

    if bool(row.get("sentence") and positions and tokens and len(positions) <= ids.shape[0]):
        picks = [int(i) for i in positions if int(i) < len(tokens)]
        return [
            _cell(row_index, surface(tokens[position]), position,
                  masked=(True if masked_set is None else position in masked_set))
            for row_index, position in enumerate(picks)
            if row_index < ids.shape[0]
        ]
    if holes:
        picks, names = list(range(min(len(holes), ids.shape[0]))), [surface(h) for h in holes]
    elif positions and len(positions) <= ids.shape[0]:
        picks, names = [int(i) for i in positions], [surface(t) for t in tokens]
    elif ids.shape[0] == 1:
        picks, names = [0], [" ".join(surface(t) for t in tokens) or "sequence"]
    else:
        picks = list(range(ids.shape[0]))
        pieces = row.get("pieces") or []
        names = ([str(one) for one in pieces] if pieces else [surface(t) for t in tokens])[:len(picks)]
        names = names or [str(i + 1) for i in picks]
    return [_cell(p, names[j] if j < len(names) else str(p), p) for j, p in enumerate(picks)]


class BatchProcessor(ABC):
    """Base class for pre/post batch operations (e.g. complicated evaluations); it can change data after each batch or accumulate state for the final summary."""

    @abstractmethod
    def process(self, batch: Any, result: Any = None) -> Any:
        """Process one batch.

        Args:
            batch: the batch.
            result: the task result for the batch, None when used as pre-processor.
        """
        raise NotImplementedError


class MatformerTask(ABC):
    """
    Args:
        config: TaskConfig (or subclass) instance.
        model: loaded Matformer model.
        num_devices: num_devices for dataloader.
        logger: optional MatformerLogger; receives metrics, summaries and (opt-in) records.
        trainer: optional trainer, set when the task runs as evaluation during training.
    """
    requires_data: ClassVar[bool] = True

    def __init__(self, config: TaskConfig, model: Any = None, num_devices: int | None = None,
                 logger: Any = None, trainer: Any = None) -> None:
        """Set up the task and its dataloader (see class docstring)."""
        self.was_initialized = True
        self.config = config
        self.model = model
        self.single_item_id = 0 # Used to count each single saved row
        self.logger = logger
        self.trainer = trainer
        self.execution = None       # logger token linking this task run to its training run
        self._began = False
        self.interactive = False    # True when driven one batch at a time (see __call__)
        self.save_results = True    # False to return results without saving them (see __call__)
        self.stream_callback: Callable | None = None  # Set per call by __call__, read by streamable tasks
        self.metrics = {}             # Numbers of the last run (tokens, seconds), for the console
        self.status = ""              # One line of run-time state the console shows after a run
        self.system_prompt = None     # Chat plumbing, not applied yet (see GenerationTask)
        self.chat_template = None
        self._rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0

        # Instantiate dataloader
        self.dataloader = None
        data = getattr(config, 'data', None)
        if data is not None:
            datamodule = data.instantiate(num_devices=num_devices,
                                          tokenizer=getattr(model, 'tokenizer', None))
            datamodule.setup()
            self.dataloader = datamodule.train_dataloader()
            if self.model and self.model.runtime_mode == 'virtual':
                self.model.activation_store.switch_databank(data.name, rewind=True)

        self.is_training = trainer is not None # True if evaluation is performed during model's training
        if self.is_training:
            self.training_metadata = {
                "project_name": trainer.configs.training.project_name,
                "run_name": trainer.configs.training.run_name
            }
        self.sweep = getattr(getattr(model, 'configs', None), 'active_sweep', None)

    def ensure_began(self) -> None:
        """Call begin_task() once, the first time it is needed."""
        if not self._began:
            self.begin_task()
            self._began = True

    def begin_task(self) -> None:
        """Hook run before the first batch (by default, point a virtual model to this task's data)."""
        data = getattr(self.config, 'data', None)
        if self.model is not None and getattr(self.model, 'runtime_mode', None) == 'virtual' and data is not None:
            self.model.activation_store.switch_databank(data.name, rewind=True)

    def end_task(self) -> None:
        """Hook run after the last batch."""

    def reset(self) -> None:
        """Clear accumulated state."""

    def present(self, rows: Any) -> str | None:
        """Render the rows of one interactive run as text (None = generic rendering).

        Args:
            rows: the results of the run.
        """
        return None

    def clear(self) -> None:
        """Drop run-local buffers (generated context and the like)."""
        self.reset()

    def set_system_prompt(self, text: str | None) -> str:
        """Store the system prompt for a future chat template.

        Args:
            text: the prompt, empty or None to clear it.
        """
        self.system_prompt = text or None
        return f"system prompt {'cleared' if not text else 'set'} (no chat template applied yet)"

    def set_chat_template(self, text: str | None) -> str:
        """Store the chat template name (applying it is not implemented yet).

        Args:
            text: the template name, empty or None to clear it.
        """
        self.chat_template = (text or '').strip() or None
        return (f"chat template '{self.chat_template}' selected (applying it is not implemented yet)"
                if self.chat_template else "chat template cleared")

    def process_batch(self, batch: Any) -> tuple[Any, Any]:
        """Run one batch and return (batch, result); the result is saved, None means nothing to save. Must be implemented.

        Args:
            batch: the batch to process.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement process_batch().")

    def wrap_process_batch(self, batch: Any) -> tuple[Any, Any]:
        """Run process_batch() with the pre/post-processors around it, save the result, return (batch, result)."""
        self.ensure_began()
        device = getattr(self.model, "device", None)
        if device is not None and hasattr(batch, "to"):
            try:
                batch = batch.to(device)
            except Exception:
                pass
        for pre in self.config.batch_preprocessors:
            batch, _ = pre(batch)
        batch, result = self.process_batch(batch)
        for post in self.config.batch_postprocessors:
            batch, result = post(batch, result)
        self.save_batch(batch, result)
        return batch, result

    def compute(self) -> dict | None:
        """Final summary of the run as a dict; override it."""
        return None

    def _position(self) -> tuple[int | None, int | None]:
        """(step, epoch) of the training run driving the task, (None, None) if standalone."""
        return getattr(self.trainer, 'step', None), getattr(self.trainer, 'epoch', None)

    @staticmethod
    def _split(result: Any, size: int) -> list:
        """Turn a batch-level result into `size` per-item results (batch-sized tensors/lists are split, anything else is repeated)."""
        if isinstance(result, dict):
            columns = {key: MatformerTask._split(value, size) for key, value in result.items()}
            return [{key: column[i] for key, column in columns.items()} for i in range(size)]
        if torch.is_tensor(result):
            return list(result) if result.shape and result.shape[0] == size else [result] * size
        if isinstance(result, (list, tuple)) and len(result) == size:
            return list(result)
        return [result] * size

    def records(self, batch: Any, result: Any) -> list[dict]:
        """One record per batch item: the result, plus input ids and attributes if configured."""
        if self.config.save_following_attributes:
            raise NotImplementedError("save_following_attributes is not implemented yet")
        size = len(batch)
        rows = self._split(result, size)
        inputs = batch.pad().detach() if self.config.save_input_ids else None
        attributes = self._split(batch.attributes, size) if self.config.save_attributes else None
        records = []
        for i, row in enumerate(rows):
            self.single_item_id += 1
            data = {"id": self.single_item_id}
            data.update(row if self.config.flatten_dict and isinstance(row, dict) else {"result": row})
            if inputs is not None:
                data['input_ids'] = inputs[i]
            if attributes is not None:
                data['attributes'] = attributes[i]
            records.append(data)
        return records

    def save_batch(self, batch: Any, result: Any) -> None:
        """Send per-item records to the logger when config.save_batch is enabled."""
        if not self.save_results or result is None or not self.config.save_batch or self.logger is None:
            return
        records = self.records(batch, result)
        step, epoch = self._position()
        self.logger.log_records(self.config.name, records, step=step, epoch=epoch, task_run=self.execution)

    def __call__(self, batch: Any = None, save: bool = False, stream_callback: Callable | None = None,
                 delete_keys: list[str] | None = None, wanted_keys: list[str] | None = None) -> Any:
        """Interactive mode: process one batch and return its result (the whole dataset via run() if no batch).

        Args:
            batch: the batch to process, None runs the whole dataset.
            save: save the result to the sinks, False so probing never pollutes the output files.
            stream_callback: called with partial output by tasks that can stream.
            delete_keys: if the result is a dict, drop these keys.
            wanted_keys: if the result is a dict, keep only these keys (wins over delete_keys).
        """
        if batch is None:
            return self.run()
        self.interactive = True
        self.save_results = save
        self.stream_callback = stream_callback
        _, result = self.wrap_process_batch(batch)
        if isinstance(result, dict):
            if wanted_keys is not None:
                return {k: v for k, v in result.items() if k in wanted_keys}
            if delete_keys is not None:
                return {k: v for k, v in result.items() if k not in delete_keys}
        return result

    def _start_execution(self) -> None:
        """Open the logger's record of this run (step/epoch, and whether it is inside a training or standalone)."""
        if self.logger is None or not hasattr(self.logger, 'start_task'):
            self.execution = None
            return
        step, epoch = self._position()
        self.execution = self.logger.start_task(self.config.name, step=step, epoch=epoch,
                                                phase="training" if self.is_training else "standalone")

    def _end_execution(self) -> None:
        """Close the logger's record of this run."""
        if self.execution is not None:
            self.logger.finish_task(self.execution)
            self.execution = None

    def run(self) -> dict | None:
        """Run process_batch() on every batch, then compute() once and return the summary.

        Tasks with requires_data = False (weight or module analysis) skip the loader and just run compute().
        """
        if self.dataloader is None and self.requires_data:
            raise AssertionError("run() needs a data_config at construction time. If you want to "
                                 "run the task interactively, call it without .run()")
        self.stream_callback = None
        self.interactive = False
        self.save_results = True
        self.begin_task()
        self._began = True
        self._start_execution()
        try:
            if self.dataloader is not None:
                desc = getattr(self.config, 'name', '') or type(self).__name__
                for batch in progress(self.dataloader, total=getattr(self.dataloader, 'length', None),
                                      desc=desc, unit="batch"):
                    self.wrap_process_batch(batch)
            summary = self.compute_summary()
            self.end_task()
            return summary
        finally:
            self._end_execution()

    def compute_summary(self) -> dict:
        """Call compute(), add sweep/training info, and log the summary."""
        summary = self.compute() or {}
        if self.sweep is not None:
            summary["sweep"] = self.sweep.name
        step, epoch = self._position()
        if self.is_training:
            summary.update(self.training_metadata)
            summary["epoch"], summary["step"] = epoch, step
        if self.logger is not None:
            for key, value in summary.items():
                self.logger.log(f"{self.config.name}/{key}", value)
            if self.config.save_summary:
                self.logger.log_summary(self.config.name, summary, step=step, epoch=epoch,
                                        task_run=self.execution)
        return summary
