from __future__ import annotations

import math
import re
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, field
from fnmatch import fnmatch
from typing import ClassVar, Optional

import torch

from matformer.dataclasses.tensors_dataclasses import TensorDC
from matformer.matformer_registry import registry
from matformer.tasks.task import MatformerTask, TaskConfig
from matformer.utils.key_templates import parameter_metadata
from matformer.utils.tensor_stats import RunningStats, compute_tensor_stats

_SPECTRAL = {"auto": "auto", "always": True, "never": False}


def _unwrap(model):
    for _ in range(4):
        inner = getattr(model, "module", None) or getattr(model, "_forward_module", None)
        if inner is None or inner is model:
            break
        model = inner
    return model


def _named_parameters(model) -> list:
    wrapper = _unwrap(model)
    mapping = getattr(wrapper, "_mappings", None)
    if mapping and hasattr(wrapper, "_get_weight_pointer"):
        found, seen = [], set()
        for stable in mapping:
            param = wrapper._get_weight_pointer(stable)
            if param is not None and id(param) not in seen:
                seen.add(id(param))
                found.append((stable, param))
        if found:
            return found
    return list(wrapper.named_parameters())


def _numeric(items, prefix=""):
    out = {}
    for key, value in (items or {}).items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_numeric(value, f"{name}_"))
        elif isinstance(value, (int, float)):
            out[name] = float(value)
    return out


def _token_count(obj) -> int:
    tensor = getattr(obj, "tensor", obj)
    if torch.is_tensor(tensor):
        if tensor.numel() == 0:
            return 0
        if (mask := getattr(obj, "padding_mask", None)) is not None:
            return int((~mask).sum())
        if getattr(obj, "isUnpadded", False):
            return int(tensor.shape[0])
        return int(tensor.numel() // max(int(tensor.shape[-1]), 1))
    return sum(int(one.numel()) for one in obj.detach()) if hasattr(obj, "detach") else 0


def _summarize(out: dict, prefix: str, groups: dict, slash: bool = True) -> None:
    for key, acc in groups.items():
        label = str(key).replace(".", "/") if slash else str(key)
        out.update(acc.summary(f"{prefix}/{label}/"))


_NON_LIVE_ANALYSIS = TaskConfig._non_live_fields | frozenset({"presentation"})


@registry.register_dataclass("task", "static_model_analysis")
@dataclass
class StaticModelAnalysisConfig(TaskConfig):
    _ref_fields: ClassVar[dict] = {}
    _basic_fields: ClassVar[tuple] = ("per_parameter", "gradients", "spectral", "outlier_sigma", "families")
    _non_live_fields: ClassVar[frozenset] = _NON_LIVE_ANALYSIS
    per_parameter: bool = True
    gradients: bool = True
    spectral: str = "auto"
    outlier_sigma: float = 6.0
    include: list = field(default_factory=list)
    exclude: list = field(default_factory=list)
    families: list = field(default_factory=list)


@registry.register("task", "static_model_analysis", "default")
class StaticModelAnalysis(MatformerTask):
    requires_data = False

    def process_batch(self, batch):
        return batch, {"summary": self.compute()}

    def present(self, rows) -> Optional[str]:
        if not rows or not isinstance(rows[0], dict) or "summary" not in rows[0]:
            return None
        s = rows[0]["summary"]
        return (f"  Static analysis: {int(s.get('model/parameters', 0)):,} params across "
                f"{int(s.get('model/tensors', 0))} tensors ({len(s)} metrics in Analysis tab)")

    def _wanted(self, name: str, family: str) -> bool:
        if self.config.include and not any(fnmatch(name, pat) for pat in self.config.include):
            return False
        if self.config.exclude and any(fnmatch(name, pat) for pat in self.config.exclude):
            return False
        return not self.config.families or family in self.config.families

    def compute(self) -> dict:
        if self.runtime.is_distributed and not self.runtime.is_sharded:
            out = self._compute_local() if self.runtime.is_global_zero else None
            return self.runtime.broadcast_object(out, src=0)
        return self._compute_local()

    def _compute_local(self) -> dict:
        out, counts = {}, defaultdict(lambda: [0, 0])
        weight_groups, grad_groups = defaultdict(RunningStats), defaultdict(RunningStats)
        total_elements = total_bytes = trainable = total_tensors = 0
        spectral = _SPECTRAL.get(str(self.config.spectral).lower(), "auto")

        for name, param in _named_parameters(self.model):
            if "alibi" in name or "extra_state" in name:
                continue
            meta = parameter_metadata(name)
            if not self._wanted(name, meta["family"]):
                continue
            stats = compute_tensor_stats(param.detach(), spectral=spectral,
                                         outlier_sigma=self.config.outlier_sigma)
            if stats is None:
                continue
            numel, weight = int(param.numel()), max(int(param.numel()), 1)
            layer_key = "none" if meta["layer"] < 0 else str(meta["layer"])
            total_elements += numel
            total_bytes += numel * param.element_size()
            total_tensors += 1
            trainable += numel if param.requires_grad else 0
            for bucket in (meta["family"], f"layer/{layer_key}"):
                counts[bucket][0] += numel
                counts[bucket][1] += 1
            for key in ("all", meta["family"], f"layer/{layer_key}"):
                weight_groups[key].update(stats, weight=weight)
            if self.config.per_parameter:
                prefix = f"weights/{name.replace('.', '/')}/"
                for key, value in (*stats.items(), *meta.items(), ("requires_grad", bool(param.requires_grad))):
                    if isinstance(value, (int, float)):
                        out[f"{prefix}{key}"] = value
            if self.config.gradients and param.grad is not None:
                gstats = compute_tensor_stats(param.grad.detach(), spectral=False,
                                              vector_stats=False, outlier_sigma=self.config.outlier_sigma)
                for key in ("all", f"layer/{layer_key}"):
                    grad_groups[key].update(gstats, weight=weight)
                if self.config.per_parameter:
                    grad_groups[name.replace(".", "/")].update(gstats, weight=weight)

        out.update({"model/parameters": total_elements, "model/trainable_parameters": trainable,
                    "model/frozen_parameters": total_elements - trainable,
                    "model/tensors": total_tensors, "model/bytes": int(total_bytes)})
        for bucket, (n_params, n_tensors) in counts.items():
            out[f"model/{bucket}/parameters"] = n_params
            out[f"model/{bucket}/tensors"] = n_tensors
        _summarize(out, "weights", weight_groups, slash=False)
        _summarize(out, "gradients", grad_groups, slash=False)
        return out


@registry.register_dataclass("task", "activation_analysis")
@dataclass
class ActivationAnalysisConfig(TaskConfig):
    _basic_fields: ClassVar[tuple] = (
        "gradients", "spectral", "outlier_sigma", "record_outliers",
        "outlier_limit", "include", "exclude", "module_logs",
    )
    _non_live_fields: ClassVar[frozenset] = _NON_LIVE_ANALYSIS
    learning_signal: Optional[str] = None
    gradients: bool = True
    per_parameter_gradients: bool = True
    spectral: str = "never"
    outlier_sigma: float = 6.0
    include: list = field(default_factory=list)
    exclude: list = field(default_factory=list)
    module_logs: bool = True
    evaluate_mode: bool = True
    profile: bool = False
    profile_memory: bool = True
    profile_per_module: bool = False
    record_outliers: bool = False
    outlier_limit: int = 100


@registry.register("task", "activation_analysis", "default")
class ActivationAnalysis(MatformerTask):
    def _reset_accumulators(self):
        self._activations = defaultdict(RunningStats)
        self._gradients = defaultdict(RunningStats)
        self._module_logs = defaultdict(RunningStats)
        self._loss = RunningStats(keep_std=False)
        self._tokens = self._batches = 0
        self._pending_outliers, self._outlier_summary = [], []

    def begin_task(self):
        super().begin_task()
        self._wrapper = _unwrap(self.model)
        self._reset_accumulators()
        self._signal = (registry.create("learning_signal", self.config.learning_signal, wrapper=self.model)
                        if self.config.learning_signal else None)
        self._profiler = None
        if self.config.module_logs and hasattr(self._wrapper, "enable_module_diagnostics"):
            self._wrapper.refresh_diagnostics()
            self._wrapper.enable_module_diagnostics(True)
        if self.config.profile and (factory := getattr(self._wrapper, "component_profiler", None)):
            self._profiler = factory(memory=self.config.profile_memory,
                                     per_module=self.config.profile_per_module)
            self._profiler.start()

    def end_task(self):
        if self._profiler is not None:
            self._profiler.stop()
        if self.config.module_logs and hasattr(self._wrapper, "enable_module_diagnostics"):
            self._wrapper.enable_module_diagnostics(False)
        super().end_task()

    def _capture(self, name, output):
        if isinstance(output, dict):
            for key, value in output.items():
                self._capture(f"{name}.{key}" if name else str(key), value)
            return
        tensor = getattr(output, "tensor", output)
        if not torch.is_tensor(tensor) or tensor.numel() == 0:
            return
        spectral = _SPECTRAL.get(str(self.config.spectral).lower(), False)
        stats = (output.stats(spectral=spectral, outlier_sigma=self.config.outlier_sigma)
                 if isinstance(output, TensorDC)
                 else compute_tensor_stats(tensor, spectral=spectral, outlier_sigma=self.config.outlier_sigma))
        self._activations[name].update(stats, weight=max(float(_token_count(output)), 1.0))
        if self.config.record_outliers or self.interactive:
            self._remember_outliers(name, output, tensor)

    def _remember_outliers(self, name, output, tensor):
        mask = getattr(output, "padding_mask", None)
        flat = tensor.detach().float()
        if mask is not None and flat.dim() >= 2:
            vectors = flat[~mask].reshape(-1, flat.shape[-1])
            indices = torch.nonzero((~mask).reshape(-1), as_tuple=True)[0]
        else:
            vectors = flat.reshape(-1, flat.shape[-1])
            indices = torch.arange(vectors.shape[0])
        norms = vectors.norm(dim=-1)
        if not norms.numel():
            return
        threshold = float(norms.mean() + self.config.outlier_sigma * norms.std(unbiased=False))
        picks = (norms > threshold).nonzero(as_tuple=True)[0][:self.config.outlier_limit]
        tokenizer = getattr(self.model, "tokenizer", None)
        batch_ids = getattr(self, "_batch_ids", None)
        for pick in picks.tolist():
            token = int(indices[pick])
            token_id = int(batch_ids[token]) if batch_ids is not None and token < len(batch_ids) else None
            text = None
            if token_id is not None and tokenizer is not None:
                try:
                    text = tokenizer.decode([token_id])
                except Exception:
                    text = None
            record = {"module": name, "token": token, "norm": float(norms[pick]),
                      "max_abs": float(vectors[pick].abs().max()), "token_id": token_id, "text": text}
            self._pending_outliers.append(record)
            self._outlier_summary.append(record)

    def _forward_and_loss(self, batch):
        if self._signal is not None:
            signals = [self._signal]
        elif (selector := getattr(self._wrapper, "learning_signal_selector", None)) is not None:
            signals = list(selector.pick(batch, getattr(self, "_batch_index", None)) or [])
        else:
            signals = []
        if not signals:
            self.model(batch)
            return None
        total = None
        for signal in signals:
            inp, meta = signal.prepare_inputs(batch)
            preds = self.model(inp, **signal.model_kwargs(meta))
            preds, targets = signal.select_targets(preds, batch, meta)
            loss = signal.loss_function(preds, targets)
            total = loss if total is None else total + loss
        return total

    def _gradient_stats(self, loss):
        params = [(name, p) for name, p in _named_parameters(self.model) if p.requires_grad]
        if not params:
            return
        try:
            grads = torch.autograd.grad(loss, [p for _, p in params], allow_unused=True, retain_graph=False)
        except RuntimeError as err:
            self._loss.update({"gradient_error": 1.0})
            self.status = f"gradients skipped: {err}"
            return
        total_norm_sq, max_abs, counted = 0.0, 0.0, 0
        for (name, param), grad in zip(params, grads):
            if grad is None:
                continue
            detached = grad.detach()
            stats = compute_tensor_stats(detached, spectral=False, vector_stats=False,
                                         outlier_sigma=self.config.outlier_sigma)
            weight = max(param.numel(), 1)
            self._gradients["all"].update(stats, weight=weight)
            if self.config.per_parameter_gradients:
                self._gradients[name].update(stats, weight=weight)
            total_norm_sq += float(detached.float().pow(2).sum())
            max_abs = max(max_abs, float(detached.abs().max()))
            counted += 1
        self._loss.update({"loss": float(loss.detach()), "grad_norm": math.sqrt(total_norm_sq),
                           "grad_max_abs": max_abs, "grad_tensors": float(counted)})

    def process_batch(self, batch):
        if self.interactive:
            self._reset_accumulators()
        self._batch_index = self._batches
        tensor = getattr(batch, "tensor", None)
        self._batch_ids = tensor.detach().reshape(-1).cpu() if torch.is_tensor(tensor) else None
        self._tokens += _token_count(batch)
        was_training = self.model.training
        if self.config.evaluate_mode:
            self.model.eval()
        loss = None
        try:
            with (nullcontext() if self.config.gradients else torch.no_grad()):
                if getattr(self._wrapper, "runtime_mode", None) == "virtual":
                    self._capture("virtual", self.model(batch))
                else:
                    trace_ctx = (self._wrapper.trace_activations(
                        self._capture, include=self.config.include, exclude=self.config.exclude)
                        if hasattr(self._wrapper, "trace_activations") else nullcontext())
                    with trace_ctx:
                        loss = self._forward_and_loss(batch)
            if self.config.gradients and loss is not None and loss.requires_grad:
                self._gradient_stats(loss)
            elif loss is not None:
                self._loss.update({"loss": float(loss.detach())})
            if self.config.module_logs and hasattr(self._wrapper, "collect_module_diagnostics"):
                for name, values in self._wrapper.collect_module_diagnostics().items():
                    self._module_logs[name].update(_numeric(values), weight=1.0)
            if self._pending_outliers and self.logger is not None and hasattr(self.logger, "log_records"):
                if not self.runtime.is_distributed or self.interactive:
                    step, epoch = self._position()
                    self.logger.log_records(self.config.name, self._pending_outliers,
                                            step=step, epoch=epoch, task_run=self.execution)
                    self._pending_outliers = []
        finally:
            if self.config.evaluate_mode:
                self.model.train(was_training)
            self._batches += 1
        if self.interactive:
            return batch, {"summary": self.compute()}
        return batch, None

    def present(self, rows) -> Optional[str]:
        if not rows or not isinstance(rows[0], dict) or "summary" not in rows[0]:
            return None
        s = rows[0]["summary"]
        n_act = len({k.rsplit("/", 1)[0] for k in s if k.startswith("activations/")})
        outliers = s.get("outliers") or []
        parts = [f"  Activation analysis: {int(s.get('tokens', 0))} tokens, {n_act} traced modules"]
        if "loss" in s:
            parts.append(f"loss={s['loss']:.4g}")
        if outliers:
            top = outliers[0]
            tok = f" '{top['text']}'" if top.get("text") else ""
            parts.append(f"{len(outliers)} outlier(s) (top: {top['module']} tok#{top['token']}{tok} norm={top['norm']:.3g})")
        return " | ".join(parts) + " (see Analysis tab)"

    def reduce(self) -> None:
        if not self.runtime.is_distributed or self.runtime.dp_world_size <= 1:
            return
        if self.logger is not None and hasattr(self.logger, "log_records"):
            any_outliers = self.runtime.any_active(bool(self._pending_outliers))
            if any_outliers:
                step, epoch = self._position()
                self.logger.log_records(self.config.name, self._pending_outliers,
                                        step=step, epoch=epoch, task_run=self.execution)
                self._pending_outliers = []
        payload = {
            "batches": self._batches,
            "tokens": self._tokens,
            "activations": {k: v.to_state() for k, v in self._activations.items()},
            "gradients": {k: v.to_state() for k, v in self._gradients.items()},
            "module_logs": {k: v.to_state() for k, v in self._module_logs.items()},
            "loss": self._loss.to_state(),
            "outliers": list(self._outlier_summary),
        }
        gathered = self.runtime.all_gather_object(payload)
        self._batches = sum(int(g["batches"]) for g in gathered)
        self._tokens = sum(int(g["tokens"]) for g in gathered)
        for attr in ("activations", "gradients", "module_logs"):
            merged = defaultdict(RunningStats)
            for g in gathered:
                for k, st in g[attr].items():
                    merged[k].merge(st)
            setattr(self, f"_{attr}", merged)
        merged_loss = RunningStats(keep_std=False)
        for g in gathered:
            merged_loss.merge(g["loss"])
        self._loss = merged_loss
        all_outliers = [rec for g in gathered for rec in g["outliers"]]
        self._outlier_summary = sorted(all_outliers, key=lambda one: one["norm"],
                                       reverse=True)[:self.config.outlier_limit]

    def compute(self) -> dict:
        out = {"batches": self._batches, "tokens": self._tokens}
        _summarize(out, "activations", self._activations)
        _summarize(out, "gradients", self._gradients)
        out.update(self._loss.summary())
        _summarize(out, "diagnostics", self._module_logs)
        if self._outlier_summary:
            out["outliers"] = sorted(self._outlier_summary, key=lambda one: one["norm"],
                                     reverse=True)[:self.config.outlier_limit]
        if self._profiler is not None:
            if getattr(self._profiler, "_running", False):
                self._profiler.stop()
            out.update(self._profiler.report())
        return out


@registry.register_documentation("task", "static_model_analysis")
class StaticModelAnalysisDoc:
    short_description = """Inspect weight distributions, spectra, parameter counts, and current gradients without running a dataset."""
    docstring = """
    `static_model_analysis` walks every model parameter by its [[components/matformer-module#parameterrenamer | stable name]] and computes the shared [[training/analysis | tensor statistics]] — distribution moments, magnitude, sparsity, outliers, and (for 2-D matrices) singular-value spectra (`effective_rank`, `stable_rank`, `condition_number`).

    Because it sets `requires_data = False`, it needs no dataset and is very cheap to schedule inside `validation:` or trigger mid-training through [[training/control | Control]]. Results are aggregated globally, per layer, and per architectural family (`attention`, `mlp`, `norm`, `embedding`, `head`, `other`), and optionally include any `.grad` tensors currently attached to the weights (`gradients: true`). See [[training/analysis | Model and activation analysis]].
    """


@registry.register_documentation("task", "activation_analysis")
class ActivationAnalysisDoc:
    short_description = """Trace module activations, non-destructive gradients, outlier tokens, module diagnostics, and component timings over data."""
    docstring = """
    `activation_analysis` runs batches through the model and computes [[training/analysis | tensor statistics]] on the output of every socket-holding module (automatically excluding padding tokens).

    When `gradients: true`, it differentiates the active [[training/learning-signals | learning signal]] via `torch.autograd.grad` so live training `.grad` buffers stay untouched. Setting `record_outliers: true` logs individual tokens exceeding `outlier_sigma` standard deviations (with decoded text), `module_logs: true` collects architecture-specific `_log()` diagnostics, and `profile: true` attaches `ComponentProfiler` to report per-component wall/CUDA time and memory deltas under `profile/*`. See [[training/analysis | Model and activation analysis]].
    """

