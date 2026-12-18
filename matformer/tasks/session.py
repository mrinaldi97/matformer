"""The driving layer of Matformer: TaskSession binds a loaded model to its tasks and feeds it,
Stats accounts for what a run cost. The interactive shell is matformer/tasks/console.py."""
from __future__ import annotations

import dataclasses
import gc
import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Optional

import torch

from matformer.matformer_registry import registry
from matformer.matformer_configs import scope_artifact
from matformer.dataclasses.tensors_dataclasses import PaddedTensor, TensorDC
from matformer.tasks.task import (
    PRESENTATIONS,
    TaskConfig,
    class_label,
    per_position,
    prediction_cells,
    top_k,
)
from matformer.utils.distributed import Runtime
from matformer.utils.schema import field_docs, fields_schema as build_fields_schema


def describe(config) -> str:
    docs = field_docs(type(config))
    width = max(len(f.name) for f in dataclasses.fields(config))
    lines = [f"{type(config).__name__} '{config.name}'", '']
    lines += [f"  {f.name:<{width}}  {str(getattr(config, f.name))[:70]:<24}  {docs.get(f.name, '')}"
              for f in dataclasses.fields(config)]
    return '\n'.join(lines)


def render(value) -> str:
    if torch.is_tensor(value):
        value = value.item() if value.numel() == 1 else value.tolist()
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, dict):
        return '  '.join(f"{key}={render(item)}" for key, item in value.items())
    if isinstance(value, (list, tuple)):
        if len(value) > 6:
            if all(isinstance(item, (int, float)) for item in value):
                picks = sorted(range(len(value)), key=value.__getitem__, reverse=True)[:3]
                return '[' + ', '.join(f"#{i}:{render(value[i])}" for i in picks) + f', …/{len(value)}]'
            value = list(value[:3]) + ['…']
        return '[' + ', '.join(render(item) for item in value) + ']'
    return str(value)


def format_summary(summary, hide=('model', 'tokenizer', 'data', 'task', 'training')) -> str:
    summary = {key: value for key, value in (summary or {}).items() if key not in hide}
    return '\n'.join(f"  {key}: {render(value)}" for key, value in summary.items()) or '  (no summary)'


def format_rows(rows, stream=False) -> str:
    return '\n'.join(render(row) for row in rows if not (stream and isinstance(row, str)))


def token_count(batch) -> int:
    """How many real tokens a batch holds (padding excluded)."""
    mask = getattr(batch, 'padding_mask', None)
    if mask is not None:
        return int((~mask).sum())
    return int((batch.tensor if isinstance(batch, TensorDC) else batch).numel())


def gib(bytes_: Optional[float]) -> str:
    return f"{bytes_ / 2**30:.2f} GiB" if bytes_ is not None else "-"


def _normalize_field_value(kind: str, value):
    if isinstance(value, bool) or kind == "bool":
        return bool(value)
    if kind == "json" and value is not None:
        return json.dumps(value, default=str)
    return value


def _tensor_summary(value) -> dict:
    if torch.is_tensor(value):
        return {"shape": list(value.shape), "dtype": str(value.dtype), "device": str(value.device)}
    if isinstance(value, dict):
        return {"outputs": {key: _tensor_summary(one) for key, one in value.items()}}
    return {"output": type(value).__name__}


@dataclass
class Stats:
    """What the session did so far. The seconds are the wall clock around the task call, the
    token counts and the per-phase speeds are reported by the task itself. `report` describes the
    last run, `full` describes all of them together with the memory of the process."""
    runs: int = 0
    in_tokens: int = 0
    out_tokens: int = 0
    seconds: float = 0.0
    last: dict = field(default_factory=dict)

    def add(self, in_tokens=0, out_tokens=0, seconds=0.0, metrics=None) -> None:
        self.runs += 1
        self.in_tokens += in_tokens
        self.out_tokens += out_tokens
        self.seconds += seconds
        self.last = {'in': in_tokens, 'out': out_tokens, 'seconds': seconds, 'metrics': metrics or {}}

    @staticmethod
    def rate(tokens, seconds) -> str:
        return f"{tokens / seconds:.1f} tok/s" if seconds else "-"

    @property
    def tokens_per_sec(self) -> float:
        return self.out_tokens / self.seconds if self.seconds else 0.0

    def report(self) -> str:
        if not self.last:
            return "no run yet"
        bits = [f"{self.last['in']} in", f"{self.last['out']} out tok",
                f"{self.last['seconds'] * 1e3:.0f} ms"]
        if self.last['out']:
            bits.append(f"{self.rate(self.last['out'], self.last['seconds'])}")
        for key, value in self.last['metrics'].items():
            if key.endswith('_tokens') and f"{key[:-7]}_seconds" in self.last['metrics']:
                name = key[:-7]
                bits.append(f"{name} {self.rate(value, self.last['metrics'][f'{name}_seconds'])}")
        return ' · '.join(bits)

    def full(self, model) -> str:
        info, cache = memory(model), getattr(model, 'cache', None)
        lines = [f"  runs        {self.runs}",
                 f"  tokens      {self.in_tokens} in / {self.out_tokens} out",
                 f"  time        {self.seconds:.2f} s  ({self.tokens_per_sec:.1f} tok/s)"]
        for key, value in (self.last.get('metrics') or {}).items():
            lines.append(f"  {key:<11}  {value:.1f}" if isinstance(value, float)
                         else f"  {key:<11}  {value}")
        lines += ['',
                  f"  parameters  {info['parameters'] / 1e6:.1f} M",
                  f"  weights     {gib(info['weights'])}"]
        if 'allocated' in info:
            lines += [f"  cuda        {gib(info['allocated'])} allocated",
                      f"  reserved    {gib(info['reserved'])}  (peak {gib(info['peak'])})"]
        if cache is not None:
            kv = cache.kv_cache_report()
            lines.append(f"  kv cache    {kv if kv else 'none (use_cache is off)'}")
            lines.append(f"  misc cache  {cache.get_cache_size()}")
        return '\n'.join(lines)


def memory(model) -> dict:
    """Size of the loaded model and of the active accelerator allocator around it."""
    from matformer.utils.gpu import accelerator
    params = sum(p.numel() for p in model.parameters())
    out = {"parameters": params, "weights": sum(p.numel() * p.element_size() for p in model.parameters())}
    out.update(accelerator.memory_stats())
    return out


class StreamDecoder:

    def __init__(self, tokenizer, prompt_ids, eos_token_id=None):
        self.tokenizer, self.eos_token_id = tokenizer, eos_token_id
        self.ids = list(prompt_ids)
        self.printed = len(tokenizer.decode(self.ids))

    def push(self, token_id) -> str:
        if token_id == self.eos_token_id:
            return ''
        self.ids.append(token_id)
        text = self.tokenizer.decode(self.ids)
        new_chars, self.printed = text[self.printed:], len(text)
        return new_chars


class TaskSession:

    INPUT_FORMATS = {'jsonl': 'jsonl', 'json': 'jsonl', 'csv': 'csv', 'conll': 'conll',
                     'conllu': 'conllu', 'mdat': 'mdat'}
    _SCHEMA_SKIP = frozenset({"name", "type", "data", "batch_preprocessors", "batch_postprocessors"})

    def __init__(self, model, configs, task=None, overrides=None, num_devices=1, source=None,
                 presentation=None, runtime: Runtime | None = None):
        self.model, self.configs = model, configs
        self.runtime = runtime if runtime is not None else Runtime.current(device=getattr(model, "device", None))
        self.num_devices = self.runtime.dp_world_size if self.runtime.is_distributed else num_devices
        self._base_configs = configs
        self.source = source
        self.stats = Stats()
        self._task = None
        self.last_rows = None
        self._word_level_tokenizer = None
        self.use(task if task is not None else self.suggested_task())
        if overrides:
            self.configs.set_override(overrides)
            self._task = None
        if presentation:
            self.configure('presentation', presentation)

    @staticmethod
    def resolve_configs(cfg=None, *, attention: Optional[str] = None, tokenizer: Optional[str] = None,
                        sweep: Optional[str] = None, virtual: Optional[dict] = None):
        """Build MatformerConfigs from YAML paths, tokenizer/attention overrides, sweep point, or virtual store."""
        from matformer.matformer_configs import MatformerConfigs
        if attention:
            os.environ["MATFORMER_ATTENTION_NORMAL"] = attention
        configs = MatformerConfigs.create_configs(list(cfg or []))
        if tokenizer:
            configs.import_config({"tokenizer": {"pretrained_name": tokenizer}})
        if sweep:
            points = {point.name: point for point in configs.sweep_points()}
            if sweep not in points:
                raise ValueError(f"'{sweep}' is not a point of this sweep: {', '.join(points) or 'none'}")
            configs = configs.sweep_variant(points[sweep])
        if virtual:
            spec = dict(virtual)
            backend = str(spec.pop("backend", "lmdb")).lower()
            check_input = bool(spec.pop("check_input", False))
            configs.import_config({
                "training": {"virtual_only": True},
                "virtual_model": {"check_input": check_input,
                                  "input_address": spec.pop("input_address", "encoder.model_input")},
                "activation_store": {"type": backend, "readonly": True, **spec},
            })
        return configs

    @classmethod
    def load(cls, model: Optional[str] = None, cfg=None, overrides=None, device=None,
             attention: Optional[str] = None, tokenizer: Optional[str] = None,
             task: Optional[str] = None, presentation: Optional[str] = None,
             virtual: Optional[dict] = None, sweep: Optional[str] = None,
             configs=None) -> "TaskSession":
        """Load a model (or virtual activation store) and wrap it in a TaskSession."""
        from matformer.matformer_wrapper import load_model
        if configs is None:
            configs = cls.resolve_configs(cfg, attention=attention, tokenizer=tokenizer,
                                          sweep=sweep, virtual=virtual)
        if virtual:
            model = None
        from matformer.utils.gpu import accelerator
        wanted = device if isinstance(device, torch.device) else torch.device(
            device or accelerator.detect_device()
        )
        loaded = load_model(path=model, map_location=wanted, dtype=torch.bfloat16,
                            inference=True, configs=configs)
        return cls(
            loaded["model"], loaded["configs"], task=task, overrides=overrides,
            source=model, presentation=presentation,
        )

    def close(self) -> None:
        """Close mounted plugins and activation store, drop active task, and clear CUDA cache."""
        model = getattr(self, "model", None)
        closables = [
            *list((getattr(model, "plugins", {}) or {}).values()),
            getattr(model, "activation_store", None),
        ]
        for obj in closables:
            close = getattr(obj, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
        self._task = None
        self.last_rows = None
        gc.collect()
        from matformer.utils.gpu import accelerator
        accelerator.empty_cache()

    def apply_sweep(self, point: Optional[str] = None, base_configs=None) -> dict:
        """Switch the session onto one point of its sweep, or back onto the base configs."""
        base = base_configs or self._base_configs or self.configs
        points = {one.name: one for one in base.sweep_points()}
        if point and point not in points:
            raise ValueError(f"'{point}' is not a point of this sweep: {', '.join(points) or 'none'}")
        if point and base.crosses_model():
            raise ValueError(
                f"'{point}' changes the model itself: run this sweep from "
                "run_task.py or the training queue, which build one model per point"
            )
        self.configs = base.sweep_variant(points[point]) if point else base
        self._task = None
        return {
            "sweep": self.configs.active_sweep.name if self.configs.active_sweep else None,
            "task": self.task_name,
        }

    def state_dict(self, base_configs=None) -> dict:
        """Structured snapshot of the session's model, active task, sweeps, edits, and chat template."""
        template = getattr(self.model, "chat_template", None)
        edited_params = []
        if callable(getattr(self.model, "_store", None)):
            try:
                edited_params = sorted(str(k) for k in self.model._store().keys())
            except Exception:
                edited_params = []
        base = base_configs or self._base_configs or self.configs
        return {
            "loaded": True,
            "source": self.source,
            "task": self.task_name,
            "task_type": type(self.task_config).__name__,
            "tasks": list(self.configs.task.list_configs()),
            "configured": [
                {"name": name, "variant": getattr(config, "_matformer_variant", ""),
                 "data": getattr(getattr(config, "data", None), "name", None)}
                for name, config in self.configs.task
            ],
            "types": self.task_types(),
            "sweep": self.configs.active_sweep.name if self.configs.active_sweep else None,
            "sweeps": len(base.sweep_points()) if base else 0,
            "device": str(self.model.device),
            "edited_params": edited_params,
            "chat_template": bool(template),
            "chat_features": template.features if template else [],
        }

    def describe(self, section: Optional[str] = None) -> str:
        """Readable description of the active task config or of any named config section."""
        if section is None:
            return describe(self.task_config)
        value = getattr(self.configs, section, None)
        if value is None:
            return f"the configs have no '{section}' section"
        return describe(value) if dataclasses.is_dataclass(value) else str(value)

    def fields_schema(self) -> dict:
        """Schema of the active task's config (with current values and MaskingConfig merge)."""
        cfg_cls = type(self.task_config)
        cls_name = cfg_cls.__name__
        base = {f.name for f in dataclasses.fields(TaskConfig)}
        fields = build_fields_schema(cfg_cls, skip=self._SCHEMA_SKIP)
        for e in fields:
            name = e["name"]
            e["interactive"] = name in base
            e.setdefault("advanced", False)
            e.setdefault("live", True)
            e["default"] = _normalize_field_value(e["kind"], getattr(self.task_config, name, None))
        if self.task_name in ("masking", "evaluation") or cls_name in ("MaskingTaskConfig", "EvaluationTaskConfig"):
            from matformer.dataclasses.model_dataclasses import MaskingConfig
            mcfg = getattr(self.configs, "masking", None)
            eval_masked = (
                cls_name == "EvaluationTaskConfig"
                and getattr(self.task_config, "learning_signal", None) == "masked"
            )
            for me in build_fields_schema(MaskingConfig):
                raw_name = me["name"]
                val = getattr(mcfg, raw_name, None) if mcfg is not None else self._MASKING_DEFAULTS.get(raw_name)
                is_core_mask = not me.get("advanced", False)
                me.update(
                    name=f"masking.{raw_name}",
                    section="Masking",
                    default=_normalize_field_value(me["kind"], val),
                    live=is_core_mask,
                    advanced=not (is_core_mask and eval_masked),
                    interactive=False,
                )
                fields.append(me)
        return {"task": self.task_name, "type": cls_name, "fields": fields}

    def internals(self) -> list[dict]:
        """Inspect loaded model internals: runtime, backbone, plugins, cache, and attention backend."""
        m = self.model
        rows = [
            {"what": "runtime", "name": m.runtime_mode, "detail": str(m.device)},
            {"what": "backbone", "name": type(m.model).__name__,
             "detail": f"causal={getattr(m.config, 'is_causal', None)} "
                       f"layers={getattr(m.config, 'num_hidden_layers', getattr(m.config, 'n_layers', None))}"},
        ]
        for name, plug in (getattr(m, "plugins", {}) or {}).items():
            rows.append({"what": "plugin", "name": name, "detail": type(plug).__name__})
        cache = getattr(m, "cache", None)
        if cache is not None:
            kv = cache.storage.get("paged_kv") if hasattr(cache, "storage") else None
            rows.append({"what": "cache", "name": type(cache).__name__, "detail": str(kv or "no paged kv")})
        attn = os.environ.get("MATFORMER_ATTENTION_NORMAL", "")
        if attn:
            rows.append({"what": "attention", "name": attn, "detail": "via MATFORMER_ATTENTION_NORMAL"})
        return rows

    def chat(self, use: Optional[bool] = None, system: Optional[str] = None,
             options: Optional[dict] = None) -> dict:
        """Read or update the active task's chat template settings."""
        template = getattr(self.model, "chat_template", None)
        if use is not None:
            self.configure("use_chat_template", bool(use))
        if options is not None:
            self.configure("chat_options", options or None)
        if system is not None:
            self.configure("system_prompt", system or None)
        cfg = self.task.config
        return {
            "available": bool(template),
            "features": template.features if template else [],
            "use": bool(getattr(cfg, "use_chat_template", False)),
            "system_prompt": getattr(cfg, "system_prompt", None) or getattr(self.task, "system_prompt", None),
            "options": getattr(cfg, "chat_options", None),
            "add_generation_prompt": getattr(cfg, "add_generation_prompt", None),
        }

    def forward(self, text: Optional[str] = None, ids: Optional[list] = None) -> dict:
        """Run one raw forward pass on `text` or `ids` and return a structured output summary."""
        if ids is not None:
            batch = torch.tensor([ids], dtype=torch.long, device=self.model.device)
        elif text is not None:
            batch = self.batch([text])
        else:
            raise ValueError("forward needs text or ids")
        with torch.no_grad():
            output = self.model(batch)
        tokens = len(ids) if ids is not None else int(batch.pad().pad_right().tensor.numel())
        return {
            "text": text,
            "tokens": tokens,
            "device": str(self.model.device),
            "output": _tensor_summary(output),
        }

    def _pick_row(self, rows=None, item: int = 0):
        src = self.last_rows if rows is None else rows
        if not src:
            return None
        try:
            return src[item]
        except (IndexError, TypeError):
            return None

    def cells(self, rows=None, item: int = 0) -> Optional[list[dict]]:
        """Build clickable prediction cells from `rows` (or the last feed/step rows)."""
        row = self._pick_row(rows, item=item)
        if row is None:
            return None
        return prediction_cells(
            [row],
            id2label=getattr(self.task, "id2label", None),
            tokenizer=getattr(self.model, "tokenizer", None),
        )

    def probs(self, index: int = 0, top: int = 50, rows=None, item: int = 0) -> dict:
        """Full probability distribution and stats for one predicted position."""
        row = self._pick_row(rows, item=item)
        if not isinstance(row, dict):
            raise RuntimeError("no prediction stored: run a text first")
        id2label = getattr(self.task, "id2label", None)
        tokenizer = getattr(self.model, "tokenizer", None)
        i = max(int(index), 0)
        if "probs" in row:
            dist = per_position(row["probs"])
            i = min(i, dist.shape[0] - 1)
            dist = dist[i].float()
            values, indices = dist.topk(top_k(int(top), dist.shape[-1]))
            stats = {
                "position": i,
                "classes": int(dist.shape[-1]),
                "entropy": float(-(dist * (dist + 1e-12).log()).sum()),
            }
            targets = row.get("targets")
            if targets is not None and targets.numel() > i:
                gold = int(targets.reshape(-1)[i])
                stats["gold"] = class_label(gold, id2label=id2label, tokenizer=tokenizer)
                stats["gold_probability"] = float(dist[gold]) if gold < dist.shape[-1] else 0.0
        else:
            ids, probs = per_position(row["topk_ids"]), per_position(row["topk_probs"])
            i = min(i, ids.shape[0] - 1)
            values, indices = probs[i].float(), ids[i]
            stats = {
                "position": i,
                "candidates": int(values.shape[-1]),
                "classes": int(getattr(self.model.config, "num_classes", None) or self.model.config.vocab_size),
            }
        stats["predicted"] = class_label(indices[0], id2label=id2label, tokenizer=tokenizer) if values.numel() else None
        stats["probability"] = float(values[0]) if values.numel() else 0.0
        stats["margin"] = float(values[0] - values[1]) if values.numel() > 1 else 1.0
        if "gold" in stats:
            stats["correct"] = stats["gold"] == stats["predicted"]
        return {
            "distribution": [
                {"class": class_label(c, id2label=id2label, tokenizer=tokenizer), "prob": float(q)}
                for c, q in zip(indices.tolist(), values.tolist())
            ],
            "stats": stats,
        }

    def details(self, rows=None, item: int = 0) -> list[dict]:
        """Per-position detail rows (token, prediction, probability, runner-up candidates)."""
        cells = self.cells(rows=rows, item=item)
        if not cells:
            raise RuntimeError("no per-token detail: run a text with topk_present set")
        return [
            {
                "position": i,
                "token": cell["tok"],
                "prediction": cell["label"],
                "probability": cell["p"],
                "candidates": "  ".join(f"{name} {q:.1%}" for name, q in cell["top"][1:5]),
            }
            for i, cell in enumerate(cells)
        ]

    def present_rows(self, rows, *, stream: bool = False) -> dict:
        """Package interactive feed rows into a rendered response payload with cells and summary."""
        rendered = self.task.present(rows)
        if rendered is None:
            rendered = format_rows(rows, stream)
        first = rows[0] if rows and isinstance(rows[0], dict) else {}
        summary = first.get("summary")
        summary = _json_safe_summary(summary, getattr(self.model, "tokenizer", None)) if isinstance(summary, dict) else None
        return {
            "rendered": rendered,
            "status": self.status(),
            "reason": "done",
            "streamed": bool(stream),
            "presentation": getattr(self.task_config, "presentation", "probs"),
            "used_chat_template": bool(getattr(self.task, "chat_mode", False)),
            "chat_prompt": getattr(self.task, "rendered_prompt", None),
            "token_level": getattr(self.task, "token_level", None),
            "cells": self.cells(rows),
            "tokens": first.get("tokens"),
            "positions": first.get("positions"),
            "masked_positions": first.get("masked_positions"),
            "all_token_probs": bool(first.get("all_token_probs", False)),
            "sentence": first.get("sentence"),
            "vocab_head": first.get("vocab_head"),
            "restored": first.get("restored"),
            "summary": summary,
        }

    def stop_generation(self) -> dict:
        """Finish an active step-by-step generation cleanly and return its final state."""
        gen_st = getattr(self.task, "gen_state", None)
        if gen_st is not None and not gen_st.ended and hasattr(self.model.model, "finish_generation"):
            self.model.model.finish_generation(gen_st)
        return self.generation_state()

    def suggested_task(self) -> str:
        group = getattr(self.configs, 'task', None)
        if group is not None and group.objects:
            return group.default
        variant = getattr(getattr(self.configs, 'model', None), '_matformer_variant', '')
        return 'evaluation' if variant in ('classification', 'multiprobe') else 'generation'

    def new_entry(self, task_type) -> dict:
        entry = {'type': task_type, 'name': task_type}
        if task_type == 'evaluation':
            active = getattr(self.model, 'active_classifier', lambda: None)()
            scope = (
                getattr(getattr(active, 'config', None), 'scope', None)
                or getattr(getattr(self.configs, 'model', None), 'scope', None)
            )
            entry['learning_signal'] = 'token_classification' if scope == 'token' else 'sequence_classification'
        return entry

    @staticmethod
    def task_types() -> list:
        return list(registry.get_registry_info(category='task')['task']['variants'])

    @property
    def task_config(self):
        return getattr(self.configs.task, self.task_name)

    _STRUCTURAL_TASK_FIELDS = frozenset({
        "type", "ref_data", "data", "learning_signal",
        "batch_preprocessors", "batch_postprocessors",
    })

    def use(self, name) -> str:
        group = getattr(self.configs, 'task', None)
        if group is None or name not in group.objects:
            if name not in self.task_types():
                raise ValueError(f"'{name}' is neither a configured task "
                                 f"{group.list_configs() if group else []} nor a task type {self.task_types()}")
            self.configs.import_config({'task': [self.new_entry(name)]})
            self.configs.resolve_references()
        self.configs.task.set_default(name)
        if getattr(self, 'task_name', None) == name and self._task is not None:
            return name
        self.task_name, self._task = name, None
        return name

    _MASKING_DEFAULTS = {"masked_substitution_rate": 0.15, "cloze_probability": 1.0}

    def _ensure_masking_config(self) -> None:
        if 'masking' not in self.configs.objects:
            self.configs.import_config({'masking': dict(self._MASKING_DEFAULTS)})

    def configure(self, path, value=None, reset: bool = False) -> None:
        if path.startswith('masking.'):
            self._ensure_masking_config()
        if '.' not in path or path.split('.')[0] not in self.configs.objects:
            valid = {f.name for f in dataclasses.fields(self.task_config)}
            if path not in valid:
                raise ValueError(f"'{path}' is not a parameter of {type(self.task_config).__name__}. "
                                 f"Valid: {sorted(valid)}")
            path = f"task.{self.task_name}.{path}"
        if path.endswith('.learning_signal') and str(value).strip().strip('"\'') == 'masked':
            self._ensure_masking_config()
        self.configs.set_override(f"{path}={value}")
        if path == 'masking.masked_substitution_rate' and hasattr(self.task_config, 'masking_ratio'):
            try:
                rate = float(value)
                self.configs.set_override(f"task.{self.task_name}.masking_ratio={rate}")
            except (TypeError, ValueError):
                pass
        if self._task is None:
            return
        section = path.split('.', 1)[0]
        leaf = path.rsplit('.', 1)[-1]
        cfg = self.task_config
        if reset or section != 'task' or leaf in self._STRUCTURAL_TASK_FIELDS \
                or type(getattr(self._task, 'config', None)) is not type(cfg):
            self._task = None
            return
        self._task.config = cfg
        if leaf == 'system_prompt' and hasattr(self._task, 'system_prompt'):
            self._task.system_prompt = getattr(cfg, 'system_prompt', None)

    @property
    def task(self):
        if self._task is None:
            self._task = self.task_config.instantiate(
                model=self.model, num_devices=self.num_devices, runtime=self.runtime
            )
        return self._task

    @property
    def tokenizer(self):
        tokenizer = getattr(self.model, 'tokenizer', None)
        if tokenizer is None:
            raise ValueError("This model has no tokenizer: load one with --tokenizer.")
        return tokenizer

    def data_rules(self):
        rules = getattr(self.task_config, 'data', None)
        if rules is not None:
            return rules
        group = getattr(self.configs, 'data', None)
        if group is not None and group.objects:
            return getattr(group, group.default)
        return registry.get_definition('data', 'lazy').from_dict({})

    def _tokenizer_for(self, words: bool):
        tok = self.tokenizer
        if not words or getattr(tok, 'supports_word_mapping', True):
            return tok
        if self._word_level_tokenizer is None or self._word_level_tokenizer.config is not tok.config:
            from matformer.matformer_tokenizers import ensure_word_mapping_tokenizer
            self._word_level_tokenizer = ensure_word_mapping_tokenizer(tok)
        return self._word_level_tokenizer

    def batch(self, texts):
        rules = self.data_rules()
        words = bool(getattr(self.task, 'word_level', False))
        tokenizer = self._tokenizer_for(words)
        mask_str = getattr(getattr(tokenizer, 'tokenizer', None), 'mask_token', None)
        norm = (lambda s: str(s).replace('[MASK]', mask_str)) if (mask_str and mask_str != '[MASK]') else str
        texts = [norm(text).split() for text in texts] if words else [norm(text) for text in texts]
        encoded = tokenizer.encode(
            text=texts, is_split_into_words=words, return_word_ids=words,
            add_bos=rules.add_bos, add_eos=rules.add_eos,
            max_length=rules.max_seq_len or getattr(getattr(self.configs, 'model', None), 'max_position_embeddings', None))
        rows = [torch.tensor(ids, dtype=torch.long, device=self.model.device) for ids in encoded['input_ids']]
        batch = PaddedTensor.from_rows(rows, pad_value=getattr(tokenizer.config, 'pad_token_id', None) or 0)
        if words:
            batch.attributes.update(words=texts, word_ids=encoded['word_ids'])
        return batch.unpad() if rules.varlen_strategy == 'unpadding' else batch

    @property
    def wants_stream(self) -> bool:
        return bool(self.task_config.get('stream', False))

    def batch_for(self, text):
        """The batch one interactive text becomes: a chat turn when the active task renders one
        through the model's template, otherwise the plain tokenized prompt."""
        task = self.task
        build = getattr(task, 'build_chat_batch', None)
        if getattr(task, 'chat_mode', False) and build is not None:
            return build([text])
        return self.batch([text])

    def feed(self, text, stream=False, save=False, streamer=None, batch=None, **kwargs) -> list:
        """Run one text through the task. Pass a custom `streamer(next_tokens, step)` to receive
        the tokens somewhere other than stdout (GUI, server): the same code path the TUI uses.
        `batch` lets a caller that already built it (for the stream decoder) reuse it, so a chat
        turn is rendered exactly once."""
        if batch is None:
            batch = self.batch_for(text)
        streamer = streamer or (self.streamer(batch) if stream else None)
        started = time.perf_counter()
        rows = self.task._split(self.task(batch, save=save, stream_callback=streamer, **kwargs),
                                len(batch))
        metrics = dict(self.task.metrics)
        self.stats.add(metrics.pop('in_tokens', token_count(batch)), metrics.pop('new_tokens', 0),
                       time.perf_counter() - started, metrics)
        self.last_rows = rows
        return rows

    def step(self, prompt=None, n_tokens: int = 1, stream: bool = False, streamer=None, **kwargs) -> dict:
        """Start a paused step-by-step generation (when `prompt` is given) or advance the active
        generation by `n_tokens` tokens."""
        task = self.task
        if not hasattr(task, "step"):
            raise RuntimeError(f"the '{self.task_name}' task does not support step-by-step generation")
        batch = self.batch_for(prompt) if prompt is not None else None
        if streamer is None and stream and batch is not None:
            streamer = self.streamer(batch)
        out = task.step(batch=batch, n_tokens=n_tokens, stream_callback=streamer, **kwargs)
        cand = task.step_candidates_rows() if hasattr(task, "step_candidates_rows") else None
        if cand:
            self.last_rows = cand
        return out

    def pause(self) -> dict:
        task = self.task
        if not hasattr(task, "pause"):
            raise RuntimeError(f"the '{self.task_name}' task does not support pause")
        return task.pause()

    def resume(self, n_tokens: Optional[int] = None, stream: bool = False, streamer=None) -> dict:
        task = self.task
        if not hasattr(task, "resume"):
            raise RuntimeError(f"the '{self.task_name}' task does not support resume")
        out = task.resume(n_tokens=n_tokens, stream_callback=streamer)
        cand = task.step_candidates_rows() if hasattr(task, "step_candidates_rows") else None
        if cand:
            self.last_rows = cand
        return out

    def generation_state(self) -> dict:
        task = self.task
        if not hasattr(task, "generation_state_dict"):
            return {"active": False, "paused": False, "finished": False, "step": 0}
        return task.generation_state_dict()

    def streamer(self, batch):
        ids = batch.pad().pad_right().tensor[0].tolist()
        decoder = StreamDecoder(self.tokenizer, ids, getattr(self.tokenizer.config, 'eos_token_id', None))

        def emit(next_tokens, step):
            sys.stdout.write(decoder.push(next_tokens[0].item()))
            sys.stdout.flush()
        return emit

    def status(self) -> str:
        """The last run, plus whatever the task wants to show: the console prints this after every
        request, so the cost of the conversation is never more than a glance away."""
        bits = [self.stats.report(), self.task.status, self.kv_status()]
        return '  '.join(bit for bit in bits if bit)

    def kv_status(self) -> str:
        """KV cache footprint, only once it exists: an off use_cache should not clutter the line."""
        cache = getattr(self.model, 'cache', None)
        if cache is None or not cache.storage.get('paged_kv'):
            return ""
        kv = cache.storage['paged_kv']
        return f"kv {kv.bytes / 2**20:.0f} MiB ({kv.used_tokens}/{kv.capacity_tokens} tok)"

    def run_text(self, text, save=False) -> str:
        """One text through the current task, rendered the way the task likes to be read."""
        stream = self.wants_stream
        rows = self.feed(text, stream=stream, save=save)
        rendered = self.task.present(rows)
        if rendered is None:
            rendered = format_rows(rows, stream)
        return ('\n' if stream else '') + '\n'.join(bit for bit in (rendered, self.status()) if bit)

    def model_info(self) -> str:
        config, lines = getattr(self.configs, 'model', None), []
        lines.append(f"  source      {self.source or f'untrained {type(self.model.model).__name__}'}")
        lines.append(f"  model       {type(self.model.model).__name__}"
                     + (f" ({config._matformer_variant})" if config is not None else ''))
        if config is not None:
            for key in ('name', 'scope', 'num_classes', 'hidden_size', 'num_hidden_layers', 'vocab_size',
                        'max_position_embeddings', 'is_causal', 'training_objective'):
                value = getattr(config, key, None)
                if value not in (None, []):
                    lines.append(f"  {key:<11}  {value}")
            label2id = getattr(config, 'label2id', None)
            if label2id:
                lines.append(f"  labels      " + ', '.join(
                    f"{i}={name}" for name, i in sorted(label2id.items(), key=lambda kv: kv[1])))
        lines.append(f"  runtime     {self.model.runtime_mode} on {self.model.device}, "
                     f"plugins: {list(getattr(self.model, 'plugins', {}) or {})}")
        tokenizer = getattr(self.model, 'tokenizer', None)
        if tokenizer is not None:
            lines.append(f"  tokenizer   {getattr(tokenizer.config, 'pretrained_name', None)}")
            lines.append('  specials    ' + '  '.join(
                f"{key}={getattr(tokenizer.config, key, None)}"
                for key in ('bos_token_id', 'eos_token_id', 'pad_token_id', 'mask_token_id')))
        lines += ['', self.stats.full(self.model)]
        return '\n'.join(lines)

    def probe_memory(self, **kwargs) -> dict:
        return self.task.probe_memory(**kwargs)

    def run(self) -> dict:
        return self._run()[1]

    def _run(self):
        task = self.task
        try:
            summary = task.run()
        finally:
            self._task = None
        return task, summary

    def _resolve_input(self, input_path, mdat_dataset=None):
        suffix = os.path.splitext(input_path)[1].lstrip('.').lower()
        is_mdat = os.path.isdir(input_path) or suffix == 'mdat'
        if '::' in input_path:
            input_path, mdat_dataset = input_path.rsplit('::', 1)
            suffix = os.path.splitext(input_path)[1].lstrip('.').lower()
            is_mdat = os.path.isdir(input_path) or suffix == 'mdat' or mdat_dataset is not None
        if not is_mdat and suffix not in self.INPUT_FORMATS and suffix not in ('pl', 'py'):
            raise ValueError(
                f"Cannot read '{input_path}': choose one of {sorted(set(self.INPUT_FORMATS) | {'pl', 'py'})} files."
            )
        return input_path, mdat_dataset, suffix, is_mdat

    def _build_lazy_data_config(self, name, input_path, suffix, is_mdat, column='text',
                                label=None, limit=None, batch_size=None, mdat_dataset=None,
                                chat=None, keep_metadata=True, transform_fn=None):
        rules = self.data_rules()
        if not is_mdat and suffix in ('pl', 'py'):
            return {
                'name': name, 'type': 'generative',
                'engine': 'prolog' if suffix == 'pl' else 'python',
                'data_root': input_path, 'text_column': column, 'label_column': label,
                'task': 'sentence-level' if label else 'lm', 'tokenize': True,
                'keep_metadata': keep_metadata, 'keep_original_text': keep_metadata,
                'num_samples': int(limit) if limit else 100,
                'max_seq_len': rules.max_seq_len or getattr(self.configs.model, 'max_position_embeddings', None) or 512,
                'varlen_strategy': rules.varlen_strategy,
                'batch_size': batch_size or rules.batch_size,
            }
        file_format = 'mdat' if is_mdat else self.INPUT_FORMATS[suffix]
        data_config = {'name': name, 'type': 'lazy', 'file_format': file_format,
                       'data_root': input_path, 'text_column': column, 'label_column': label,
                       'task': 'sentence-level' if label else 'lm', 'tokenize': True,
                       'keep_metadata': keep_metadata, 'keep_original_text': keep_metadata,
                       'precompute_len': True,
                       'max_seq_len': rules.max_seq_len or getattr(self.configs.model, 'max_position_embeddings', None) or 512,
                       'varlen_strategy': rules.varlen_strategy,
                       'batch_size': batch_size or rules.batch_size, 'head_samples': limit}
        if file_format == 'mdat':
            data_config['mdat_dataset'] = mdat_dataset
            if transform_fn:
                data_config['transform_fn'] = transform_fn
        if chat and chat.get('use_chat_template'):
            data_config.update({
                'use_chat_template': True,
                'chat_column': chat.get('chat_column'),
                'role_column': chat.get('role_column'),
                'system_prompt': chat.get('system_prompt'),
                'prompt_prefix': chat.get('prompt_prefix'),
                'add_generation_prompt': bool(chat.get('add_generation_prompt', False)),
                'continue_final_message': bool(chat.get('continue_final_message', False)),
                'chat_options': chat.get('chat_options'),
                'store_template_in_input_ids': bool(chat.get('store_template_in_input_ids', False)),
            })
        return data_config

    def run_dataset(self, input_path, column='text', label=None, limit=None, batch_size=None,
                    mdat_dataset=None, per_token_stats=False, progress_cb=None,
                    cancel_check=None) -> dict:
        """Run the active task over an external dataset and return only the summary (no per-row file)."""
        input_path, mdat_dataset, suffix, is_mdat = self._resolve_input(input_path, mdat_dataset)
        data_config = self._build_lazy_data_config(
            'run_dataset', input_path, suffix, is_mdat, column=column, label=label,
            limit=limit, batch_size=batch_size, mdat_dataset=mdat_dataset, keep_metadata=False)
        data_obj = registry.get_definition('data', data_config['type']).from_dict(data_config)
        valid_task_fields = {f.name for f in dataclasses.fields(self.task_config)}
        updates = {'save_batch': False}
        if per_token_stats and 'compute_perplexity_by_token' in valid_task_fields:
            updates['compute_perplexity_by_token'] = True
            if 'num_classes' in valid_task_fields and not getattr(self.task_config, 'num_classes', None):
                n_cls = getattr(self.model.config, 'num_classes', None) or getattr(self.model.config, 'vocab_size', None)
                if n_cls:
                    updates['num_classes'] = int(n_cls)
        run_cfg = dataclasses.replace(self.task_config, **updates)
        run_cfg.data = data_obj
        task = run_cfg.instantiate(model=self.model, num_devices=self.num_devices, runtime=self.runtime)
        task.stream_callback = None
        task.interactive = False
        task.save_results = False
        task.begin_task()
        task._began = True
        done_batches = 0
        done_items = 0
        total_batches = getattr(task.dataloader, 'length', None) if task.dataloader is not None else 0
        if total_batches is None and task.dataloader is not None:
            try:
                total_batches = len(task.dataloader)
            except TypeError:
                total_batches = None
        cancelled = False
        try:
            if task.dataloader is not None:
                if progress_cb is not None:
                    progress_cb(0, total_batches, 0)
                for batch in task.dataloader:
                    if cancel_check is not None and cancel_check():
                        cancelled = True
                        break
                    task.wrap_process_batch(batch)
                    done_batches += 1
                    try:
                        done_items += len(batch)
                    except TypeError:
                        done_items += 1
                    if progress_cb is not None and self.runtime.is_global_zero:
                        progress_cb(done_batches, total_batches, done_items)
            task.reduce()
            summary = _json_safe_summary(task.compute_summary(), getattr(self.model, 'tokenizer', None))
            task.end_task()
            self.runtime.barrier()
            if self.runtime.is_distributed:
                totals = self.runtime.all_reduce_scalars([done_items, done_batches], op="sum")
                done_items, done_batches = int(totals[0]), int(totals[1])
        finally:
            self._task = None
        return {'rows': done_items, 'batches': done_batches, 'cancelled': cancelled, 'summary': summary}

    def annotate(self, input_path, output_path=None, column='text', label=None,
                 limit=None, batch_size=None, output_format=None, keys_only=False,
                 mdat_dataset=None, chat=None) -> dict:
        input_path, mdat_dataset, suffix, is_mdat = self._resolve_input(input_path, mdat_dataset)
        if output_format is None:
            output_format = 'mdat' if is_mdat or (output_path or '').rstrip('/').endswith('.mdat') else 'jsonl'
        if output_format not in ('jsonl', 'mdat'):
            raise ValueError(f"Unknown annotation output format '{output_format}'")
        if keys_only and output_format != 'mdat':
            raise ValueError("keys_only=True is only available with an mdat output")
        if output_path is None:
            stem = input_path.rstrip('/')
            output_path = (stem if is_mdat else os.path.splitext(stem)[0]) + \
                ('.annotated.mdat' if output_format == 'mdat' else '.annotated.jsonl')
        if is_mdat and output_format == 'mdat' and \
                os.path.abspath(output_path) == os.path.abspath(input_path):
            raise ValueError("The annotation output cannot be the input mdat itself; choose another path.")
        if self.configs.active_sweep is not None:   # every point of a sweep annotates its own file
            output_path = scope_artifact(output_path, self.configs.active_sweep.name)
        data_config = self._build_lazy_data_config(
            'annotate', input_path, suffix, is_mdat, column=column, label=label,
            limit=limit, batch_size=batch_size, mdat_dataset=mdat_dataset, chat=chat,
            keep_metadata=True)
        self.configs.import_config({'data': [data_config]})
        valid_task_fields = {f.name for f in dataclasses.fields(self.task_config)}
        task_settings = {'ref_data': 'annotate', 'save_batch': True,
                         'save_attributes': True, 'flatten_dict': True}
        if 'save_probs' in valid_task_fields:
            task_settings['save_probs'] = True
        if chat and chat.get('use_chat_template'):
            if 'use_chat_template' in valid_task_fields:
                task_settings['use_chat_template'] = True
            if 'add_generation_prompt' in valid_task_fields:
                task_settings['add_generation_prompt'] = bool(chat.get('add_generation_prompt', False))
        for path, value in task_settings.items():
            self.configure(f"task.{self.task_name}.{path}", value)
        from matformer.logging import JsonlLogger, MatformerLogger, MdatLogger
        backend = (MdatLogger(output_path, data_column=column, keys_only=keys_only, runtime=self.runtime)
                   if output_format == 'mdat' else JsonlLogger(path=output_path, runtime=self.runtime))
        task = self.task
        task.logger = MatformerLogger(backend)
        try:
            with task.logger:
                summary = task.run()
            total_rows = int(self.runtime.all_reduce_scalars([task.single_item_id], op="sum")[0])
        finally:
            self._task = None
        return {'output': output_path, 'rows': total_rows, **summary}


def _json_safe_summary(summary: dict, tokenizer=None) -> dict:
    """Convert any tensor values in a task summary to plain Python types (and summarize per-token ppl)."""
    out = {}
    pbt = (summary or {}).get('perplexity_by_token')
    tids = (summary or {}).get('token_ids_for_perplexity_by_token')
    if torch.is_tensor(pbt) and torch.is_tensor(tids) and pbt.numel() > 0:
        vals = pbt.detach().float().cpu()
        ids = tids.detach().long().cpu()
        k = min(20, int(vals.numel()))
        top_vals, top_idx = torch.topk(vals, k)
        for rank, (v, idx) in enumerate(zip(top_vals.tolist(), top_idx.tolist())):
            tid = int(ids[idx].item())
            label = str(tid)
            if tokenizer is not None:
                try:
                    label = tokenizer.decode([tid]).replace('\n', '\\n').strip() or str(tid)
                except Exception:
                    pass
            out[f"per_token_ppl/{rank:02d}_{label}"] = float(v)
    for key, value in (summary or {}).items():
        if key in ('perplexity_by_token', 'token_ids_for_perplexity_by_token'):
            continue
        if torch.is_tensor(value):
            out[key] = value.item() if value.numel() == 1 else value.detach().cpu().tolist()
        else:
            out[key] = value
    return out
