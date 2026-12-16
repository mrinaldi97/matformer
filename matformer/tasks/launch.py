# matformer/tasks/launch.py
"""The queued-task runner: every mode a job can run (annotate over a file or MDAT, one dataset
pass, a list of texts) against the same TaskSession the console drives, with full sweep support
(including checkpoint directory sweeps) and optional step-indexed RunDB logging so checkpoint
evaluations and static weight analyses plot directly in Runs & Plots."""
from __future__ import annotations

import os
import signal
from pathlib import Path

from matformer.training.control import arm_pdeathsig as _arm_pdeathsig
from matformer.utils import env_variables


def _configs(spec):
    from matformer.training.ckpt_manager import CheckpointDirectoryManager
    ckpt_spec = spec.get("checkpoint") if isinstance(spec.get("checkpoint"), dict) else {}
    configs, _ = CheckpointDirectoryManager.build_sweep_configs(
        ckpt_spec.get("path"),
        cfg=spec.get("cfg"),
        tokenizer=spec.get("tokenizer"),
        model_name=ckpt_spec.get("model_name"),
        every_n_steps=int(ckpt_spec.get("every_n_steps") or 0),
        versions=ckpt_spec.get("versions"),
        last=int(ckpt_spec.get("last") or 0),
        sweep=ckpt_spec.get("sweep"),
        project=ckpt_spec.get("project"),
        run_name=ckpt_spec.get("run_name"),
    )
    return configs


def build_checkpoint_sweep_spec(
    target: str | Path,
    *,
    task_type: str = "static_model_analysis",
    filters: dict | None = None,
    cfg: list[str] | None = None,
    overrides: list[str] | None = None,
    task_fields: dict | None = None,
    mode: str | None = None,
    input_path: str | None = None,
    column: str = "text",
    label: str | None = None,
    limit: int | None = None,
    dataset: str | None = None,
    project: str = "checkpoint_eval",
    run_name: str | None = None,
    sweep_group: str | None = None,
    device: str | None = None,
) -> tuple[dict, str, str, str]:
    target_path = Path(target)
    task_name = (task_type or "static_model_analysis").strip()
    rname = (run_name or f"{target_path.name}-{task_name}").strip()
    sgroup = (sweep_group or rname).strip()
    proj = project or "checkpoint_eval"
    spec: dict = {
        "mode": (mode or ("annotate" if input_path else "run")).strip(),
        "task": task_name,
        "checkpoint": {"path": str(target_path), **(filters or {})},
        "cfg": list(cfg or []),
        "overrides": list(overrides or []),
        "task_fields": dict(task_fields or {}),
        "log_to_rundb": True,
        "project": proj,
        "run_name": rname,
        "sweep_group": sgroup,
        "save_dir": str(target_path),
    }
    if input_path:
        spec.update(input=str(input_path), column=column or "text")
        if label:
            spec["label"] = label
        if limit:
            spec["limit"] = int(limit)
        if dataset:
            spec["dataset"] = dataset
    if device:
        spec["device"] = device
    return spec, proj, rname, sgroup


def _chat_spec(spec):
    """The chat-template block a batch run reads from the job spec, or None when it is off."""
    if not spec.get("use_chat_template"):
        return None
    return {"use_chat_template": True,
            "chat_column": spec.get("chat_column"),
            "role_column": spec.get("role_column"),
            "system_prompt": spec.get("system_prompt"),
            "prompt_prefix": spec.get("prompt_prefix"),
            "add_generation_prompt": bool(spec.get("add_generation_prompt", False)),
            "continue_final_message": bool(spec.get("continue_final_message", False)),
            "chat_options": spec.get("chat_options"),
            "store_template_in_input_ids": bool(spec.get("store_template_in_input_ids", False))}


def _overrides(spec, task):
    overrides = list(spec.get("overrides") or [])
    for key, value in (spec.get("task_fields") or {}).items():
        if value is not None:
            overrides.append(f"task.{task}.{key}={value}")
    if task == "generation":
        if spec.get("max_new_tokens") is not None:
            overrides.append(f"task.generation.max_new_tokens={int(spec['max_new_tokens'])}")
        if spec.get("temperature") is not None:
            overrides.append(f"task.generation.temperature={float(spec['temperature'])}")
        if spec.get("mode") != "text":
            overrides.append("task.generation.stream=false")
        elif spec.get("use_chat_template"):
            overrides.append("task.generation.use_chat_template=true")
            if "add_generation_prompt" in spec:
                overrides.append(
                    f"task.generation.add_generation_prompt={str(bool(spec['add_generation_prompt'])).lower()}"
                )
    return overrides


def resolve_runtime_settings(spec: dict | None, configs=None, task_name: str | None = None) -> dict:
    """Resolve effective runtime topology: explicit spec > target task config > training config > defaults."""
    spec = spec or {}
    task_cfg = None
    task_group = getattr(configs, "task", None) if configs is not None else None
    if task_group is not None and getattr(task_group, "objects", None):
        target = task_name if (task_name and task_name in task_group.objects) else task_group.default
        if target in task_group.objects:
            task_cfg = getattr(task_group, target)
    train_cfg = getattr(configs, "training", None) if configs is not None else None

    def _pick(spec_keys, attr, default):
        for k in spec_keys:
            if spec.get(k) is not None:
                return spec[k]
        for obj in (task_cfg, train_cfg):
            if obj is not None and getattr(obj, attr, None) is not None:
                return getattr(obj, attr)
        return default

    devices = max(int(_pick(("device_count", "num_devices", "gpus_per_node"), "device_count", 1)), 1)
    num_nodes = max(int(_pick(("num_nodes", "nodes"), "num_nodes", 1)), 1)
    strategy = str(_pick(("parallel_strategy", "strategy"), "parallel_strategy", "ddp") or "ddp")
    precision = str(_pick(("precision",), "precision", "bf16-mixed") or "bf16-mixed")
    seed = _pick(("seed",), "seed", None)
    return {
        "device_count": devices,
        "num_nodes": num_nodes,
        "parallel_strategy": strategy,
        "precision": precision,
        "seed": int(seed) if seed is not None else None,
    }


def _finish(loaded, spec, collector=None, runtime=None):
    is_zero = runtime is None or runtime.is_global_zero
    mounted = list((getattr(loaded["model"], "plugins", {}) or {}).values())
    stores = [plugin for plugin in mounted
              if hasattr(plugin, "databank") and hasattr(plugin, "available_addresses")
              and hasattr(plugin, "flush")]
    for plugin in stores:
        if hasattr(plugin, "sync"):
            plugin.sync()
        else:
            plugin.flush()
    vector = spec.get("vectorize") or {}
    if collector is not None:
        collector.close()
        if is_zero:
            print(f"vectors: {collector.saved} rows -> {vector.get('filename')}", flush=True)
    else:
        if is_zero:
            print(f"stores: {len(stores)}; vectorize: {vector.get('enabled')} -> {vector.get('filename')}",
                  flush=True)
        if is_zero and vector.get("enabled") and vector.get("filename") and stores:
            from matformer.vectors.pooling import pool_activation_store
            vector.setdefault("source", getattr(getattr(stores[0], "config", None), "filename", None))
            saved = pool_activation_store(stores[0], vector, spec.get("label_key") or "label",
                                          spec.get("model"))
            print(f"vectors: {saved} rows -> {vector['filename']}", flush=True)
        if runtime is not None:
            runtime.barrier()
    for plugin in stores:
        plugin.close()


def _ensure_collect_store(model, spec):
    store_cfg = spec.get("collect_store")
    if not store_cfg or not store_cfg.get("filename"):
        return
    mounted = [p for p in (getattr(model, "plugins", {}) or {}).values()
               if hasattr(p, "databank") and hasattr(p, "available_addresses") and hasattr(p, "flush")]
    if mounted or not getattr(model, "sockets", None):
        return
    from matformer.matformer_registry import registry
    backend = store_cfg.get("backend") or "lmdb"
    kind = f"activation_store_{backend}"
    cfg_cls = registry.get_definition("plugin", kind)
    cfg = cfg_cls.from_dict({
        "filename": store_cfg["filename"],
        "databank": store_cfg.get("databank") or "activations",
        "readonly": False,
        "flush_every": 8,
        "preload": False,
    })
    last_socket = list(model.sockets)[-1]
    model.attach(last_socket, cfg, name="collect_store")


def _flatten_numeric(obj, prefix: str = "") -> dict:
    from matformer.logging.run_db import as_number
    out = {}
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in ("model", "tokenizer", "data", "task", "training", "rows", "output"):
                continue
            name = f"{prefix}/{key}" if prefix else str(key)
            if isinstance(value, dict):
                out.update(_flatten_numeric(value, name))
            else:
                num = as_number(value)
                if num is not None:
                    out[name] = num
    return out


def _checkpoint_step(point, source, fallback_index: int) -> int:
    from matformer.training.ckpt_manager import CheckpointDirectoryManager
    candidates = []
    if point is not None:
        for key, val in point.values.items():
            if "checkpoint" in key and isinstance(val, str):
                candidates.append(val)
    if isinstance(source, str) and source:
        candidates.append(source)
    for cand in candidates:
        parsed = CheckpointDirectoryManager.parse(Path(cand).name)
        if parsed is not None:
            return int(parsed[2])
    return int(fallback_index)


def _open_sweep_logger(spec: dict, configs, task: str):
    from matformer.matformer_configs import MatformerConfigs
    from matformer.logging.sqlite import SQLiteLogger
    ckpt_spec = spec.get("checkpoint") if isinstance(spec.get("checkpoint"), dict) else {}
    save_dir = ckpt_spec.get("path") or spec.get("save_dir") or "."
    project = spec.get("project") or "checkpoint_eval"
    run_name = spec.get("run_name") or spec.get("name") or f"{Path(str(save_dir)).name}-{task}"
    sweep_group = spec.get("sweep_group") or run_name
    log_cfg = MatformerConfigs.create_configs(stdin={
        "training": {
            "project_name": project,
            "run_name": run_name,
            "checkpoint_name": ckpt_spec.get("model_name") or Path(str(save_dir)).name,
            "save_dir": str(save_dir),
            "sweep_group": sweep_group,
            "log_db": spec.get("log_db"),
        }
    })
    logger = SQLiteLogger(configs=log_cfg)
    if logger._db is not None and logger._run_id is not None:
        extra = {
            "checkpoint_sweep/task": task,
            "checkpoint_sweep/path": str(Path(str(save_dir)).expanduser().resolve()),
            "checkpoint_sweep/every_n_steps": ckpt_spec.get("every_n_steps", 0),
            "checkpoint_sweep/versions": ckpt_spec.get("versions"),
            "checkpoint_sweep/last": ckpt_spec.get("last", 0),
            "checkpoint_sweep/sweep": ckpt_spec.get("sweep"),
        }
        logger._db.add_parameters(logger._run_id, {k: v for k, v in extra.items() if v not in (None, "")})
    return logger


def _run_one(loaded, run_configs, spec: dict, task: str, mode: str, point=None, runtime=None) -> dict:
    from matformer.tasks.session import TaskSession, format_rows, format_summary

    is_zero = runtime is None or runtime.is_global_zero
    _ensure_collect_store(loaded["model"], spec)
    source = spec.get("model") or run_configs.checkpoint_path()
    session = TaskSession(loaded["model"], run_configs, task=task,
                          overrides=_overrides(spec, task), source=source,
                          presentation=spec.get("presentation"), runtime=runtime)
    if mode == "run":
        collector = None
        mounted_stores = [
            p for p in (getattr(loaded["model"], "plugins", {}) or {}).values()
            if hasattr(p, "databank") and hasattr(p, "available_addresses") and hasattr(p, "flush")
        ]
        vector = spec.get("vectorize") or {}
        if vector.get("enabled") and vector.get("filename") and not mounted_stores:
            from matformer.vectors.pooling import BatchVectorCollector
            collector = BatchVectorCollector(
                loaded["model"], vector, spec.get("label_key") or "label", source
            )
            session.task.config.batch_postprocessors.append(collector)
        task_names = (
            list(run_configs.task.list_configs())
            if (spec.get("all_tasks") and hasattr(run_configs, "task") and run_configs.task.objects)
            else [task]
        )
        summaries = {}
        for tname in task_names:
            session.use(tname)
            if collector is not None and collector not in session.task.config.batch_postprocessors:
                session.task.config.batch_postprocessors.append(collector)
            if is_zero:
                print(f"\n=== {tname} ({type(session.task_config).__name__}) ===", flush=True)
            summary = session.run()
            if is_zero:
                print(format_summary(summary) if isinstance(summary, dict) else f"run complete: {summary}", flush=True)
            summaries[tname] = summary if isinstance(summary, dict) else {"value": summary}
        _finish(loaded, spec, collector=collector, runtime=runtime)
        return summaries[task_names[0]] if len(task_names) == 1 else summaries

    if mode == "text":
        texts = spec.get("texts") or ([spec["text"]] if spec.get("text") else [])
        if not texts:
            raise ValueError("mode 'text' needs text or texts")
        rendered = []
        for text in texts:
            rows = session.feed(text, stream=False, save=bool(spec.get("save")))
            line = session.task.present(rows)
            if line is None:
                line = format_rows(rows, False)
            if is_zero:
                print(f"\n=== {text!r} ===\n{line}\n{session.status()}", flush=True)
            rendered.append({"text": text, "rendered": line, "status": session.status()})
        if spec.get("output") and is_zero:
            import json
            out_path = spec["output"]
            if point is not None:
                from matformer.matformer_configs import scope_artifact
                out_path = scope_artifact(out_path, point.name)
            with open(out_path, "w") as handle:
                for row in rendered:
                    handle.write(json.dumps(row) + "\n")
            print(f"answers written to {out_path}", flush=True)
        _finish(loaded, spec, runtime=runtime)
        return {"texts": len(rendered)}

    out_path = spec.get("output") or None
    if out_path and point is not None:
        from matformer.matformer_configs import scope_artifact
        out_path = scope_artifact(out_path, point.name)
    summary = session.annotate(
        spec["input"], output_path=out_path,
        column=spec.get("column") or "text", label=spec.get("label") or None,
        limit=spec.get("limit") or None, batch_size=spec.get("batch_size") or None,
        output_format=spec.get("format") or None, keys_only=bool(spec.get("keys_only")),
        mdat_dataset=spec.get("dataset") or None, chat=_chat_spec(spec))
    if is_zero:
        print(f"annotation complete: {summary.get('rows')} rows -> {summary.get('output')}", flush=True)
        for key, value in summary.items():
            if key not in ("rows", "output"):
                print(f"  {key}: {value}", flush=True)
    _finish(loaded, spec, runtime=runtime)
    return summary if isinstance(summary, dict) else {"value": summary}


def execute(spec: dict) -> None:
    if any(os.environ.get(k) not in (None, "") for k in ("LOCAL_RANK", "GLOBAL_RANK", "RANK")):
        _arm_pdeathsig(signal.SIGKILL)
    import torch
    from matformer.matformer_configs import iter_sweep_models
    from matformer.utils.distributed import Runtime

    torch.set_float32_matmul_precision(env_variables.matmul_precision)
    if spec.get("attention"):
        os.environ["MATFORMER_ATTENTION_NORMAL"] = str(spec["attention"])
    if spec.get("gpus") and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        os.environ["CUDA_VISIBLE_DEVICES"] = spec["gpus"] if isinstance(spec["gpus"], str) else \
            ",".join(str(one) for one in spec["gpus"])

    device_name = spec.get("device") or "auto"
    configs = _configs(spec)
    mode = spec.get("mode") or ("run" if not spec.get("input") and not spec.get("text") and not spec.get("texts") else "annotate")
    task = spec.get("task") or (
        configs.task.default if (mode == "run" and hasattr(configs, "task") and configs.task.objects)
        else ("forward" if mode == "run" else "evaluation")
    )
    rt_cfg = resolve_runtime_settings(spec, configs, task_name=task)
    runtime = Runtime.launch(
        accelerator=device_name,
        devices=rt_cfg["device_count"],
        num_nodes=rt_cfg["num_nodes"],
        precision=rt_cfg["precision"],
        strategy=rt_cfg["parallel_strategy"],
        seed=rt_cfg["seed"],
        inference=True,
    )
    want_rundb = bool(spec.get("log_to_rundb") or isinstance(spec.get("checkpoint"), dict))
    logger = _open_sweep_logger(spec, configs, task) if (want_rundb and runtime.is_global_zero) else None
    try:
        for index, total, point, loaded, run_configs in iter_sweep_models(
            configs,
            model=spec.get("model"),
            selection=spec.get("sweep"),
            map_location=runtime.device,
            dtype=runtime.dtype,
            inference=True,
            announce=runtime.is_global_zero,
        ):
            loaded["model"] = runtime.prepare_model(loaded["model"], inference=True)
            summary = _run_one(loaded, run_configs, spec, task, mode, point=point, runtime=runtime)
            if logger is not None and isinstance(summary, dict):
                source = spec.get("model") or run_configs.checkpoint_path()
                step = _checkpoint_step(point, source, index)
                flat = _flatten_numeric(summary)
                if flat:
                    logger.log(flat, step=step)
                logger.log_summary(task, summary, step=step, phase="checkpoint_sweep")
                logger.flush()
            runtime.barrier()
    finally:
        if logger is not None:
            logger.close()


def main(argv=None) -> int:
    from matformer.training.launch import _load_job_spec
    os.environ["MATFORMER_SERVER"] = "0"
    _arm_pdeathsig(signal.SIGKILL)
    execute(_load_job_spec())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
