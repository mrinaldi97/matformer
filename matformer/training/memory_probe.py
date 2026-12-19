import gc
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from matformer.matformer_wrapper import MatformerModelWrapper
from matformer.logging import run_dir_for
from matformer.utils import env_variables
from matformer.utils.gpu import accelerator
from matformer.training.utils import optimizer_state_to_device

def _unwrap_model(model):
    target = model
    while not isinstance(target, MatformerModelWrapper):
        inner = getattr(target, "module", None) or getattr(target, "_forward_module", None)
        if inner is None or inner is target:
            break
        target = inner
    return target


def _to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().to("cpu")
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    return obj


def _num_classes(configs) -> int:
    model_cls = getattr(getattr(configs, "model", None), "num_classes", None)
    if model_cls:
        return int(model_cls)
    if hasattr(configs, "plugin"):
        for _, cfg in configs.plugin.items():
            if getattr(cfg, "num_classes", None):
                return int(cfg.num_classes)
    return 2


def make_mock_batch(datamodule, configs, rows: int, seq_len: int, device):
    pad = int(getattr(getattr(configs, "tokenizer", None), "pad_token_id", 0) or 0)
    vocab = max(int(getattr(getattr(configs, "model", None), "vocab_size", 0) or 0), pad + 2, 2)
    ids = np.random.randint(1, vocab, size=(rows, seq_len))
    if pad:
        ids[ids == pad] = 1
    if datamodule is None:
        from matformer.dataclasses.tensors_dataclasses import NormalTensor
        return NormalTensor(tensor=torch.as_tensor(ids, dtype=torch.long, device=device))
    task = str(getattr(datamodule.config, "task", "lm") or "lm")
    classes = max(_num_classes(configs), 1)
    labels = (
        np.random.randint(0, classes, size=(rows, seq_len))
        if task == "token-level"
        else np.random.randint(0, classes, size=rows)
        if task in ("sentence-level", "regression")
        else None
    )
    items = []
    for row in range(rows):
        item = {"object": ids[row].tolist(), "is_same_document": True}
        if labels is not None:
            item["labels"] = labels[row].tolist() if task == "token-level" else int(labels[row])
        items.append(item)
    return datamodule.collate_fn(items).to(device)


def _mock_batch(trainer, rows: int, seq_len: int):
    return make_mock_batch(trainer.datamodule, trainer.configs, rows, seq_len, trainer.fabric.device)


def measure_step(fn, device, *, cleanup=None):
    acc = accelerator.for_device(device)
    has_gpu = acc.is_accelerator
    floor, allocated, reserved, phys_used = 0, 0, 0, 0
    if has_gpu:
        floor = acc.memory_allocated(device)
        acc.reset_peak_memory_stats(device)
    try:
        fn()
        fits = True
    except Exception as raised:
        if not acc.is_oom_error(raised):
            raise
        fits = False
    if has_gpu:
        allocated = acc.max_memory_allocated(device)
        reserved = acc.max_memory_reserved(device)
        phys_used = acc.memory_used(device)
    if cleanup is not None:
        cleanup(fits)
    if has_gpu and not fits:
        gc.collect()
        acc.empty_cache()
    return fits, floor, allocated, reserved, phys_used


def _probe_step(trainer, rows: int, seq_len: int, optimize: bool = False, sync_gradients: bool = False,
                zero_after: bool = True):
    def _run():
        batch = _mock_batch(trainer, rows, seq_len)
        with trainer.fabric.no_backward_sync(trainer.model, enabled=not sync_gradients):
            loss = trainer.model.training_step(batch, 0)
            trainer.fabric.backward(loss)
            if optimize:
                trainer.fabric.clip_gradients(
                    trainer.model, trainer.optimizers[0], max_norm=trainer.configs.training.gradient_clip_val
                )
                for optimizer in trainer.optimizers:
                    optimizer.step()

    def _clean(fits: bool):
        if zero_after or not fits:
            for optimizer in trainer.optimizers:
                optimizer.zero_grad(set_to_none=True)
        cache = getattr(trainer.model, "cache", None)
        if getattr(cache, "storage", None):
            cache.storage.clear()
        if getattr(cache, "clear_cache", None):
            cache.clear_cache()

    return measure_step(_run, trainer.fabric.device, cleanup=_clean)


def search_batch_size(
    run_step,
    *,
    device,
    seq_len: int,
    fill=None,
    max_rows: int = 0,
    steps: int = 3,
    initial_low: int = 1,
    runtime=None,
    fabric=None,
    confirm_kwargs=None,
    after_confirm=None,
    warmup_fn=None,
    verbose: bool = True,
) -> dict:
    if fill is None:
        fill = env_variables.MEMORY_PROBE_FILL
    acc = accelerator.for_device(device)
    cuda = acc.is_accelerator
    total = acc.total_memory(device) if cuda else 0
    budget = int(total * fill)

    def _world() -> int:
        if fabric is not None:
            return max(int(fabric.world_size or 1), 1)
        if runtime is not None:
            return max(int(runtime.world_size or 1), 1)
        return 1

    world = _world()

    def _emit(msg: str) -> None:
        if not verbose:
            return
        if fabric is not None:
            fabric.print(msg, flush=True)
        elif runtime is not None:
            runtime.print(msg, flush=True)
        else:
            print(msg, flush=True)

    def _all_reduce_scalar(val: float, op: str) -> float:
        if world <= 1:
            return val
        if fabric is not None:
            return float(fabric.all_reduce(torch.tensor([float(val)], device=device), reduce_op=op).item())
        return float(runtime.all_reduce_scalars([float(val)], op=op)[0])

    if world > 1:
        budget = int(_all_reduce_scalar(budget, "min"))
        if max_rows:
            max_rows = int(_all_reduce_scalar(max_rows, "min"))

    attempts, peak, fits, slope, low = [], 0, True, 0.0, max(int(initial_low or 1), 1)

    def probe(rows, step_verbose=False, **kw):
        began = time.perf_counter()
        ok, floor, measured_alloc, measured_res, measured_phys = run_step(rows, **kw)
        measured = max(measured_alloc, measured_res, measured_phys)
        seconds = max(time.perf_counter() - began, 1e-9)
        if world > 1:
            ok = bool(_all_reduce_scalar(1.0 if ok else 0.0, "min"))
            measured = int(_all_reduce_scalar(measured, "max"))
        attempts.append({
            "rows": rows,
            "tokens": rows * seq_len,
            "fits": ok,
            "floor_mib": round(floor / 2**20),
            "peak_mib": round(measured_alloc / 2**20),
            "reserved_mib": round(measured_res / 2**20),
        })
        if step_verbose:
            if ok:
                _emit(f"[probe]   Trying batch size {rows:>6} ... OK  ({rows * seq_len / seconds:,.0f} tokens/s)")
            else:
                _emit(f"[probe]   Trying batch size {rows:>6} ... FAILED (out of memory)")
        return ok, measured

    _emit("\n[probe] Determining the largest batch this run fits ...")
    if warmup_fn is not None:
        warmup_fn()
    base = max(acc.memory_reserved(device), acc.memory_allocated(device)) if cuda else 0
    if world > 1 and cuda:
        base = int(_all_reduce_scalar(base, "max"))

    if cuda:
        fits, peak_one = probe(1, step_verbose=True)
        low, points, high = (1, [(1, peak_one)], None) if fits else (0, [], 1)

        def fit():
            if len(points) < 2:
                return max(peak_one - base, 1), base
            (r1, p1), (r2, p2) = points[-2], points[-1]
            s = max((p2 - p1) / max(r2 - r1, 1), 1.0)
            return s, p2 - s * r2

        candidate = 2
        for _ in range(12):
            candidate = max(int(candidate), low + 1)
            if max_rows:
                candidate = min(candidate, int(max_rows))
            if candidate <= low or (high is not None and candidate >= high):
                break
            fits, peak = probe(candidate, step_verbose=True)
            if not fits:
                high = candidate
                candidate = (low + high) // 2
                continue
            low, peak = candidate, peak
            points.append((candidate, peak))
            slope, intercept = fit()
            if peak >= budget * 0.85:
                break
            predicted = int((budget - intercept) / slope)
            candidate = min(2 * low, predicted) if len(points) < 3 else predicted
        slope, _ = fit()
        low = min(low, int(max_rows)) if max_rows else low
        if peak > budget and low > 1:
            slope, intercept = fit()
            low = max(min(low, int((budget - intercept) / slope)), 1)

    target_steps = max(int(steps), 1)

    def confirm(rows):
        if cuda:
            gc.collect()
            acc.empty_cache()
        began, measured_peak, tokens, done = time.perf_counter(), 0, 0, 0
        for idx in range(target_steps):
            kw = confirm_kwargs(idx, target_steps) if confirm_kwargs is not None else {}
            ok, measured = probe(rows, step_verbose=False, **kw)
            if not ok:
                break
            measured_peak = max(measured_peak, measured)
            tokens, done = tokens + rows * seq_len, done + 1
        if after_confirm is not None:
            after_confirm()
        seconds = time.perf_counter() - began
        holds = done == target_steps
        within = holds and (not cuda or not budget or measured_peak <= budget)
        status = (
            f"OK  ({tokens / max(seconds, 1e-9):,.0f} tokens/s)"
            if within
            else f"FAILED (over the {budget / 2**20:,.0f} MiB ceiling)"
            if holds
            else "FAILED (out of memory)"
        )
        _emit(f"[probe]   Trying batch size {rows:>6} ... {status}")
        return within, measured_peak, seconds, tokens

    accepted, seconds, tokens = None, 0.0, 0
    if low >= 1:
        within, peak, seconds, tokens = confirm(low)
        if within:
            accepted = (low, seconds, tokens, peak)
        else:
            high, low = low, 1
            for _ in range(int(math.log2(max(high, 2))) + 2):
                if high - low <= 1:
                    break
                mid = (low + high) // 2
                if mid <= low or mid >= high:
                    break
                within, mid_peak, mid_seconds, mid_tokens = confirm(mid)
                if within:
                    low = mid
                    accepted = (mid, mid_seconds, mid_tokens, mid_peak)
                    if not cuda or not total or total - mid_peak <= 3 * 2**30:
                        break
                else:
                    high = mid
        if accepted and accepted[0] == low:
            fits, seconds, tokens, peak = True, accepted[1], accepted[2], accepted[3]
        else:
            fits, peak, seconds, tokens = confirm(low)

    if cuda:
        acc.empty_cache()

    gpu_name = acc.device_name(device) if cuda else ""
    return {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "gpu": gpu_name,
        "world_size": world,
        "max_seq_len": seq_len,
        "fill": fill,
        "vram_mib": round(total / 2**20),
        "base_mib": round(base / 2**20),
        "budget_mib": round(budget / 2**20),
        "rows_per_rank": low,
        "tokens_per_rank": low * seq_len,
        "peak_mib": round(peak / 2**20),
        "headroom_mib": round((budget - peak) / 2**20),
        "bytes_per_token": round(slope / seq_len) if (slope and seq_len) else 0,
        "bytes_per_row": round(slope),
        "probes": attempts,
        "fits": bool(fits and low >= 1),
        "confirm_seconds": seconds,
        "confirm_tokens": tokens,
        "confirm_steps": target_steps,
    }


def probe_memory(
    trainer,
    fill=None,
    max_rows=0,
    steps=3,
    seq_len=None,
    apply=False,
    keep_weights=True,
    report_path=None,
):
    if fill is None:
        fill = env_variables.MEMORY_PROBE_FILL
    training, data = trainer.configs.training, trainer.datamodule.config
    seq_len = int(
        seq_len
        or getattr(data, "max_seq_len", None)
        or getattr(trainer.configs.model, "max_position_embeddings", 0)
        or 0
    )
    accumulate = int(getattr(training, "accumulate_grad_batches", 1) or 1)
    target = _unwrap_model(trainer.model)
    target.strict_steps = True
    selector = getattr(target, "learning_signal_selector", None)
    signals = list(getattr(selector, "learning_signals", []) or [])
    names = [type(one).__name__.replace("LearningSignal", "") for one in signals]

    rates = {}
    for signal in signals:
        maskerator = getattr(signal, "maskerator", None)
        if maskerator is None:
            continue
        configured = getattr(getattr(trainer.configs, "masking", None), "masked_substitution_rate", None)
        worst = (
            max(configured)
            if isinstance(configured, (list, tuple)) and configured
            else configured
            if isinstance(configured, (int, float)) and configured
            else 0.15
        )
        rates[id(maskerator)] = (
            maskerator.substitution_rate,
            maskerator.substitution_rate_upper,
            maskerator.external_schedule,
        )
        maskerator.substitution_rate, maskerator.substitution_rate_upper = float(worst), None
        maskerator.external_schedule = False

    cycle = None
    if selector is not None and len(signals) > 1 and "multitask" not in str(getattr(training, "learning_signal_selector", "")):
        cycle = itertools.cycle(signals)
        selector.pick = lambda batch, batch_idx=None: [next(cycle)]

    snapshot = moments = None
    try:
        if keep_weights:
            snapshot = [p.detach().to("cpu") for p in trainer.model.parameters()]
            moments = [_to_cpu(opt.state_dict()) for opt in trainer.optimizers]

        target_steps = max(int(steps), len(signals) if cycle is not None else 1, 1)
        core = search_batch_size(
            lambda rows, **kw: _probe_step(trainer, rows, seq_len, **kw),
            device=trainer.fabric.device,
            seq_len=seq_len,
            fill=fill,
            max_rows=max_rows,
            steps=target_steps,
            initial_low=max(int(training.batch_size or 1), 1),
            fabric=trainer.fabric,
            warmup_fn=lambda: _probe_step(trainer, 1, seq_len, optimize=True, sync_gradients=True),
            confirm_kwargs=lambda idx, total_s: {
                "optimize": not (accumulate > 1 and idx == 0 and total_s > 1),
                "sync_gradients": not (accumulate > 1 and idx == 0 and total_s > 1),
                "zero_after": not (accumulate > 1 and idx == 0 and total_s > 1),
            },
            after_confirm=lambda: [opt.zero_grad(set_to_none=True) for opt in trainer.optimizers],
        )

        low, fits = core["rows_per_rank"], core["fits"]
        speed = (
            trainer._report_speed(core["confirm_seconds"], core["confirm_tokens"], low * core["confirm_steps"], core["confirm_steps"])
            if fits
            else {}
        )

        if keep_weights and snapshot is not None:
            with torch.no_grad():
                for p, saved in zip(trainer.model.parameters(), snapshot):
                    p.copy_(saved.to(p.device))
                for opt, state in zip(trainer.optimizers, moments):
                    opt.load_state_dict(state)
                    optimizer_state_to_device(opt, trainer.fabric.device)
        snapshot = moments = None
    finally:
        target.strict_steps = False
        if cycle is not None:
            del selector.pick
        for signal in signals:
            maskerator = getattr(signal, "maskerator", None)
            saved = rates.get(id(maskerator)) if maskerator is not None else None
            if saved is not None:
                (
                    maskerator.substitution_rate,
                    maskerator.substitution_rate_upper,
                    maskerator.external_schedule,
                ) = saved

    world = core["world_size"]
    report = {
        **{k: v for k, v in core.items() if not k.startswith("confirm_")},
        "precision": training.precision,
        "accumulate_grad_batches": accumulate,
        "rows_per_optimizer_step": low * world * accumulate,
        "token_per_batch": low * seq_len * accumulate,
        "token_per_batch_global": low * seq_len * world * accumulate,
        "signals_tested": names,
        "recommendation": f"training.batch_size={low}",
    }
    report.update({f"speed_{k}": v for k, v in speed.items() if v is not None})
    for key in ("rows_per_rank", "tokens_per_rank", "token_per_batch", "peak_mib", "headroom_mib", "bytes_per_token"):
        trainer.logger.log(f"probe/{key}", report[key])

    trainer.fabric.print("")
    if low >= 1:
        trainer.fabric.print(f"[probe]   Chosen batch size: {low} rows/rank ({low * seq_len:,} tokens/rank)", flush=True)
        trainer.fabric.print(
            f"[probe]   Peak memory: {report['peak_mib']:,} / {report['vram_mib']:,} MiB (headroom {report['headroom_mib']:,})",
            flush=True,
        )
        trainer.fabric.print(
            f"[probe]   Throughput: {report.get('speed_tokens_per_second', 0):,.0f} tokens/s/rank · "
            f"{report.get('speed_step_ms', 0):.1f} ms/step",
            flush=True,
        )
    else:
        trainer.fabric.print("[probe]   No batch size fits this GPU", flush=True)

    if apply and low >= 1:
        training.batch_size = data.batch_size = low
        if getattr(trainer.datamodule, "mdat", None) is not None:
            trainer.datamodule.mdat.batch_size = low
        trainer.configs.set_override(f"training.batch_size={low}")
        trainer.configs.set_override(f"training.token_per_batch={low * seq_len * accumulate}")
        trainer.dataloader = trainer.fabric.setup_dataloaders(trainer.datamodule.train_dataloader())
        trainer.fabric.print(f"[probe]   Batch size applied: {low} rows/rank", flush=True)

    if trainer.fabric.is_global_zero:
        path = Path(report_path) if report_path else run_dir_for(training)
        report.setdefault("run", training.run_name)
        if getattr(trainer.configs, "active_sweep", None) is not None:
            report["sweep"] = trainer.configs.active_sweep.asdict()
        path.mkdir(parents=True, exist_ok=True)
        (path / "memory_probe.json").write_text(json.dumps(report, indent=1, default=str))
    return report


def probe_task_memory(
    task,
    *,
    fill=None,
    max_rows: int = 0,
    steps: int = 2,
    seq_len: int | None = None,
    apply: bool = False,
    report_path=None,
) -> dict:
    data = getattr(task.config, "data", None)
    model_configs = getattr(task.model, "configs", None)
    seq_len = int(
        seq_len
        or getattr(data, "max_seq_len", None)
        or getattr(getattr(task.model, "config", None), "max_position_embeddings", 0)
        or 512
    )
    device = task.runtime.device if task.runtime.is_distributed else getattr(task.model, "device", task.runtime.device)
    datamodule = getattr(task, "datamodule", None)
    if not max_rows and datamodule is not None:
        try:
            max_rows = max(int(len(datamodule) or 0), 0)
        except Exception:
            max_rows = 0

    prev_save, prev_began = task.save_results, task._began
    task.save_results = False
    task.ensure_began()

    def _run_one(rows: int):
        def _fn():
            batch = make_mock_batch(datamodule, model_configs, rows, seq_len, device)
            with torch.no_grad(), task.runtime.autocast():
                task.process_batch(batch)

        def _clean(_fits: bool):
            task.reset()
            cache = getattr(task.model, "cache", None)
            if getattr(cache, "storage", None):
                cache.storage.clear()
            if getattr(cache, "clear_cache", None):
                cache.clear_cache()

        return measure_step(_fn, device, cleanup=_clean)

    try:
        init_bs = getattr(data, "batch_size", 1) if data is not None else 1
        init_low = int(init_bs) if isinstance(init_bs, int) and init_bs > 0 else 1
        core = search_batch_size(
            _run_one,
            device=device,
            seq_len=seq_len,
            fill=fill,
            max_rows=max_rows,
            steps=steps,
            initial_low=init_low,
            runtime=task.runtime,
            warmup_fn=lambda: _run_one(1),
        )
    finally:
        task.reset()
        task.save_results = prev_save
        task._began = prev_began

    low = core["rows_per_rank"]
    secs = max(core["confirm_seconds"], 1e-9)
    report = {
        **{k: v for k, v in core.items() if not k.startswith("confirm_")},
        "task": getattr(task.config, "name", type(task).__name__),
        "speed_tokens_per_second": round(core["confirm_tokens"] / secs, 1) if core["fits"] else 0.0,
        "recommendation": f"data.{getattr(data, 'name', 'test')}.batch_size={low}",
    }
    if apply and low >= 1 and data is not None and datamodule is not None:
        data.batch_size = low
        if getattr(datamodule, "mdat", None) is not None:
            datamodule.mdat.batch_size = low
        task.dataloader = datamodule.train_dataloader()
        task.runtime.print(f"[probe]   Task batch size applied: {low} rows/rank", flush=True)
    if report_path and task.runtime.is_global_zero:
        path = Path(report_path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "memory_probe.json").write_text(json.dumps(report, indent=1, default=str))
    return report


def write_memory_report(trainer) -> None:
    path = env_variables.memory_report_path()
    acc = accelerator.for_device(trainer.fabric.device)
    if not path or not acc.is_accelerator or not acc.is_available():
        return
    rank = int(getattr(trainer.fabric, "global_rank", 0) or 0)
    payload = {
        "rank": rank,
        "peak_allocated_mib": round(acc.max_memory_allocated(trainer.fabric.device) / 2**20, 1),
        "peak_reserved_mib": round(acc.max_memory_reserved(trainer.fabric.device) / 2**20, 1),
        "device": acc.device_name(trainer.fabric.device),
    }
    Path(f"{path}.rank{rank}.json").write_text(json.dumps(payload))


PROBE_PATTERNS = (
    "*/logs/*/memory_probe.json",
    "*/*/logs/*/memory_probe.json",
    "logs/*/memory_probe.json",
    "*/memory_probe.json",
)


def find_probe_reports(roots, limit: int | None = None) -> list[Path]:
    cap = env_variables.PROBE_REPORTS_LIMIT if limit is None else int(limit)
    seen, paths = set(), []
    for base in roots:
        base_path = Path(base).expanduser()
        for pattern in PROBE_PATTERNS:
            for path in base_path.glob(pattern):
                if path not in seen:
                    seen.add(path)
                    paths.append(path)
    return sorted(paths, key=lambda one: one.stat().st_mtime, reverse=True)[:cap]
