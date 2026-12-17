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


def _mock_batch(trainer, rows: int, seq_len: int):
    pad = int(getattr(getattr(trainer.configs, "tokenizer", None), "pad_token_id", 0) or 0)
    vocab = max(int(getattr(trainer.configs.model, "vocab_size", 0) or 0), pad + 2, 2)
    ids = np.random.randint(1, vocab, size=(rows, seq_len))
    if pad:
        ids[ids == pad] = 1
    task = str(getattr(trainer.datamodule.config, "task", "lm") or "lm")
    classes = max(_num_classes(trainer.configs), 1)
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
    return trainer.datamodule.collate_fn(items).to(trainer.fabric.device)


def _probe_step(trainer, rows: int, seq_len: int, optimize: bool = False, sync_gradients: bool = False,
                zero_after: bool = True):
    acc = accelerator.for_device(trainer.fabric.device)
    has_gpu = acc.is_accelerator
    floor, allocated, reserved, phys_used = 0, 0, 0, 0
    if has_gpu:
        floor = acc.memory_allocated(trainer.fabric.device)
        acc.reset_peak_memory_stats(trainer.fabric.device)
    try:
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
        fits = True
    except Exception as raised:
        if not acc.is_oom_error(raised):
            raise
        fits = False

    if has_gpu:
        allocated = acc.max_memory_allocated(trainer.fabric.device)
        reserved = acc.max_memory_reserved(trainer.fabric.device)
        phys_used = acc.memory_used(trainer.fabric.device)
    if zero_after or not fits:
        for optimizer in trainer.optimizers:
            optimizer.zero_grad(set_to_none=True)
    cache = getattr(trainer.model, "cache", None)
    if getattr(cache, "storage", None):
        cache.storage.clear()
    if getattr(cache, "clear_cache", None):
        cache.clear_cache()
    batch = None
    if has_gpu and not fits:
        gc.collect()
        acc.empty_cache()
    return fits, floor, allocated, reserved, phys_used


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
    acc = accelerator.for_device(trainer.fabric.device)
    cuda = acc.is_accelerator
    total = acc.total_memory(trainer.fabric.device) if cuda else 0
    budget = int(total * fill)
    world = max(int(trainer.fabric.world_size or 1), 1)
    if world > 1:
        budget = int(
            trainer.fabric.all_reduce(
                torch.tensor([float(budget)], device=trainer.fabric.device), reduce_op="min"
            ).item()
        )
        if max_rows:
            max_rows = int(
                trainer.fabric.all_reduce(
                    torch.tensor([float(max_rows)], device=trainer.fabric.device), reduce_op="min"
                ).item()
            )
    accumulate = int(getattr(training, "accumulate_grad_batches", 1) or 1)

    target = _unwrap_model(trainer.model)
    target.strict_steps = True
    selector = getattr(target, "learning_signal_selector", None)
    signals = list(getattr(selector, "learning_signals", []) or [])
    names = [type(one).__name__.replace("LearningSignal", "") for one in signals]
    attempts, peak, fits, slope, low = [], 0, True, 0, max(int(training.batch_size or 1), 1)

    # Pin masking rates to worst-case maximum and cycle through non-multitask signals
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

    def probe(rows, optimize=False, sync_gradients=False, verbose=False, zero_after=True):
        began = time.perf_counter()
        ok, floor, measured_alloc, measured_res, measured_phys = _probe_step(
            trainer, rows, seq_len, optimize=optimize, sync_gradients=sync_gradients, zero_after=zero_after
        )
        measured = max(measured_alloc, measured_res, measured_phys)
        seconds = max(time.perf_counter() - began, 1e-9)
        if world > 1:
            ok = bool(
                trainer.fabric.all_reduce(
                    torch.tensor([1.0 if ok else 0.0], device=trainer.fabric.device), reduce_op="min"
                ).item()
            )
            measured = int(
                trainer.fabric.all_reduce(
                    torch.tensor([float(measured)], device=trainer.fabric.device), reduce_op="max"
                ).item()
            )
        attempts.append({
            "rows": rows,
            "tokens": rows * seq_len,
            "fits": ok,
            "floor_mib": round(floor / 2**20),
            "peak_mib": round(measured_alloc / 2**20),
            "reserved_mib": round(measured_res / 2**20),
        })
        if verbose:
            if ok:
                trainer.fabric.print(
                    f"[probe]   Trying batch size {rows:>6} ... OK  ({rows * seq_len / seconds:,.0f} tokens/s)",
                    flush=True,
                )
            else:
                trainer.fabric.print(f"[probe]   Trying batch size {rows:>6} ... FAILED (out of memory)", flush=True)
        return ok, measured

    snapshot = moments = None
    try:
        trainer.fabric.print("\n[probe] Determining the largest batch this run fits ...", flush=True)
        if keep_weights:
            snapshot = [p.detach().to("cpu") for p in trainer.model.parameters()]
            moments = [_to_cpu(opt.state_dict()) for opt in trainer.optimizers]
        _probe_step(trainer, 1, seq_len, optimize=True, sync_gradients=True)
        base = max(acc.memory_reserved(trainer.fabric.device), acc.memory_allocated(trainer.fabric.device)) if cuda else 0
        if world > 1 and cuda:
            base = int(
                trainer.fabric.all_reduce(
                    torch.tensor([float(base)], device=trainer.fabric.device), reduce_op="max"
                ).item()
            )

        if cuda:
            fits, peak_one = probe(1, verbose=True)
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
                fits, peak = probe(candidate, verbose=True)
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

        target_steps = max(int(steps), len(signals) if cycle is not None else 1, 1)

        def confirm(rows):
            if cuda:
                gc.collect()
                acc.empty_cache()
            began, measured_peak, tokens, done = time.perf_counter(), 0, 0, 0
            # When accumulate_grad_batches > 1, keep grads alive across an accumulation step
            # so persistent grad buffers are included in the measured peak.
            for idx in range(target_steps):
                accum_hold = accumulate > 1 and idx == 0 and target_steps > 1
                ok, measured = probe(
                    rows,
                    optimize=not accum_hold,
                    sync_gradients=not accum_hold,
                    verbose=False,
                    zero_after=not accum_hold,
                )
                if not ok:
                    break
                measured_peak = max(measured_peak, measured)
                tokens, done = tokens + rows * seq_len, done + 1
            for optimizer in trainer.optimizers:
                optimizer.zero_grad(set_to_none=True)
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
            trainer.fabric.print(f"[probe]   Trying batch size {rows:>6} ... {status}", flush=True)
            return within, measured_peak, seconds, tokens

        speed, accepted = {}, None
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
            speed = trainer._report_speed(seconds, tokens, low * target_steps, target_steps) if fits else {}

        if keep_weights and snapshot is not None:
            with torch.no_grad():
                for p, saved in zip(trainer.model.parameters(), snapshot):
                    p.copy_(saved.to(p.device))
                for opt, state in zip(trainer.optimizers, moments):
                    opt.load_state_dict(state)
                    trainer._optimizer_state_to_device(opt, trainer.fabric.device)
        snapshot = moments = None
        if cuda:
            acc.empty_cache()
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

    gpu_name = acc.device_name(trainer.fabric.device) if cuda else ""
    report = {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "gpu": gpu_name,
        "precision": training.precision,
        "world_size": world,
        "accumulate_grad_batches": accumulate,
        "max_seq_len": seq_len,
        "fill": fill,
        "vram_mib": round(total / 2**20),
        "base_mib": round(base / 2**20),
        "budget_mib": round(budget / 2**20),
        "rows_per_rank": low,
        "tokens_per_rank": low * seq_len,
        "rows_per_optimizer_step": low * world * accumulate,
        "token_per_batch": low * seq_len * accumulate,
        "token_per_batch_global": low * seq_len * world * accumulate,
        "peak_mib": round(peak / 2**20),
        "headroom_mib": round((budget - peak) / 2**20),
        "bytes_per_token": round(slope / seq_len) if (slope and seq_len) else 0,
        "bytes_per_row": round(slope),
        "signals_tested": names,
        "probes": attempts,
        "fits": bool(fits and low >= 1),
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
