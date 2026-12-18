#!/usr/bin/env python3
"""
Modular LLM Profiling Suite (tests/perf/profiling.py)
===================================================
DRY companion to `tests/perf/benchmark.py` reusing `Framework`,
`FRAMEWORK_REGISTRY`, `MockBatchGenerator`, and `FrameworkExecutor` directly.

Attaches Matformer's non-invasive `ComponentProfiler` (deferred CUDA events,
inclusive & exclusive/self component times, named phases, GPU memory breakdown,
and `torch.profiler` CUDA op-family grouping) to Matformer and any adversarial
framework (HuggingFace, etc.) for side-by-side bottleneck diagnosis.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import os
import sys
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

_THIS_DIR = str(Path(__file__).resolve().parent)
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from benchmark import (  # noqa: E402
    _RESULT_SENTINEL,
    BenchmarkConfig,
    FRAMEWORK_REGISTRY,
    FrameworkExecutor,
    MockBatchGenerator,
    ReportAnalyzer,
    cuda_cleanup,
    cuda_sync,
    default_perf_output,
    get_hardware_info,
    parse_venv_map,
)


def _extract_profiler_payload(prof: Any, mem_breakdown: dict[str, float], top_n: int = 15) -> dict[str, Any]:
    prof.flush()
    total_ms = round(prof.total_seconds * 1000.0, 3)

    phases = {
        name: {
            "calls": rec.calls,
            "total_ms": round(rec.seconds * 1000.0, 3),
            "mean_ms": round((rec.seconds * 1000.0) / max(rec.calls, 1), 3),
            "max_ms": round(rec.max_seconds * 1000.0, 3),
            "pct_wall": round(100.0 * rec.seconds / max(prof.total_seconds, 1e-9), 2),
            "peak_mib": round(prof.phase_peaks.get(name, 0.0), 2),
        }
        for name, rec in sorted(prof.phases.items(), key=lambda kv: kv[1].seconds, reverse=True)
    }

    components = {
        name: {
            "calls": rec.calls,
            "self_ms": round(rec.self_seconds * 1000.0, 3),
            "incl_ms": round(rec.seconds * 1000.0, 3),
            "self_mean_ms": round((rec.self_seconds * 1000.0) / max(rec.calls, 1), 3),
            "alloc_delta_mib": round(rec.allocated_delta / (1024**2), 2),
            "alloc_max_mib": round(rec.allocated_max / (1024**2), 2),
        }
        for name, rec in sorted(
            ((k, v) for k, v in prof.components.items() if "/" not in k),
            key=lambda kv: kv[1].self_seconds,
            reverse=True,
        )
    }

    per_module = {
        name: {
            "calls": rec.calls,
            "self_ms": round(rec.self_seconds * 1000.0, 3),
            "incl_ms": round(rec.seconds * 1000.0, 3),
        }
        for name, rec in sorted(
            ((k, v) for k, v in prof.components.items() if "/" in k),
            key=lambda kv: kv[1].self_seconds,
            reverse=True,
        )[:40]
    }

    return {
        "total_wall_ms": total_ms,
        "phases": phases,
        "components": components,
        "per_module_top": per_module,
        "op_families": prof.op_families,
        "top_ops": prof.top_ops(top_n),
        "memory_breakdown_mib": mem_breakdown,
    }


def _profile_generation_scenario(
    fw: Any,
    cfg: BenchmarkConfig,
    *,
    batch_size: int,
    decode_steps: int,
    variant: str,
    use_torch_profiler: bool,
    per_module: bool,
    trace_dir: Optional[str],
    run_id: str,
) -> dict[str, Any]:
    os.environ["MATFORMER_SERVER"] = "0"
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)
    import torch
    from matformer.training.profiling import ComponentProfiler

    packing = fw.resolve_packing(cfg.packing_requested, fw.resolved_attention, "generation", use_cache=cfg.use_cache)
    fw.resolved_packing = packing
    batch = MockBatchGenerator.make_batch(
        batch_size=batch_size,
        seq_len=cfg.prompt_len,
        vocab_size=fw.vocab_size,
        device=cfg.device,
        packing=packing,
        varlen=cfg.varlen_mock,
        min_len_ratio=cfg.varlen_min_ratio,
        include_labels=False,
        seed=cfg.seed,
    )

    # Warmup outside profiler so kernels, RoPE caches, and allocator pools are warm
    wstate = None
    try:
        wtok, wstate = fw.prefill(batch, use_cache=cfg.use_cache, config=cfg)
        _, wstate = fw.decode_step(wtok, wstate, use_cache=cfg.use_cache)
        del wtok
    finally:
        if wstate is not None:
            fw.release_generation_state(wstate)
    cuda_sync(cfg.device)
    cuda_cleanup()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(cfg.device)

    trace_path = None
    if trace_dir:
        Path(trace_dir).mkdir(parents=True, exist_ok=True)
        kv_tag = "kv" if cfg.use_cache else "nokv"
        trace_path = str(Path(trace_dir) / f"{fw.name}_gen_{variant}_{kv_tag}_bs{batch_size}.json")

    state = None
    prof = ComponentProfiler(
        fw.profile_model,
        memory=True,
        per_module=per_module,
        torch_profiler=False,
        device=cfg.device,
    )
    try:
        with prof:
            next_tokens, state = fw.prefill(batch, use_cache=cfg.use_cache, config=cfg, profiler=prof)
            for _ in range(decode_steps):
                next_tokens, state = fw.decode_step(next_tokens, state, use_cache=cfg.use_cache, profiler=prof)
            cuda_sync(cfg.device)
        mem_bd = prof.memory_breakdown(optimizer=None, cache=fw.profile_cache)
    finally:
        if state is not None:
            fw.release_generation_state(state)
            state = None

    # Clean second pass with torch.profiler only (no forward hooks) so op timings and hook timings never distort each other
    if use_torch_profiler:
        op_prof = ComponentProfiler(
            fw.profile_model,
            include=["__never_match__"],
            memory=False,
            torch_profiler=True,
            trace_path=trace_path,
            device=cfg.device,
        )
        try:
            with op_prof:
                next_tokens, state = fw.prefill(batch, use_cache=cfg.use_cache, config=cfg)
                for _ in range(decode_steps):
                    next_tokens, state = fw.decode_step(next_tokens, state, use_cache=cfg.use_cache)
                cuda_sync(cfg.device)
            prof.op_families = op_prof.op_families
            prof._top_ops_rows = op_prof._top_ops_rows
        finally:
            if state is not None:
                fw.release_generation_state(state)
    del batch
    cuda_cleanup()

    return {
        "run_id": run_id,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "task": "generation",
        "variant": variant,
        "framework": fw.name,
        "hardware": get_hardware_info(),
        "framework_metadata": fw.metadata(),
        "config": {
            **asdict(cfg),
            "batch_size": batch_size,
            "decode_steps": decode_steps,
            "attention_resolved": fw.resolved_attention,
            "packing_resolved": fw.resolved_packing,
        },
        "trace_path": trace_path,
        "profile": _extract_profiler_payload(prof, mem_bd),
    }


def _profile_training_scenario(
    fw: Any,
    cfg: BenchmarkConfig,
    *,
    batch_size: int,
    seq_len: int,
    steps: int,
    use_torch_profiler: bool,
    per_module: bool,
    trace_dir: Optional[str],
    run_id: str,
) -> dict[str, Any]:
    os.environ["MATFORMER_SERVER"] = "0"
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)
    import torch
    from matformer.training.profiling import ComponentProfiler

    packing = fw.resolve_packing(cfg.packing_requested, fw.resolved_attention, "training")
    fw.resolved_packing = packing
    batch = MockBatchGenerator.make_batch(
        batch_size=batch_size,
        seq_len=seq_len,
        vocab_size=fw.vocab_size,
        device=cfg.device,
        packing=packing,
        varlen=cfg.varlen_mock,
        min_len_ratio=cfg.varlen_min_ratio,
        include_labels=True,
        seed=cfg.seed,
    )

    for _ in range(cfg.warmup_steps):
        fw.train_step(batch)
    cuda_sync(cfg.device)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(cfg.device)

    trace_path = None
    if trace_dir:
        Path(trace_dir).mkdir(parents=True, exist_ok=True)
        pk_tag = "packed" if packing else "unpacked"
        trace_path = str(Path(trace_dir) / f"{fw.name}_train_{pk_tag}_bs{batch_size}_L{seq_len}.json")

    prof = ComponentProfiler(
        fw.profile_model,
        memory=True,
        per_module=per_module,
        torch_profiler=False,
        device=cfg.device,
    )
    with prof:
        for _ in range(steps):
            fw.train_step(batch, profiler=prof)
        cuda_sync(cfg.device)
    mem_bd = prof.memory_breakdown(optimizer=fw.profile_optimizer, cache=fw.profile_cache)

    if use_torch_profiler:
        op_prof = ComponentProfiler(
            fw.profile_model,
            include=["__never_match__"],
            memory=False,
            torch_profiler=True,
            trace_path=trace_path,
            device=cfg.device,
        )
        with op_prof:
            for _ in range(steps):
                fw.train_step(batch)
            cuda_sync(cfg.device)
        prof.op_families = op_prof.op_families
        prof._top_ops_rows = op_prof._top_ops_rows
    del batch
    cuda_cleanup()

    return {
        "run_id": run_id,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "task": "training",
        "variant": f"seq_{seq_len}_{'packed' if packing else 'unpacked'}",
        "framework": fw.name,
        "hardware": get_hardware_info(),
        "framework_metadata": fw.metadata(),
        "config": {
            **asdict(cfg),
            "batch_size": batch_size,
            "seq_len": seq_len,
            "profile_steps": steps,
            "attention_resolved": fw.resolved_attention,
            "packing_resolved": fw.resolved_packing,
        },
        "trace_path": trace_path,
        "profile": _extract_profiler_payload(prof, mem_bd),
    }


def _execute_profile_worker(action: str, framework_name: str, payload: dict[str, Any]) -> Any:
    if framework_name not in FRAMEWORK_REGISTRY:
        raise KeyError(f"Unknown framework '{framework_name}'. Available: {sorted(FRAMEWORK_REGISTRY)}")
    fw = FRAMEWORK_REGISTRY[framework_name]()
    cfg = BenchmarkConfig(**payload["config"])
    try:
        if action == "profile_generation":
            records = []
            for sc in payload["scenarios"]:
                sc_cfg = dataclasses.replace(
                    cfg,
                    attention_requested=sc["attention"],
                    use_cache=sc["use_cache"],
                    max_tokens=cfg.prompt_len + sc["decode_steps"] + 32,
                )
                target_attn = fw.resolve_attention(
                    sc_cfg.attention_requested, sc_cfg.allow_attn_fallback,
                    use_cache=sc_cfg.use_cache, task="generation",
                )
                if fw._loaded_task != "generation" or target_attn != fw.resolved_attention:
                    fw.load_model(sc_cfg, task="generation")
                records.append(
                    _profile_generation_scenario(
                        fw,
                        sc_cfg,
                        batch_size=sc["batch_size"],
                        decode_steps=sc["decode_steps"],
                        variant=sc["variant"],
                        use_torch_profiler=payload["torch_profiler"],
                        per_module=payload["per_module"],
                        trace_dir=payload["trace_dir"],
                        run_id=payload["run_id"],
                    )
                )
            return records

        if action == "profile_training":
            fw.load_model(cfg, task="training")
            return [
                _profile_training_scenario(
                    fw,
                    cfg,
                    batch_size=payload["batch_size"],
                    seq_len=seq_len,
                    steps=payload["steps"],
                    use_torch_profiler=payload["torch_profiler"],
                    per_module=payload["per_module"],
                    trace_dir=payload["trace_dir"],
                    run_id=payload["run_id"],
                )
                for seq_len in cfg.seq_lens
            ]

        raise ValueError(f"Unknown profile worker action: {action}")
    finally:
        fw.unload()


def _worker_main() -> None:
    raw = sys.stdin.read()
    try:
        req = json.loads(raw)
        data = _execute_profile_worker(req["action"], req["framework"], req["payload"])
        out = {"ok": True, "data": data}
    except Exception as exc:
        import traceback

        out = {"ok": False, "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}
    print(f"{_RESULT_SENTINEL}{json.dumps(out)}", flush=True)


# =============================================================================
# Profile Report Comparison Formatter
# =============================================================================


def format_profile_comparison(records: list[dict[str, Any]]) -> str:
    sections: list[str] = []
    grouped: dict[tuple[str, str, bool, bool], dict[str, dict[str, Any]]] = {}
    for r in records:
        c = r["config"]
        key = (r["task"], r["variant"], bool(c.get("use_cache")), bool(c.get("packing_requested")))
        grouped.setdefault(key, {})[r["framework"]] = r

    for (task, variant, kv, pack), fw_map in grouped.items():
        fws = list(fw_map.keys())
        ref_cfg = next(iter(fw_map.values()))["config"]
        title = (
            f"### Profile: {task} / {variant} "
            f"(model={ref_cfg.get('model_id')}, bs={ref_cfg.get('batch_size')}, kv={kv}, pack={pack})"
        )
        blocks = [title]

        # 1. Phases + Wall time
        all_phases = list(dict.fromkeys(p for r in fw_map.values() for p in r["profile"]["phases"]))
        p_headers = ["Phase"] + [f"{fw} ms (%)" for fw in fws]
        p_rows = [["TOTAL WALL"] + [f"{fw_map[fw]['profile']['total_wall_ms']:.1f}" for fw in fws]]
        for ph in all_phases:
            row = [ph]
            for fw in fws:
                pd = fw_map[fw]["profile"]["phases"].get(ph)
                row.append(f"{pd['total_ms']:.1f} ({pd['pct_wall']:.1f}%)" if pd else "-")
            p_rows.append(row)
        blocks.append("**Phase Timing**\n" + ReportAnalyzer._render_table(p_headers, p_rows))

        # 2. Component self time (avoids nested double-counting)
        all_comps = list(dict.fromkeys(c for r in fw_map.values() for c in r["profile"]["components"]))
        c_headers = ["Component"] + [f"{fw} self_ms (incl_ms)" for fw in fws]
        c_rows = []
        for comp in all_comps:
            row = [comp]
            for fw in fws:
                cd = fw_map[fw]["profile"]["components"].get(comp)
                row.append(f"{cd['self_ms']:.2f} ({cd['incl_ms']:.2f})" if cd else "-")
            c_rows.append(row)
        blocks.append("**Component Forward GPU Time (self_ms / incl_ms)**\n" + ReportAnalyzer._render_table(c_headers, c_rows))

        # 3. CUDA Op Families (torch.profiler)
        all_fams = list(dict.fromkeys(f for r in fw_map.values() for f in r["profile"].get("op_families", {})))
        if all_fams:
            o_headers = ["Op Family"] + [f"{fw} cuda_ms (% | cpu_ms)" for fw in fws]
            o_rows = []
            for fam in all_fams:
                row = [fam]
                for fw in fws:
                    od = fw_map[fw]["profile"].get("op_families", {}).get(fam)
                    row.append(f"{od['cuda_ms']:.2f} ({od['pct_cuda']:.1f}% | {od['cpu_ms']:.1f})" if od else "-")
                o_rows.append(row)
            blocks.append("**CUDA Operator Families (torch.profiler)**\n" + ReportAnalyzer._render_table(o_headers, o_rows))

        # 4. Memory Breakdown
        mem_keys = [
            "weights_mib",
            "grads_mib",
            "optimizer_state_mib",
            "kv_cache_mib",
            "activations_peak_est_mib",
            "allocated_mib",
            "peak_allocated_mib",
            "peak_reserved_mib",
        ]
        m_headers = ["Memory (MiB)"] + fws
        m_rows = []
        for mk in mem_keys:
            row = [mk] + [f"{fw_map[fw]['profile']['memory_breakdown_mib'].get(mk, 0.0):.1f}" for fw in fws]
            m_rows.append(row)
        blocks.append("**GPU Memory Breakdown**\n" + ReportAnalyzer._render_table(m_headers, m_rows))

        sections.append("\n\n".join(blocks))
    return "\n\n---\n\n".join(sections)


# =============================================================================
# CLI Entrypoint
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Modular LLM Profiling Suite (reuses tests/perf/benchmark.py)")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--compare", type=str, default=None, help="Format comparison tables from an existing JSON profile report.")

    p.add_argument("--mode", choices=["generation", "training", "all"], default="all")
    p.add_argument("--frameworks", nargs="+", default=["matformer", "huggingface"])
    p.add_argument("--venv", action="append", default=[], help="Per-framework Python binary: name=/path/to/python")
    p.add_argument("--no-isolate", action="store_true")
    p.add_argument("--output", type=str, default=None, help="Output JSON report path (default: $MATFORMER_ASSETS/perf/profile_report.json).")

    p.add_argument("--gen-model", type=str, default="Qwen/Qwen3-4B")
    p.add_argument("--train-model", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--random-init", action="store_true")

    p.add_argument("--attn", choices=["flash", "sdpa"], default="flash")
    p.add_argument("--packing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--kernel-backend", choices=["auto", "torch"], default="auto")
    p.add_argument("--varlen-mock", action="store_true")

    # Generation profile knobs
    p.add_argument("--gen-batch-size", type=int, default=16)
    p.add_argument("--gen-prompt-len", type=int, default=256)
    p.add_argument("--gen-decode-steps", type=int, default=32)
    p.add_argument("--kv-modes", choices=["both", "no_kv", "kv"], default="both")
    p.add_argument("--gen-variants", choices=["both", "single", "batched"], default="both")

    # Training profile knobs
    p.add_argument("--train-batch-size", type=int, default=16)
    p.add_argument("--train-seq-lens", nargs="+", type=int, default=[1024])
    p.add_argument("--train-warmup", type=int, default=2)
    p.add_argument("--train-steps", type=int, default=3)

    # Profiler knobs
    p.add_argument("--torch-profiler", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--per-module", action="store_true")
    p.add_argument("--trace-dir", type=str, default=None)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.worker:
        _worker_main()
        return

    if args.compare:
        records = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        print(format_profile_comparison(records))
        return

    venv_map = parse_venv_map(args.venv)
    executor = FrameworkExecutor(
        python_map=venv_map,
        isolate=not args.no_isolate,
        nproc=1,
        script_path=Path(__file__).resolve(),
    )
    run_id = uuid.uuid4().hex[:10]
    collected: list[dict[str, Any]] = []

    kv_map = {"both": (False, True), "no_kv": (False,), "kv": (True,)}
    var_map = {"both": ("single_seq", "batched"), "single": ("single_seq",), "batched": ("batched",)}

    if args.mode in ("generation", "all"):
        gen_cfg = BenchmarkConfig(
            model_id=args.gen_model,
            task="generation",
            dtype=args.dtype,
            device=args.device,
            attention_requested=args.attn,
            packing_requested=args.packing,
            kernel_backend=args.kernel_backend,
            varlen_mock=args.varlen_mock,
            random_init=args.random_init,
            prompt_len=args.gen_prompt_len,
            oom_mode="stepped",
            stepped_burst_tokens=args.gen_decode_steps,
        )
        scenarios = []
        for use_cache in kv_map[args.kv_modes]:
            for var in var_map[args.gen_variants]:
                bs = 1 if var == "single_seq" else args.gen_batch_size
                scenarios.append(
                    {
                        "attention": args.attn,
                        "use_cache": use_cache,
                        "batch_size": bs,
                        "decode_steps": args.gen_decode_steps,
                        "variant": var,
                    }
                )
        for fw in args.frameworks:
            print(f"[profile:gen] Profiling '{fw}' ({len(scenarios)} scenarios)...", flush=True)
            recs = executor.invoke(
                "profile_generation",
                fw,
                {
                    "config": asdict(gen_cfg),
                    "scenarios": scenarios,
                    "torch_profiler": args.torch_profiler,
                    "per_module": args.per_module,
                    "trace_dir": args.trace_dir,
                    "run_id": run_id,
                },
            )
            collected.extend(recs)

    if args.mode in ("training", "all"):
        train_cfg = BenchmarkConfig(
            model_id=args.train_model,
            task="training",
            dtype=args.dtype,
            device=args.device,
            attention_requested=args.attn,
            packing_requested=args.packing,
            kernel_backend=args.kernel_backend,
            varlen_mock=args.varlen_mock,
            random_init=args.random_init,
            seq_lens=args.train_seq_lens,
            warmup_steps=args.train_warmup,
            measure_steps=args.train_steps,
        )
        for fw in args.frameworks:
            print(
                f"[profile:train] Profiling '{fw}' "
                f"(bs={args.train_batch_size}, seq_lens={args.train_seq_lens}, packing={args.packing})...",
                flush=True,
            )
            recs = executor.invoke(
                "profile_training",
                fw,
                {
                    "config": asdict(train_cfg),
                    "batch_size": args.train_batch_size,
                    "steps": args.train_steps,
                    "torch_profiler": args.torch_profiler,
                    "per_module": args.per_module,
                    "trace_dir": args.trace_dir,
                    "run_id": run_id,
                },
            )
            collected.extend(recs)

    out_path = Path(args.output or default_perf_output("profile_report.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(collected, indent=2), encoding="utf-8")
    print(f"\nSaved {len(collected)} profile records to {out_path}\n")
    print(format_profile_comparison(collected))


if __name__ == "__main__":
    main()
