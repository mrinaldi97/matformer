# Profiling & Performance Diagnosis Skill (SCOP3)

How to profile Matformer models, training loops, and generation workloads without modifying core model code.

## Principles
- **Zero core edits.** Never insert `time.perf_counter()`, `torch.cuda.synchronize()`, or ad-hoc wrappers into model forward paths. Attach `ComponentProfiler` externally via hooks, phase contexts, and `torch.profiler`.
- **Avoid mid-forward CUDA syncs.** `ComponentProfiler` records deferred `torch.cuda.Event` pairs per hook and synchronizes once on `flush()` / `stop()`. Always warm up 1–2 steps before entering the profiler context so CUDA kernels, allocator pools, and RoPE/ALiBi caches are populated.
- **Read `self_seconds`, not only `seconds`.** Nested containers (`block` → `attn` → `rope` / `attn_kernel` / `q_norm`) report both inclusive `seconds` and exclusive `self_seconds`. High `block.self_seconds` or `attention.self_seconds` indicates Python/TensorDC/reshape/pad-unpad overhead outside the leaf kernels.

## 1. Programmatic Profiling (`ComponentProfiler`)

`matformer.training.profiling.ComponentProfiler` attaches to any `nn.Module` (or via `wrapper.component_profiler(...)`).

```python
from matformer.training.profiling import ComponentProfiler, memory_breakdown

# Warm up first (outside profiler)
loss = wrapper.training_step(batch, 0)
loss.backward()
optimizer.step()
optimizer.zero_grad(set_to_none=True)

with wrapper.component_profiler(
    memory=True,
    per_module=False,       # True adds per-layer/per-module keys
    torch_profiler=True,    # captures CUDA op families + top kernels
    trace_path="trace.json" # optional Perfetto/Chrome trace
) as prof:
    for _ in range(3):
        with prof.phase("forward"):
            loss = wrapper.training_step(batch, 0)
        with prof.phase("backward"):
            loss.backward()
        with prof.phase("optimizer"):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

print(prof.format_summary())
print("Memory breakdown (MiB):", prof.memory_breakdown(optimizer=optimizer))
print("Top CUDA ops:", prof.top_ops(15))
```

### Component families (`matformer/utils/key_templates.py`)
`classify_component(name, module)` groups hooked modules into:
- `embedding`, `rope` (`rotary_embedding`), `attention_kernel` (`attn_kernel`), `norm` (`attn_norm`, `mlp_norm`, `q_norm`, `k_norm`), `attention` (projections + attention wrapper overhead), `mlp`, `head`, `block`.
- Use `include=["*layers.0.*"]` or `exclude=["*block*"]` to narrow hooks when profiling very deep models or long decode loops.
- Pass `logger=trainer.logger, step=step` to log `profile/*` metrics directly into RunDB/SQLite.

### Memory breakdown (`memory_breakdown`)
Returns exact GPU MiB split without touching model code:
- `weights_mib`, `buffers_mib`, `grads_mib`, `optimizer_state_mib`, `kv_cache_mib` (reads `PagedKVCache.bytes` automatically from `model.cache`), `allocated_mib`, `reserved_mib`, `peak_allocated_mib`, `activations_peak_est_mib`.

### CUDA op families (`torch_profiler=True`)
`prof.op_families` aggregates `torch.profiler` self CUDA/CPU time into diagnostic buckets:
- `gemm`, `attention`, `rope`, `norm`, `activation`, `loss_softmax`, `pad_index_copy`, `optimizer`, `comm`, `embedding`, `other`.
- Watch `pad_index_copy` for hidden `pad()`/`unpad()` roundtrips, `.to(device)` of `cu_seqlens`, or per-step KV page index builds (`KVBatchState._indexes`).
- Watch `cpu_ms >> cuda_ms` for Python dispatch overhead (small batches, unbatched decode, TensorDC/dataclass churn, socket loops).

## 2. Config-Driven Profiling Inside Tasks
`ActivationAnalysis` accepts `profile: true` to attach `ComponentProfiler` automatically during a task pass and record `profile/*` in the task summary.

## 3. Comparative Benchmarking & Profiling (`tests/perf/`)

Two interconnected scripts share `Framework`, `MockBatchGenerator`, and `FrameworkExecutor`:

- **Benchmarking (`tests/perf/benchmark.py`)**: throughput, VRAM, memory-vs-seqlen trajectories until OOM, single-GPU and multi-GPU DDP (`--nproc`), multi-venv (`--venv fw=/path/to/python`), greedy common batch-size probing via Matformer's native memory probe.
  ```bash
  # Default comparison: Matformer vs HuggingFace (Flash, packed)
  python tests/perf/benchmark.py --frameworks matformer huggingface --output bench.jsonl

  # 4-GPU DDP training + batched generation
  python tests/perf/benchmark.py --frameworks matformer huggingface --nproc 4 --output bench_ddp.jsonl

  # Compare tables from an existing report
  python tests/perf/benchmark.py --compare bench.jsonl --baseline huggingface
  ```

- **Profiling (`tests/perf/profiling.py`)**: attaches `ComponentProfiler` + `torch.profiler` + `memory_breakdown` to any registered `Framework` (Matformer, HuggingFace, etc.) on identical batches for side-by-side bottleneck diagnosis.
  ```bash
  # Profile both generation (no-KV & KV) and training (packed)
  python tests/perf/profiling.py --frameworks matformer huggingface --output profile_report.json

  # Export Chrome/Perfetto traces for visual inspection
  python tests/perf/profiling.py --frameworks matformer huggingface --trace-dir traces/ --output profile_report.json
  ```

## 4. Common Matformer Bottlenecks to Check First
1. **Pad/unpad roundtrips & host syncs**: inspect `pad_index_copy` in `op_families` and check for `cu_seqlens.to(device)` or `.item()` calls inside hot loops.
2. **RoPE kernel selection**: verify `FlashRotaryEmbedding` vs `TorchRotaryEmbedding` via `rope` component and op family; remember `FlashRotaryEmbedding` falls back to separate Q/K calls on unpadded inputs.
3. **Attention & KV cache kernels**: check `MATFORMER_ATTENTION_NORMAL` (`flash`, `flash_kv`, `sdpa`, `sdpa_kv`); inspect `KVBatchState._indexes` Python/tensor creation overhead per decode step when `use_cache=True`.
4. **Fused kernels & optimizer**: verify whether Liger kernels (`rmsnorm`, `swiglu`, `cross_entropy_loss`) are active and whether `AdamW` is running fused vs unfused (`optimizer` op family).
5. **CPU-bound dispatch in decode (`B=1`)**: compare `total_seconds` (wall) against summed GPU op time; large gaps point to Python/socket/`TensorDC` overhead per layer.
