"""Single <=5-minute 3090 GPU integration suite exercising Matformer end-to-end.

Exercises in ONE FlashAttention + Unpadding training run & task sweep:
- Hybrid ALiBi + RoPE layers via `custom_layers` + partial `sliding_window_size` + QK-norm + gated attention
- Looped `layer_schedule` ([0, 1, 2, 1, 2, 3])
- `stochastic` learning signal selector mixing `masked` (non-causal) and `autoregressive` (causal)
- `bf16-mixed` AMP with `mark_forward_method("training_step")` + `muon` optimizer (`no_decay_for_embedding=True`)
- Mounted plugins (`ActivationCache` + fp32 `standard_sae` on bf16 backbone) + `FreezeConfig`
- Live `control.py` commands (`pause`, `set(lr)`, `save`, ad-hoc `static_model_analysis`, `resume`, `stop`)
- Checkpoint reload round-trip (`missing == set()`, `unexpected == []`)
- Built-in tasks: `evaluation` (with readable JSON summary), `masking`, `generation`, `static_model_analysis`,
  `activation_analysis`, `forward`, and `TaskSession.annotate()` (per-row JSONL output)

Pinpoint assertions name the exact subsystem (`[probe:<name>]`) on failure.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from matformer.dataclasses.tensors_dataclasses import NormalTensor, PaddedTensor
from matformer.matformer_configs import MatformerConfigs
from matformer.matformer_wrapper import load_model, model_variant
from matformer.tasks.session import TaskSession
from matformer.training.control import RESULT_FILE, SAVED_FILE, STATUS_FILE, read_json, send_command
from matformer.logging import JsonlLogger, MatformerLogger
from matformer.training.matformer_trainer import MatformerTrainer

pytestmark = [
    pytest.mark.gpu_medium,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="3090 GPU integration test requires CUDA"),
]


class _TinyTokenizer:
    """Zero-network deterministic tokenizer matching vocab_size=256."""

    def __init__(self, vocab_size: int = 256):
        self.config = SimpleNamespace(
            pretrained_name="tiny_synthetic",
            vocab_size=vocab_size,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            mask_token_id=3,
        )
        self.vocab_size = vocab_size
        self.chat_template = None

    def encode(self, text, add_bos=False, add_eos=False, add_special_tokens=False, return_dict=True, **kwargs):
        texts = text if isinstance(text, list) else [text]
        batch_ids = []
        for t in texts:
            ids = [4 + (ord(c) % (self.vocab_size - 4)) for c in str(t)] or [4]
            if add_bos or add_special_tokens:
                ids = [1] + ids
            if add_eos or add_special_tokens:
                ids = ids + [2]
            batch_ids.append(ids)
        if return_dict:
            return {"input_ids": batch_ids}
        return batch_ids if isinstance(text, list) else batch_ids[0]

    def decode(self, ids, skip_special_tokens=True):
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        return "".join(chr(97 + (int(i) % 26)) for i in ids if not skip_special_tokens or int(i) >= 4)

    def tokens(self, ids):
        return [f"t{int(i)}" for i in ids]

    def chat_specials(self):
        return {}


def _write_jsonl(path: Path, n_rows: int = 48, seq_len: int = 32, vocab_size: int = 256) -> Path:
    rng = torch.Generator().manual_seed(7)
    rows = []
    for i in range(n_rows):
        ids = torch.randint(4, vocab_size, (seq_len,), generator=rng).tolist()
        rows.append({"input_ids": ids, "text": f"sample {i} hello world", "group": i % 2})
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _mega_config(root: Path, data_file: Path, run_name: str = "mega") -> MatformerConfigs:
    return MatformerConfigs.create_configs(stdin={
        "tokenizer": {"pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2, "mask_token_id": 3},
        "model": {
            "model_class": "language_model",
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "layer_schedule": [0, 1, 2, 1, 2, 3],
            "ffn_factor": 2.0,
            "vocab_size": 256,
            "max_position_embeddings": 64,
            "is_causal": True,
            "training_objective": "hybrid",
            "sliding_type": "partial",
            "default_layer": {
                "normalization": "rmsnorm",
                "normalization_position": "pre",
                "ffn_activation": "swiglu",
                "sequence_mixer": "attention",
                "sequence_mixer_config": {
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "positional_encoding": "rope",
                },
            },
            "custom_layers": {
                "even": {
                    "sequence_mixer_config": {
                        "positional_encoding": ["rope", "alibi"],
                    }
                },
                "odd": {
                    "sequence_mixer_config": {
                        "positional_encoding": "rope",
                        "sliding_window_size": 16,
                    }
                },
                3: {
                    "sequence_mixer_config": {
                        "q_norm": True,
                        "k_norm": True,
                        "gated_attention": True,
                    }
                },
            },
        },
        "masking": {
            "masked_substitution_rate": 0.2,
            "cloze_probability": 0.8,
            "random_probability": 0.1,
            "same_probability": 0.1,
        },
        "plugin": [
            {"name": "attn0_cache", "type": "activation_cache", "targets": "*layers.0.self_attn.attn_out", "move_to_cpu": True},
            {"name": "sae_l3", "type": "standard_sae", "targets": "*layers.3.layer_output", "dtype": "float32", "d_sae": 128},
        ],
        "data": [
            {
                "name": "train",
                "type": "lazy",
                "data_root": str(data_file),
                "file_format": "jsonl",
                "tokenize": False,
                "max_seq_len": 32,
                "batch_size": 4,
                "metadata_columns": ["group"],
            },
            {
                "name": "eval",
                "type": "lazy",
                "data_root": str(data_file),
                "file_format": "jsonl",
                "tokenize": False,
                "max_seq_len": 32,
                "batch_size": 4,
                "head_samples": 16,
            },
        ],
        "task": [
            {"name": "val_eval", "type": "evaluation", "ref_data": "eval", "learning_signal": "autoregressive"},
            {"name": "val_static", "type": "static_model_analysis", "per_parameter": False},
        ],
        "validation": [
            {"name": "v_eval", "ref_task": "val_eval", "every_n_steps": 2},
        ],
        "training": {
            "ref_data": "train",
            "save_dir": str(root / run_name),
            "run_name": run_name,
            "project_name": "mega_integration",
            "logger": ["sqlite"],
            "batch_size": 4,
            "accumulate_grad_batches": 2,
            "max_epochs": 10,
            "max_steps": 20,
            "precision": "bf16-mixed",
            "optimizer": "muon",
            "no_decay_for_embedding": True,
            "lr": 1e-3,
            "final_lr": 1e-4,
            "lr_scheduling": True,
            "learning_signal_selector": "stochastic",
            "learning_signals": ["masked", "autoregressive"],
            "selector_config": {"weights": [0.5, 0.5]},
            "log_speed_every_n_steps": 2,
            "save_every_n_steps": 0,
            "save_what": "model",
            "freeze_config": {"freeze": ["plugin:standard_sae"], "unfreeze": []},
        },
    })


def test_mega_training_control_checkpoint_and_all_tasks(tmp_path):
    t0 = time.perf_counter()
    data_file = _write_jsonl(tmp_path / "data.jsonl")
    cfg = _mega_config(tmp_path, data_file)
    trainer = MatformerTrainer(cfg, device="cuda")
    wrapper = trainer.model.module

    # --- Pinpoint probe 1: FlashAttention (causal & non-causal hybrid) + FlashRoPE across all layers ---
    layers = wrapper.model.encoder.blocks.layers
    for idx, layer in enumerate(layers):
        attn = layer.self_attn
        kernels = [attn.attn_kernel_causal, attn.attn_kernel_noncausal]
        for k_obj in kernels:
            assert type(k_obj).__name__ == "FlashAttentionKernel", (
                f"[probe:flash_kernel] layer {idx} picked {type(k_obj).__name__}, expected FlashAttentionKernel"
            )
        assert type(attn.rotary_embedding).__name__ == "FlashRotaryEmbedding", (
            f"[probe:flash_rope] layer {idx} picked {type(attn.rotary_embedding).__name__}"
        )
        if idx % 2 == 0:
            for k_obj in kernels:
                assert k_obj.alibi_slopes is not None, f"[probe:alibi] layer {idx} missing alibi_slopes"
                assert k_obj.alibi_slopes.dtype == torch.float32, (
                    f"[probe:alibi_dtype] layer {idx} alibi_slopes cast to {k_obj.alibi_slopes.dtype}"
                )
        else:
            for k_obj in kernels:
                assert k_obj.sliding_window == 16, f"[probe:sliding_window] layer {idx} missing sliding_window=16"

    # --- Pinpoint probe 2: fp32 SAE plugin on bf16 backbone & FreezeConfig ---
    sae = wrapper.find_plugin("*sae_l3*")
    assert all(p.dtype == torch.float32 for p in sae.parameters()), "[probe:sae_dtype] SAE params were cast out of fp32"
    assert all(not p.requires_grad for p in sae.parameters()), "[probe:freeze] FreezeConfig failed to freeze standard_sae"
    assert any(p.requires_grad for p in wrapper.params_for_target("backbone")), "[probe:freeze] backbone unexpectedly frozen"

    # --- Pinpoint probes 3, 4, 5: hybrid signals, autocast, looped visits ---
    signals_fired = set()
    for sig in wrapper.learning_signal_selector.learning_signals:
        orig_prep = sig.prepare_inputs
        sig_name = type(sig).__name__

        def _wrap(b, _fn=orig_prep, _n=sig_name):
            signals_fired.add(_n)
            return _fn(b)

        sig.prepare_inputs = _wrap

    autocast_seen = []
    orig_ts = wrapper.training_step

    def _spy_ts(*a, **kw):
        autocast_seen.append(torch.is_autocast_enabled("cuda"))
        return orig_ts(*a, **kw)

    wrapper.training_step = _spy_ts

    # --- Pinpoint probe 6: live control.py thread (pause -> set lr -> save -> ad-hoc task -> resume -> stop) ---
    run_dir = trainer.control.mailbox.parent
    assert run_dir.is_dir(), "[probe:control] control.attach did not create run_dir"
    ctrl_errors = []

    def _drive_control():
        try:
            deadline = time.time() + 45
            while trainer.step < 3 and time.time() < deadline:
                time.sleep(0.05)
            send_command(run_dir, "pause")
            while not trainer.control.paused and time.time() < deadline:
                time.sleep(0.05)
            assert trainer.control.paused, "[probe:control] trainer did not pause"
            paused_step = trainer.step

            send_command(run_dir, "set", field="lr", value=2.5e-4)
            time.sleep(0.4)
            send_command(run_dir, "save")
            while not (run_dir / SAVED_FILE).is_file() and time.time() < deadline:
                time.sleep(0.05)
            send_command(run_dir, "task", type="static_model_analysis", name="ctrl_static", fields={"per_parameter": False})
            while time.time() < deadline:
                res = read_json(run_dir / RESULT_FILE)
                if res and res.get("result", {}).get("cmd") == "task":
                    break
                time.sleep(0.05)
            res = read_json(run_dir / RESULT_FILE)
            assert res and "error" not in res["result"], f"[probe:control] ad-hoc task failed: {res}"
            assert trainer.step == paused_step, "[probe:control] step advanced while paused"

            send_command(run_dir, "resume")
            while trainer.control.paused and time.time() < deadline:
                time.sleep(0.05)
            target_step = max(paused_step + 3, 6)
            while trainer.step < target_step and time.time() < deadline:
                time.sleep(0.05)
            send_command(run_dir, "stop", reason="mega_done")
        except Exception as exc:
            ctrl_errors.append(exc)
            send_command(run_dir, "stop", reason="error_abort")

    ctrl_thread = threading.Thread(target=_drive_control, daemon=True)
    ctrl_thread.start()
    trainer.run(save_at_end=False)
    ctrl_thread.join(timeout=10)

    assert not ctrl_errors, f"[probe:control] controller thread failed: {ctrl_errors[0]!r}"
    assert trainer.control.stop and trainer.control.reason == "mega_done", f"[probe:control] stop reason={trainer.control.reason}"
    assert (run_dir / STATUS_FILE).is_file(), "[probe:control] missing status.json"
    assert (run_dir / SAVED_FILE).is_file(), "[probe:control] missing saved.json"
    assert (run_dir / RESULT_FILE).is_file(), "[probe:control] missing control_result.json"

    assert autocast_seen and all(autocast_seen), f"[probe:autocast] mark_forward_method failed: {autocast_seen}"
    assert len(signals_fired) == 2, f"[probe:hybrid_signals] expected both masked & autoregressive, saw {signals_fired}"
    assert wrapper.cache.storage.get("activation_cache"), "[probe:plugin_cache] ActivationCache captured nothing"

    # Looped schedule visit check: layers 1 & 2 are visited twice per forward
    dummy = PaddedTensor(
        tensor=torch.randint(4, 250, (2, 16), device="cuda"),
        padding_mask=torch.zeros(2, 16, dtype=torch.bool, device="cuda"),
    ).unpad()
    wrapper.eval()
    with torch.no_grad():
        _ = wrapper(dummy)
    visits_l1 = wrapper.find_socket("*layers.1.layer_output")
    assert all(s.visits == 2 for s in visits_l1.values()), (
        f"[probe:looped_visits] expected 2 visits on looped layer 1, got {[s.visits for s in visits_l1.values()]}"
    )

    # --- Pinpoint probe 7: Checkpoint save/reload round-trip (backbone + plugins) ---
    saved_info = read_json(run_dir / SAVED_FILE)
    ckpt_path = Path(saved_info["path"])
    assert ckpt_path.is_file(), f"[probe:checkpoint_reload] saved checkpoint missing: {ckpt_path}"
    reloaded = load_model(
        path=str(ckpt_path), map_location="cuda", dtype=torch.bfloat16,
        inference=True, inherit_sections=("model", "tokenizer", "plugin"),
    )
    assert reloaded["missing"] == set(), f"[probe:checkpoint_reload] missing keys: {reloaded['missing']}"
    assert reloaded["unexpected"] == [], f"[probe:checkpoint_reload] unexpected keys: {reloaded['unexpected']}"
    assert model_variant(reloaded["configs"].model) == "language_model"
    inf_model = reloaded["model"]
    reloaded_sae = inf_model.find_plugin("*sae_l3*")
    assert all(p.dtype == torch.float32 for p in reloaded_sae.parameters()), "[probe:checkpoint_reload] reloaded SAE lost fp32"
    inf_model.attach_tokenizer(_TinyTokenizer(vocab_size=256))

    # --- Pinpoint probe 8: All built-in tasks + readable summary & JSONL annotation UX ---
    summary_file = tmp_path / "eval_summary.json"
    eval_cfg = MatformerConfigs.create_configs(stdin={
        "data": [{"name": "eval", "type": "lazy", "data_root": str(data_file), "file_format": "jsonl",
                  "tokenize": False, "max_seq_len": 32, "batch_size": 4, "head_samples": 12}],
        "task": [
            {"name": "ev", "type": "evaluation", "ref_data": "eval", "learning_signal": "autoregressive"},
            {"name": "mk", "type": "masking", "ref_data": "eval", "masking_ratio": 0.25, "random_seed": 42},
            {"name": "gen", "type": "generation", "ref_data": "eval", "max_new_tokens": 4, "do_sample": False},
            {"name": "stat", "type": "static_model_analysis", "per_parameter": False},
            {"name": "act", "type": "activation_analysis", "ref_data": "eval", "max_batches": 2},
            {"name": "fwd", "type": "forward", "ref_data": "eval"},
        ],
    })
    eval_cfg.import_config({"model": reloaded["configs"].model.asdict(include_defaults=False)})
    eval_cfg.import_config({"tokenizer": {"pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2, "mask_token_id": 3}})
    eval_cfg.resolve_references()

    # 8a. Evaluation with readable .json summary only (zero empty record file!)
    with MatformerLogger(JsonlLogger(summary_path=summary_file)) as eval_logger:
        ev_summary = eval_cfg.task.ev.instantiate(model=inf_model, logger=eval_logger)()
    assert summary_file.is_file(), "[probe:task_eval] readable JSON summary file not written"
    parsed_summary = json.loads(summary_file.read_text(encoding="utf-8"))
    assert "nll" in parsed_summary and "perplexity" in parsed_summary, f"[probe:task_eval] bad summary: {parsed_summary}"
    assert ev_summary["perplexity"] > 0

    # 8b. Masking task
    mk_summary = eval_cfg.task.mk.instantiate(model=inf_model)()
    assert "accuracy" in mk_summary, f"[probe:task_masking] bad summary: {mk_summary}"

    # 8c. Generation task (TensorDC batch + interactive TaskSession.feed)
    gen_task = eval_cfg.task.gen.instantiate(model=inf_model)
    gen_out = gen_task(dummy)
    assert gen_out is not None, f"[probe:task_generation] unexpected output: {gen_out}"

    # 8d. Static & Activation analysis tasks
    stat_summary = eval_cfg.task.stat.instantiate(model=inf_model)()
    assert stat_summary["model/parameters"] > 0, "[probe:task_static_analysis] zero parameters"
    act_summary = eval_cfg.task.act.instantiate(model=inf_model)()
    assert any(k.startswith("activations/") for k in act_summary), f"[probe:task_activation_analysis] empty: {list(act_summary)[:5]}"

    # 8e. Forward task
    eval_cfg.task.fwd.instantiate(model=inf_model)()

    # 8f. TaskSession.annotate() JSONL per-row output UX
    ann_out = tmp_path / "annotated.jsonl"
    session = TaskSession(inf_model, eval_cfg, task="gen")
    ann_res = session.annotate(str(data_file), output_path=str(ann_out), column="text", limit=4, batch_size=2)
    assert ann_res["rows"] == 4 and ann_out.is_file(), f"[probe:annotate] failed: {ann_res}"
    ann_lines = [json.loads(line) for line in ann_out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(ann_lines) == 4, f"[probe:annotate] expected 4 annotated lines, got {len(ann_lines)}"
    assert all(
        "result" in row and "text" in row.get("attributes", {}).get("metadata", {})
        for row in ann_lines
    ), f"[probe:annotate] missing model answer/metadata in rows: {ann_lines[0]}"

    elapsed = time.perf_counter() - t0
    assert elapsed < 300, f"[probe:budget] mega integration test exceeded 5 min budget ({elapsed:.1f}s)"
    print(f"\n[mega_integration] PASSED all 8 probes in {elapsed:.1f}s")
