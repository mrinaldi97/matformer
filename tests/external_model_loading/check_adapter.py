#!/usr/bin/env python3
"""Validate a Matformer HuggingFace adapter against a real HF model (dry / gpu / both / auto)."""
import argparse
import io
import json
import sys
import traceback
from pathlib import Path

import torch


def resolve_path(path: str) -> str:
    return path if "://" in path else f"hf://{path}"


def _checkpoint_tensor_names(folder: Path) -> set:
    from safetensors import safe_open
    index = next(folder.glob("*.index.json"), None)
    files = (
        sorted({folder / f for f in json.loads(index.read_text())["weight_map"].values()})
        if index is not None else sorted(folder.glob("*.safetensors"))
    )
    names = set()
    for f in files:
        with safe_open(f, framework="pt", device="cpu") as sf:
            names |= set(sf.keys())
    return names


def dry_checks(path: str) -> dict:
    from matformer.loading.utils import make_holder
    from matformer.matformer_wrapper import load_model

    report, state = {"mode": "dry", "checks": []}, {}

    def check(name, fn):
        try:
            report["checks"].append({"name": name, "ok": True, "detail": fn() or ""})
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            report["checks"].append({"name": name, "ok": False, "detail": str(e)})

    def adapter_load():
        state["holder"] = make_holder(resolve_path(path))
        return f"model_type adapter loaded from {state['holder']._DEFS}"

    def config_conversion():
        cfgs = state["cfgs"] = state["holder"].get_configs()
        m = cfgs.model
        missing = [f for f in ("hidden_size", "num_hidden_layers", "vocab_size", "ffn_factor")
                   if getattr(m, f, None) is None]
        assert not missing, f"ModelConfig fields left unset: {missing}"
        return (f"hidden={m.hidden_size} layers={m.num_hidden_layers} vocab={m.vocab_size} "
                f"ffn_factor={m.ffn_factor:.3g} causal={m.is_causal} objective={m.training_objective}")

    def layer_resolution():
        m = state["cfgs"].model
        mixers = {}
        for i in range(m.num_hidden_layers):
            key = str(m.get_layer_config(i).sequence_mixer)
            mixers[key] = mixers.get(key, 0) + 1
        return f"all {m.num_hidden_layers} layers resolve; mixers: {mixers}"

    def meta_instantiation():
        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        try:
            result = load_model(configs=state["cfgs"], map_location="meta", inference=True)
        finally:
            torch.set_default_dtype(prev)
        state["expected_keys"] = set(result["model"].model._mappings)
        return f"model builds on meta device; {len(state['expected_keys'])} expected stable weights"

    def stable_name_coverage():
        holder = state["holder"]
        rename, rules, aliases = holder._expand_definition(holder.definition)
        present = _checkpoint_tensor_names(Path(holder.path))
        converted = {
            stable for src, stable in rename.items()
            if any(c in present for c in holder._candidate_source_keys(src, aliases))
        }
        runnable = [
            r for r in rules
            if any(any(c in present for c in holder._candidate_source_keys(s, aliases)) for s in r["sources"])
        ]
        converted |= {o for r in runnable for o in r["outputs"]}
        missing = state["expected_keys"] - converted
        unexpected = sorted(converted - state["expected_keys"])
        assert not unexpected, f"unexpected (adapter provides, model doesn't expect): {unexpected}"
        tied = getattr(state["cfgs"].model, "tie_word_embeddings", False)
        fatal = sorted(missing - ({"lm_head.weight"} if tied else set()))
        assert not fatal, f"missing (model expects, adapter doesn't provide): {fatal}"
        return f"{len(converted)} stable names match the model exactly"

    def checkpoint_coverage():
        holder = state["holder"]
        rename, rules, aliases = holder._expand_definition(holder.definition)
        consumed = set(rename) | {s for r in rules for s in r["sources"]}
        present = _checkpoint_tensor_names(Path(holder.path))
        candidates = {c for k in consumed for c in holder._candidate_source_keys(k, aliases)}
        unconsumed = sorted(k for k in present - candidates if "_extra_state" not in k)
        return f"{len(candidates & present)}/{len(present)} checkpoint tensors consumed; unconsumed: {unconsumed or 'none'}"

    for name, fn in (
        ("adapter-load", adapter_load),
        ("config-conversion", config_conversion),
        ("layer-resolution", layer_resolution),
        ("meta-instantiation", meta_instantiation),
        ("stable-name-coverage", stable_name_coverage),
        ("checkpoint-coverage", checkpoint_coverage),
    ):
        check(name, fn)
    report["ok"] = all(c["ok"] for c in report["checks"])
    return report


def _is_bare_model(local: str) -> bool:
    cfg = json.loads((Path(local) / "config.json").read_text())
    archs = cfg.get("architectures", [])
    return bool(archs) and not any("ForCausalLM" in a or "ForMaskedLM" in a for a in archs)


def _install_hf_component_hooks(hf_model, store):
    handles = []

    def _save(key, from_input=False):
        def hook(_module, inputs, output):
            t = inputs[0] if from_input else output
            if isinstance(t, tuple):
                t = t[0]
            store[key] = t.detach().float().cpu()
        return hook

    try:
        inner, layers = hf_model.model, hf_model.model.layers
    except AttributeError:
        return None
    pairs = [("token embeddings", "embed_tokens", ".embed_tokens")]
    handles.append(inner.embed_tokens.register_forward_hook(_save("embed_tokens")))
    for i, layer in enumerate(layers):
        p = f"layer_{i}"
        handles += [
            layer.input_layernorm.register_forward_hook(_save(f"{p}.attn_normed")),
            layer.self_attn.register_forward_hook(_save(f"{p}.attn_out")),
            layer.post_attention_layernorm.register_forward_hook(_save(f"{p}.post_attn", from_input=True)),
            layer.post_attention_layernorm.register_forward_hook(_save(f"{p}.mlp_in")),
            layer.mlp.down_proj.register_forward_hook(_save(f"{p}.mlp_hidden", from_input=True)),
            layer.mlp.register_forward_hook(_save(f"{p}.mlp_out")),
            layer.register_forward_hook(_save(f"{p}.block_out")),
        ]
        pairs += [
            (f"L{i} attn-norm out",       f"{p}.attn_normed", f".layers.{i}.pre_attn"),
            (f"L{i} attn out (o_proj)",   f"{p}.attn_out",    f".layers.{i}.self_attn"),
            (f"L{i} post-attn residual",  f"{p}.post_attn",   f".layers.{i}.post_add_attn"),
            (f"L{i} mlp-norm out",        f"{p}.mlp_in",      f".layers.{i}.pre_mlp"),
            (f"L{i} mlp hidden (pre-dn)", f"{p}.mlp_hidden",  f".layers.{i}.mlp.hidden_act"),
            (f"L{i} mlp out",             f"{p}.mlp_out",     f".layers.{i}.post_mlp"),
            (f"L{i} block out",           f"{p}.block_out",   f".layers.{i}.layer_output"),
        ]
    handles.append(inner.norm.register_forward_hook(_save("final_norm")))
    pairs.append(("final norm out", "final_norm", ".final_norm"))
    return handles, pairs


def _compare_component_pairs(pairs, hf_acts, mf_acts, sockets, atol):
    def _addr(suffix):
        name = suffix.lstrip(".")
        return next((a for a in sockets if a == name or a.endswith(suffix)), None)

    rows, first_diverged = [], None
    for label, hf_key, suffix in pairs:
        hf_t, addr = hf_acts.get(hf_key), _addr(suffix)
        raw_mf = mf_acts.get(addr) if addr else None
        mf_t = (raw_mf.tensor if hasattr(raw_mf, "tensor") else raw_mf)
        if mf_t is not None:
            mf_t = mf_t.detach().float().cpu()
        row = {"point": label, "hf": hf_key, "matformer": addr}
        if hf_t is None or mf_t is None:
            row["status"] = "NOT CAPTURED"
        elif hf_t.shape != mf_t.shape:
            row["status"] = f"SHAPE {tuple(hf_t.shape)} vs {tuple(mf_t.shape)}"
            first_diverged = first_diverged or label
        else:
            d = (hf_t - mf_t).abs()
            ref = max(hf_t.abs().max().item(), 1e-6)
            row.update(max_abs=d.max().item(), mean_abs=d.mean().item(), rel=d.max().item() / ref)
            ok = row["max_abs"] <= atol or row["rel"] <= 0.02
            row["status"] = "ok" if ok else "DIVERGED"
            if not ok:
                first_diverged = first_diverged or label
        rows.append(row)
    return rows, first_diverged


def gpu_checks(path: str, device: str, dtype: torch.dtype, seq_len: int, prompt: str | None,
               atol: float, components: bool = False) -> dict:
    from matformer.loading.utils import make_holder
    from matformer.matformer_wrapper import load_model
    from transformers import AutoModel, AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

    holder = make_holder(resolve_path(path))
    local = str(holder.path)
    masked = holder.get_configs().model.training_objective == "masked"
    bare = _is_bare_model(local)

    if prompt is not None:
        ids = torch.tensor(AutoTokenizer.from_pretrained(local)(prompt)["input_ids"])[:seq_len].unsqueeze(0)
    else:
        torch.manual_seed(0)
        ids = torch.randint(0, holder.get_configs().model.vocab_size, (1, seq_len))
    note = ("masked-LM objective: comparison assumes Matformer's plain (unmasked) forward "
            "matches the HF model without masking") if masked else ""

    hf_acts, hf_handles, component_pairs = {}, None, None
    if bare:
        hf_model = AutoModel.from_pretrained(local, torch_dtype=dtype).to(device).eval()
        with torch.no_grad():
            hf_out = hf_model(input_ids=ids.to(device)).last_hidden_state.float().cpu()
        note = ("bare model (embedding, no lm_head): comparing last hidden states; " + note).strip()
    else:
        hf_cls = AutoModelForMaskedLM if masked else AutoModelForCausalLM
        hf_model = hf_cls.from_pretrained(local, torch_dtype=dtype).to(device).eval()
        if components:
            got = _install_hf_component_hooks(hf_model, hf_acts)
            if got:
                hf_handles, component_pairs = got
            else:
                note = (note + " | component hooks unsupported on this architecture").strip(" |")
        with torch.no_grad():
            hf_out = hf_model(input_ids=ids.to(device)).logits.float().cpu()
    for h in (hf_handles or ()):
        h.remove()
    del hf_model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    result = load_model(path=resolve_path(path), map_location=device, dtype=dtype, inference=True)
    missing, unexpected = result["missing"], result["unexpected"]
    model = result["model"].eval()
    components_report = None
    with torch.no_grad():
        if components and component_pairs:
            with model.capture("*", move_to_cpu=True) as mf_acts:
                out = model(ids.to(device), return_type="hidden") if bare else model(ids.to(device))
            rows, first_diverged = _compare_component_pairs(
                component_pairs, hf_acts, mf_acts, model.sockets, atol
            )
            components_report = {"pairs": rows, "first_diverged": first_diverged}
        else:
            out = model(ids.to(device), return_type="hidden") if bare else model(ids.to(device))
        mf_out = (out.tensor if hasattr(out, "tensor") else out).float().cpu()

    diff = (hf_out - mf_out).abs()
    report = {
        "mode": "gpu",
        "missing_weights": sorted(missing or []),
        "unexpected_weights": sorted(unexpected or []),
        "max_abs_diff": diff.max().item(),
        "mean_abs_diff": diff.mean().item(),
        "atol": atol,
        "input": prompt if prompt is not None else f"random ids (1 x {ids.shape[1]}), seed 0",
        "note": note,
        "components": components_report,
    }
    missing_ok = not report["missing_weights"] or report["missing_weights"] == ["lm_head.weight"]
    report["ok"] = missing_ok and not report["unexpected_weights"] and report["max_abs_diff"] <= atol
    return report


def main():
    ap = argparse.ArgumentParser("check_adapter", description="Validate a Matformer HF adapter.")
    ap.add_argument("models", nargs="+", help="One or more HF hub repo ids or local HF-format folders")
    ap.add_argument("--mode", default="auto", choices=["dry", "gpu", "both", "auto"])
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--device", default=None)
    ap.add_argument("--atol", type=float, default=1e-4)
    ap.add_argument("--components", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    want_gpu = args.mode in ("gpu", "both") or (args.mode == "auto" and torch.cuda.is_available())
    if args.mode == "gpu" and not torch.cuda.is_available() and not args.device:
        print("WARNING: CUDA not available, running GPU check on CPU", file=sys.stderr)

    all_ok = True
    real_stdout = sys.stdout
    for model in args.models:
        reports = []
        if args.json:
            sys.stdout = io.StringIO()
        try:
            reports.append(dry_checks(model))
            if want_gpu:
                if not reports[0]["ok"]:
                    print("Dry checks failed, skipping GPU comparison.", file=sys.stderr)
                else:
                    reports.append(gpu_checks(model, device, dtype, args.seq_len,
                                              args.prompt, args.atol, components=args.components))
        except Exception:
            traceback.print_exc()
            sys.stdout = real_stdout
            if args.json:
                print(json.dumps({"ok": False, "model": model, "error": traceback.format_exc()}, indent=2))
            sys.exit(2)
        finally:
            sys.stdout = real_stdout

        ok = all(r["ok"] for r in reports)
        all_ok = all_ok and ok
        if args.json:
            payload = {"ok": ok, "reports": reports}
            if len(args.models) > 1:
                payload["model"] = model
            print(json.dumps(payload, indent=2))
        else:
            if len(args.models) > 1:
                print(f"\n########## {model} ##########")
            for r in reports:
                print(f"\n=== {r['mode'].upper()} ===")
                for c in r.get("checks", []):
                    print(f"[{'PASS' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")
                for k in ("missing_weights", "unexpected_weights", "max_abs_diff", "mean_abs_diff", "note"):
                    if r.get(k) is not None and r[k] != "":
                        print(f"  {k}: {r[k]}")
                comps = r.get("components")
                if comps:
                    print("  component parity (execution order):")
                    for c in comps["pairs"]:
                        nums = (f"  max_abs={c['max_abs']:.3e} mean_abs={c['mean_abs']:.3e} rel={c['rel']:.3e}"
                                if "max_abs" in c else "")
                        print(f"    [{c['status']:>28s}] {c['point']}{nums}")
                    print(f"  first divergence: {comps['first_diverged'] or 'none'}")
                print(f"-> {'PASS' if r['ok'] else 'FAIL'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
