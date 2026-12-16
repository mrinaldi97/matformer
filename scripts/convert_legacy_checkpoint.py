#!/usr/bin/env python3
"""Convert a legacy Lightning Matformer `.ckpt` into modern self-contained Matformer `.ckpt` format.

Usage:
    python3 scripts/convert_legacy_checkpoint.py \
        --input /path/to/FINALE_32768.ckpt \
        --output /path/to/FINALE_32768_modern.ckpt \
        --tokenizer mrinaldi/Gettone \
        --no-tie-weights
"""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path

import torch


def convert_checkpoint(
    input_path: str | Path,
    output_path: str | Path,
    *,
    tokenizer: str | None = None,
    tie_word_embeddings: bool | None = None,
    verify: bool = True,
) -> Path:
    input_path = Path(input_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    if output_path == input_path:
        raise ValueError("Refusing to overwrite input checkpoint in place; pass a different --output path.")

    prev_tie = os.environ.get("ALLOW_WEIGHT_TYING")
    prev_tok = os.environ.get("LEGACY_TOKENIZER")
    try:
        if tie_word_embeddings is False:
            os.environ["ALLOW_WEIGHT_TYING"] = "FALSE"
        elif tie_word_embeddings is True:
            os.environ["ALLOW_WEIGHT_TYING"] = "TRUE"
        if tokenizer:
            os.environ["LEGACY_TOKENIZER"] = tokenizer

        from matformer.loading.utils import make_holder
        from matformer.matformer_wrapper import load_model

        holder = make_holder(str(input_path), map_location="cpu")
        raw = holder.checkpoint or {}
        step = int(raw.get("global_step", raw.get("step", 0)) or 0)
        epoch = int(raw.get("epoch", 0) or 0)

        loaded = load_model(checkpoint_holder=holder, map_location="cpu", dtype=None, inference=True)
        model = loaded["model"]
        configs = loaded["configs"]
        print(f"[convert] Loaded legacy ckpt: missing={loaded['missing']}, unexpected={loaded['unexpected']}")

        if tie_word_embeddings is not None:
            configs.model.tie_word_embeddings = bool(tie_word_embeddings)
        if tokenizer:
            configs.tokenizer.pretrained_name = tokenizer
        if not configs.model.model_class or str(configs.model.model_class).lower() in ("bertmodel", "autoregressive_model"):
            configs.model.model_class = "language_model"

        modern = {
            "state_dict": {k: v.detach().cpu() for k, v in model.stable_state_dict().items()},
            "configs": configs.save_config(fmt="dict"),
            "step": step,
            "epoch": epoch,
        }
        del loaded, model, configs, holder, raw
        gc.collect()
    finally:
        if prev_tie is None:
            os.environ.pop("ALLOW_WEIGHT_TYING", None)
        else:
            os.environ["ALLOW_WEIGHT_TYING"] = prev_tie
        if prev_tok is None:
            os.environ.pop("LEGACY_TOKENIZER", None)
        else:
            os.environ["LEGACY_TOKENIZER"] = prev_tok

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(output_path.name + ".tmp")
    torch.save(modern, tmp_path)
    os.replace(tmp_path, output_path)
    del modern
    gc.collect()
    print(f"[convert] Wrote modern checkpoint -> {output_path}")

    if verify:
        from matformer.matformer_wrapper import load_model

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        check = load_model(path=str(output_path), map_location=dev, dtype=torch.bfloat16, inference=True)
        assert check["missing"] == set(), f"Verification missing keys: {check['missing']}"
        assert check["unexpected"] == [], f"Verification unexpected keys: {check['unexpected']}"
        print(f"[convert] Verification PASSED on {dev} (zero env vars, missing=set(), unexpected=[]).")
    return output_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", "-i", required=True, help="Legacy .ckpt path")
    p.add_argument("--output", "-o", required=True, help="Modern .ckpt destination path")
    p.add_argument("--tokenizer", default=None, help="Tokenizer pretrained_name (e.g. mrinaldi/Gettone)")
    p.add_argument("--no-tie-weights", action="store_true", help="Disable weight tying (legacy ALLOW_WEIGHT_TYING=FALSE)")
    p.add_argument("--no-verify", action="store_true", help="Skip reload verification")
    args = p.parse_args()
    convert_checkpoint(
        args.input,
        args.output,
        tokenizer=args.tokenizer,
        tie_word_embeddings=False if args.no_tie_weights else None,
        verify=not args.no_verify,
    )


if __name__ == "__main__":
    main()
