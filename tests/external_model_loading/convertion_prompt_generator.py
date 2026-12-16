#!/usr/bin/env python3
"""Build a ready-to-send conversion prompt for a HuggingFace model adapter."""
import argparse
import json
import re
from pathlib import Path

import requests
from huggingface_hub import get_safetensors_metadata, hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[2]
ADAPTERS_DIR = REPO_ROOT / "matformer" / "loading" / "adapters" / "huggingface"
PROMPT_TEMPLATE_PATH = ADAPTERS_DIR / "create_adapters" / "convertion_generation_prompt.txt"
GH_RAW = "https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/{t}/modeling_{t}.py"


def collapse(names):
    return sorted({".".join(re.sub(r"\d+", "N", p) for p in n.split(".")) for n in names})


def build_prompt(model_id: str):
    config = json.loads(Path(hf_hub_download(model_id, "config.json")).read_text())
    model_type = config.get("model_type", "unknown")

    out_yaml = ADAPTERS_DIR / f"{model_type}.yaml"
    if out_yaml.exists():
        print(f"[skip] {model_id} -> {out_yaml} already exists")
        return

    weight_names = list(get_safetensors_metadata(model_id).weight_map.keys())
    collapsed = collapse(weight_names)

    modeling_src = ""
    resp = requests.get(GH_RAW.format(t=model_type), timeout=15)
    if resp.ok:
        modeling_src = resp.text
    else:
        print(f"[warn] no modeling file for '{model_type}' (HTTP {resp.status_code})")

    parts = [
        PROMPT_TEMPLATE_PATH.read_text(),
        f"\n\n=== HF CONFIG.JSON ({model_id}) ===\n{json.dumps(config, indent=2)}",
        "\n\n=== COLLAPSED WEIGHT NAME LIST ===\n" + "\n".join(collapsed),
    ]
    if modeling_src:
        parts.append(f"\n\n=== HF MODELING FILE (modeling_{model_type}.py) ===\n{modeling_src}")

    out_file = Path(f"{model_type}_prompt.txt")
    out_file.write_text("".join(parts))
    print(f"[ok] {model_id} -> {out_file}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_id", nargs="?", help="e.g. Qwen/Qwen3-1.7B")
    ap.add_argument("--file-list", help="text file, one HF repo id per line")
    args = ap.parse_args()

    if args.file_list:
        ids = [l.strip() for l in Path(args.file_list).read_text().splitlines() if l.strip() and not l.startswith("#")]
    elif args.model_id:
        ids = [args.model_id]
    else:
        ap.error("provide a model_id or --file-list")

    for mid in ids:
        try:
            build_prompt(mid)
        except Exception as e:
            print(f"[error] {mid}: {e}")


if __name__ == "__main__":
    main()
