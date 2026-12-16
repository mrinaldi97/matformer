# matformer/interpretability/sae/load_pretrained.py
# sae:// holder: released SAEs as mount-ready plugin entries. The family guessing (QwenScope,
# GemmaScope, SAELens/Neuronpedia cfg.json layouts) lives here, string matching included, so
# that nothing of it leaks into the base classes.
#   sae://Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_100/layer20.sae.pt
#   sae://google/gemma-scope-2-4b-pt/jumprelu/resid_mid/layer_12_width_16k_l0_small/params.safetensors
#   sae://org/repo/some_saelens_folder        (cfg.json + sae_weights.safetensors)
#   sae:///local/folder                       (any of the above, on disk)
import json
import posixpath
import re
from pathlib import Path

import torch

from matformer.loading.checkpoint_holder import CheckpointHolder
from matformer.matformer_registry import registry

HOOKS = {"resid_post": "encoder.blocks.layers.{}.post_add_mlp",
         "resid_mid": "encoder.blocks.layers.{}.post_add_attn",
         "mlp_out": "encoder.blocks.layers.{}.post_mlp",
         "attn_out": "encoder.blocks.layers.{}.post_attn"}

KEYS = {"w_enc": "W_enc", "w_dec": "W_dec",
        "encoder.weight": "W_enc", "decoder.weight": "W_dec",
        "encoder.bias": "b_enc", "decoder.bias": "b_dec",
        "threshold": "activation_fn.threshold"}

ARCHES = {"topk": "topk_sae", "jumprelu": "jumprelu_sae",
          "batchtopk": "batchtopk_sae", "standard": "standard_sae"}

SIDECARS = ("sae_weights.safetensors", "sparsity.safetensors")


@registry.register("checkpoint_holder", "sae", "default")
class SAECheckpointHolder(CheckpointHolder):
    def __init__(self, path, map_location=None):
        super().__init__(path, map_location)
        if self.path.is_file():
            self.root, self.inner = self.path.parent, self.path.name
        elif self.path.is_dir():
            self.root, self.inner = self.path, ""
        else:
            # org/repo[/inner/path]: the first two segments are the hub repo
            self.root = None
            parts = str(path).split("/")
            self.repo = "/".join(parts[:2])
            self.inner = "/".join(parts[2:])

    def has_model_weights(self):
        return False

    def get_configs(self):
        raise ValueError("an sae:// source holds components, not a model: there are no configs here")

    # --- fetching: local as-is, hub one file at a time (never the whole repo) --------------------
    def _fetch(self, rel, required=True):
        if self.root is not None:
            p = self.root / rel
            return p if p.is_file() else None
        from huggingface_hub import hf_hub_download
        try:
            return Path(hf_hub_download(repo_id=self.repo, filename=rel))
        except Exception:
            if required:
                raise
            return None

    # --- what this path holds, as (weights, cfg.json) pairs of relative names --------------------
    def _artifacts(self):
        if self.inner:
            base = self.inner.rstrip("/")
            if base.endswith((".pt", ".safetensors")):
                cfg = posixpath.join(posixpath.dirname(base), "cfg.json")
                return [(base, cfg if self._fetch(cfg, required=False) else "")]
            if self._fetch(f"{base}/cfg.json", required=False):
                return [(f"{base}/sae_weights.safetensors", f"{base}/cfg.json")]
            return [(base, "")]
        if self.root is not None:
            names = [str(f.relative_to(self.root)) for f in sorted(self.root.rglob("*"))
                     if f.is_file() and (f.suffix in (".pt", ".safetensors")
                                         or f.name == "cfg.json")]
        else:
            from huggingface_hub import list_repo_files
            names = [n for n in list_repo_files(self.repo)
                     if n.endswith((".pt", ".safetensors", "cfg.json"))]
        cfgs = {posixpath.dirname(n) for n in names if n.endswith("cfg.json")}
        out = [(posixpath.join(d, "sae_weights.safetensors"), posixpath.join(d, "cfg.json"))
               for d in sorted(cfgs)]
        taken = {posixpath.dirname(a) for pair in out for a in pair}
        out += [(n, "") for n in names
                if posixpath.basename(n) not in SIDECARS and posixpath.dirname(n) not in taken]
        return out

    def list_plugins(self):
        # names only: no weights are read
        return [self._describe(weights, cfg) for weights, cfg in self._artifacts()]

    def get_plugins(self):
        artifacts = self._artifacts()
        if not artifacts:
            raise ValueError(f"sae://{self.path}: no SAE found here")
        if len(artifacts) > 1:
            raise ValueError(f"sae://{self.path} holds {len(artifacts)} SAEs, point at one of them: "
                             f"{[w for w, _ in artifacts][:10]}")
        return [self._read(*artifacts[0])]

    # --- turning one artifact into a plugin entry --------------------------------------------------
    def _guesses(self, text):
        # everything the names alone can tell: where it mounts, which architecture, k
        text = f"{text} {self.path}"
        layer = re.search(r"layer[_-]?(\d+)", text) or re.search(r"blocks[._](\d+)", text)
        hook = next((h for h in HOOKS if h in text), None) or \
            ("resid_mid" if "sae-mid" in str(self.path).lower() else "resid_post")
        # batchtopk first: "topk" is a substring of it
        family = re.search(r"batchtopk|jumprelu|topk|standard", text.lower())
        k = re.search(r"L0[_-]?(\d+)", str(self.path))
        return (HOOKS[hook].format(int(layer.group(1))) if layer else None), \
            ARCHES.get(family.group(0), "topk_sae") if family else "topk_sae", \
            (int(k.group(1)) if k else None)

    def _describe(self, weights, cfg):
        address, kind, _ = self._guesses(f"{weights} {cfg}")
        return {"type": kind, "address": address, "name": None, "index": None,
                "config": {}, "source": f"sae://{self.path}/{weights}"}

    def _read(self, weights, cfg_name):
        state = self._state_dict(self._fetch(weights))
        cfg = json.loads(Path(self._fetch(cfg_name)).read_text()) if cfg_name else {}
        out = {}
        for key, value in state.items():
            if key == "log_threshold":
                out["activation_fn.threshold"] = value.exp()
            elif key in KEYS:
                out[KEYS[key]] = value
            elif key in ("W_enc", "W_dec", "b_enc", "b_dec"):
                out[key] = value
        if "W_enc" not in out or "W_dec" not in out:
            raise ValueError(f"sae://{weights}: no encoder/decoder weights in this file "
                             f"(keys: {sorted(state)})")
        # ours: W_enc (d_in, d_sae), W_dec (d_sae, d_in); families ship them the other way round.
        # The transposed layout is QwenScope's, and it is also what says how its release expects to
        # be run: renormalising the decoder is part of their *training*, not of their inference
        # snippet, which selects on the raw pre-activations and divides nothing (their decoder rows
        # come out unit-norm anyway). Treating them as still-to-be-normalised would rescale the
        # pre-activations by 1 +- 1e-6, which decides only the near-ties -- and that is enough to
        # make an exact parity check disagree on a few slots.
        qwen_layout = "b_enc" in out and out["W_enc"].shape[1] != out["b_enc"].shape[0]
        if qwen_layout:
            out["W_enc"] = out["W_enc"].T.contiguous()
        if "b_dec" in out and out["W_dec"].shape[1] != out["b_dec"].shape[0]:
            out["W_dec"] = out["W_dec"].T.contiguous()
        address, kind, k = self._guesses(f"{weights} {cfg_name}")
        arch = ARCHES.get(str(cfg.get("architecture", "")).lower())   # a cfg.json outranks a guess
        meta = cfg.get("metadata") or {}
        hook_name = meta.get("hook_name") or (meta.get("model") or {}).get("hook_name") or ""
        if hook_name:
            address = self._guesses(hook_name)[0] or address
        kind = arch or kind
        if arch is None and "activation_fn.threshold" in out:          # a gated SAE, not a TopK
            kind = "jumprelu_sae"
        config = {"d_in": int(out["W_enc"].shape[0]), "d_sae": int(out["W_enc"].shape[1]),
                  "apply_b_dec_to_input": cfg.get("apply_b_dec_to_input", False)}
        if qwen_layout and "rescale_acts_by_decoder_norm" not in cfg:
            config["rescale_acts_by_decoder_norm"] = False
        if kind == "topk_sae":
            config["k"] = int(cfg.get("k") or k or 50)
        for field in ("jumprelu_init_threshold", "jumprelu_bandwidth"):
            if field in cfg:
                config[field] = cfg[field]
        return {"type": kind, "address": address, "name": None, "index": None,
                "config": config, "state_dict": out, "source": f"sae://{self.path}/{weights}"}

    @staticmethod
    def _state_dict(path):
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file
            return load_file(str(path), device="cpu")
        state = torch.load(path, map_location="cpu", weights_only=True)
        return state.get("state_dict", state)
