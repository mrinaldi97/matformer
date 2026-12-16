# matformer/plugins/plugin_modules/steering.py
"""Activation steering as a plugin: add `alpha * direction` to whatever passes through a socket.

Mount it on a residual-stream socket (`*layer_output`, `*post_attn`, ...); the direction is a
vector in the model's hidden size. A negative alpha ablates the same direction, a positive one
pushes the activation towards it. The direction can be given inline or read from a JSON file, so
a UI can send a short config while a study can reuse a saved vector."""
import json
import re
from dataclasses import dataclass
from typing import Optional

import torch

from matformer.matformer_registry import registry
from matformer.plugins.plugin_classes import Plugin, PluginConfig


@registry.register_dataclass("plugin", "steering")
@dataclass
class SteeringConfig(PluginConfig):
    direction: Optional[list] = None       # the vector itself
    direction_file: Optional[str] = None   # JSON list of numbers
    vector_store: Optional[str] = None     # or a vector in store (matformer.vectors)
    vector_backend: str = "lmdb"
    vector_databank: str = "vectors"
    vector_name: Optional[str] = None
    alpha: float = 1.0                     # added as alpha * direction
    positions: str = "all"                 # all | last: steer every token or only the last one


@registry.register("plugin", "steering", "default", requires=["torch"])
@registry.register_gui_panel(
    "steering",
    title="Steering",
    slot="task_inspector",
    toml="../gui_panels/steering.toml",
    plugin_kind="steering",
    when="mounted",
    order=10,
    description="Live activation steering strength, toggle, and quick vector mount",
)
class Steering(Plugin):
    name = "steering"

    def __init__(self, config, model_config, cache):
        super().__init__(config, model_config, cache)
        self.enabled: bool = True
        self.alpha = float(getattr(config, "alpha", 1.0))
        self.positions = getattr(config, "positions", "all") or "all"
        raw = self.parse_direction(getattr(config, "direction", None))
        path = getattr(config, "direction_file", None)
        if isinstance(path, str):
            path = path.strip() or None
        if raw is None and path:
            if str(path).lower().endswith((".pt", ".pth")):
                loaded = torch.load(path, map_location="cpu", weights_only=True)
                if isinstance(loaded, dict):
                    loaded = loaded.get("direction", loaded.get("vector", next(iter(loaded.values()))))
                raw = loaded.detach().float().reshape(-1).tolist() if isinstance(loaded, torch.Tensor) else list(loaded)
            else:
                with open(path, encoding="utf-8") as handle:
                    loaded = json.load(handle)
                if isinstance(loaded, dict):
                    loaded = loaded.get("direction", loaded.get("vector"))
                raw = loaded
        vector_name = getattr(config, "vector_name", None)
        if raw is None and vector_name:
            from matformer import vectors
            store = vectors.store({"filename": getattr(config, "vector_store", None),
                                   "backend": getattr(config, "vector_backend", "lmdb"),
                                   "databank": getattr(config, "vector_databank", "vectors"),
                                   "readonly": True})
            record = vectors.find(store, vector_name)
            if record is None:
                raise ValueError(f"steering vector '{vector_name}' is not in the store")
            raw = vectors.vector_of(store, record).tolist()
        self.direction = None if raw is None else torch.tensor(raw, dtype=torch.float32).reshape(-1)
        hidden = getattr(model_config, "hidden_size", None)
        if self.direction is not None and hidden is not None and self.direction.numel() != int(hidden):
            raise ValueError(
                f"steering direction dimension ({self.direction.numel()}) does not match "
                f"model hidden_size ({hidden})"
            )

    @staticmethod
    def parse_direction(raw):
        if raw is None:
            return None
        if isinstance(raw, str):
            text = raw.strip()
            if not text:
                return None
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = [float(tok) for tok in re.split(r"[\s,;]+", text.strip("[]()")) if tok]
            if isinstance(parsed, dict):
                parsed = parsed.get("direction", parsed.get("vector"))
            if not isinstance(parsed, (list, tuple)) or not parsed:
                raise ValueError("direction must be a non-empty list of floats")
            return [float(x) for x in parsed]
        if isinstance(raw, (list, tuple)):
            return [float(x) for x in raw] if raw else None
        if isinstance(raw, torch.Tensor):
            return raw.detach().float().reshape(-1).tolist()
        raise ValueError(f"unsupported direction type: {type(raw).__name__}")

    def runtime_summary(self) -> dict:
        return {
            "steering": {
                "enabled": bool(self.enabled),
                "alpha": float(self.alpha),
                "positions": str(self.positions or "all"),
                "direction_dim": int(self.direction.numel()) if self.direction is not None else None,
            }
        }

    @staticmethod
    def describe(plugin) -> dict:
        st = plugin.runtime_summary()["steering"] if hasattr(plugin, "runtime_summary") else {}
        return {
            "id": plugin.id,
            "name": getattr(plugin, "name", ""),
            "socket": getattr(getattr(plugin, "socket", None), "address", ""),
            "alpha": st.get("alpha", float(getattr(plugin, "alpha", 0.0))),
            "positions": st.get("positions", str(getattr(plugin, "positions", "all") or "all")),
            "enabled": st.get("enabled", bool(getattr(plugin, "enabled", True))),
            "dim": st.get("direction_dim"),
        }

    def set_alpha(self, alpha: float) -> float:
        self.alpha = float(alpha)
        if getattr(self, "config", None) is not None and hasattr(self.config, "alpha"):
            self.config.alpha = self.alpha
        return self.alpha

    def update(self, alpha=None, enabled=None, positions=None) -> dict:
        if enabled is None and alpha is None and positions is None:
            self.enabled = not bool(self.enabled)
        else:
            if alpha is not None and alpha != "":
                self.set_alpha(float(alpha))
            if enabled is not None and enabled != "":
                self.enabled = bool(enabled)
            if positions is not None and str(positions).strip():
                self.positions = str(positions).strip()
                if getattr(self, "config", None) is not None and hasattr(self.config, "positions"):
                    self.config.positions = self.positions
        return self.describe(self)

    def set_direction(self, direction, alpha=None):
        self.direction = None if direction is None else torch.tensor(direction, dtype=torch.float32)
        if alpha is not None:
            self.set_alpha(alpha)
        return self.direction

    @classmethod
    def mount_from_spec(
        cls,
        model,
        *,
        vector=None,
        socket=None,
        alpha=None,
        positions: str = "all",
        direction=None,
        direction_file=None,
        name=None,
    ):
        from matformer.utils.key_templates import expand_template

        parsed_dir = cls.parse_direction(direction)
        file_arg = direction_file.strip() if isinstance(direction_file, str) and direction_file.strip() else None
        if parsed_dir is not None or file_arg:
            alpha_val = 1.0 if alpha is None else float(alpha)
            config = {
                "direction": parsed_dir,
                "direction_file": file_arg,
                "alpha": alpha_val,
                "positions": positions or "all",
            }
            targets = expand_template(socket or "*layer_output", model)
            meta = {"name": name or "manual", "dim": len(parsed_dir) if parsed_dir is not None else None}
        else:
            from matformer import vectors as V

            spec = dict(vector or {})
            if not (spec.get("filename") or spec.get("path")):
                raise ValueError("steer.apply needs a vector store or a manual direction / direction_file")
            physical = V.store({**spec, "readonly": True})
            record = V.find(physical, spec.get("name"), spec.get("kind"))
            if record is None:
                raise RuntimeError(f"no vector '{spec.get('name')}' in {physical.databank}")
            alpha_val = float(alpha) if alpha is not None else float(record.get("alpha", 1.0))
            targets = expand_template(socket or record.get("address") or "*", model)
            config = {
                "vector_store": spec.get("filename") or spec.get("path"),
                "vector_backend": spec.get("backend") or "lmdb",
                "vector_databank": spec.get("databank") or "vectors",
                "vector_name": record["name"],
                "alpha": alpha_val,
                "positions": positions or "all",
            }
            meta = V.as_public(record)
            name = name or record.get("name") or "steering"
        if not targets:
            raise ValueError(f"no model socket matched '{socket}'")
        cfg = SteeringConfig(**config)
        mounted = [one for target in targets for one in model.attach(target, cfg, name=name or "steering")]
        return meta, targets, alpha_val, mounted

    def forward(self, x, *args, **kwargs):
        if not self.enabled or self.direction is None or not self.alpha:
            return None
        tensor = x if isinstance(x, torch.Tensor) else getattr(x, "tensor", None)
        if tensor is None or tensor.shape[-1] != self.direction.numel():
            return None
        direction = self.direction.to(device=tensor.device, dtype=tensor.dtype)
        delta = direction * self.alpha
        changed = tensor.clone()
        if self.positions == "last" and changed.ndim >= 2:
            changed[..., -1, :] = changed[..., -1, :] + delta
        elif self.positions == "first" and changed.ndim >= 2:
            changed[..., 0, :] = changed[..., 0, :] + delta
        else:
            changed = changed + delta
        if isinstance(x, torch.Tensor):
            return changed
        from dataclasses import replace
        return replace(x, tensor=changed)
