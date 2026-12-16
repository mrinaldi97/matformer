from dataclasses import dataclass
from typing import Iterable, Optional, Union
import torch
import torch.nn as nn

from matformer.dataclasses.matformer_config import MatformerMultiConfig
from matformer.matformer_module import MatformerModule
from matformer.utils.key_templates import match_key_patterns


def json_safe_value(val):
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, torch.Tensor):
        return f"Tensor(shape={list(val.shape)}, dtype={val.dtype}, device={val.device})"
    if isinstance(val, dict):
        return {str(k): json_safe_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [json_safe_value(v) for v in val]
    return str(val)


def module_device_dtype(module: Optional[nn.Module], fallback: Optional[nn.Module] = None):
    for m in (module, fallback):
        if m is None:
            continue
        p = next(m.parameters(), None)
        if p is not None:
            return p.device, p.dtype
        b = next(m.buffers(), None)
        if b is not None:
            return b.device, b.dtype
        dev = getattr(m, "_matformer_device", None) or getattr(m, "device", None)
        dt = getattr(m, "_matformer_dtype", None) or getattr(m, "dtype", None)
        if dev is not None or dt is not None:
            return dev, dt
    return None, None


def align_module_to_owner(
    module: nn.Module,
    owner: Optional[nn.Module],
    *,
    fallback: Optional[nn.Module] = None,
    init_weights: bool = False,
) -> nn.Module:
    if init_weights:
        from matformer.utils.initialization import init_transformer_weights_
        module.apply(init_transformer_weights_)
    device, dtype = module_device_dtype(owner, fallback)
    if device is not None and getattr(device, "type", None) != "meta":
        module = module.to(device=device)
    has_explicit_dtype = (
        getattr(module, "compute_dtype", None) is not None
        or getattr(getattr(module, "config", None), "dtype", None) is not None
    )
    if dtype is not None and not has_explicit_dtype:
        module = module.to(dtype=dtype)
    if isinstance(module, nn.Module) and owner is not None and hasattr(owner, "training"):
        module.train(owner.training)
    return module


def resolve_unique_name(base_label: str, taken: Iterable[str]) -> str:
    taken_set = set(taken)
    candidate, n = base_label, 0
    while candidate in taken_set:
        n += 1
        candidate = f"{base_label}_{n}"
    return candidate


def summarize_module_parameters(module: nn.Module, *, include_tensors: bool = True) -> Optional[dict]:
    if not hasattr(module, "parameters"):
        return None
    params = list(module.parameters())
    if not params:
        return None
    total = sum(int(p.numel()) for p in params)
    trainable = sum(int(p.numel()) for p in params if p.requires_grad)
    info = {
        "total": total, "trainable": trainable, "frozen": total - trainable,
        "dtype": str(params[0].dtype), "device": str(params[0].device),
    }
    if include_tensors:
        sd = module.stable_state_dict() if hasattr(module, "stable_state_dict") else module.state_dict()
        info["tensors"] = {k: list(v.shape) for k, v in sd.items() if hasattr(v, "shape")}
    return info


class AttachmentModule(MatformerModule):
    def __init__(self, config=None, model_config=None, cache=None):
        super().__init__()
        self.config = config
        self.model_config = model_config
        self.cache = cache
        self.id: Optional[str] = None
        self.kind: Optional[str] = None
        self.name: Optional[str] = None
        self.enabled: bool = True

    def load(self, path=None, sd=None):
        if sd is not None:
            assert path is None, "Either restore from state dict or from path!"
            return self.load_stable_state_dict(sd)
        if path is not None:
            ckpt = torch.load(path, weights_only=False)
            return self.load(sd=ckpt["state_dict"])
        raise ValueError("Provide either `path` or `sd`.")

    def config_dict(self) -> dict:
        cfg = getattr(self, "config", None)
        if cfg is None:
            return {}
        if hasattr(cfg, "asdict"):
            try:
                raw = cfg.asdict(include_defaults=True)
            except TypeError:
                raw = cfg.asdict()
        elif isinstance(cfg, dict):
            raw = dict(cfg)
        else:
            raw = dict(getattr(cfg, "__dict__", {}))
        out = json_safe_value(raw)
        if isinstance(out, dict) and "type" not in out:
            variant = getattr(cfg, "_matformer_variant", None) or getattr(self, "kind", None)
            if variant:
                out["type"] = variant
        return out

    def runtime_summary(self) -> dict:
        return {}


@dataclass
class AttachmentConfig(MatformerMultiConfig):
    targets: Optional[Union[list, str]] = None
    name: Optional[str] = None
    path: Optional[str] = None
