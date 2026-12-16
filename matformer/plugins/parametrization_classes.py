from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Callable, Optional, Union

import torch
import torch.nn as nn

from matformer.matformer_registry import registry
from matformer.plugins.attachment_base import AttachmentConfig, AttachmentModule


def get_target_tensor(module: nn.Module, param_name: str) -> torch.Tensor:
    p_dict = getattr(module, "parametrizations", None)
    if p_dict is not None and param_name in p_dict:
        plist = p_dict[param_name]
        if getattr(plist, "is_tensor", False):
            return plist.original
        raise NotImplementedError(
            f"Multi-tensor parametrization on {type(module).__name__}.{param_name} is not supported."
        )
    tensor = getattr(module, param_name, None)
    if not isinstance(tensor, torch.Tensor):
        raise AttributeError(f"Module {type(module).__name__} has no tensor parameter '{param_name}'.")
    return tensor


def matches_target_types(module: nn.Module, target_types: tuple[tuple[str, str], ...]) -> bool:
    if not target_types:
        return True
    cat, var = registry.identify(module)
    if cat is None:
        return False
    var_str = var or ""
    return any(fnmatchcase(cat, c_pat) and fnmatchcase(var_str, v_pat) for c_pat, v_pat in target_types)


class Parametrization(AttachmentModule):
    target_types: tuple[tuple[str, str], ...] = ()
    default_param_names: tuple[str, ...] = ("weight",)
    _parametrization_name: Optional[str] = None

    def __init__(self, config, target_module: nn.Module, param_name: str = "weight",
                 model_config=None, cache=None):
        super().__init__(config=config, model_config=model_config, cache=cache)
        # Bypass nn.Module.__setattr__ to avoid a module ownership cycle with target_module.
        self.__dict__["_target_module_ref"] = target_module
        self.param_name: str = param_name
        self.target_address: Optional[str] = None

    @property
    def target_module(self) -> Optional[nn.Module]:
        return self.__dict__.get("_target_module_ref")

    @property
    def index(self) -> Optional[int]:
        mod = self.target_module
        p_dict = getattr(mod, "parametrizations", None) if mod is not None else None
        if p_dict is None or self.param_name not in p_dict:
            return None
        for i, p in enumerate(p_dict[self.param_name]):
            if p is self:
                return i
        return None

    @classmethod
    def supports_module(cls, module: nn.Module, param_name: str = "weight") -> bool:
        if not matches_target_types(module, cls.target_types):
            return False
        try:
            get_target_tensor(module, param_name)
            return True
        except (AttributeError, NotImplementedError):
            return False

    def init_weights(self) -> None:
        pass

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def parametrize_forward(self, X: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return X if not self.enabled else self.parametrize_forward(X)

    def delta(self, X: Optional[torch.Tensor] = None) -> torch.Tensor:
        base = X if X is not None else get_target_tensor(self.target_module, self.param_name)
        if not self.enabled:
            return torch.zeros_like(base)
        with torch.no_grad():
            return self.parametrize_forward(base) - base

    def to_entry_dict(self) -> dict:
        return {
            "target": self.target_address,
            "param_name": self.param_name,
            "index": self.index or 0,
            "state_dict": {k: v.detach().cpu() for k, v in self.stable_state_dict().items()},
        }

    def save(self, path) -> None:
        kind = (
            getattr(self.config, "_matformer_variant", None)
            or self.kind
            or getattr(type(self), "_parametrization_name", None)
        )
        torch.save(
            {
                "format": "matformer_parametrization",
                "version": 1,
                "parametrization_kind": kind,
                "name": self.name,
                "parametrization_config": self.config_dict(),
                "entries": [self.to_entry_dict()],
            },
            path,
        )


class FunctionParametrization(Parametrization):
    """Lightweight weight-space callable wrapper (symmetrical to FunctionHook)."""
    _parametrization_name = "weight_hook"

    def __init__(self, fn: Callable, target_module: nn.Module, param_name: str = "weight",
                 model_config=None, cache=None):
        super().__init__(config=None, target_module=target_module, param_name=param_name,
                         model_config=model_config, cache=cache)
        self.fn = fn

    def parametrize_forward(self, X: torch.Tensor) -> torch.Tensor:
        out = self.fn(X)
        return X if out is None else out


@dataclass
class ParametrizationConfig(AttachmentConfig):
    param_names: Optional[Union[list[str], str]] = None
    module_types: Optional[Union[list, str]] = None
    enabled: bool = True
