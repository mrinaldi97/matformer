from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from matformer.matformer_registry import registry
from matformer.plugins.parametrization_classes import get_target_tensor
from matformer.plugins.parametrization_modules.lora import LoRAConfig, LoRAParametrization


@registry.register_dataclass("parametrization", "dora")
@dataclass
class DoRAConfig(LoRAConfig):
    detach_norm: bool = True   # detach directional norm denominator (Liu et al., 2024)
    norm_eps: float = 1e-6


@registry.register("parametrization", "dora", "default")
class DoRAParametrization(LoRAParametrization):
    """Weight-Decomposed Low-Rank Adaptation (DoRA) inheriting shared low-rank machinery from LoRA.

    Parameterizes per-output-channel magnitude via relative deviation `lora_m` (initialized to 0)
    so `W_eff = (1 + lora_m) * ||W|| * (W + dW) / ||W + dW||` stays exact identity at init even
    when base weights are loaded after mounting.
    """
    _parametrization_name = "dora"
    _params_names = {"lora_A": "A", "lora_B": "B", "lora_m": "m"}

    def __init__(self, config: DoRAConfig, target_module: nn.Module, param_name: str = "weight",
                 model_config=None, cache=None):
        super().__init__(config=config, target_module=target_module, param_name=param_name,
                         model_config=model_config, cache=cache)
        tensor = get_target_tensor(target_module, param_name)
        cat, _ = registry.identify(target_module)
        self.norm_dims = (0,) if (self.fan_in_fan_out and cat != "embedding") else tuple(range(1, tensor.ndim))
        m_shape = tuple(1 if i in self.norm_dims else s for i, s in enumerate(tensor.shape))
        self.detach_norm = bool(config.detach_norm)
        self.norm_eps = float(config.norm_eps)
        self.lora_m = nn.Parameter(torch.zeros(m_shape))
        self.init_weights()

    def init_weights(self) -> None:
        super().init_weights()
        if hasattr(self, "lora_m"):
            nn.init.zeros_(self.lora_m)

    def _apply_dora(self, X: torch.Tensor, *, apply_dropout: bool) -> torch.Tensor:
        adapted = X + super().delta(X, apply_dropout=apply_dropout)
        orig_norm = X.detach().float().norm(dim=self.norm_dims, keepdim=True)
        new_norm = adapted.float().norm(dim=self.norm_dims, keepdim=True).clamp_min(self.norm_eps)
        if self.detach_norm:
            new_norm = new_norm.detach()
        scale = ((1.0 + self.lora_m.float()) * (orig_norm / new_norm)).to(dtype=X.dtype)
        return adapted * scale

    def parametrize_forward(self, X: torch.Tensor) -> torch.Tensor:
        return self._apply_dora(X, apply_dropout=True)

    def delta(self, X: Optional[torch.Tensor] = None, *, apply_dropout: bool = False) -> torch.Tensor:
        base = X if X is not None else get_target_tensor(self.target_module, self.param_name)
        if not self.enabled:
            return torch.zeros_like(base)
        with torch.no_grad():
            return self._apply_dora(base, apply_dropout=apply_dropout) - base

    @torch.no_grad()
    def singular_values(self) -> torch.Tensor:
        d = self.delta().float()
        return torch.linalg.svdvals(d) if d.ndim == 2 else torch.tensor([float(d.norm().item())], device=d.device)

    def runtime_summary(self) -> dict:
        return {"dora": {
            "rank": self.rank, "alpha": self.lora_alpha, "scaling": self.scaling,
            "detach_norm": self.detach_norm, "enabled": self.enabled,
        }}
