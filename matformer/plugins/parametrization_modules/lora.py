from dataclasses import dataclass
import math
from typing import Optional

import torch
import torch.nn as nn

from matformer.matformer_registry import registry
from matformer.plugins.parametrization_classes import Parametrization, ParametrizationConfig, get_target_tensor


@registry.register_dataclass("parametrization", "lora", default=True)
@dataclass
class LoRAConfig(ParametrizationConfig):
    rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    fan_in_fan_out: Optional[bool] = None  # None = auto-infer from registry identity


@registry.register("parametrization", "lora", "default")
class LoRAParametrization(Parametrization):
    _parametrization_name = "lora"
    _params_names = {"lora_A": "A", "lora_B": "B"}
    target_types = (("linear", "linear"), ("embedding", "*"))
    default_param_names = ("weight",)

    def __init__(self, config: LoRAConfig, target_module: nn.Module, param_name: str = "weight",
                 model_config=None, cache=None):
        super().__init__(config=config, target_module=target_module, param_name=param_name,
                         model_config=model_config, cache=cache)
        tensor = get_target_tensor(target_module, param_name)
        cat, _ = registry.identify(target_module)
        fan_in_fan_out = (cat == "embedding") if config.fan_in_fan_out is None else bool(config.fan_in_fan_out)
        if fan_in_fan_out:
            fan_in, fan_out = tensor.shape[0], tensor.shape[1]
        elif tensor.ndim == 2:
            fan_out, fan_in = tensor.shape
        else:
            fan_out, fan_in = tensor.shape[0], math.prod(tensor.shape[1:])

        self.fan_in_fan_out = fan_in_fan_out
        self.rank = int(config.rank)
        self.lora_alpha = float(config.lora_alpha)
        self.scaling = self.lora_alpha / self.rank

        a_shape = (fan_in, self.rank) if fan_in_fan_out else (self.rank, fan_in)
        b_shape = (self.rank, fan_out) if fan_in_fan_out else (fan_out, self.rank)
        self.lora_A = nn.Parameter(torch.empty(a_shape))
        self.lora_B = nn.Parameter(torch.empty(b_shape))

        self.lora_dropout = nn.Dropout(p=config.lora_dropout) if config.lora_dropout > 0 else None
        mask_shape = (fan_in, 1) if fan_in_fan_out else (1, fan_in)
        self.register_buffer("lora_dropout_mask", torch.ones(mask_shape), persistent=False)
        self.init_weights()

    def init_weights(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def delta(self, X: Optional[torch.Tensor] = None, *, apply_dropout: bool = False) -> torch.Tensor:
        if not self.enabled:
            base = X if X is not None else get_target_tensor(self.target_module, self.param_name)
            return torch.zeros_like(base)
        A = self.lora_A
        if apply_dropout and self.lora_dropout is not None:
            A = A * self.lora_dropout(self.lora_dropout_mask.to(dtype=A.dtype))
        d = (A @ self.lora_B) if self.fan_in_fan_out else (self.lora_B @ A)
        if X is not None:
            d = d.view(X.shape).to(dtype=X.dtype)
        return d * self.scaling

    def parametrize_forward(self, X: torch.Tensor) -> torch.Tensor:
        return X + self.delta(X, apply_dropout=True)

    @torch.no_grad()
    def singular_values(self) -> torch.Tensor:
        """Exact singular values of delta in O(r^2 * d) via QR of the low-rank factors."""
        if not self.enabled:
            return torch.zeros(self.rank, dtype=torch.float32, device=self.lora_A.device)
        left, right = (self.lora_A.float(), self.lora_B.float()) if self.fan_in_fan_out else (self.lora_B.float(), self.lora_A.float())
        _, r_left = torch.linalg.qr(left, mode="reduced")
        _, r_right = torch.linalg.qr(right.T, mode="reduced")
        return torch.linalg.svdvals(r_left @ r_right.T) * abs(self.scaling)

    def runtime_summary(self) -> dict:
        return {"lora": {"rank": self.rank, "alpha": self.lora_alpha, "scaling": self.scaling, "enabled": self.enabled}}
