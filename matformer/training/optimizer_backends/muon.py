import math
import torch

from matformer.matformer_registry import registry
from matformer.training.optimizer_backends.torch_optimizers import (
    embedding_param_ids,
    is_embedding_or_head,
)


# Adapted from MoonshotAI/Moonlight (Newton-Schulz quintic orthogonalization)
def zeropower_via_newtonschulz5(G, steps):
    assert len(G.shape) == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if G.size(0) > G.size(1):
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X


class Muon(torch.optim.Optimizer):
    def __init__(
        self,
        lr=1e-3,
        wd=0.1,
        muon_params=None,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        adamw_params=None,
        adamw_betas=(0.9, 0.95),
        adamw_eps=1e-8,
        no_decay_params=None,
    ):
        defaults = dict(
            lr=lr,
            wd=wd,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
        )
        muon_params = list(muon_params) if muon_params is not None else []
        adamw_params = list(adamw_params) if adamw_params is not None else []
        no_decay_params = list(no_decay_params) if no_decay_params is not None else []
        params = muon_params + adamw_params
        super().__init__(params, defaults)

        for p in muon_params:
            assert p.ndim == 2, p.ndim
            self.state[p]["use_muon"] = True
        for p in adamw_params:
            self.state[p]["use_muon"] = False
        for p in no_decay_params:
            self.state[p]["no_decay"] = True

    def adjust_lr_for_muon(self, lr, param_shape):
        A, B = param_shape[:2]
        return lr * 0.2 * math.sqrt(max(A, B))

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        with torch.no_grad():
            for group in self.param_groups:
                lr = group["lr"]
                wd = group["wd"]
                momentum = group["momentum"]

                for p in group["params"]:
                    if not self.state[p].get("use_muon", False):
                        continue
                    g = p.grad
                    if g is None:
                        continue
                    if g.ndim > 2:
                        g = g.view(g.size(0), -1)

                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)
                    g = g.add(buf, alpha=momentum) if group["nesterov"] else buf
                    u = zeropower_via_newtonschulz5(g, steps=group["ns_steps"])

                    adjusted_lr = self.adjust_lr_for_muon(lr, p.shape)
                    if not state.get("no_decay", False):
                        p.mul_(1 - lr * wd)
                    p.add_(u, alpha=-adjusted_lr)

                beta1, beta2 = group["adamw_betas"]
                eps = group["adamw_eps"]
                for p in group["params"]:
                    if self.state[p].get("use_muon", False):
                        continue
                    g = p.grad
                    if g is None:
                        continue
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["moment1"] = torch.zeros_like(g)
                        state["moment2"] = torch.zeros_like(g)
                    state["step"] += 1
                    step = state["step"]
                    buf1, buf2 = state["moment1"], state["moment2"]
                    buf1.lerp_(g, 1 - beta1)
                    buf2.lerp_(g.square(), 1 - beta2)

                    update = buf1 / (eps + buf2.sqrt())
                    bias_correction1 = 1 - beta1 ** step
                    bias_correction2 = 1 - beta2 ** step
                    scale = bias_correction1 / (bias_correction2 ** 0.5)
                    if not state.get("no_decay", False):
                        p.mul_(1 - lr * wd)
                    p.add_(update, alpha=-lr / scale)

        return loss


@registry.register("optimizer", "muon", "default")
class MatformerMuon(Muon):
    def __init__(self, model, config):
        embed_ids = embedding_param_ids(model)
        no_decay_embed = bool(getattr(config, "no_decay_for_embedding", False))
        muon_params, adamw_params, no_decay_params, seen = [], [], [], set()

        for name, param in model.named_parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            is_embed = is_embedding_or_head(name, param, embed_ids)
            if "conv" in name or is_embed or param.ndim != 2:
                adamw_params.append(param)
            else:
                muon_params.append(param)
            if no_decay_embed and is_embed:
                no_decay_params.append(param)

        muon_count = sum(p.numel() for p in muon_params)
        adamw_count = sum(p.numel() for p in adamw_params)
        no_decay_note = (
            f" | no_decay: {len(no_decay_params)} tensors ({sum(p.numel() for p in no_decay_params):,} params)"
            if no_decay_params
            else ""
        )
        print(
            f"[optimizer:muon] Muon: {len(muon_params)} tensors ({muon_count:,} params) | "
            f"AdamW: {len(adamw_params)} tensors ({adamw_count:,} params){no_decay_note}"
        )

        super().__init__(
            lr=config.lr,
            wd=getattr(config, "weight_decay", 0.01),
            muon_params=muon_params,
            momentum=getattr(config, "muon_momentum", 0.95),
            nesterov=getattr(config, "muon_nesterov", True),
            ns_steps=getattr(config, "muon_ns_steps", 5),
            adamw_params=adamw_params,
            adamw_betas=tuple(getattr(config, "betas", (0.9, 0.95))),
            adamw_eps=getattr(config, "eps", 1e-8),
            no_decay_params=no_decay_params,
        )
