import torch
import torch.nn as nn

from matformer.matformer_registry import registry


def embedding_param_ids(model) -> set:
    return {
        id(p)
        for mod in model.modules()
        if isinstance(mod, nn.Embedding)
        for p in mod.parameters(recurse=False)
    }


def is_embedding_or_head(name: str, param: nn.Parameter, embed_ids: set) -> bool:
    return id(param) in embed_ids or "lm_head" in name or "embed_tokens" in name


def build_param_groups(model, config) -> list:
    embed_ids = embedding_param_ids(model)
    no_decay_embed = bool(getattr(config, "no_decay_for_embedding", False))
    wd = float(getattr(config, "weight_decay", 0.0))
    decay, no_decay, seen = [], [], set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if no_decay_embed and is_embedding_or_head(name, param, embed_ids):
            no_decay.append(param)
        else:
            decay.append(param)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": wd})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def _fused_kwarg(groups: list, config) -> dict:
    if not getattr(config, "fused_optimizer", False):
        return {}
    params = [p for g in groups for p in g["params"]]
    can_fuse = bool(params) and torch.cuda.is_available() and all(p.is_cuda and p.is_floating_point() for p in params)
    return {"fused": True} if can_fuse else {}


@registry.register("optimizer", "adamw", "default")
class MatformerAdamW(torch.optim.AdamW):
    def __init__(self, model, config):
        groups = build_param_groups(model, config)
        super().__init__(
            groups,
            lr=config.lr,
            betas=tuple(getattr(config, "betas", (0.9, 0.999))),
            eps=getattr(config, "eps", 1e-8),
            weight_decay=getattr(config, "weight_decay", 0.01),
            **_fused_kwarg(groups, config),
        )


@registry.register("optimizer", "adam", "default")
class MatformerAdam(torch.optim.Adam):
    def __init__(self, model, config):
        groups = build_param_groups(model, config)
        super().__init__(
            groups,
            lr=config.lr,
            betas=tuple(getattr(config, "betas", (0.9, 0.999))),
            eps=getattr(config, "eps", 1e-8),
            weight_decay=getattr(config, "weight_decay", 0.0),
            **_fused_kwarg(groups, config),
        )


@registry.register("optimizer", "sgd", "default")
class MatformerSGD(torch.optim.SGD):
    def __init__(self, model, config):
        groups = build_param_groups(model, config)
        super().__init__(
            groups,
            lr=config.lr,
            momentum=getattr(config, "momentum", 0.0),
            weight_decay=getattr(config, "weight_decay", 0.0),
            **_fused_kwarg(groups, config),
        )


@registry.register("optimizer", "rmsprop", "default")
class MatformerRMSprop(torch.optim.RMSprop):
    def __init__(self, model, config):
        super().__init__(
            build_param_groups(model, config),
            lr=config.lr,
            eps=getattr(config, "eps", 1e-8),
            momentum=getattr(config, "momentum", 0.0),
            weight_decay=getattr(config, "weight_decay", 0.0),
        )
