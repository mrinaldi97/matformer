import random, uuid
import numpy as np
import torch

from matformer.dataclasses.tensors_dataclasses import PaddedTensor, UnpaddedTensor
from matformer.utils.gpu import accelerator


def detect_device():
    return accelerator.detect_device()


def precision_dtype(precision):
    text = str(precision or "").lower()
    if text.endswith("-true"):
        if "bf16" in text or "bfloat" in text:
            return torch.bfloat16
        if "16" in text or "half" in text:
            return torch.float16
        return torch.float64 if "64" in text else torch.float32
    if "bf16" in text or "bfloat" in text:
        return torch.bfloat16
    return torch.float64 if "64" in text else torch.float32


def num_classes_targets(configs):
    targets = [m] if (m := getattr(configs, "model", None)) is not None else []
    if hasattr(configs, "plugin"):
        targets.extend(cfg for _, cfg in configs.plugin.items())
    return targets


def sync_label2id(configs, model=None, datamodule=None, label2id=None):
    l2i = dict(label2id) if label2id else None
    if not l2i and datamodule is not None and hasattr(datamodule, "get_label_maps"):
        try:
            dm_l2i, _ = datamodule.get_label_maps()
            l2i = dict(dm_l2i) if dm_l2i else None
        except Exception:
            pass
    if not l2i:
        cfg_l2i = getattr(getattr(getattr(configs, "training", None), "data", None), "label2id", None)
        l2i = dict(cfg_l2i) if cfg_l2i else None
    if not l2i:
        return
    targets = num_classes_targets(configs)
    if isinstance(plugins := getattr(model, "plugins", None), dict):
        targets.extend(getattr(p, "config", None) for p in plugins.values())
    for cfg in targets:
        if cfg is not None and hasattr(cfg, "label2id") and not getattr(cfg, "label2id", None):
            cfg.label2id = dict(l2i)


def validate_num_classes(configs, datamodule):
    if getattr(getattr(datamodule, "config", None), "task", None) == "regression":
        return
    try:
        num_labels = datamodule.get_num_labels()
    except Exception:
        return
    if not num_labels:
        return
    for cfg in num_classes_targets(configs):
        if hasattr(cfg, "num_classes") and (cfg.num_classes or 2) != num_labels:
            raise ValueError(
                f"num_classes={cfg.num_classes} mismatches dataset labels ({num_labels}); "
                f"set num_classes={num_labels} or data.label2id."
            )


def sync_optimizer_lr_from_scheduler(scheduler):
    if scheduler is None or not hasattr(scheduler, "optimizer"):
        return
    try:
        lrs = scheduler.get_last_lr()
    except Exception:
        return
    for group, lr in zip(scheduler.optimizer.param_groups, lrs):
        group["lr"] = lr


def optimizer_state_to_device(optimizer, device):
    keep_step_cpu = not any(bool(g.get("capturable") or g.get("fused")) for g in getattr(optimizer, "param_groups", ()))
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to("cpu") if (keep_step_cpu and k == "step" and v.ndim == 0) else v.to(device)


def restore_state(targets, states, label, tolerant=False, on_load=None):
    if targets is None or states is None:
        return
    try:
        for target, state in zip(targets if isinstance(targets, list) else [targets], states if isinstance(states, list) else [states]):
            target.load_state_dict(state)
            if on_load:
                on_load(target)
    except Exception as e:
        if not tolerant:
            raise
        print(f"WARNING! Impossible to resume {label}'s state: {e}")


def new_run_uid(runtime=None) -> str:
    if runtime is not None and runtime.is_distributed:
        return runtime.broadcast_object(uuid.uuid4().hex if runtime.is_global_zero else None, src=0)
    return uuid.uuid4().hex


def gather_rng_state(runtime):
    from matformer.matformer_registry import accelerator as reg_accelerator

    local = {"python": random.getstate(), "numpy": np.random.get_state(), "torch_cpu": torch.get_rng_state()}
    if (acc_state := reg_accelerator.get_rng_state(runtime.device)) is not None:
        local["torch_accelerator"] = acc_state
    return runtime.gather_object(local, dst=0)


def restore_rng_state(runtime, rng_states, *, step=0, base_seed=27, printer=print) -> None:
    if not rng_states:
        return
    from matformer.matformer_registry import accelerator as reg_accelerator

    states = rng_states if isinstance(rng_states, list) else [rng_states]
    rank = runtime.rank
    if rank < len(states) and isinstance(states[rank], dict):
        st = states[rank]
        try:
            if "python" in st:
                random.setstate(st["python"])
            if "numpy" in st:
                np.random.set_state(st["numpy"])
            if "torch_cpu" in st and torch.is_tensor(st["torch_cpu"]):
                torch.set_rng_state(st["torch_cpu"].cpu().to(torch.uint8))
            acc_state = st.get("torch_accelerator") if st.get("torch_accelerator") is not None else st.get("torch_cuda")
            if acc_state is not None:
                reg_accelerator.set_rng_state(acc_state, runtime.device)
        except Exception as e:
            printer(f"WARNING: could not restore RNG state on rank {rank}: {e}")
    else:
        # New rank added by world-size expansion: derive a distinct deterministic stream
        derived = (int(base_seed or 27) + int(step) * 1009 + rank * 7919) % (2**31 - 1)
        random.seed(derived)
        np.random.seed(derived)
        torch.manual_seed(derived)
        reg_accelerator.manual_seed(derived, runtime.device)


def make_dummy_finished_batch(device, varlen_strategy="unpadding", max_seq_len=1):
    if varlen_strategy == "unpadding":
        return UnpaddedTensor(
            tensor=torch.zeros(1, dtype=torch.long, device=device),
            indices=torch.zeros(1, dtype=torch.long, device=device),
            cu_seqlens=torch.tensor([0, 1], dtype=torch.int32, device=device),
            max_seq_len=1, original_seq_len=int(max_seq_len or 1), batch_size=1,
            following_attributes={}, attributes={"worker_has_finished": True},
        )
    return PaddedTensor(
        tensor=torch.zeros((1, 1), dtype=torch.long, device=device),
        padding_mask=torch.ones((1, 1), dtype=torch.bool, device=device),
        following_attributes={}, attributes={"worker_has_finished": True},
    )


def resolve_task_config(configs, spec: dict):
    from matformer.matformer_configs import MatformerConfigs
    from matformer.matformer_registry import registry

    fields = {**(spec.get("fields") or {}), **(spec.get("config") or {})}
    name = spec.get("name") or spec.get("task") or spec.get("type") or "analysis"
    task_type = spec.get("type")
    copy = MatformerConfigs.create_configs(stdin=configs.asdict(include_defaults=False))
    if task_type is None and name in getattr(getattr(configs, "task", None), "objects", []):
        for key, value in fields.items():
            copy.set_override(f"task.{name}.{key}={value}")
    else:
        task_type = task_type or name
        data_group = getattr(copy, "data", None)
        if (
            "ref_data" not in fields and data_group is not None and data_group.objects
            and "ref_data" in getattr(registry.get_definition("task", task_type), "__dataclass_fields__", {})
        ):
            fields["ref_data"] = "test" if "test" in data_group.objects else data_group.default
        copy.import_config({"task": [{"name": name, "type": task_type, **fields}]})
    copy.resolve_references()
    return getattr(copy.task, name)
