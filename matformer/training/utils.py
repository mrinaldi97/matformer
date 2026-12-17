import torch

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
    if "64" in text:
        return torch.float64
    return torch.float32
