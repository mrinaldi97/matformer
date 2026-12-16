"""Static launch and probe schemas without importing torch.

Kept separate from `matformer.training.launch` so CLI parsing and server/GUI
dialogs (`train.options`, `train.probeOptions`) never pay for a torch import.
"""

RESET_CHOICES = ("lr_scheduler", "optimizer", "datamodule", "steps")
DEVICES = ("auto", "cuda", "cpu", "mps", "tpu")
CLI_TO_TRAINING_FIELD = {
    "gpu": "device_count", "nodes": "num_nodes", "reset": "what_to_reset",
    "ckpt_version": "version", "checkpoint": "checkpoint",
    "start_from_scratch": "start_from_scratch", "max_steps": "max_steps", "compile": "compile",
}

_EXTRA_FIELDS = (
    {"name": "device", "label": "Accelerator", "kind": "choice", "options": list(DEVICES),
     "default": "auto", "doc": "What the job asks torch for"},
    {"name": "gpus", "label": "Pin to GPUs", "kind": "text", "default": None,
     "doc": "CUDA_VISIBLE_DEVICES for this job only, e.g. 2,3"},
    {"name": "sweep", "label": "Sweep points", "kind": "text", "default": None,
     "doc": "Only these points of the config's sweep (numbers or name globs); empty runs them all"},
    {"name": "save_model", "label": "Save model", "kind": "bool", "default": True, "doc": ""},
    {"name": "save_plugins", "label": "Save plugins", "kind": "bool", "default": False, "doc": ""},
)

_TRAINING_FIELDS = (
    {"name": "device_count", "label": "GPUs", "kind": "int", "default": 1, "min": 0,
     "doc": "GPU count for this job"},
    {"name": "num_nodes", "label": "Nodes", "kind": "int", "default": 1, "min": 1,
     "doc": "SLURM nodes for this job"},
    {"name": "what_to_reset", "label": "Reset", "kind": "text", "default": None,
     "doc": "Comma separated: lr_scheduler, optimizer, datamodule, steps"},
    {"name": "version", "label": "Checkpoint version", "kind": "int", "default": 1, "min": 1},
    {"name": "checkpoint", "label": "Checkpoint", "kind": "path", "default": None,
     "doc": "Resume or start from this checkpoint"},
    {"name": "start_from_scratch", "label": "Start from scratch", "kind": "bool", "default": False},
    {"name": "max_steps", "label": "Max steps", "kind": "int", "default": None, "min": 0},
    {"name": "compile", "label": "torch.compile", "kind": "bool", "default": False},
)

_PROBE_FIELDS = (
    {"name": "fill", "label": "Fill", "kind": "float", "default": 0.94,
     "doc": "Fraction of the GPU's memory the probe is allowed to reach"},
    {"name": "max_rows", "label": "Max rows", "kind": "int", "default": 0,
     "doc": "Hard ceiling on rows per rank; 0 means none"},
    {"name": "steps", "label": "Steps", "kind": "int", "default": 3,
     "doc": "Consecutive steps run at the winning size: confirms it holds, and times it"},
    {"name": "apply", "label": "Apply", "kind": "bool", "default": False,
     "doc": "Train at the batch size the probe found, in the same job"},
    {"name": "keep_weights", "label": "Keep weights", "kind": "bool", "default": True,
     "doc": "Give back the weights and optimizer state the probe's steps touched"},
)
_PROBE_TYPES = {**{field["name"]: field["kind"] for field in _PROBE_FIELDS},
                "seq_len": "int", "report_path": "text"}


def spec_fields() -> list:
    return [dict(field) for field in (*_EXTRA_FIELDS, *_TRAINING_FIELDS)]


def probe_fields() -> list:
    return [dict(field) for field in _PROBE_FIELDS]


def probe_settings(tokens) -> dict:
    """Parse `--probe fill=0.9 steps=5` into typed values matching `probe_memory`."""
    settings = {}
    for token in tokens or []:
        key, _, value = str(token).partition("=")
        kind = _PROBE_TYPES.get(key)
        if kind is None:
            raise SystemExit(f"--probe accepts {sorted(_PROBE_TYPES)}, not '{key}'")
        if kind == "bool":
            settings[key] = value.strip().lower() in ("1", "true", "yes", "on")
        elif kind == "int":
            settings[key] = int(value)
        elif kind == "float":
            settings[key] = float(value)
        else:
            settings[key] = value
    return settings
