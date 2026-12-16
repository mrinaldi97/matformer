import gc
import json
import os
import signal

import torch

from matformer.matformer_configs import MatformerConfigs, iter_sweep_variants, summarize_sweep
from matformer.training.control import arm_pdeathsig as _arm_pdeathsig
from matformer.training.spec_fields import probe_fields, probe_settings
from matformer.training.utils import detect_device
from matformer.utils import env_variables


def build_configs(config_files, overrides, options: dict) -> MatformerConfigs:
    """The configs every caller ends up with: YAMLs merged left to right, then the overrides"""
    configs = MatformerConfigs.create_configs(list(config_files or []), overrides=list(overrides or []))
    from matformer.dataclasses.training_dataclasses import TrainingConfig

    known = set(TrainingConfig.__dataclass_fields__)
    picked = {field: value for field, value in (options or {}).items()
              if field in known and value is not None}
    if picked:
        configs.load_config(stdin={"training": picked})
    return configs


def execute(spec: dict) -> None:
    if any(os.environ.get(k) not in (None, "") for k in ("LOCAL_RANK", "GLOBAL_RANK", "RANK")):
        _arm_pdeathsig(signal.SIGKILL)
    from matformer.training.matformer_trainer import MatformerTrainer

    torch.set_float32_matmul_precision(env_variables.matmul_precision)
    if spec.get("gpus") and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        os.environ["CUDA_VISIBLE_DEVICES"] = spec["gpus"] if isinstance(spec["gpus"], str) else \
            ",".join(str(one) for one in spec["gpus"])
    device = spec.get("device") or detect_device()
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("device cuda, but torch sees no GPU")
    configs = build_configs(spec.get("config"), spec.get("overrides"), spec.get("options"))
    base_group = spec.get("sweep_group") or spec.get("name") or getattr(getattr(configs, "training", None), "run_name", None)
    for _index, total, point, variant in iter_sweep_variants(configs, spec.get("sweep")):
        if total > 1 and base_group and hasattr(variant, "training") and not variant.training.sweep_group:
            variant.training.sweep_group = base_group
        trainer = MatformerTrainer(variant, device=device)
        apply = False
        probe = spec.get("probe")
        if probe is not None:
            apply = bool(probe.get("apply"))
            trainer.probe_memory(apply=apply,
                                 **{key: value for key, value in probe.items() if key != "apply"})
            if not apply:
                del trainer, variant
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
        trainer.run(save_at_end=True, save_model=spec.get("save_model", True),
                    save_plugins=spec.get("save_plugins", False))
        del trainer, variant
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _load_job_spec() -> dict:
    spec_file = os.environ.get("MATFORMER_JOB_SPEC_FILE")
    if spec_file:
        with open(spec_file, "r", encoding="utf-8") as handle:
            return json.load(handle)
    raw = os.environ.get("MATFORMER_JOB_SPEC")
    if raw is not None:
        return json.loads(raw)
    raise SystemExit("this is the queue's worker re-entry (it needs MATFORMER_JOB_SPEC_FILE "
                     "or MATFORMER_JOB_SPEC); to train, run train_model.py or 'cli.py train'.")


def main(argv=None) -> int:
    os.environ["MATFORMER_SERVER"] = "0"
    _arm_pdeathsig(signal.SIGKILL)
    execute(_load_job_spec())
    print("Training complete.  Bye.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())