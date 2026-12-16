# matformer/dataclasses/weights_dataclasses.py
from dataclasses import dataclass, field
from typing import List, Optional, Union

from matformer.dataclasses.matformer_config import MatformerMultiConfig
from matformer.matformer_registry import registry


@dataclass
class WeightConfig(MatformerMultiConfig):
    """Additional-weights source (wanted/discard filter stable keys lazily at the holder)."""
    path: Optional[str] = None
    weight_mapping: dict = field(default_factory=dict)
    definition: Optional[dict] = None
    wanted: Optional[Union[List[str], str]] = None
    discard: Optional[Union[List[str], str]] = None


@registry.register_dataclass("weights", "torch", default=True)
@dataclass
class TorchWeightConfig(WeightConfig):
    pass


@registry.register_dataclass("weights", "safetensors")
@dataclass
class SafetensorWeightConfig(WeightConfig):
    pass


@registry.register_dataclass("weights", "hf")
@dataclass
class HFWeightConfig(WeightConfig):
    pass


@registry.register_dataclass("checkpoint", "matformer", default=True)
@dataclass
class CheckpointConfig(MatformerMultiConfig):
    """Multi-checkpoint selector for sweeps over saved checkpoint folders."""
    path: Optional[str] = None
    project: Optional[str] = None
    run_name: Optional[str] = None
    model_name: Optional[str] = None
    every_n_steps: int = 0
    versions: Optional[List[int]] = None
    last: int = 0
    sweep: Optional[str] = None

    def expand(self, path=None) -> list:
        from matformer.training.ckpt_manager import CheckpointDirectoryManager
        path = path if path is not None else self.path
        if not path:
            return []
        if isinstance(path, (list, tuple)):
            return [one for item in path for one in self.expand(item)]
        return CheckpointDirectoryManager.select(
            str(path),
            model_name=self.model_name,
            every_n_steps=self.every_n_steps,
            versions=self.versions,
            last=self.last,
            sweep=self.sweep,
            project=self.project,
            run_name=self.run_name,
        )
