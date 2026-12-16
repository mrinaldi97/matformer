# matformer/tasks/forward.py
from dataclasses import dataclass
from typing import ClassVar, Optional
from matformer.matformer_registry import registry
from matformer.tasks.task import MatformerTask, TaskConfig


@registry.register_dataclass("task", "forward")
@dataclass
class ForwardTaskConfig(TaskConfig):
    prompt:               Optional[str] = None
    _basic_fields: ClassVar[tuple] = ("presentation",)
    _non_live_fields: ClassVar[frozenset] = TaskConfig._non_live_fields | {"prompt"}


@registry.register("task", "forward", "default")
class ForwardTask(MatformerTask):
    """
    A pure forward. Useful if you attach plugins.
    """

    def process_batch(self, batch):
        _ = self.model(batch)
        return batch, None


@registry.register_documentation("task", "forward")
class ForwardTaskDoc:
    short_description = """Pure forward pass over a dataset with no metric aggregation, designed to drive attached plugins."""
    docstring = """
    `forward` is intentionally minimal: it runs each batch through the model and discards the output. That makes it the cleanest driver whenever the real work happens inside mounted [[components/plugins | plugins]] — most commonly collecting hidden states into an [[components/stores | ActivationStore]] for a [[components/virtual-models | VirtualModel]], or pooling activations into a [[components/stores#vector-stores | VectorStore]] via a batch postprocessor.

    ```yaml
    task:
      - name: collect
        type: forward
        ref_data: train
        save_batch: false
    ```
    """

