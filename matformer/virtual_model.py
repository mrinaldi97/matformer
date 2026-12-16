# matformer/virtual_model.py
from dataclasses import dataclass
from typing import Optional
import types
import torch

from matformer.dataclasses.matformer_config import MatformerConfig
from matformer.matformer_module import MatformerModule
from matformer.matformer_registry import registry


@registry.register_dataclass("virtual_model", "default", default=True)
@dataclass
class VirtualModelConfig(MatformerConfig):
    check_input: bool = True
    input_address: str = "encoder.model_input"
    default_return: Optional[str] = None
    return_multiprobe: bool = True


class VirtualModel(MatformerModule):
    """Virtual model with sockets for plugins that replays activations from an activation store."""

    def __init__(self, config, cache, store, model_config):
        super().__init__()
        self.model_config = model_config
        self.init_sockets()
        self.config = config
        self.cache = cache
        self.store = store
        self.register_buffer("_device_probe", torch.empty(0), persistent=False)
        self.sockets_by_address = {a: self.add_nested_socket(a) for a in store.available_addresses()}

    def default_plugins(self):
        """Same plugins the live model of this config would mount (probes etc.)."""
        from matformer.matformer_wrapper import model_variant
        variant = model_variant(self.model_config)
        cls = registry.registry['model'].variants[variant].implementations['default'].get_implementation()
        if not hasattr(cls, 'default_plugins'):
            return []
        proxy = types.SimpleNamespace(config=self.model_config)
        return cls.default_plugins(proxy)

    def on_epoch_start(self):
        self.store.position = 0

    def forward(self, ids=None, batch_size=None, **kwargs):
        unpadded = ids is not None and ids.isUnpadded
        batch_size = batch_size or (ids.batch_size if unpadded else len(ids))
        ids_range = [i % len(self.store) for i in range(self.store.position, self.store.position + batch_size)]
        active = [a for a, s in self.sockets_by_address.items() if s.components]
        needed = set(active) | ({self.config.input_address} if self.config.check_input else set())
        data, amount = self.store.fetch_all(ids_range, needed)
        data = {a: (v.unpad() if unpadded else v).to(self.device) for a, v in data.items()}

        if self.config.check_input and ids is not None:
            stored = data[self.config.input_address]
            if not torch.equal(stored.tensor, ids.tensor):
                print(
                    f"WARNING: inconsistent data between forward and storage "
                    f"(counter={self.store.position}, databank={self.store.databank})"
                )

        self.cache.storage['probe_outputs'] = {}
        for address in active:
            data[address] = self.sockets_by_address[address](data[address])
        self.store.position += amount
        if self.config.return_multiprobe:
            return self.cache.storage['probe_outputs']
        return data[self.config.default_return] if self.config.default_return else data

    @torch.no_grad()
    def replay_generation(self, steps: Optional[int] = None, *, generation_id: Optional[str] = None,
                          token_ids: Optional[list] = None, batch_size: int = 1):
        """Replay stored activations step-by-step while firing GenerationMixin plugin lifecycle hooks
        (`on_generation_start`, `on_generation_step`, `on_generation_end`) on mounted plugins."""
        from matformer.transformer_blocks.mixin.text_generation import (
            GenerationState, notify_generation_plugins,
        )
        n_steps = int(steps) if steps is not None else max(0, len(self.store) - self.store.position)
        dev = self.device
        empty = torch.zeros((batch_size, 0), dtype=torch.long, device=dev)
        state = GenerationState(
            prompt_ids=empty.clone(),
            current_ids=empty.clone(),
            generated_ids=empty.clone(),
            finished=torch.zeros(batch_size, dtype=torch.bool, device=dev),
            max_new_tokens=n_steps,
            generation_id=generation_id or f"replay-{self.store.databank}",
        )
        notify_generation_plugins(self, "on_generation_start", state)
        outputs = []
        try:
            for i in range(n_steps):
                out = self.forward(batch_size=batch_size)
                outputs.append(out)
                tid = int(token_ids[i]) if token_ids is not None and i < len(token_ids) else i
                tok_t = torch.full((batch_size,), tid, dtype=torch.long, device=dev)
                state.current_ids = torch.cat([state.current_ids, tok_t.unsqueeze(1)], dim=1)
                state.generated_ids = torch.cat([state.generated_ids, tok_t.unsqueeze(1)], dim=1)
                state.last_tokens = tok_t
                state.step += 1
                notify_generation_plugins(self, "on_generation_step", state, tok_t, None)
        finally:
            state.ended = True
            notify_generation_plugins(self, "on_generation_end", state)
        return state, outputs
