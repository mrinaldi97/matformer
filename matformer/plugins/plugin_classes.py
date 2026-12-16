from dataclasses import dataclass
from typing import Optional, Union
from matformer.plugins.attachment_base import AttachmentConfig, AttachmentModule, json_safe_value


class Plugin(AttachmentModule):
    def __init__(self, config, model_config, cache):
        super().__init__(config=config, model_config=model_config, cache=cache)
        self.socket = None  # Assigned by PluginManager at mount time

    @property
    def address(self):
        return self.socket.address if self.socket is not None else getattr(self, "_last_socket_address", None)

    @property
    def visit(self):
        return self.socket.visits if self.socket is not None else 0

    @property
    def layer_idx(self):
        return getattr(self.socket.owner, "layer_idx", None) if self.socket is not None else None

    @property
    def index(self):
        if self.socket is None:
            return getattr(self, "_last_index", None)
        for i, plug in enumerate(self.socket.components):
            if plug is self:
                return i

    def save(self, path):
        import torch
        torch.save(
            {
                "plugin_kind": self.config._matformer_variant or getattr(type(self), "name", None),
                "name": self.name,
                "address": self.address,
                "id": self.id,
                "state_dict": self.stable_state_dict(),
                "index": self.index or 0,
                "plugin_config": self.config.asdict(),
            },
            path,
        )


@dataclass
class PluginConfig(AttachmentConfig):
    only_first: bool = False  # a pattern that matches several sockets mounts one instance only
