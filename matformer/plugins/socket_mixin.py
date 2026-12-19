import torch
import torch.nn as nn
from contextlib import contextmanager
from matformer.matformer_registry import registry
from matformer.utils.presentations.progress import natural_sort_key


def _module_device_dtype(module, fallback=None):
    from matformer.plugins.attachment_base import module_device_dtype
    return module_device_dtype(module, fallback)


def transfer_module_weights(old_module, new_module, mode="transfer", fallback_owner=None):
    """Align device/dtype of `new_module` and transfer or reinitialize weights according to `mode`.
    Modes: 'transfer' (copy matching stable/raw weights, init any missing), 'reinit', 'keep'."""
    if mode not in ("transfer", "reinit", "keep"):
        raise ValueError(f"Unknown weights mode '{mode}'. Expected 'transfer', 'reinit', or 'keep'.")
    if new_module is None:
        return {"missing": set(), "unexpected": []}
    from matformer.plugins.attachment_base import align_module_to_owner
    new_module = align_module_to_owner(
        new_module, old_module, fallback=fallback_owner,
        init_weights=(mode == "reinit" or (mode != "keep" and old_module is None)),
    )
    if mode in ("keep", "reinit") or old_module is None:
        return {"missing": set(), "unexpected": []}

    if hasattr(old_module, "stable_state_dict") and hasattr(new_module, "load_stable_state_dict"):
        sd = old_module.stable_state_dict()
        missing, unexpected = new_module.load_stable_state_dict(sd)
        return {"missing": missing, "unexpected": unexpected}
    res = new_module.load_state_dict(old_module.state_dict(), strict=False)
    return {"missing": set(res.missing_keys), "unexpected": list(res.unexpected_keys)}


class Socket:
    def __init__(self, name, owner, attr=None):
        self.name = name
        self.owner = owner
        self.address = name
        self.attr = attr
        self.components, self.visits = [], 0

    def structural_index(self):
        if not self.components:
            return None
        if self.attr and hasattr(self.owner, self.attr):
            cur = getattr(self.owner, self.attr)
            for i, c in enumerate(self.components):
                if c is cur:
                    return i
        for i, c in enumerate(self.components):
            if getattr(c, "socket", None) is not self:
                return i
        return None

    def index(self, ref):                          
        if isinstance(ref, int):
            return ref
        return next(i for i, c in enumerate(self.components) if getattr(c, "name", None) == ref)

    def add(self, component, index=None):
        self.components.insert(len(self.components) if index is None else index, component)

    def add_first(self, component): self.add(component, 0)
    def add_end(self, component):   self.add(component)

    def get(self, ref=0):                return self.components[self.index(ref)]
    def remove(self, ref=0):             return self.components.pop(self.index(ref))
    def replace(self, component, ref=0): self.components[self.index(ref)] = component

    def swap(self, a, b):
        i, j = self.index(a), self.index(b)
        self.components[i], self.components[j] = self.components[j], self.components[i]

    def reorder(self, order):
        self.components = [self.components[i] for i in order]

    def inspect(self):
        if not self.components:
            return "(identity)"
        return " -> ".join(f"[{i}] {getattr(c, 'name', type(c).__name__)}"
                           for i, c in enumerate(self.components))
    __repr__ = inspect

    def __call__(self, x, **kw):
        for component in self.components:
            out = component(x, **kw)
            if out is not None:                    
                x = out
        self.visits += 1                           
        return x



class SocketMixin:
    def init_sockets(self, stream_type="residual_stream"):
        self.sockets = {}
        self.stream = registry.create("stream", stream_type)
        self.stream.bind(self.sockets)

    def add_socket(self, name, attr=None):
        self.sockets[name] = Socket(name, owner=self, attr=attr)

    def register_socket(self, name, component, attr=None):
        """Structural component. attr is the attribute name on self, i.e. the checkpoint key.
        Passing component=None registers an empty (identity) socket while reserving `attr`."""
        if name not in self.sockets:
            self.add_socket(name, attr=attr)
        elif attr:
            self.sockets[name].attr = attr
        if component is None:
            return
        if attr:
            setattr(self, attr, component)
        self.sockets[name].add(component)

    def replace_socket(self, name, component, weights="transfer", ref=None):
        """Replace (or clear with None/'nope') the structural component of socket `name`,
        preserving any mounted runtime plugins and optionally transferring stable weights."""
        if name not in self.sockets:
            raise KeyError(f"Unknown socket '{name}' on {type(self).__name__}. Available: "
                           f"{sorted(self.sockets, key=natural_sort_key)}")
        sock = self.sockets[name]
        idx = sock.structural_index() if ref is None else sock.index(ref)
        old = sock.components[idx] if idx is not None else None
        disabled = component is None or (isinstance(component, str) and component.strip().lower() in ("", "nope", "none"))
        new_comp = None if disabled else component
        report = transfer_module_weights(old, new_comp, mode=weights, fallback_owner=self)
        if new_comp is None:
            if idx is not None:
                sock.components.pop(idx)
            if sock.attr and hasattr(self, sock.attr):
                setattr(self, sock.attr, None)
        else:
            if idx is not None:
                sock.components[idx] = new_comp
            else:
                sock.add_first(new_comp)
            if sock.attr:
                setattr(self, sock.attr, new_comp)
        if hasattr(self, "invalidate_mappings"):
            self.invalidate_mappings()
        return report

    def inspect_sockets(self):
        return "\n".join(
            f"{name:15s} {socket.inspect()}"
            for name, socket in sorted(self.sockets.items(), key=lambda kv: natural_sort_key(kv[0]))
        )

    def add_nested_socket(self, address):
        """Create a socket at a dotted address ('encoder.layers.0.model_input'),
        building empty intermediate modules as needed. Returns the Socket."""
        *path, name = address.split(".")
        owner = self
        for p in path:
            if p not in owner._modules:
                owner.add_module(p, SocketNode())
            owner = owner._modules[p]
        owner.add_socket(name)
        return owner.sockets[name]
        
class SocketNode(nn.Module, SocketMixin):
    """Empty module that only holds sockets, so named_modules() yields dotted addresses."""
    def __init__(self):
        super().__init__()
        self.sockets = {}