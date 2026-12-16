---
title: Sockets, plugins and the stream
sources:
  - matformer/plugins/socket_mixin.py
  - matformer/modules/stream.py
---
# Sockets, plugins and the stream

In Matformer, any neural network can be defined with having one or more "Socket" where components (including "[[components/plugins | Plugins]]") are "mounted" and integrated in the computational graph. This is particularly handy for several reasons: it permits to being very DRY when extending the implementation to support very different model families, it allows to insert extra components into the computational graph natively, as if they were hard-coded into the architecture, and allow for inspection and intervention at any stage of the computation, which is a very useful feature for Interpretability experimentation. Finally, the Socket/Plugin system allows for the easy replacement of any components, for development or experimental purposes. Hypothetically, the entire transformer backbone can have all of its components replaced to model, with no code change to the core parts, even for very experimental architectures.

While this system may seem confusing at a first glance, it is actually very simple.

Each [[components/matformer-module | MatformerModule]], for example the [[file:matformer/transformer_blocks/transformer.py:NakedTransformer | default modules of transformer models]] inherit from [[file:matformer/plugins/socket_mixin.py:SocketMixin | SocketMixin]] and, at initialization time, should call "init_sockets" with a specific stream type (default to [[registry:stream.residual_stream | residual stream]], but potentially could be AttnRes, mHC or whatever else). Any useful position in the network's computational graph should be added as a socket, for example "attention" or "normalization" or "mlp". Adding sockets is inexpensive, because if unpopulated they default to identity. For this reason, it is suggested to add sockets to any position that can be useful not only for default components to sit, but also where inspection or additional plugins could be mounted, wheter in training or during inference.

[[file:matformer/plugins/socket_mixin.py:Socket | Socket]], indeed, contain inside an ordered list of components, which can be empty, that can be reordered, inspected and where components can be easily removed, inserted or replaced. The socket system totally substitute and improves the Pytorch's hook design: for this reason, if you plan to use an hook in Matformer, first ask yourself if the same can instead be achieved via the socket/plugin system.

## The Socket object

A [[file:matformer/plugins/socket_mixin.py:Socket | Socket]] is a named, ordered chain of callables sitting at a point of the computational graph. When the forward pass reaches a socket, the current tensor enters the first component in the chain, its output feeds the next one, and so on. If a component returns `None`, the tensor passes through untouched. An empty socket behaves like the identity, so that a passive probe can inspect, log, or cache the tensor and return `None` without affecting the computation; an active component instead can return a new tensor and immediately becomes part of the graph, gradients included.

Because also structural blocks (the normalization, the sequence mixer, the MLP) are put inside sockets right alongside plugins, the socket does not distinguish between "core model" and "extension". A plugin can be inserted before or after a block (`add_first`, `add_end`, `add`) and the chain can be inspected (`inspect()`), reordered or components swapped (`reorder`, `swap`), or remove and replace them by index or name (`get`, `remove`, `replace`). [[file:matformer/plugins/socket_mixin.py:SocketMixin | SocketMixin]] offers `replace_socket`, which swaps out the structural component of a socket while leaving any runtime plugins attached to that same socket untouched, and, when `weights="transfer"`, copies matching [[components/matformer-module#parameterrenamer | stable weights]] from the old module to the new one automatically. Passing `None` (or `"nope"`) disables that structural slot altogether. This allows, for example, switching from a fast attention kernels such as FlashAttention to an interpretability-friendly einops version without having to reload the whole model.

Every socket also keeps a `visits` counter that increments each time it is called during a forward pass (and resets at the start of the next forward): in a looped model where the same block is traversed multiple times via `layer_schedule`, a component mounted inside that block can read its visit count to know whether it is seeing the first pass or a later iteration.

## The Stream object

The Stream object, configured in each sockets, describes how the signal flow between the sockets. This allows to avoid hard-coding the classical additive residual stream: the way in which sockets are merged together is registered and configurable, enabling extensions to alternative to classical additive residual streams (ex. mHC or AttnRes, not implemented yet) and give an additional entry point for interpretability studies.

```python
stream.init(x)                 # start the forward with the incoming tensor
with stream.branch() as s:     # open a child stream on the current value
    s.apply("pre_attn")
    s.apply("self_attn", **kwargs)
    s.apply("post_attn")
stream.apply("post_add_attn")  # back on the main stream after the merge
return stream.exit()
```

`branch()` acts as a context manager: on entry it creates a child stream of the same class, binds it to the same sockets, and initializes it with the current value; inside the `with` block it is possible to apply sockets belonging to the branch; on exit, the parent stream calls `self.merge(child)`.
The default stream registered in Matformer is [[registry:stream.residual_stream | ResidualStream]], whose `merge` is simply `self.x = self.x + branch.x`.

In this way, the `TransformerBlock` itself never assumes that branches are combined by plain addition. In order to experiment with a different residual topology, weighted or learned residual scaling, attention over previous residual states (AttnRes), multi-stream / hyper-connection designs (mHC), gating between branches, or recording branch trajectories across depth, instead of forking `TransformerBlock` it is possible to register a new `Stream` subclass in the [[components/registry | registry]], and set it in the model configuration.

## Putting sockets and streams together

An example of custom block with `MatformerModule` (which already inherits `SocketMixin`) can be:

```python
class MyBlock(MatformerModule):
    def __init__(self, config):
        super().__init__()
        self.init_sockets(stream_type="residual_stream")
        self.register_socket("pre_attn", registry.create("norm", "rmsnorm", normalized_shape=config.hidden_size), attr="attn_norm")
        self.register_socket("self_attn", registry.create("sequence_mixer", "attention", hidden_size=config.hidden_size), attr="self_attn")
        self.add_socket("post_attn")
        self.add_socket("post_add_attn")

    def forward(self, x, **kwargs):
        self.stream.init(x)
        with self.stream.branch() as s:
            s.apply("pre_attn")
            s.apply("self_attn", **kwargs)
            s.apply("post_attn")
        self.stream.apply("post_add_attn")
        return self.stream.exit()
```

Notice the two ways to declare a socket: `add_socket(name)` creates an empty hook point (zero cost when unused), while `register_socket(name, component, attr=...)` mounts a structural component and optionally binds it as a named attribute on the module so it participates cleanly in PyTorch's module tree and in [[components/matformer-module#parameterrenamer | ParameterRenamer]]. When a module needs to synthesize a hierarchy of sockets dynamically (as [[components/virtual-models | VirtualModel]] does to mimic a real transformer's addresses), `add_nested_socket("encoder.blocks.layers.0.post_add_mlp")` builds the intermediate `SocketNode` containers automatically.
