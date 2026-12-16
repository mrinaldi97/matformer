"""Interactive interpretability primitives built on Matformer sockets, plugins, and TensorDC."""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
import inspect
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from matformer.dataclasses.tensors_dataclasses import NormalTensor, TensorDC
from matformer.plugins.plugin_classes import Plugin
from matformer.utils.presentations.table import Table

_LAYER_RE = re.compile(r"\blayers\.(\d+)\b")


def _unwrap_tensor(x: Any) -> torch.Tensor:
    if isinstance(x, TensorDC):
        return x.pad().tensor
    return x


def _encode_inputs(model, inputs, add_special_tokens: bool = True) -> Tuple[TensorDC, Optional[List[str]]]:
    """Accept str, list[str], torch.Tensor, or TensorDC -> (TensorDC, token_labels or None)."""
    if isinstance(inputs, TensorDC):
        ids = inputs.pad().tensor
        toks = _decode_token_labels(model, ids[0]) if ids.ndim == 2 and ids.dtype in (torch.long, torch.int, torch.int32) else None
        return inputs, toks
    if isinstance(inputs, torch.Tensor):
        t = inputs.unsqueeze(0) if inputs.ndim == 1 else inputs
        toks = _decode_token_labels(model, t[0]) if t.dtype in (torch.long, torch.int, torch.int32) else None
        return NormalTensor(tensor=t), toks
    tok = getattr(model, "tokenizer", None)
    if tok is None:
        raise ValueError("Passing text inputs requires a tokenizer attached to the model.")
    texts = [inputs] if isinstance(inputs, str) else list(inputs)
    encoded = tok.encode(texts[0] if len(texts) == 1 else texts)
    if isinstance(encoded, dict):
        ids = encoded["input_ids"]
    elif hasattr(encoded, "tensor"):
        ids = encoded.pad().tensor
    else:
        ids = encoded
    if not isinstance(ids, torch.Tensor):
        ids = torch.as_tensor(ids, dtype=torch.long)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    return NormalTensor(tensor=ids), _decode_token_labels(model, ids[0])


def _decode_one(tok, idx: int) -> str:
    if tok is None or not hasattr(tok, "decode"):
        return str(idx)
    try:
        out = tok.decode([int(idx)])
        return out if isinstance(out, str) else str(out)
    except Exception:
        return str(idx)


def _decode_token_labels(model, token_ids: torch.Tensor) -> Optional[List[str]]:
    tok = getattr(model, "tokenizer", None)
    if tok is None:
        return None
    return [_decode_one(tok, i) for i in token_ids.detach().cpu().tolist()]


class FunctionHook(Plugin):
    """Lightweight temporary plugin executing a user Python callable on a socket."""

    name = "function_hook"

    def __init__(self, fn: Callable, model_config=None, cache=None):
        super().__init__(config=None, model_config=model_config, cache=cache)
        self.fn = fn
        sig = inspect.signature(fn)
        params = list(sig.parameters.values())
        self._takes_ctx = (
            len(params) > 1
            or any(p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) for p in params)
        )

    def forward(self, x, **kwargs):
        out = self.fn(x, socket=self.socket, visit=self.visit) if self._takes_ctx else self.fn(x)
        if out is None:
            return x
        if isinstance(x, TensorDC) and isinstance(out, torch.Tensor):
            return replace(x, tensor=out)
        return out


@contextmanager
def hook(model, sockets: Union[str, Sequence[str]], fn: Callable, at: Optional[int] = None, name: str = "_hook"):
    """Mount `fn` as a temporary Matformer plugin on every socket matching `sockets`."""
    matched = model.find_socket(sockets)
    if not matched:
        raise ValueError(f"No socket matches '{sockets}'. Available (first 15): {sorted(model.sockets)[:15]}")
    mounted = []
    try:
        for sock in matched.values():
            plug = FunctionHook(fn, model_config=model.config, cache=model.cache)
            mounted.append(model._mount(sock, plug, index=at, name=name, init_weights=False))
        yield mounted
    finally:
        for plug in mounted:
            model._unmount(plug.socket, plug.name)


@contextmanager
def hooks(model, mapping: Dict[str, Callable], at: Optional[int] = None):
    """Mount multiple `{socket_pattern: fn}` temporary plugins simultaneously."""
    mounted = []
    try:
        for pattern, fn in mapping.items():
            matched = model.find_socket(pattern)
            if not matched:
                raise ValueError(f"No socket matches '{pattern}'.")
            for sock in matched.values():
                plug = FunctionHook(fn, model_config=model.config, cache=model.cache)
                mounted.append(model._mount(sock, plug, index=at, name="_hook", init_weights=False))
        yield mounted
    finally:
        for plug in mounted:
            model._unmount(plug.socket, plug.name)


@contextmanager
def substitute(model, target, component=None, *, variant=None, preferred=None,
               constraints=None, weights: str = "transfer", **overrides):
    """Temporarily replace a structural component (or ablate with 'nope') and restore on exit."""
    from matformer.utils.key_templates import parse_layer_spec

    saved = []
    if isinstance(target, tuple) and len(target) == 2:
        layer_spec, slot = target
        blocks = model._transformer_blocks()
        for i in sorted(parse_layer_spec(layer_spec, len(blocks.layers))):
            b = blocks.layers[i]
            sock = b.sockets[slot]
            idx = sock.structural_index()
            saved.append((b, slot, sock.components[idx] if idx is not None else None))
    else:
        for sock in model.find_socket(target).values():
            idx = sock.structural_index()
            saved.append((sock.owner, sock.name, sock.components[idx] if idx is not None else None))
    if not saved:
        raise ValueError(f"No socket matches '{target}'.")

    model.replace_component(
        target, component, variant=variant, preferred=preferred,
        constraints=constraints, weights=weights, **overrides,
    )
    try:
        yield model
    finally:
        for owner, slot, prev in saved:
            owner.replace_socket(slot, prev, weights="keep")
        model._after_structure_change()


class ActivationBatch(dict):
    """Dict of `{socket_address: captured_value}` with research convenience helpers."""

    def select(self, pattern: str) -> "ActivationBatch":
        return ActivationBatch({k: v for k, v in self.items() if fnmatchcase(k, pattern)})

    def tensor(self, key: str) -> torch.Tensor:
        if key not in self:
            matches = [k for k in self if fnmatchcase(k, key)]
            if len(matches) == 1:
                key = matches[0]
            else:
                raise KeyError(f"Key '{key}' not found (matches={matches[:8]}).")
        val = self[key]
        if isinstance(val, list):
            val = val[-1]
        return _unwrap_tensor(val)

    def layer_items(self, suffix: str = "layer_output") -> List[Tuple[int, str, torch.Tensor]]:
        items = []
        for k in self:
            if k.endswith(suffix):
                m = _LAYER_RE.search(k)
                if m:
                    items.append((int(m.group(1)), k, self.tensor(k)))
        return sorted(items, key=lambda t: t[0])

    def layers(self, suffix: str = "layer_output") -> torch.Tensor:
        items = self.layer_items(suffix)
        if not items:
            raise KeyError(f"No captured sockets end with '{suffix}'. Available: {sorted(self)[:10]}")
        return torch.stack([t for _, _, t in items], dim=0)

    def summary(self) -> Table:
        rows = []
        for k in sorted(self):
            t = self.tensor(k)
            rows.append({
                "socket": k,
                "shape": str(tuple(t.shape)),
                "dtype": str(t.dtype).replace("torch.", ""),
                "norm": round(float(t.detach().float().norm().item()), 4) if t.numel() else 0.0,
            })
        return Table(["socket", "shape", "dtype", "norm"], rows)


def run_with_cache(model, inputs, sockets: Union[str, Sequence[str]] = "*",
                   move_to_cpu: bool = False, grad: bool = False, **forward_kwargs):
    """Run `model` on text, Tensor, or TensorDC and return `(output, ActivationBatch)`."""
    dc, _ = _encode_inputs(model, inputs)
    ctx = nullcontext() if grad else torch.no_grad()
    with ctx, model.capture(sockets=sockets, move_to_cpu=move_to_cpu) as raw:
        out = model(dc, **forward_kwargs)
    return out, ActivationBatch(raw)


def unembed(model, hidden: Union[torch.Tensor, TensorDC], apply_final_norm: bool = True) -> torch.Tensor:
    """Project hidden states `[..., hidden_size]` to vocabulary logits using the model's unembedding path."""
    core = getattr(model, "model", model)
    dc = hidden if isinstance(hidden, TensorDC) else NormalTensor(tensor=hidden)
    dc = dc.to(model.device)
    if apply_final_norm:
        blocks = getattr(getattr(core, "encoder", None), "blocks", None)
        if blocks is not None and "final_norm" in getattr(blocks, "sockets", {}):
            dc = blocks.sockets["final_norm"](dc)
    if "lm_head_transform" in getattr(core, "sockets", {}):
        dc = core.sockets["lm_head_transform"](dc)
    if "lm_head" not in getattr(core, "sockets", {}):
        raise ValueError("Model has no 'lm_head' socket to project hidden states to vocabulary logits.")
    logits = core.sockets["lm_head"](dc).pad().tensor
    cap = getattr(getattr(core, "config", None), "final_logit_softcap", None)
    if cap:
        logits = cap * torch.tanh(logits / cap)
    return logits


@dataclass
class LogitLensResult:
    layer_names: List[str]
    tokens: List[str]
    logits: torch.Tensor        # [L, S, V]
    probs: torch.Tensor         # [L, S, V]
    top_ids: torch.Tensor       # [L, S, K]
    top_probs: torch.Tensor     # [L, S, K]
    top_tokens: List[List[List[str]]]
    entropy: torch.Tensor       # [L, S]

    def table(self, pos: int = -1, top_k: int = 3) -> Table:
        S = len(self.tokens)
        p = pos + S if pos < 0 else pos
        rows = []
        for li, name in enumerate(self.layer_names):
            preds = ", ".join(
                f"{self.top_tokens[li][p][j]!r} ({self.top_probs[li, p, j].item():.2f})"
                for j in range(min(top_k, self.top_ids.shape[-1]))
            )
            rows.append({
                "layer": name,
                "top1": self.top_tokens[li][p][0],
                "prob": round(float(self.top_probs[li, p, 0].item()), 4),
                "entropy": round(float(self.entropy[li, p].item()), 3),
                "top_k": preds,
            })
        return Table(["layer", "top1", "prob", "entropy", "top_k"], rows)

    def plot(self, **kwargs):
        from matformer.interpretability.viz import plot_logit_lens
        return plot_logit_lens(self, **kwargs)


@torch.no_grad()
def logit_lens(model, inputs, sockets: str = "*layer_output", top_k: int = 5,
               apply_final_norm: bool = True, include_embed: bool = True, batch_idx: int = 0,
               **forward_kwargs) -> LogitLensResult:
    """Compute Logit Lens predictions across layers for a single sequence (text, Tensor, or TensorDC)."""
    dc, tokens = _encode_inputs(model, inputs)
    patterns = [sockets]
    if include_embed and any(k.endswith("embed_tokens") for k in model.sockets):
        patterns.append("*embed_tokens")
    with model.capture(sockets=patterns) as raw:
        model(dc, **forward_kwargs)
    acts = ActivationBatch(raw)

    stages: List[Tuple[str, torch.Tensor]] = []
    if include_embed:
        embed_keys = [k for k in acts if k.endswith("embed_tokens")]
        if embed_keys:
            stages.append(("embed", acts.tensor(embed_keys[0])[batch_idx]))
    for idx, _, t in acts.layer_items(sockets.lstrip("*")):
        stages.append((f"L{idx}", t[batch_idx]))
    if not stages:
        for k in sorted(acts):
            stages.append((k, acts.tensor(k)[batch_idx]))

    layer_names = [name for name, _ in stages]
    stacked = torch.stack([t for _, t in stages], dim=0)  # [L, S, D]
    logits = unembed(model, stacked, apply_final_norm=apply_final_norm).float().cpu()
    probs = F.softmax(logits, dim=-1)
    k = min(top_k, probs.shape[-1])
    top_probs, top_ids = probs.topk(k, dim=-1)
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)

    tok = getattr(model, "tokenizer", None)
    decode_id = (lambda i: _decode_one(tok, i)) if tok and hasattr(tok, "decode") else str
    top_tokens = [
        [[decode_id(i) for i in top_ids[li, pos].tolist()] for pos in range(logits.shape[1])]
        for li in range(logits.shape[0])
    ]
    if tokens is None:
        tokens = [str(i) for i in range(logits.shape[1])]
    return LogitLensResult(
        layer_names=layer_names, tokens=tokens, logits=logits, probs=probs,
        top_ids=top_ids, top_probs=top_probs, top_tokens=top_tokens, entropy=entropy,
    )


@dataclass
class AttentionResult:
    tokens: List[str]
    patterns: Dict[int, torch.Tensor]     # layer_idx -> [H, Q, K]
    scores: Dict[int, torch.Tensor]       # layer_idx -> [H, Q, K]

    def head(self, layer: int, head: int) -> torch.Tensor:
        return self.patterns[layer][head]

    def head_entropy(self) -> torch.Tensor:
        """Mean normalized attention entropy per (layer, head) -> [L, H]."""
        layers = sorted(self.patterns)
        rows = []
        for l in layers:
            p = self.patterns[l].float()
            h = -(p * p.clamp_min(1e-12).log()).sum(dim=-1).mean(dim=-1)
            rows.append(h)
        return torch.stack(rows, dim=0)

    def rollout(self, residual_weight: float = 0.5) -> torch.Tensor:
        """Abnar & Zuidema attention rollout across captured layers -> [Q, K]."""
        layers = sorted(self.patterns)
        S = self.patterns[layers[0]].shape[-1]
        eye = torch.eye(S)
        joint = eye.clone()
        for l in layers:
            avg = self.patterns[l].float().mean(dim=0)
            a = residual_weight * avg + (1.0 - residual_weight) * eye
            a = a / a.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            joint = a @ joint
        return joint

    def plot(self, layer: int = 0, head: Union[int, str] = 0, mode: str = "heatmap", **kwargs):
        from matformer.interpretability.viz import plot_attention_head
        return plot_attention_head(self.patterns, self.tokens, layer=layer, head=head, mode=mode, **kwargs)


@torch.no_grad()
def attention_patterns(model, inputs, layers="all", batch_idx: int = 0,
                       restore: bool = True, **forward_kwargs) -> AttentionResult:
    """Capture per-head attention weights `[H, Q, K]` using InterpretableMultiHeadAttention sockets."""
    from matformer.utils.key_templates import parse_layer_spec
    from matformer.transformer_blocks.sequence_mixer.interpretable_attention import InterpretableMultiHeadAttention

    dc, tokens = _encode_inputs(model, inputs)
    blocks = model._transformer_blocks()
    indices = sorted(parse_layer_spec(layers, len(blocks.layers)))
    to_swap = [
        i for i in indices
        if blocks.layers[i].sockets["self_attn"].components
        and not isinstance(blocks.layers[i].self_attn, InterpretableMultiHeadAttention)
    ]
    saved = [(i, blocks.layers[i].self_attn) for i in to_swap] if restore else []
    if to_swap:
        model.set_interpretable_layers(to_swap, enabled=True, components=("self_attn",), weights="transfer")
    try:
        with model.capture(sockets=["*attn_pattern", "*attn_scores"], move_to_cpu=True) as raw:
            model(dc, **forward_kwargs)
    finally:
        if saved:
            for i, old_attn in saved:
                blocks.layers[i].replace_socket("self_attn", old_attn, weights="keep")
                blocks.layers[i].layer_config.interpretability_friendly = False
            model._after_structure_change()

    acts = ActivationBatch(raw)
    patterns = {i: t[batch_idx].float() for i, _, t in acts.layer_items("attn_pattern") if i in indices}
    scores = {i: t[batch_idx].float() for i, _, t in acts.layer_items("attn_scores") if i in indices}
    if tokens is None:
        S = next(iter(patterns.values())).shape[-1] if patterns else 0
        tokens = [str(i) for i in range(S)]
    return AttentionResult(tokens=tokens, patterns=patterns, scores=scores)
