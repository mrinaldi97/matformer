#matformer/dataclasses/tensors_dataclasses.py

from __future__ import annotations
from dataclasses import dataclass, replace, field
from typing import ClassVar, Tuple, Optional
import torch
import torch.nn.functional as F
from einops import rearrange


@dataclass(frozen=False, kw_only=True)
class TensorDC:
    tensor: torch.Tensor
    tensor_order: Optional[str] = None  # Useful to keep track of what is represented in the tensor (ex. heads in MHA)    
    following_attributes: dict = field(default_factory=dict)      # same (B,S,...) leading dims as tensor; padded/unpadded together with it
    attributes: dict = field(default_factory=dict)  # anything else: different-shaped tensors, metadata, etc. and carried unchanged
    isUnpadded: ClassVar[bool] = False
    isPadded: ClassVar[bool] = False
    isNormal: ClassVar[bool] = True
    def has(self, key: str) -> bool:
        return key in self.following_attributes or key in self.attributes

    @property
    def shape(self) -> Tuple[int, ...]: return self.tensor.shape
    @property
    def nested(self) -> bool: return self.tensor.is_nested
    @property
    def dtype(self) -> torch.dtype: return self.tensor.dtype
    @property
    def device(self) -> torch.device: return self.tensor.device

    @property
    def num_tokens(self) -> int:
        return int(self.tensor.shape[0] * self.tensor.shape[1]) if self.tensor.dim() >= 2 else int(self.tensor.shape[0])

    def to(self, *args, **kwargs) -> "TensorDC":
        """Move tensor and tensor-valued attributes to device/dtype in place (keeping int/bool dtypes)."""
        self.tensor = self.tensor.to(*args, **kwargs)
        dev = self.tensor.device
        def _move(v):
            if not isinstance(v, torch.Tensor):
                return v
            return v.to(device=dev) if not v.is_floating_point() else v.to(*args, **kwargs)
        self.following_attributes = {k: _move(v) for k, v in self.following_attributes.items()}
        self.attributes = {k: _move(v) for k, v in self.attributes.items()}
        return self

    def meta(self, key: str, default=None) -> list:
        """Extract one metadata column across batch samples (from attributes['metadata'])."""
        rows = self.attributes.get("metadata")
        if not rows:
            return []
        return [row.get(key, default) if isinstance(row, dict) else default for row in rows]

    def meta_tensor(self, key: str, dtype: Optional[torch.dtype] = None, device=None) -> torch.Tensor:
        """Extract a numeric/bool metadata column as a 1-D tensor on `device` (default: self.device)."""
        values = self.meta(key)
        if not values or any(v is None for v in values):
            raise KeyError(f"Metadata key '{key}' missing or contains None in batch metadata")
        return torch.tensor(values, dtype=dtype, device=self.device if device is None else device)

    def __add__(self, addendum) -> "TensorDC":
        """Add a tensor (or another TensorDC's tensor) to this one; attributes are untouched. Used e.g. for residual connections."""
        if isinstance(addendum, TensorDC):
            return replace(self, tensor=self.tensor + addendum.tensor)
        elif isinstance(addendum, torch.Tensor):
            return replace(self, tensor=self.tensor + addendum)
        return NotImplemented

    def __mul__(self, factor) -> "TensorDC":
        """Elementwise product with a tensor (or another TensorDC's tensor); attributes are untouched. Used e.g. in gated MLPs."""
        if isinstance(factor, TensorDC):
            return replace(self, tensor=self.tensor * factor.tensor)
        elif isinstance(factor, torch.Tensor):
            return replace(self, tensor=self.tensor * factor)
        return NotImplemented

    def apply(self, module, *args, **kwargs) -> "TensorDC":
        """Syntactic sugar for replace(self, tensor=module(self.tensor, *args, **kwargs))."""
        return replace(self, tensor=module(self.tensor, *args, **kwargs))

    def unpad(self) -> "UnpaddedTensor":
        """Convert to an UnpaddedTensor. Implemented only on PaddedTensor."""
        raise NotImplementedError(f"Cannot unpad a tensor of type {type(self).__name__}")

    def pad(self, seq_len: Optional[int] = None) -> "PaddedTensor":
        """Convert to a PaddedTensor. Implemented only on UnpaddedTensor."""
        raise NotImplementedError(f"Cannot pad a tensor of type {type(self).__name__}")

    def detach(self) -> list:
        """Return a list of per-sample tensors with padding removed."""
        raise NotImplementedError(f"Cannot detach a tensor of type {type(self).__name__}")

    def stats(self, include_padding: bool = False, **kwargs) -> dict:
        """Statistics of the tensor, padding excluded by default."""
        from matformer.utils.tensor_stats import compute_tensor_stats
        tensor = self.tensor
        mask = getattr(self, "padding_mask", None)
        if not include_padding and mask is not None and tensor.dim() >= 2:
            tensor = tensor[~mask]
        return compute_tensor_stats(tensor, **kwargs)

    def with_attr(self, key: str, value) -> "TensorDC":
        """Return a copy with one attributes entry replaced."""
        return replace(self, attributes={**self.attributes, key: value})
    def detach_attributes(self) -> list:
        raise NotImplementedError
@dataclass(frozen=False, kw_only=True)
class NormalTensor(TensorDC):
    def pad(self) -> "NormalTensor":
        """No-op: already in unpadded/unbatched semantics."""
        return self
    def detach(self) -> list:
        """Return the wrapped tensor as a single-element list."""
        return [self.tensor]
    def reverse(self) -> "NormalTensor":
        """ flip the single sequence dim (dim=1, i.e. S in B,S,...)."""
        raise NotImplementedError
        # Fix if dimension includes batch or not
        return replace(self, tensor=self.tensor.flip(dims=[1]))
    def __len__(self):
        return len(self.tensor)
@dataclass(frozen=False, kw_only=True)
class PaddedTensor(TensorDC):
    isPadded: ClassVar[bool] = True
    isNormal: ClassVar[bool] = False
    padding_mask: torch.Tensor  # True = padding position, False = real data

    @property
    def num_tokens(self) -> int:
        return int((~self.padding_mask).sum().item())

    def to(self, *args, **kwargs) -> "PaddedTensor":
        super().to(*args, **kwargs)
        self.padding_mask = self.padding_mask.to(device=self.tensor.device)
        return self

    def pad(self) -> "PaddedTensor":
        return self

    def unpad(self) -> "UnpaddedTensor":
        """Strip padding, flattening (batch, seq) into a packed sequence indexed by cu_seqlens."""
        mask = ~self.padding_mask
        indices = torch.nonzero(mask.flatten()).flatten()
        unpadded_x = rearrange(self.tensor, 'b s ... -> (b s) ...')[indices]

        seqlens = mask.sum(dim=1, dtype=torch.int32)
        cu_seqlens = F.pad(torch.cumsum(seqlens, dim=0, dtype=torch.int32), (1, 0))
        # Keep max_seq_len a python int: a 0-d GPU tensor would force an implicit
        # GPU->CPU sync every time it is passed to flash-attn / triton kernels (per layer).
        max_seq_len = int(seqlens.max())

        def _unpad(v):
            return v.reshape(-1, *v.shape[2:])[indices]

        return UnpaddedTensor(
            tensor=unpadded_x,
            indices=indices,
            cu_seqlens=cu_seqlens,
            max_seq_len=max_seq_len,
            original_seq_len=self.padding_mask.shape[1],
            batch_size=self.padding_mask.shape[0],
            following_attributes={k: _unpad(v) for k, v in self.following_attributes.items()},
            attributes=self.attributes,
        )
    def __len__(self):
        return self.padding_mask.shape[0]
    def detach(self) -> list:
        """Return a list of raw tensors, one per batch element, with padding removed."""
        return [self.tensor[t][self.padding_mask[t] == False] for t in range(self.padding_mask.shape[0])]

    def pad_right(self) -> "PaddedTensor":
        """Left-pad so real tokens are right-aligned — required for autoregressive generation.

        Args: none. Reads real lengths from padding_mask.
        Returns: new PaddedTensor with real tokens flush-right, pads on the left.
        """
        real_lens = (~self.padding_mask).sum(dim=1)
        B, L = self.tensor.shape[0], self.tensor.shape[1]
        out = self.tensor.new_zeros(B, L)
        new_mask = torch.ones(B, L, dtype=torch.bool, device=self.tensor.device)
        for i, n in enumerate(real_lens.tolist()):
            n = int(n)
            out[i, L-n:] = self.tensor[i, :n]
            new_mask[i, L-n:] = False
        return replace(self, tensor=out, padding_mask=new_mask)
    @classmethod
    def from_rows(cls, rows: list, pad_value=0) -> "PaddedTensor":
        """Inverse of detach(): rebuild a PaddedTensor from variable-length per-sequence
        tensors, batching to the max length among them and deriving padding_mask fresh."""
        lengths = [r.shape[0] for r in rows]
        B, L = len(rows), max(lengths)
        out = rows[0].new_full((B, L, *rows[0].shape[1:]), pad_value)
        mask = torch.ones(B, L, dtype=torch.bool, device=rows[0].device)
        for i, r in enumerate(rows):
            out[i, :len(r)] = r
            mask[i, :len(r)] = False
        return cls(tensor=out, padding_mask=mask)

@dataclass(frozen=False, kw_only=True)
class UnpaddedTensor(TensorDC):
    indices: torch.Tensor
    cu_seqlens: torch.Tensor
    max_seq_len: int
    original_seq_len: int
    batch_size: int
    isUnpadded: ClassVar[bool] = True
    isNormal: ClassVar[bool] = False
    # Instance-scoped lazy caches: shared across dataclasses.replace() within one batch, freed with it.
    _cu_cache: dict = field(default_factory=dict, repr=False, compare=False)
    _layout_cache: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def num_tokens(self) -> int:
        return int(self.tensor.shape[0])

    def to(self, *args, **kwargs) -> "UnpaddedTensor":
        super().to(*args, **kwargs)
        self.indices = self.indices.to(device=self.tensor.device)
        return self

    def unpad(self) -> "UnpaddedTensor":
        return self

    def pad(self, seq_len: Optional[int] = None, pad_token=0) -> "PaddedTensor":
        """Scatter packed tokens back into a (batch, seq_len) padded layout. `pad_token` fills the main tensor's pad slots; attributes are always zero-filled. A target narrower than original_seq_len recomputes the scatter positions from the packed lengths, so a short batch is not padded to the model window."""
        target_seq_len = seq_len if seq_len is not None else self.original_seq_len
        if target_seq_len == self.original_seq_len:
            indices = self.indices
        else:
            lengths = (self.cu_seqlens[1:] - self.cu_seqlens[:-1]).tolist()
            step = target_seq_len
            indices = torch.cat([
                torch.arange(row * step, row * step + length, dtype=torch.long,
                             device=self.indices.device)
                for row, length in enumerate(lengths)]) if lengths else self.indices
        n = self.batch_size * target_seq_len

        def _scatter(v, fill=0):
            out = v.new_full((n, *v.shape[1:]), fill)
            out[indices] = v
            return rearrange(out, '(b s) ... -> b s ...', b=self.batch_size, s=target_seq_len)

        padding_mask_flat = torch.ones(n, dtype=torch.bool, device=self.indices.device)
        padding_mask_flat[indices] = False

        return PaddedTensor(
            tensor=_scatter(self.tensor, pad_token),
            padding_mask=rearrange(padding_mask_flat, '(b s) -> b s', b=self.batch_size, s=target_seq_len),
            following_attributes={k: _scatter(v) for k, v in self.following_attributes.items()},
            attributes=self.attributes,
        )

    def cu_seqlens_device(self, device=None, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """cu_seqlens on the compute device (default: token device), cached per batch."""
        target = torch.device(self.tensor.device if device is None else device)
        target_dtype = self.cu_seqlens.dtype if dtype is None else dtype
        if self.cu_seqlens.device == target and self.cu_seqlens.dtype == target_dtype:
            return self.cu_seqlens
        key = (str(target), target_dtype)
        moved = self._cu_cache.get(key)
        if moved is None:
            moved = self.cu_seqlens.to(device=target, dtype=target_dtype)
            self._cu_cache[key] = moved
        return moved

    def _compute_layout(self):
        n = self.tensor.shape[0]
        dev = self.tensor.device
        key = (n, str(dev))
        cached = self._layout_cache.get(key)
        if cached is None:
            cu = self.cu_seqlens_device(dev)
            pos = torch.arange(n, device=dev)
            segment_ids = torch.searchsorted(cu, pos, right=True) - 1
            starts, ends = cu[:-1], cu[1:]
            reverse_index = starts[segment_ids] + (ends[segment_ids] - 1 - pos)
            cached = (segment_ids, reverse_index)
            self._layout_cache[key] = cached
        return cached

    def reverse_index(self) -> torch.Tensor:
        return self._compute_layout()[1]

    def segment_ids(self) -> torch.Tensor:
        """Which packed segment each token belongs to."""
        return self._compute_layout()[0]

    def reverse(self) -> "UnpaddedTensor":
        """Flip within each packed segment; involution with cached reversal index."""
        idx = self.reverse_index()
        return replace(self, tensor=self.tensor[idx],
                       following_attributes={k: v[idx] for k, v in self.following_attributes.items()})

    def __len__(self):
        return self.batch_size

def apply_kernel(module, x, *args, **kwargs):
    """Run a kernel on `x`, which is either a TensorDC (its padding/unpadding wrapper rides along)
    or a plain tensor. Registered kernels must accept both: nested inside another kernel - a linear
    used by an MLP, for instance - there is no TensorDC left to carry the wrapper."""
    return x.apply(module, *args, **kwargs) if isinstance(x, TensorDC) else module(x, *args, **kwargs)
