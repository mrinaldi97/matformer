# matformer/utils/matformer_cache.py
import math
from dataclasses import dataclass
from typing import Dict, Optional
from warnings import warn

import torch


class LayerStateCache:
    """Generic per-layer sequential state store, indexed by layer_idx."""

    def __init__(self):
        self._states = {}

    def __len__(self):
        return (max(self._states.keys()) + 1) if self._states else 0

    def __getitem__(self, layer_idx):
        return self._states[layer_idx]

    def __contains__(self, layer_idx):
        return layer_idx in self._states

    def update(self, layer_idx, **kwargs):
        self._states[layer_idx] = kwargs
        return self._states[layer_idx]

    def get(self, layer_idx, default=None):
        return self._states.get(layer_idx, default)

    def clear(self):
        self._states = {}


@dataclass
class AdditionalLoss:
    """Auxiliary loss reported by a component during forward (e.g. MoE router, SAE sparsity)."""
    name: str
    loss: torch.Tensor


def compute_yarn_inv_freq(dim, base, factor, original_max_position_embeddings,
                          beta_fast, beta_slow, attention_factor, device):
    """Returns (inv_freq, mscale). Standard YaRN NTK-by-parts interpolation."""
    def find_correction_dim(num_rot, dim, base, max_pos):
        return (dim * math.log(max_pos / (num_rot * 2 * math.pi))) / (2 * math.log(base))

    def find_correction_range(lo, hi, dim, base, max_pos):
        l = math.floor(find_correction_dim(lo, dim, base, max_pos))
        h = math.ceil(find_correction_dim(hi, dim, base, max_pos))
        return max(l, 0), min(h, dim - 1)

    def linear_ramp(mn, mx, n, device):
        if mn == mx:
            mx += 0.001
        v = (torch.arange(n, dtype=torch.float32, device=device) - mn) / (mx - mn)
        return torch.clamp(v, 0, 1)

    pos_freqs = base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim)
    inv_extrap = 1.0 / pos_freqs
    inv_interp = 1.0 / (factor * pos_freqs)

    low, high = find_correction_range(beta_fast, beta_slow, dim, base, original_max_position_embeddings)
    extrap_factor = 1 - linear_ramp(low, high, dim // 2, device)
    inv_freq = inv_interp * (1 - extrap_factor) + inv_extrap * extrap_factor

    mscale = attention_factor if attention_factor is not None else (0.1 * math.log(factor) + 1.0)
    return inv_freq, mscale


class AlibiCacheMixin:
    def _get_slopes(self, n):
        """Original ALiBi slopes function from the paper."""
        def get_slopes_power_of_2(n):
            start = 2 ** (-2 ** -(math.log2(n) - 3))
            return [start * start ** i for i in range(n)]

        if math.log2(n).is_integer():
            return get_slopes_power_of_2(n)
        closest = 2 ** math.floor(math.log2(n))
        return get_slopes_power_of_2(closest) + self._get_slopes(2 * closest)[0::2][:n - closest]

    def _build_alibi(self, L: int, S: int, num_heads: int, slopes: torch.Tensor, device=None):
        """ALiBi bias matrix (1, H, L, S), compatible with BERT-style models."""
        context_position = torch.arange(L, device=device)[:, None]
        memory_position = torch.arange(S, device=device)[None, :]
        relative_position = torch.abs(memory_position - context_position)
        slopes = slopes.to(device) * -1
        alibi = slopes[:, None, None] * relative_position[None, :, :]
        return alibi.unsqueeze(0)

    def get_alibi_slopes(self, nheads: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (nheads, device, dtype)
        if key not in self.slope_cache:
            self.slope_cache[key] = torch.tensor(self._get_slopes(nheads), device=device, dtype=dtype)
        return self.slope_cache[key]

    def get_alibi_bias(self, L: int, S: int, nheads: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (nheads, L, S, device, dtype)
        if key not in self.bias_cache:
            slopes = self.get_alibi_slopes(nheads, device, dtype)
            self.bias_cache[key] = self._build_alibi(L, S, nheads, slopes, device).to(dtype)
        return self.bias_cache[key]


class RopeCacheMixin:
    def _compute_inv_freq(self, dim, theta, device, scaling_type="default", factor=1.0,
                          original_max_position_embeddings=None, beta_fast=32, beta_slow=1,
                          attention_factor=None, low_freq_factor=1.0, high_freq_factor=4.0):
        """dim here is the rotary_dim (already reduced by partial_rotary_factor upstream)."""
        if scaling_type == "yarn":
            return compute_yarn_inv_freq(
                dim, theta, factor, original_max_position_embeddings,
                beta_fast, beta_slow, attention_factor, device,
            )
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
        if scaling_type == "linear":
            return inv_freq / factor, 1.0
        if scaling_type == "llama3":
            wavelen = 2 * torch.pi / inv_freq
            blend = torch.clamp(
                (original_max_position_embeddings / wavelen - low_freq_factor)
                / (high_freq_factor - low_freq_factor),
                0.0, 1.0,
            )
            return (1 - blend) * inv_freq / factor + blend * inv_freq, 1.0
        return inv_freq, 1.0

    def get_rotary_cos_sin(self, seq_len, dim, device, dtype, theta=10000.0,
                           partial_rotary_factor=1.0, scaling_type="default", scaling_factor=1.0,
                           original_max_position_embeddings=None, beta_fast=32, beta_slow=1,
                           attention_factor=None, low_freq_factor=1.0, high_freq_factor=4.0):
        rotary_dim = int(dim * partial_rotary_factor)
        key = (rotary_dim, theta, device, scaling_type, scaling_factor, low_freq_factor, high_freq_factor)
        if key in self.rotary_emb_cache:
            cos, sin, cached_len = self.rotary_emb_cache[key]
            if cached_len >= seq_len and cos.dtype == dtype:
                return cos[:seq_len], sin[:seq_len]

        # Grow cached length geometrically (next power of 2 >= 256) so incremental decode
        # does not recompute the full RoPE table on every single generated token.
        alloc_len = max(256, 1 << (max(seq_len, 1) - 1).bit_length())
        inv_freq, mscale = self._compute_inv_freq(
            rotary_dim, theta, device, scaling_type, scaling_factor,
            original_max_position_embeddings, beta_fast, beta_slow,
            attention_factor, low_freq_factor, high_freq_factor,
        )
        t = torch.arange(alloc_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        freqs = torch.cat([freqs, freqs], dim=-1)
        cos, sin = (freqs.cos() * mscale).to(dtype), (freqs.sin() * mscale).to(dtype)
        self.rotary_emb_cache[key] = (cos, sin, alloc_len)
        return cos[:seq_len], sin[:seq_len]


class KVCacheMixin:
    def register_kv_layer(self, layer_idx, num_kv_heads, head_dim, *metadatas):
        self.kv_layers[layer_idx] = {
            'num_kv_heads': num_kv_heads,
            'head_dim': head_dim,
            'paged': all(meta.get('needs_kv_cache', False) for meta in metadatas if meta),
            'page_multiple': max([meta.get('kv_page_multiple', 1) for meta in metadatas if meta] or [1]),
        }

    def kv_cache(self, tokens=0, dtype=None, device=None, page_size=16):
        from matformer.generation.kv_cache import PAGED_KV_CACHE_KEY, PagedKVCache
        kv = self.storage.get(PAGED_KV_CACHE_KEY)
        if kv is not None:
            if kv.capacity_tokens < tokens:
                raise RuntimeError(
                    f"KV cache holds {kv.capacity_tokens} tokens, need {tokens}: clear conversation first"
                )
            return kv
        if not self.kv_layers:
            raise RuntimeError("No layer registered a KV cache: this model cannot generate incrementally.")
        missing = sorted(idx for idx, layer in self.kv_layers.items() if not layer['paged'])
        if missing:
            raise RuntimeError(
                f"Layers {missing[:4]}{'...' if len(missing) > 4 else ''} have no cache-aware attention kernel "
                "(sdpa_kv, flash_kv or flashinfer)."
            )
        geometry = self.kv_layers[max(self.kv_layers)]
        page_size = max(page_size, max(l['page_multiple'] for l in self.kv_layers.values()))
        # Size by max layer_idx + 1 (not len) so hybrid models with sparse attention layers don't IndexError;
        # unused slots stay None and allocate zero GPU memory.
        kv = PagedKVCache(
            num_layers=max(self.kv_layers) + 1,
            num_kv_heads=geometry['num_kv_heads'],
            head_dim=geometry['head_dim'],
            dtype=dtype,
            device=device,
            page_size=page_size,
            max_tokens=tokens,
        )
        self.storage[PAGED_KV_CACHE_KEY] = kv
        return kv

    def kv_cache_report(self):
        from matformer.generation.kv_cache import PAGED_KV_CACHE_KEY
        kv = self.storage.get(PAGED_KV_CACHE_KEY)
        return kv.report() if kv is not None else None

    def reset_kv_cache(self):
        from matformer.generation.kv_cache import PAGED_KV_CACHE_KEY
        return self.storage.pop(PAGED_KV_CACHE_KEY, None)


class CachedStuff(AlibiCacheMixin, RopeCacheMixin, KVCacheMixin):
    """Per-model shared cache: storage, auxiliary losses/logs, layer states, ALiBi, RoPE, KV cache."""

    def __init__(self):
        self.slope_cache = {}
        self.bias_cache = {}
        self.rotary_emb_cache = {}
        self.cu_seqlens_cache = {}
        self.storage = {}
        self.additional_losses = []
        self.additional_logs = {}
        self.layer_states = LayerStateCache()
        self.kv_layers = {}

    def get_cu_seqlens_cpu(self, cu_seqlens: torch.Tensor) -> list:
        key = (cu_seqlens.data_ptr(), cu_seqlens.numel(), str(cu_seqlens.device))
        cached = self.cu_seqlens_cache.get(key)
        if cached is not None and cached[0] is cu_seqlens:
            return cached[1]
        values = cu_seqlens.detach().to(device='cpu', dtype=torch.int64).tolist()
        self.cu_seqlens_cache[key] = (cu_seqlens, values)
        while len(self.cu_seqlens_cache) > 8:
            self.cu_seqlens_cache.pop(next(iter(self.cu_seqlens_cache)))
        return values

    def clear_cache(self, cache_name: Optional[str] = None) -> None:
        caches = {
            'slopes': self.slope_cache,
            'bias': self.bias_cache,
            'rotary': self.rotary_emb_cache,
            'cu_seqlens': self.cu_seqlens_cache,
        }
        if cache_name is None:
            for c in caches.values():
                c.clear()
        elif cache_name in caches:
            caches[cache_name].clear()
        else:
            raise ValueError(f"Unknown cache name: {cache_name}")

    def get_cache_size(self) -> Dict[str, int]:
        return {
            'slopes': len(self.slope_cache),
            'bias': len(self.bias_cache),
            'rotary': len(self.rotary_emb_cache),
            'cu_seqlens': len(self.cu_seqlens_cache),
        }


def ensure_cache(cache):
    if cache is None:
        warn("Cache not provided, initializing new cache. Consider passing cache for efficiency.")
        cache = CachedStuff()
    return cache
