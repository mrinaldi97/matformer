# matformer/generation/kv_cache.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import torch

from matformer.utils import env_variables

PAGED_KV_CACHE_KEY = "paged_kv"


class PagedKVCache:
    def __init__(self, num_layers, num_kv_heads, head_dim, dtype, device,
                 page_size: Optional[int] = None, max_tokens: Optional[int] = None):
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device or "cpu")
        self.page_size = env_variables.KV_CACHE_PAGE_SIZE if page_size is None else page_size
        cap = env_variables.KV_CACHE_MAX_TOKENS if max_tokens is None else max_tokens
        self.max_pages = max(1, -(-cap // self.page_size))
        self._free = list(range(self.max_pages))
        self._layers: List[Optional[tuple]] = [None] * num_layers

    def allocate(self, pages: int) -> list:
        if pages > len(self._free):
            raise RuntimeError(f"PagedKVCache out of pages: {pages} asked, {len(self._free)} free "
                               f"({self.max_pages} of {self.page_size} tokens total).")
        return [self._free.pop() for _ in range(pages)]

    def release(self, pages) -> None:
        self._free.extend(pages)

    def layer(self, layer_idx: int, dtype=None, device=None) -> tuple:
        if self._layers[layer_idx] is None:
            shape = (self.max_pages, self.page_size, self.num_kv_heads, self.head_dim)
            dtype, device = dtype or self.dtype, device or self.device
            self._layers[layer_idx] = (torch.empty(shape, dtype=dtype, device=device),
                                       torch.empty(shape, dtype=dtype, device=device))
        return self._layers[layer_idx]

    def new_state(self, batch_size: int) -> "KVBatchState":
        return KVBatchState(self, batch_size)

    def clear(self) -> None:
        self._free = list(range(self.max_pages))
        self._layers = [None] * self.num_layers

    @property
    def token_bytes(self) -> int:
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * self.dtype.itemsize

    @property
    def capacity_tokens(self) -> int:
        return self.max_pages * self.page_size

    @property
    def used_tokens(self) -> int:
        return (self.max_pages - len(self._free)) * self.page_size

    @property
    def bytes(self) -> int:
        live = sum(1 for layer in self._layers if layer is not None)
        return live * 2 * self.capacity_tokens * self.num_kv_heads * self.head_dim * self.dtype.itemsize

    def report(self) -> str:
        return (f"{self.bytes / 2**20:.0f} MiB over {self.max_pages} pages "
                f"[{self.used_tokens}/{self.capacity_tokens} tokens, "
                f"{self.token_bytes / 1024:.1f} KiB/token]")


@dataclass
class KVBatchState:
    cache: PagedKVCache
    page_ids: List[list]
    lengths: List[int]
    phase: str = "prefill"
    backend_state: dict = field(default_factory=dict)

    def __init__(self, cache: PagedKVCache, batch_size: int):
        self.cache, self.page_ids, self.lengths = cache, [[] for _ in range(batch_size)], [0] * batch_size
        self.q_lens, self.version = [0] * batch_size, 0
        self.phase = "prefill"
        self.backend_state = {}

    @property
    def total_tokens(self) -> int:
        return sum(self.lengths)

    def prepare(self, q_lens, phase: Optional[str] = None) -> "KVBatchState":
        q_lens = [int(n) for n in q_lens]
        cache, old = self.cache, self.lengths
        for i, (length, n) in enumerate(zip(old, q_lens)):
            missing = (length + n + cache.page_size - 1) // cache.page_size - len(self.page_ids[i])
            if missing > 0:
                self.page_ids[i].extend(cache.allocate(missing))
        self.lengths = [length + n for length, n in zip(old, q_lens)]
        self.phase = phase or ("decode" if all(n == 1 for n in q_lens) else "prefill")
        self.prefix_lens = old
        self._indexes(q_lens, old)
        self.version += 1
        return self

    def _indexes(self, q_lens, old) -> None:
        device, page_size = self.cache.device, self.cache.page_size
        q = torch.tensor(q_lens, dtype=torch.int32, device=device)
        self.qo_indptr = torch.cat((q.new_zeros(1), q.cumsum(0)))
        counts = torch.tensor([len(pages) for pages in self.page_ids], dtype=torch.int32, device=device)
        self.kv_indptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        self.kv_indices = torch.tensor([page for pages in self.page_ids for page in pages],
                                       dtype=torch.int32, device=device)
        self.kv_last_page_len = torch.tensor([(n - 1) % page_size + 1 for n in self.lengths],
                                             dtype=torch.int32, device=device)
        self.batch_indices = torch.arange(len(q_lens), dtype=torch.int32, device=device).repeat_interleave(q)
        local = (torch.arange(int(q.sum()), dtype=torch.int32, device=device)
                 - self.qo_indptr[:-1].repeat_interleave(q))
        self.positions = torch.tensor(old, dtype=torch.int32, device=device).repeat_interleave(q) + local
        self.seq_lens = self.kv_last_page_len.new_tensor(self.lengths, dtype=torch.int32)
        self.cache_seqlens = self.seq_lens - q.to(self.seq_lens.device)
        # Compute write_pages on CPU from q_lens/old/page_ids to avoid GPU->CPU .tolist() syncs
        write_pages = [
            self.page_ids[b][(p0 + step) // page_size]
            for b, (p0, n) in enumerate(zip(old, q_lens))
            for step in range(n)
        ]
        self.write_pages = torch.tensor(write_pages, dtype=torch.long, device=device)
        self.write_offsets = (self.positions % page_size).long()
        width = max(len(pages) for pages in self.page_ids)
        self.page_table = torch.tensor(
            [pages + [pages[-1]] * (width - len(pages)) for pages in self.page_ids],
            dtype=torch.int32, device=device)

    def write(self, layer_idx, k, v):
        keys, values = self.cache.layer(layer_idx, k.dtype, k.device)
        keys[self.write_pages, self.write_offsets] = k.reshape(-1, *k.shape[-2:]).to(keys.dtype)
        values[self.write_pages, self.write_offsets] = v.reshape(-1, *v.shape[-2:]).to(values.dtype)
        return keys, values

    def gather(self, pages):
        length = int(self.seq_lens.max())
        positions = torch.arange(length, device=pages.device)
        selected = self.page_table[:, (positions // self.cache.page_size).long()]
        return pages[selected, (positions % self.cache.page_size).long()]

    def release(self) -> None:
        self.cache.release(page for pages in self.page_ids for page in pages)
        self.page_ids = [[] for _ in self.page_ids]
        self.lengths = [0] * len(self.lengths)
        self.backend_state.clear()
