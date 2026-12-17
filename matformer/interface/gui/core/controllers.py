"""Generic, frontend-independent OOP controllers shared across Layer 2 (zero tkinter)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Paginator:
    """Reusable offset/limit pagination state for any table or sequence browser."""

    offset: int = 0
    limit: int = 50
    total: int = 0

    def reset(self, *, limit: int | None = None) -> None:
        self.offset = 0
        if limit is not None and limit > 0:
            self.limit = int(limit)

    def step(self, delta_pages: int) -> bool:
        prev = self.offset
        nxt = max(0, self.offset + delta_pages * self.limit)
        if self.total and nxt >= self.total:
            nxt = max(0, ((self.total - 1) // self.limit) * self.limit)
        self.offset = nxt
        return self.offset != prev

    def slice(self, rows: list[Any]) -> list[Any]:
        self.total = len(rows)
        if self.offset >= self.total and self.total > 0:
            self.offset = max(0, ((self.total - 1) // self.limit) * self.limit)
        return rows[self.offset : self.offset + self.limit]

    def summary(self) -> str:
        if not self.total:
            return "0 / 0"
        start = self.offset + 1
        end = min(self.total, self.offset + self.limit)
        return f"{start}–{end} / {self.total}"


@dataclass
class TableFilter:
    """Generic multi-facet + substring filter for any list of row dicts."""

    facets: dict[str, Any] = field(default_factory=dict)
    query: str = ""
    search_fields: tuple[str, ...] = ()
    all_tokens: tuple[str, ...] = ("", "all", "(all)")

    def apply(self, rows: list[dict]) -> list[dict]:
        out = []
        q = (self.query or "").strip().lower()
        for row in rows or ():
            if not isinstance(row, dict):
                continue
            ok = True
            for key, wanted in self.facets.items():
                if wanted is None:
                    continue
                s = str(wanted).strip()
                if s.lower() in self.all_tokens or s.lower().startswith("all "):
                    continue
                if str(row.get(key, "")) != s:
                    ok = False
                    break
            if not ok:
                continue
            if q:
                fields = self.search_fields or tuple(row.keys())
                if not any(q in str(row.get(f, "")).lower() for f in fields):
                    continue
            out.append(row)
        return out


@dataclass
class NavHistory:
    """Browser-style back/forward navigation stack (used by file browser, pages, inspectors)."""

    entries: list[str] = field(default_factory=list)
    index: int = -1

    @property
    def current(self) -> str | None:
        return self.entries[self.index] if 0 <= self.index < len(self.entries) else None

    @property
    def can_back(self) -> bool:
        return self.index > 0

    @property
    def can_forward(self) -> bool:
        return 0 <= self.index < len(self.entries) - 1

    def push(self, item: str) -> None:
        if self.current == item:
            return
        del self.entries[self.index + 1 :]
        self.entries.append(item)
        self.index = len(self.entries) - 1

    def back(self) -> str | None:
        if not self.can_back:
            return None
        self.index -= 1
        return self.current

    def forward(self) -> str | None:
        if not self.can_forward:
            return None
        self.index += 1
        return self.current

    def clear(self) -> None:
        self.entries.clear()
        self.index = -1


class ClusterGridController:
    """Frontend-independent model for 2D neuron/channel/cluster grids (whole-model map & channel editor)."""

    def __init__(
        self,
        *,
        layers: list[dict] | None = None,
        n_channels: int = 0,
        labels: list[int] | None = None,
        selected: set[int] | None = None,
        cluster_names: dict[int, str] | None = None,
        scores: list[float] | None = None,
        on_apply: Callable[[dict], None] | None = None,
    ):
        self.layers = list(layers or [])
        self.n_channels = int(n_channels)
        self.labels = list(labels or [])
        self.selected: set[int] = set(selected or ())
        self.cluster_names: dict[int, str] = dict(cluster_names or {})
        self.scores = list(scores or [])
        self.on_apply = on_apply
        self.search: str = ""
        self.active_cluster: int | None = None

    def toggle_channel(self, idx: int) -> bool:
        if idx in self.selected:
            self.selected.discard(idx)
            return False
        self.selected.add(idx)
        return True

    def select_cluster(self, cluster_id: int, *, additive: bool = False) -> set[int]:
        members = {i for i, cid in enumerate(self.labels) if cid == cluster_id}
        if additive:
            self.selected |= members
        else:
            self.selected = members
        self.active_cluster = cluster_id
        return self.selected

    def select_all(self) -> set[int]:
        self.selected = set(range(self.n_channels))
        return self.selected

    def clear_selection(self) -> None:
        self.selected.clear()
        self.active_cluster = None

    def invert_selection(self) -> set[int]:
        self.selected = set(range(self.n_channels)) - self.selected
        return self.selected

    def visible_channels(self) -> list[int]:
        q = self.search.strip().lower()
        if not q:
            return list(range(self.n_channels))
        out = []
        for i in range(self.n_channels):
            cid = self.labels[i] if i < len(self.labels) else -1
            cname = self.cluster_names.get(cid, "").lower()
            if q in str(i) or q in str(cid) or (cname and q in cname):
                out.append(i)
        return out
